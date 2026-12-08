"""High-rate live static-fire DAQ ingestion transports and async SQLite WAL persistence.

Supports three asynchronous hardware/replay transports:

1. :class:`SerialTransport` (``pyserial-asyncio``) for USB/ACM serial bridges
   (``/dev/ttyUSB*``, ``/dev/ttyACM*``) streaming 100-1000 Hz CSV or binary
   sensor frames.
2. :class:`UDPTransport` (:class:`asyncio.DatagramProtocol`) for Ethernet/Wi-Fi
   DAQ nodes pushing CSV lines or packed binary frames.
3. :class:`ReplaySimulatorTransport` replaying historical CSV static-fire logs or
   synthesizing a realistic noisy burn trajectory from a solved motor at a
   configurable ``time_scale`` for hardware-free Ubuntu workstation testing.

Every packet is persisted asynchronously to a dedicated SQLite3 WAL table
(``daq_telemetry_logs``) keyed by ``test_run_id`` and linked to
``design_run_id`` in ``polecat_memory.db``.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import math
import os
import sqlite3
import struct
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import serial_asyncio

from polecat_rt.config import DesignRequirements, EngineState, MaterialId, PropellantId
from polecat_rt.core_accel import (
    DAQBatchEvalResult,
    RedlineCheckResult,
    check_redline_frame,
    parse_and_check_daq_batch,
)
from polecat_rt.database import get_propellant_props
from polecat_rt.memory.design_store import init_memory_db, resolve_memory_db_path
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d

__all__ = [
    "BINARY_FRAME_HEADER",
    "BINARY_FRAME_STRUCT",
    "DAQ_SCHEMA_SQL",
    "RAW_BINARY_FRAME_STRUCT",
    "AsyncSQLiteTelemetryWriter",
    "BaseDAQTransport",
    "DAQPacket",
    "DAQStreamBridge",
    "ReplaySimulatorTransport",
    "SerialTransport",
    "UDPTransport",
    "encode_binary_daq_frame",
    "evaluate_redline_frame",
    "export_daq_to_static_fire_df",
    "init_daq_tables",
    "parse_and_check_binary_stream",
    "parse_daq_frame",
    "query_daq_telemetry",
]

BINARY_FRAME_HEADER: Final[bytes] = b"\xaa\x55"
#: Framed binary packet: 2-byte sync (0xAA55), uint64 timestamp_us, 4x float32 sensors (26 bytes).
BINARY_FRAME_STRUCT: Final[struct.Struct] = struct.Struct("<2sQ4f")
#: Unframed binary payload fallback: uint64 timestamp_us + 4x float32 sensors (24 bytes).
RAW_BINARY_FRAME_STRUCT: Final[struct.Struct] = struct.Struct("<Q4f")

PacketCallback = Callable[["DAQPacket"], Awaitable[Any] | Any]

DAQ_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS daq_test_runs (
    test_run_id         TEXT PRIMARY KEY,
    design_run_id       TEXT REFERENCES design_runs (run_id) ON DELETE SET NULL,
    transport_kind      TEXT NOT NULL,
    started_utc         TEXT NOT NULL,
    ended_utc           TEXT,
    sample_rate_hz      REAL NOT NULL,
    packet_count        INTEGER NOT NULL DEFAULT 0,
    state               TEXT NOT NULL DEFAULT 'IDLE',
    calibration_version TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS daq_telemetry_logs (
    log_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    test_run_id    TEXT NOT NULL REFERENCES daq_test_runs (test_run_id) ON DELETE CASCADE,
    design_run_id  TEXT,
    seq_no         INTEGER NOT NULL,
    timestamp_us   INTEGER NOT NULL,
    load_cell_N    REAL NOT NULL,
    pc_bar         REAL NOT NULL,
    tc_throat_K    REAL NOT NULL,
    tc_bulkhead_K  REAL NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_daq_telemetry_run_ts
    ON daq_telemetry_logs (test_run_id, timestamp_us);
"""


# --------------------------------------------------------------------------- #
# Packet Record & Binary / CSV Codec
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class DAQPacket:
    """Single 5-channel static test-stand telemetry frame."""

    timestamp_us: int
    load_cell_N: float
    pc_bar: float
    tc_throat_K: float
    tc_bulkhead_K: float
    seq_no: int = 0


def encode_binary_daq_frame(pkt: DAQPacket) -> bytes:
    """Encode a :class:`DAQPacket` into a 26-byte little-endian sync-framed binary packet."""
    return BINARY_FRAME_STRUCT.pack(
        BINARY_FRAME_HEADER,
        int(pkt.timestamp_us),
        float(pkt.load_cell_N),
        float(pkt.pc_bar),
        float(pkt.tc_throat_K),
        float(pkt.tc_bulkhead_K),
    )


def parse_daq_frame(raw: bytes | str, seq_no: int = 0) -> DAQPacket | None:
    """Parse either a framed/unframed binary DAQ packet or CSV line into :class:`DAQPacket`."""
    if isinstance(raw, bytes):
        if len(raw) == BINARY_FRAME_STRUCT.size and raw.startswith(BINARY_FRAME_HEADER):
            _hdr, ts_us, f_n, pc_b, t_th, t_bh = BINARY_FRAME_STRUCT.unpack(raw)
            if all(math.isfinite(v) for v in (f_n, pc_b, t_th, t_bh)):
                return DAQPacket(
                    int(ts_us), float(f_n), float(pc_b), float(t_th), float(t_bh), seq_no
                )
            return None
        if len(raw) == RAW_BINARY_FRAME_STRUCT.size and not raw.lstrip()[:1].isdigit():
            ts_us, f_n, pc_b, t_th, t_bh = RAW_BINARY_FRAME_STRUCT.unpack(raw)
            if all(math.isfinite(v) for v in (f_n, pc_b, t_th, t_bh)):
                return DAQPacket(
                    int(ts_us), float(f_n), float(pc_b), float(t_th), float(t_bh), seq_no
                )
            return None
        try:
            text = raw.decode("utf-8", errors="ignore").strip()
        except Exception:
            return None
    else:
        text = raw.strip()

    if not text or text.startswith("#") or text.lower().startswith("timestamp"):
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 5:
        return None
    try:
        ts_val = int(float(parts[0]))
        f_val = float(parts[1])
        pc_val = float(parts[2])
        t_th_val = float(parts[3])
        t_bh_val = float(parts[4])
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in (f_val, pc_val, t_th_val, t_bh_val)):
        return None
    return DAQPacket(ts_val, f_val, pc_val, t_th_val, t_bh_val, seq_no)


def evaluate_redline_frame(
    pkt: DAQPacket,
    *,
    t_s: float,
    dt_dt_k_s: float = 0.0,
    ignition_window_s: float = 0.25,
    pc_ignition_max_bar: float = 65.0,
    pc_steady_max_bar: float = 58.0,
    pc_steady_min_bar: float = 10.0,
    dt_dt_max_k_s: float = 450.0,
    t_wall_abort_k: float = 520.0,
    t_throat_abort_k: float = 2400.0,
) -> RedlineCheckResult:
    """Evaluate a :class:`DAQPacket` against compiled redlines via Rust ``polecat_core``."""
    return check_redline_frame(
        t_s=t_s,
        pc_bar=pkt.pc_bar,
        tc_throat_k=pkt.tc_throat_K,
        tc_bulkhead_k=pkt.tc_bulkhead_K,
        dt_dt_k_s=dt_dt_k_s,
        ignition_window_s=ignition_window_s,
        pc_ignition_max_bar=pc_ignition_max_bar,
        pc_steady_max_bar=pc_steady_max_bar,
        pc_steady_min_bar=pc_steady_min_bar,
        dt_dt_max_k_s=dt_dt_max_k_s,
        t_wall_abort_k=t_wall_abort_k,
        t_throat_abort_k=t_throat_abort_k,
    )


def parse_and_check_binary_stream(
    raw_bytes: bytes | bytearray,
    *,
    ignition_window_s: float = 0.25,
    pc_ignition_max_bar: float = 65.0,
    pc_steady_max_bar: float = 58.0,
    pc_steady_min_bar: float = 10.0,
    dt_dt_max_k_s: float = 450.0,
    t_wall_abort_k: float = 520.0,
    t_throat_abort_k: float = 2400.0,
) -> DAQBatchEvalResult:
    """Zero-allocation binary DAQ batch parse + inline redline evaluation."""
    return parse_and_check_daq_batch(
        raw_bytes,
        ignition_window_s=ignition_window_s,
        pc_ignition_max_bar=pc_ignition_max_bar,
        pc_steady_max_bar=pc_steady_max_bar,
        pc_steady_min_bar=pc_steady_min_bar,
        dt_dt_max_k_s=dt_dt_max_k_s,
        t_wall_abort_k=t_wall_abort_k,
        t_throat_abort_k=t_throat_abort_k,
    )


# --------------------------------------------------------------------------- #
# SQLite3 WAL Persistence & Query Helpers
# --------------------------------------------------------------------------- #
def _open_wal_conn(mem_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(mem_path, timeout=30.0)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_daq_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Initialize ``daq_test_runs`` and ``daq_telemetry_logs`` inside ``polecat_memory.db``."""
    mem_path = init_memory_db(resolve_memory_db_path(db_path))
    conn = _open_wal_conn(mem_path)
    try:
        conn.executescript(DAQ_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return mem_path


def query_daq_telemetry(
    test_run_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> list[DAQPacket]:
    """Read raw logged packets for ``test_run_id`` ordered by ascending ``timestamp_us``."""
    mem_path = init_daq_tables(db_path)
    conn = _open_wal_conn(mem_path)
    try:
        sql = (
            "SELECT seq_no, timestamp_us, load_cell_N, pc_bar, tc_throat_K, tc_bulkhead_K "
            "FROM daq_telemetry_logs WHERE test_run_id = ? ORDER BY timestamp_us ASC, log_id ASC"
        )
        params: tuple[Any, ...] = (test_run_id,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (test_run_id, int(limit))
        rows = conn.execute(sql, params).fetchall()
        return [
            DAQPacket(
                timestamp_us=int(r["timestamp_us"]),
                load_cell_N=float(r["load_cell_N"]),
                pc_bar=float(r["pc_bar"]),
                tc_throat_K=float(r["tc_throat_K"]),
                tc_bulkhead_K=float(r["tc_bulkhead_K"]),
                seq_no=int(r["seq_no"]),
            )
            for r in rows
        ]
    finally:
        conn.close()


def export_daq_to_static_fire_df(
    test_run_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Export logged DAQ packets into a DataFrame matching ``calibrate_from_static_fire``."""
    packets = query_daq_telemetry(test_run_id, db_path=db_path)
    if not packets:
        return pd.DataFrame(
            columns=[
                "timestamp_s",
                "chamber_pressure_bar",
                "thrust_N",
                "tc_throat_K",
                "tc_bulkhead_K",
            ]
        )
    t0_us = packets[0].timestamp_us
    ts_list: list[float] = []
    pc_list: list[float] = []
    f_list: list[float] = []
    th_list: list[float] = []
    bh_list: list[float] = []
    prev_t = -1.0
    for pkt in packets:
        t_s = max(prev_t + 1.0e-5, (pkt.timestamp_us - t0_us) * 1.0e-6)
        prev_t = t_s
        ts_list.append(t_s)
        pc_list.append(pkt.pc_bar)
        f_list.append(pkt.load_cell_N)
        th_list.append(pkt.tc_throat_K)
        bh_list.append(pkt.tc_bulkhead_K)
    return pd.DataFrame(
        {
            "timestamp_s": ts_list,
            "chamber_pressure_bar": pc_list,
            "thrust_N": f_list,
            "tc_throat_K": th_list,
            "tc_bulkhead_K": bh_list,
        }
    )


class AsyncSQLiteTelemetryWriter:
    """Non-blocking batched async writer dumping high-rate packets into SQLite WAL."""

    def __init__(
        self,
        test_run_id: str,
        design_run_id: str | None,
        db_path: Path,
        *,
        batch_size: int = 64,
        flush_interval_s: float = 0.04,
    ) -> None:
        self.test_run_id = test_run_id
        self.design_run_id = design_run_id
        self.db_path = db_path
        self.batch_size = max(1, batch_size)
        self.flush_interval_s = flush_interval_s
        self._queue: asyncio.Queue[DAQPacket | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self.written_count = 0

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._writer_loop())

    async def enqueue(self, pkt: DAQPacket) -> None:
        await self._queue.put(pkt)

    def _flush_batch_sync(self, batch: list[DAQPacket]) -> None:
        if not batch:
            return
        conn = _open_wal_conn(self.db_path)
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO daq_telemetry_logs (
                        test_run_id,
                        design_run_id,
                        seq_no,
                        timestamp_us,
                        load_cell_N,
                        pc_bar,
                        tc_throat_K,
                        tc_bulkhead_K
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            self.test_run_id,
                            self.design_run_id,
                            pkt.seq_no,
                            pkt.timestamp_us,
                            pkt.load_cell_N,
                            pkt.pc_bar,
                            pkt.tc_throat_K,
                            pkt.tc_bulkhead_K,
                        )
                        for pkt in batch
                    ],
                )
                conn.execute(
                    """
                    UPDATE daq_test_runs
                       SET packet_count = packet_count + ?
                     WHERE test_run_id = ?
                    """,
                    (len(batch), self.test_run_id),
                )
            self.written_count += len(batch)
        finally:
            conn.close()

    async def _writer_loop(self) -> None:
        batch: list[DAQPacket] = []
        stop_requested = False
        while not stop_requested:
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=self.flush_interval_s)
                if item is None:
                    stop_requested = True
                else:
                    batch.append(item)
                    while len(batch) < self.batch_size and not self._queue.empty():
                        nxt = self._queue.get_nowait()
                        if nxt is None:
                            stop_requested = True
                            break
                        batch.append(nxt)
            except TimeoutError:
                pass

            if batch and (stop_requested or len(batch) >= self.batch_size or self._queue.empty()):
                to_write = batch
                batch = []
                await asyncio.to_thread(self._flush_batch_sync, to_write)

    async def flush_and_close(self) -> int:
        if self._task is not None:
            await self._queue.put(None)
            await self._task
            self._task = None
        return self.written_count


# --------------------------------------------------------------------------- #
# Asynchronous Transports: Serial, UDP, Replay Simulator
# --------------------------------------------------------------------------- #
class BaseDAQTransport(ABC):
    """Abstract async sensor stream transport emitting :class:`DAQPacket` instances."""

    transport_kind: str = "base"

    @abstractmethod
    async def run(self, on_packet: PacketCallback) -> None:
        """Start streaming frames into ``on_packet`` until stopped or exhausted."""

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully stop the transport."""


async def _dispatch_packet(cb: PacketCallback, pkt: DAQPacket) -> None:
    res = cb(pkt)
    if asyncio.iscoroutine(res):
        await res


class SerialTransport(BaseDAQTransport):
    """Async USB/ACM serial transport powered by ``pyserial-asyncio``."""

    transport_kind: str = "serial"

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 921600,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self._stop_event = asyncio.Event()
        self._writer: asyncio.StreamWriter | None = None

    async def run(self, on_packet: PacketCallback) -> None:
        reader, writer = await serial_asyncio.open_serial_connection(
            url=self.port,
            baudrate=self.baudrate,
        )
        self._writer = writer
        seq = 0
        try:
            while not self._stop_event.is_set():
                peek = await reader.read(2)
                if not peek:
                    break
                if peek == BINARY_FRAME_HEADER:
                    rest = await reader.readexactly(BINARY_FRAME_STRUCT.size - 2)
                    pkt = parse_daq_frame(peek + rest, seq_no=seq)
                else:
                    rest_line = await reader.readline()
                    pkt = parse_daq_frame(peek + rest_line, seq_no=seq)
                if pkt is not None:
                    seq += 1
                    await _dispatch_packet(on_packet, pkt)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def stop(self) -> None:
        self._stop_event.set()
        if self._writer is not None:
            self._writer.close()


class _UDPDAQProtocol(asyncio.DatagramProtocol):
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        on_packet: PacketCallback,
    ) -> None:
        self._loop = loop
        self._on_packet = on_packet
        self._seq = 0

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        _ = addr
        if len(data) == BINARY_FRAME_STRUCT.size and data.startswith(BINARY_FRAME_HEADER):
            pkt = parse_daq_frame(data, seq_no=self._seq)
            if pkt is not None:
                self._seq += 1
                self._loop.create_task(_dispatch_packet(self._on_packet, pkt))
            return
        for line in data.splitlines():
            pkt = parse_daq_frame(line, seq_no=self._seq)
            if pkt is not None:
                self._seq += 1
                self._loop.create_task(_dispatch_packet(self._on_packet, pkt))


class UDPTransport(BaseDAQTransport):
    """Async Ethernet/Wi-Fi UDP datagram listener implementing ``DatagramProtocol``."""

    transport_kind: str = "udp"

    def __init__(self, host: str = "127.0.0.1", port: int = 9900) -> None:
        self.host = host
        self.port = int(port)
        self.bound_port: int = self.port
        self._stop_event = asyncio.Event()
        self._ready_event = asyncio.Event()
        self._transport: asyncio.DatagramTransport | None = None

    async def wait_ready(self, timeout_s: float = 5.0) -> int:
        await asyncio.wait_for(self._ready_event.wait(), timeout=timeout_s)
        return self.bound_port

    async def run(self, on_packet: PacketCallback) -> None:
        loop = asyncio.get_running_loop()
        transport, _proto = await loop.create_datagram_endpoint(
            lambda: _UDPDAQProtocol(loop, on_packet),
            local_addr=(self.host, self.port),
        )
        self._transport = transport
        sockname = transport.get_extra_info("sockname")
        if isinstance(sockname, tuple) and len(sockname) >= 2:
            self.bound_port = int(sockname[1])
        self._ready_event.set()
        try:
            await self._stop_event.wait()
        finally:
            transport.close()

    async def stop(self) -> None:
        self._stop_event.set()
        if self._transport is not None:
            self._transport.close()


class ReplaySimulatorTransport(BaseDAQTransport):
    """High-rate CSV or physics-synthesized replay simulator with Gaussian noise & time scaling."""

    transport_kind: str = "replay"

    def __init__(
        self,
        *,
        csv_path: str | os.PathLike[str] | None = None,
        state_or_solution: Ballistics1DSolution | EngineState | DesignRequirements | None = None,
        sample_rate_hz: float = 200.0,
        time_scale: float = 1.0,
        noise_pc_bar: float = 0.35,
        noise_thrust_N: float = 6.5,
        noise_temp_K: float = 2.0,
        burn_rate_bias: float = 1.06,
        eta_bias: float = 0.96,
        inject_anomaly: bool = False,
        seed: int = 42,
        db_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.state_or_solution = state_or_solution
        self.sample_rate_hz = float(max(20.0, min(2000.0, sample_rate_hz)))
        self.time_scale = float(max(0.1, time_scale))
        self.noise_pc_bar = float(noise_pc_bar)
        self.noise_thrust_N = float(noise_thrust_N)
        self.noise_temp_K = float(noise_temp_K)
        self.burn_rate_bias = float(burn_rate_bias)
        self.eta_bias = float(eta_bias)
        self.inject_anomaly = bool(inject_anomaly)
        self.seed = int(seed)
        self.db_path = db_path
        self._stop_event = asyncio.Event()

    def _build_packets(self) -> list[DAQPacket]:
        rng = np.random.default_rng(self.seed)
        if self.csv_path is not None and self.csv_path.is_file():
            df = pd.read_csv(self.csv_path)
            cols = {c.lower(): c for c in df.columns}
            t_col = cols.get("timestamp_us") or cols.get("timestamp_s")
            if t_col is None:
                raise ValueError(f"Replay CSV missing timestamp column: {list(df.columns)}")
            t_raw = df[t_col].to_numpy(dtype=np.float64)
            t_us_arr = t_raw if "us" in t_col.lower() else np.rint(t_raw * 1.0e6)
            pc_arr = df[cols.get("pc_bar") or cols["chamber_pressure_bar"]].to_numpy(
                dtype=np.float64
            )
            f_arr = df[cols.get("load_cell_n") or cols["thrust_n"]].to_numpy(dtype=np.float64)
            th_arr = (
                df[cols["tc_throat_k"]].to_numpy(dtype=np.float64)
                if "tc_throat_k" in cols
                else 310.0 + 480.0 * (pc_arr / max(1.0, float(np.max(pc_arr))))
            )
            bh_arr = (
                df[cols["tc_bulkhead_k"]].to_numpy(dtype=np.float64)
                if "tc_bulkhead_k" in cols
                else 296.0 + 0.08 * (th_arr - 296.0)
            )
            packets: list[DAQPacket] = []
            for idx in range(len(t_us_arr)):
                packets.append(
                    DAQPacket(
                        timestamp_us=int(t_us_arr[idx]),
                        load_cell_N=float(
                            max(0.0, f_arr[idx] + rng.normal(0.0, self.noise_thrust_N))
                        ),
                        pc_bar=float(max(1.0, pc_arr[idx] + rng.normal(0.0, self.noise_pc_bar))),
                        tc_throat_K=float(
                            max(250.0, th_arr[idx] + rng.normal(0.0, self.noise_temp_K))
                        ),
                        tc_bulkhead_K=float(max(250.0, bh_arr[idx] + rng.normal(0.0, 0.8))),
                        seq_no=idx,
                    )
                )
            return packets

        # Synthesize realistic test-stand burn sequence (+ lead-in + post-burn soak)
        src = self.state_or_solution
        if src is None:
            src = DesignRequirements(
                target_avg_thrust_N=800.0,
                burn_time_s=2.0,
                max_outer_diameter_m=0.075,
                design_chamber_pressure_Pa=5.0e6,
                safety_factor=1.5,
                propellant_id=PropellantId.KNSO,
                casing_material_id=MaterialId.AL_6061_T6,
                nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
            )
        if isinstance(src, Ballistics1DSolution):
            sol = src
        else:
            sol = solve_ballistics_1d(src, db_path=self.db_path)

        req = sol.state.requirements
        prop_db = get_propellant_props(req.propellant_id, db_path=self.db_path)
        assert sol.state.grain is not None
        assert sol.state.nozzle is not None

        # Physical propellant dispersion so post-burn calibration improves RMSE
        from polecat_rt.external_solvers.static_fire_tuner import _simulate_trajectories_on_grid

        lead_s = 0.25
        burn_nom_s = float(sol.t[-1])
        burn_true_s = max(0.35, burn_nom_s / max(0.5, self.burn_rate_bias))
        soak_s = 0.45
        total_s = lead_s + burn_true_s + soak_s
        dt_s = 1.0 / self.sample_rate_hz
        n_samples = max(120, round(total_s / dt_s))
        t_grid = np.linspace(0.0, total_s, n_samples, dtype=np.float64)

        t_burn_rel = t_grid - lead_s
        in_burn = (t_burn_rel >= 0.0) & (t_burn_rel <= burn_true_s + 0.15)
        t_ode_sub = np.maximum(0.0, t_burn_rel[in_burn])

        pc_true_pa, f_true_n, _ = _simulate_trajectories_on_grid(
            t_eval_s=t_ode_sub,
            burn_duration_target_s=burn_true_s,
            grain=sol.state.grain,
            throat_area_m2=sol.state.nozzle.throat_area_m2,
            rho_p_kg_m3=prop_db.density_kg_m3,
            burn_rate_coeff_a=prop_db.burn_rate_coeff_a * self.burn_rate_bias,
            pressure_exponent_n=prop_db.pressure_exponent_n,
            c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
            eta_c_star=min(1.0, prop_db.eta_c_star * self.eta_bias),
            c_f=(
                float(np.max(sol.F_thrust))
                / max(1.0, float(np.max(sol.P_c)) * sol.state.nozzle.throat_area_m2)
            ),
        )

        pc_bar_arr = np.full(n_samples, 1.01325, dtype=np.float64)
        f_n_arr = np.zeros(n_samples, dtype=np.float64)
        pc_bar_arr[in_burn] = np.maximum(1.01325, pc_true_pa * 1.0e-5)
        f_n_arr[in_burn] = np.maximum(0.0, f_true_n)
        # Sharp realistic igniter ramp on first 30 ms of burn
        ramp = (t_burn_rel >= 0.0) & (t_burn_rel < 0.03)
        if np.any(ramp):
            alpha_ramp = np.clip(t_burn_rel[ramp] / 0.03, 0.05, 1.0)
            pc_bar_arr[ramp] *= alpha_ramp
            f_n_arr[ramp] *= alpha_ramp

        # Thermal soak profile on nozzle throat & forward bulkhead thermocouples [K]
        t_th_arr = np.full(n_samples, 295.0, dtype=np.float64)
        t_bh_arr = np.full(n_samples, 294.0, dtype=np.float64)
        for i, tr in enumerate(t_burn_rel):
            if tr <= 0.0:
                t_th_arr[i] = 295.0
                t_bh_arr[i] = 294.0
            elif tr <= burn_true_s:
                frac = tr / burn_true_s
                t_th_arr[i] = 295.0 + 780.0 * (1.0 - math.exp(-2.2 * frac))
                t_bh_arr[i] = 294.0 + 42.0 * frac
            else:
                after = tr - burn_true_s
                peak_th = 295.0 + 780.0 * (1.0 - math.exp(-2.2))
                t_th_arr[i] = peak_th - 35.0 * min(1.0, after)
                t_bh_arr[i] = 336.0 + 18.0 * (1.0 - math.exp(-1.5 * after))

        if self.inject_anomaly:
            mid_mask = (t_burn_rel >= 0.42 * burn_true_s) & (t_burn_rel <= 0.62 * burn_true_s)
            pc_bar_arr[mid_mask] *= 1.42
            f_n_arr[mid_mask] *= 1.38
            t_th_arr[t_burn_rel >= 0.42 * burn_true_s] += 260.0

        packets = []
        for idx in range(n_samples):
            packets.append(
                DAQPacket(
                    timestamp_us=round(float(t_grid[idx]) * 1.0e6),
                    load_cell_N=float(
                        max(0.0, f_n_arr[idx] + rng.normal(0.0, self.noise_thrust_N))
                    ),
                    pc_bar=float(max(0.5, pc_bar_arr[idx] + rng.normal(0.0, self.noise_pc_bar))),
                    tc_throat_K=float(
                        max(250.0, t_th_arr[idx] + rng.normal(0.0, self.noise_temp_K))
                    ),
                    tc_bulkhead_K=float(max(250.0, t_bh_arr[idx] + rng.normal(0.0, 0.8))),
                    seq_no=idx,
                )
            )
        return packets

    async def run(self, on_packet: PacketCallback) -> None:
        packets = self._build_packets()
        if not packets:
            return
        t_start = asyncio.get_running_loop().time()
        t0_us = packets[0].timestamp_us
        for pkt in packets:
            if self._stop_event.is_set():
                break
            target_elapsed = ((pkt.timestamp_us - t0_us) * 1.0e-6) / self.time_scale
            wait_s = target_elapsed - (asyncio.get_running_loop().time() - t_start)
            if wait_s > 0.001:
                await asyncio.sleep(min(wait_s, 0.1))
            await _dispatch_packet(on_packet, pkt)

    async def stop(self) -> None:
        self._stop_event.set()


# --------------------------------------------------------------------------- #
# DAQ Stream Bridge (Ingestion + WAL Persistence + Listener Fan-Out)
# --------------------------------------------------------------------------- #
class DAQStreamBridge:
    """Async DAQ ingestion coordinator linking a transport to SQLite WAL & Twin."""

    def __init__(
        self,
        transport: BaseDAQTransport,
        *,
        test_run_id: str | None = None,
        design_run_id: str | None = None,
        sample_rate_hz: float = 200.0,
        db_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.test_run_id = test_run_id or f"daq-{uuid.uuid4().hex[:10]}"
        self.design_run_id = design_run_id
        self.transport = transport
        self.sample_rate_hz = float(sample_rate_hz)
        self.mem_path = init_daq_tables(db_path)
        self.writer = AsyncSQLiteTelemetryWriter(
            self.test_run_id,
            self.design_run_id,
            self.mem_path,
        )
        self._listeners: list[PacketCallback] = []
        self._run_task: asyncio.Task[None] | None = None
        self.received_count = 0

    def add_listener(self, callback: PacketCallback) -> None:
        self._listeners.append(callback)

    def _register_test_run_sync(self) -> None:
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        conn = _open_wal_conn(self.mem_path)
        try:
            with conn:
                d_id: str | None = self.design_run_id
                if d_id is not None:
                    exists = conn.execute(
                        "SELECT 1 FROM design_runs WHERE run_id = ?",
                        (d_id,),
                    ).fetchone()
                    if exists is None:
                        d_id = None
                conn.execute(
                    """
                    INSERT OR REPLACE INTO daq_test_runs (
                        test_run_id,
                        design_run_id,
                        transport_kind,
                        started_utc,
                        sample_rate_hz,
                        packet_count,
                        state
                    ) VALUES (?, ?, ?, ?, ?, 0, 'RUNNING')
                    """,
                    (
                        self.test_run_id,
                        d_id,
                        self.transport.transport_kind,
                        now_iso,
                        self.sample_rate_hz,
                    ),
                )
        finally:
            conn.close()

    def _finalize_test_run_sync(self, state: str, calibration_version: str | None = None) -> None:
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        conn = _open_wal_conn(self.mem_path)
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE daq_test_runs
                       SET ended_utc = ?, state = ?, calibration_version = ?
                     WHERE test_run_id = ?
                    """,
                    (now_iso, state, calibration_version, self.test_run_id),
                )
        finally:
            conn.close()

    async def _on_packet(self, pkt: DAQPacket) -> None:
        self.received_count += 1
        await self.writer.enqueue(pkt)
        for listener in self._listeners:
            await _dispatch_packet(listener, pkt)

    async def start(self) -> None:
        await asyncio.to_thread(self._register_test_run_sync)
        self.writer.start()
        self._run_task = asyncio.create_task(self.transport.run(self._on_packet))

    async def wait_finished(self) -> int:
        if self._run_task is not None:
            await self._run_task
        # Give UDP pending tasks one short event-loop turn before flushing
        await asyncio.sleep(0.01)
        written = await self.writer.flush_and_close()
        await asyncio.to_thread(self._finalize_test_run_sync, "COMPLETED")
        return written

    async def stop(self, *, state: str = "STOPPED", calibration_version: str | None = None) -> int:
        await self.transport.stop()
        if self._run_task is not None and not self._run_task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(self._run_task, timeout=2.0)
        written = await self.writer.flush_and_close()
        await asyncio.to_thread(self._finalize_test_run_sync, state, calibration_version)
        return written
