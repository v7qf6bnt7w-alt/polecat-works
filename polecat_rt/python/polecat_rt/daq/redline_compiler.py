"""Hardware Redline & E-Stop Threshold Compiler for static-fire DAQ microcontrollers.

Compiles a converged :class:`~polecat_rt.config.EngineState` and
:class:`~polecat_rt.learning.surrogate_model.PolecatPhysicsSurrogate` ``+/- 3 * sigma``
uncertainty bounds into deterministic safety abort envelopes:

* Ignition hard-start ceiling (``Pc_ignition_max`` during ``0 <= t <= 0.25 s``)
* Time-windowed steady over-pressure and flameout/unstart bounds (``Pc_high(t)``, ``Pc_low(t)``)
* Casing/throat thermocouple ``dT/dt`` ceiling & wall abort (``dT_dt_max`` [K/s], ``T_wall_abort``)
* Valve-to-pressure response timeout (``t_valve_ack_max_ms`` [ms])

Exports ready-to-flash headers into ``outputs/daq/``:
* ``polecat_redlines_{run_id}.h`` (C++17 for STM32 / Arduino / Teensy DAQ controllers)
* ``polecat_redlines_{run_id}.py`` (MicroPython for Raspberry Pi Pico / Pi test stands)
"""

from __future__ import annotations

import datetime
import math
import os
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from polecat_rt.config import EngineState, MaterialId, PropulsionRegime
from polecat_rt.learning.surrogate_model import PolecatPhysicsSurrogate

if TYPE_CHECKING:
    from polecat_rt.solvers.transient_startup import TransientStartupResult

_CASING_MAX_SERVICE_TEMP_K: Final[dict[MaterialId, float]] = {
    MaterialId.AL_6061_T6: 520.0,
    MaterialId.SS_304L: 850.0,
    MaterialId.INCONEL_625: 1050.0,
    MaterialId.ISOMOLDED_GRAPHITE: 2600.0,
}

__all__ = [
    "DEFAULT_DAQ_OUTPUT_DIR",
    "IGNITION_WINDOW_S",
    "REDLINE_SCHEMA_SQL",
    "CompiledRedlineArtifacts",
    "CompiledRedlineRecord",
    "RedlineEnvelope",
    "compile_and_export_redlines",
    "compile_redline_envelope",
    "init_redline_tables",
    "list_compiled_redlines",
    "render_cpp_redline_header",
    "render_micropython_redlines",
]

DEFAULT_DAQ_OUTPUT_DIR: Final[Path] = Path("outputs/daq")
IGNITION_WINDOW_S: Final[float] = 0.25
_ENVELOPE_KNOT_COUNT: Final[int] = 32
_PA_TO_BAR: Final[float] = 1.0e-5

REDLINE_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS compiled_redlines (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                TEXT NOT NULL,
    timestamp_utc         TEXT NOT NULL,
    pc_ignition_max_bar   REAL NOT NULL,
    pc_steady_max_bar     REAL NOT NULL,
    pc_steady_min_bar     REAL NOT NULL,
    dt_dt_max_K_s         REAL NOT NULL,
    t_wall_abort_K        REAL NOT NULL,
    t_throat_abort_K      REAL NOT NULL,
    t_valve_ack_max_ms    REAL NOT NULL,
    cpp_header_path       TEXT NOT NULL,
    micropython_path      TEXT NOT NULL
) STRICT;
"""


@dataclass(frozen=True, slots=True)
class RedlineEnvelope:
    """Time-windowed ``+/- 3 * sigma`` E-Stop abort envelope & thermal limits."""

    run_id: str
    burn_time_s: float
    ignition_window_s: float
    pc_ignition_max_Pa: float
    pc_ignition_max_bar: float
    pc_steady_max_Pa: float
    pc_steady_max_bar: float
    pc_steady_min_Pa: float
    pc_steady_min_bar: float
    dt_dt_max_K_s: float
    t_wall_abort_K: float
    t_throat_abort_K: float
    t_valve_ack_max_ms: float
    sigma_pc_rel: float
    sigma_stress_Pa: float
    t_knots_s: tuple[float, ...]
    pc_high_bar: tuple[float, ...]
    pc_low_bar: tuple[float, ...]
    t_wall_high_K: tuple[float, ...] = ()
    startup_phase_end_s: float = 0.0
    shutdown_phase_start_s: float = 0.0
    has_transient_envelope: bool = False


@dataclass(frozen=True, slots=True)
class CompiledRedlineArtifacts:
    """Compiled envelope and paths to exported C++ and MicroPython abort headers."""

    run_id: str
    envelope: RedlineEnvelope
    cpp_header_path: Path
    micropython_path: Path


@dataclass(frozen=True, slots=True)
class CompiledRedlineRecord:
    """SQLite record representing exported DAQ abort firmware thresholds."""

    id: int
    run_id: str
    timestamp_utc: str
    pc_ignition_max_bar: float
    pc_steady_max_bar: float
    pc_steady_min_bar: float
    dt_dt_max_K_s: float
    t_wall_abort_K: float
    t_valve_ack_max_ms: float
    cpp_header_path: str
    micropython_path: str


def _open_wal(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_redline_tables(db_path: str | os.PathLike[str]) -> Path:
    """Initialize ``compiled_redlines`` table in ``polecat_memory.db``."""
    with _open_wal(db_path) as conn:
        conn.executescript(REDLINE_SCHEMA_SQL)
        conn.commit()
    return Path(db_path)


def compile_redline_envelope(
    state: EngineState,
    *,
    run_id: str = "polecat_run",
    surrogate: PolecatPhysicsSurrogate | None = None,
    t_s: Sequence[float] | None = None,
    pc_Pa: Sequence[float] | None = None,
    t_wall_K: Sequence[float] | None = None,
    transient_result: TransientStartupResult | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> RedlineEnvelope:
    """Compile ``+/- 3 * sigma`` & transient physics abort envelopes from ``EngineState``."""
    req = state.requirements
    bal = state.ballistics
    struct = state.structural
    therm = state.thermal

    if transient_result is not None:
        if t_s is None:
            t_s = transient_result.t_s
        if pc_Pa is None:
            pc_Pa = transient_result.pc_Pa
        if t_wall_K is None:
            t_wall_K = transient_result.t_wall_K

    pc_max_nom = bal.max_chamber_pressure_Pa if bal is not None else req.design_chamber_pressure_Pa
    pc_avg_nom = bal.avg_chamber_pressure_Pa if bal is not None else pc_max_nom
    burn_time_s = (
        float(transient_result.t_s[-1])
        if transient_result is not None and len(transient_result.t_s) >= 2
        else (bal.burn_time_s if bal is not None else req.burn_time_s)
    )
    ignition_win = min(IGNITION_WINDOW_S, max(0.08, 0.25 * burn_time_s))
    if transient_result is not None:
        ignition_win = max(ignition_win, float(transient_result.startup_phase_end_s))

    sigma_stress_pa = 0.05 * (struct.von_mises_stress_Pa if struct is not None else 8.0e7)
    sigma_pc_rel = 0.05
    if surrogate is not None:
        pred = surrogate.predict_one(state.requirements, state, propellant_db_path=db_path)
        sigma_stress_pa = max(1.0e5, pred.S_vm_max_std_Pa)
        rel_svm = pred.S_vm_max_std_Pa / max(1.0e6, pred.S_vm_max_mean_Pa)
        rel_imp = pred.total_impulse_std_Ns / max(10.0, pred.total_impulse_mean_Ns)
        sigma_pc_rel = max(0.03, min(0.14, 0.55 * math.hypot(rel_svm, rel_imp)))

    # Structural burst ceiling guard
    burst_pa = (
        struct.burst_pressure_Pa
        if struct is not None
        else pc_max_nom * max(1.35, req.safety_factor * 1.15)
    )
    three_sigma_upper = pc_max_nom * (1.0 + 3.0 * sigma_pc_rel)
    pc_steady_max_pa = min(0.92 * burst_pa, max(pc_max_nom * 1.09, three_sigma_upper))
    pc_ignition_max_pa = min(
        0.96 * burst_pa,
        max(pc_steady_max_pa * 1.06, pc_max_nom * (1.0 + 3.8 * sigma_pc_rel)),
    )
    if transient_result is not None:
        pc_ignition_max_pa = min(
            0.96 * burst_pa,
            max(pc_ignition_max_pa, transient_result.pc_peak_transient_Pa * 1.15),
        )
    if pc_ignition_max_pa <= pc_steady_max_pa:
        pc_ignition_max_pa = pc_steady_max_pa * 1.04

    pc_steady_min_pa = max(1.2e5, pc_avg_nom * max(0.32, 1.0 - 3.0 * sigma_pc_rel))
    if pc_steady_min_pa >= pc_avg_nom * 0.90:
        pc_steady_min_pa = pc_avg_nom * 0.72

    # Thermal redlines (K/s rate of rise and structural material wall limit K)
    if state.propulsion_regime is PropulsionRegime.LIQUID_REGEN and state.regen_cooling is not None:
        rc = state.regen_cooling
        t_wall_abort_k = min(
            0.82 * rc.liner_melt_temp_K, max(rc.peak_hot_wall_temp_K + 85.0, 620.0)
        )
        t_throat_abort_k = t_wall_abort_k + 60.0
    else:
        max_service_k = _CASING_MAX_SERVICE_TEMP_K.get(req.casing_material_id, 550.0)
        t_wall_nom_k = therm.peak_casing_temp_K if therm is not None else 365.0
        t_wall_abort_k = min(max_service_k * 0.96, max(t_wall_nom_k + 90.0, 450.0))
        t_throat_nom_k = therm.peak_nozzle_temp_K if therm is not None else 1150.0
        t_throat_abort_k = max(t_throat_nom_k * 1.15, t_wall_abort_k + 450.0)

    expected_delta_t = max(40.0, (t_wall_abort_k - 293.15) * 0.45)
    dt_dt_max_k_s = max(
        25.0, min(400.0, (expected_delta_t / max(0.4, burn_time_s)) * (2.6 + 6.0 * sigma_pc_rel))
    )
    if transient_result is not None:
        dt_dt_max_k_s = max(dt_dt_max_k_s, transient_result.max_dt_dt_K_s * 1.35)

    # Valve-to-pressure acknowledgment timeout [ms]
    base_lag_ms = 65.0
    if state.feed_network is not None:
        tau_max_ms = (
            max(
                state.feed_network.oxidizer_line.tau_feed_s,
                state.feed_network.fuel_line.tau_feed_s,
            )
            * 1.0e3
        )
        base_lag_ms = 50.0 + tau_max_ms
    t_valve_ack_max_ms = max(95.0, min(450.0, base_lag_ms * (1.45 + 3.0 * sigma_pc_rel)))

    # Build 32-point time-windowed lookup tables Pc_high(t) & Pc_low(t)
    t_knots = np.linspace(0.0, burn_time_s, _ENVELOPE_KNOT_COUNT, dtype=np.float64)
    if t_s is not None and pc_Pa is not None and len(t_s) >= 2 and len(t_s) == len(pc_Pa):
        t_src = np.asarray(t_s, dtype=np.float64)
        pc_src = np.asarray(pc_Pa, dtype=np.float64)
        pc_nom_curve = np.interp(t_knots, t_src, pc_src)
    else:
        pc_nom_curve = np.full_like(t_knots, pc_avg_nom)
        ramp_up = min(0.10, 0.12 * burn_time_s)
        tail_start = 0.90 * burn_time_s
        for idx, tk in enumerate(t_knots):
            if tk < ramp_up:
                pc_nom_curve[idx] = pc_avg_nom * max(0.15, tk / max(1.0e-4, ramp_up))
            elif tk > tail_start:
                pc_nom_curve[idx] = pc_avg_nom * max(
                    0.15, (burn_time_s - tk) / max(1.0e-4, burn_time_s - tail_start)
                )

    high_list: list[float] = []
    low_list: list[float] = []
    tail_cutoff = (
        min(0.95 * burn_time_s, float(transient_result.shutdown_phase_start_s))
        if transient_result is not None
        else 0.90 * burn_time_s
    )
    for tk, p_nom in zip(t_knots, pc_nom_curve, strict=True):
        if float(tk) <= ignition_win:
            high_list.append(float(round(float(pc_ignition_max_pa) * _PA_TO_BAR, 4)))
            low_list.append(0.0)
        elif float(tk) >= tail_cutoff:
            p_tail_hi = (
                max(0.25 * pc_steady_max_pa, min(pc_steady_max_pa, float(p_nom) * 1.35 + 2.0e5))
                if transient_result is not None
                else pc_steady_max_pa
            )
            high_list.append(float(round(float(p_tail_hi) * _PA_TO_BAR, 4)))
            low_list.append(0.0)
        else:
            p_hi = min(
                pc_ignition_max_pa, max(pc_steady_max_pa, float(p_nom) * (1.0 + 3.0 * sigma_pc_rel))
            )
            p_lo = min(pc_steady_min_pa, max(1.0e5, float(p_nom) * (1.0 - 3.0 * sigma_pc_rel)))
            high_list.append(float(round(float(p_hi) * _PA_TO_BAR, 4)))
            low_list.append(float(round(float(p_lo) * _PA_TO_BAR, 4)))

    has_transient = False
    t_wall_high_list: list[float] = []
    if t_s is not None and t_wall_K is not None and len(t_s) >= 2 and len(t_s) == len(t_wall_K):
        has_transient = True
        tw_src = np.asarray(t_wall_K, dtype=np.float64)
        tw_nom_curve = np.interp(t_knots, np.asarray(t_s, dtype=np.float64), tw_src)
        for tw_nom in tw_nom_curve:
            tw_margin = max(45.0, 0.14 * max(0.0, float(tw_nom) - 293.15))
            tw_hi = min(float(t_wall_abort_k), max(380.0, float(tw_nom) + tw_margin))
            t_wall_high_list.append(float(round(float(tw_hi), 3)))

    return RedlineEnvelope(
        run_id=run_id,
        burn_time_s=float(burn_time_s),
        ignition_window_s=float(ignition_win),
        pc_ignition_max_Pa=float(pc_ignition_max_pa),
        pc_ignition_max_bar=float(pc_ignition_max_pa * _PA_TO_BAR),
        pc_steady_max_Pa=float(pc_steady_max_pa),
        pc_steady_max_bar=float(pc_steady_max_pa * _PA_TO_BAR),
        pc_steady_min_Pa=float(pc_steady_min_pa),
        pc_steady_min_bar=float(pc_steady_min_pa * _PA_TO_BAR),
        dt_dt_max_K_s=float(dt_dt_max_k_s),
        t_wall_abort_K=float(t_wall_abort_k),
        t_throat_abort_K=float(t_throat_abort_k),
        t_valve_ack_max_ms=float(t_valve_ack_max_ms),
        sigma_pc_rel=float(sigma_pc_rel),
        sigma_stress_Pa=float(sigma_stress_pa),
        t_knots_s=tuple(round(float(x), 4) for x in t_knots),
        pc_high_bar=tuple(high_list),
        pc_low_bar=tuple(low_list),
        t_wall_high_K=tuple(t_wall_high_list),
        startup_phase_end_s=(
            float(transient_result.startup_phase_end_s)
            if transient_result is not None
            else float(ignition_win)
        ),
        shutdown_phase_start_s=float(tail_cutoff),
        has_transient_envelope=has_transient,
    )


def _format_c_array(values: Sequence[float]) -> str:
    return ", ".join(f"{v:.4f}f" for v in values)


def render_cpp_redline_header(envelope: RedlineEnvelope) -> str:
    """Render standalone C++17 / STM32 / Arduino redline abort header."""
    guard = re.sub(r"[^A-Za-z0-9_]", "_", envelope.run_id).upper()
    n = len(envelope.t_knots_s)
    tw_curve = (
        envelope.t_wall_high_K
        if len(envelope.t_wall_high_K) == n
        else tuple(envelope.t_wall_abort_K for _ in range(n))
    )
    has_trans_cpp = "true" if envelope.has_transient_envelope else "false"
    return f"""#pragma once
#ifndef POLECAT_REDLINES_{guard}_H
#define POLECAT_REDLINES_{guard}_H

// Auto-generated by Polecat Works Stage 19 / Stage 35 Hardware Redline Compiler
// Run ID: {envelope.run_id} | Uncertainty Band: +/- 3*sigma (rel={envelope.sigma_pc_rel:.4f})

#include <cstddef>

namespace polecat_redlines {{

constexpr std::size_t kEnvelopePoints = {n}U;
constexpr float kBurnTimeS = {envelope.burn_time_s:.4f}f;
constexpr float kIgnitionWindowS = {envelope.ignition_window_s:.4f}f;
constexpr bool kHasTransientEnvelope = {has_trans_cpp};
constexpr float kStartupPhaseEndS = {envelope.startup_phase_end_s:.4f}f;
constexpr float kShutdownPhaseStartS = {envelope.shutdown_phase_start_s:.4f}f;

constexpr float kPcIgnitionMaxBar = {envelope.pc_ignition_max_bar:.4f}f;
constexpr float kPcSteadyMaxBar = {envelope.pc_steady_max_bar:.4f}f;
constexpr float kPcSteadyMinBar = {envelope.pc_steady_min_bar:.4f}f;
constexpr float kDtDtMaxKPerS = {envelope.dt_dt_max_K_s:.3f}f;
constexpr float kTWallAbortK = {envelope.t_wall_abort_K:.2f}f;
constexpr float kTThroatAbortK = {envelope.t_throat_abort_K:.2f}f;
constexpr float kValveAckMaxMs = {envelope.t_valve_ack_max_ms:.2f}f;

constexpr float kEnvelopeTimeS[{n}] = {{{_format_c_array(envelope.t_knots_s)}}};
constexpr float kEnvelopePcHighBar[{n}] = {{{_format_c_array(envelope.pc_high_bar)}}};
constexpr float kEnvelopePcLowBar[{n}] = {{{_format_c_array(envelope.pc_low_bar)}}};
constexpr float kEnvelopeTWallHighK[{n}] = {{{_format_c_array(tw_curve)}}};

enum class AbortCode : int {{
    NOMINAL = 0,
    IGNITION_HARD_START = 1,
    STEADY_OVER_PRESSURE = 2,
    FLAMEOUT_UNDER_PRESSURE = 3,
    THERMAL_RUNAWAY_DT_DT = 4,
    WALL_OVER_TEMP = 5,
    VALVE_ACK_TIMEOUT = 6,
}};

inline float interp_limit(
    float t_s,
    const float* xs,
    const float* ys,
    std::size_t n
) {{
    if (t_s <= xs[0]) return ys[0];
    if (t_s >= xs[n - 1]) return ys[n - 1];
    for (std::size_t i = 0; i + 1 < n; ++i) {{
        if (t_s >= xs[i] && t_s <= xs[i + 1]) {{
            const float den = (xs[i + 1] - xs[i]);
            const float frac = (den > 1.0e-6f) ? ((t_s - xs[i]) / den) : 0.0f;
            return ys[i] + frac * (ys[i + 1] - ys[i]);
        }}
    }}
    return ys[n - 1];
}}

inline AbortCode check_abort(
    float t_s,
    float pc_bar,
    float t_wall_K,
    float dT_dt_K_s,
    float valve_elapsed_ms
) {{
    if (t_s <= kIgnitionWindowS && pc_bar > kPcIgnitionMaxBar) {{
        return AbortCode::IGNITION_HARD_START;
    }}
    if (t_s <= kBurnTimeS) {{
        if (t_s > (kValveAckMaxMs * 1.0e-3f) && pc_bar < 1.2f &&
            valve_elapsed_ms > kValveAckMaxMs) {{
            return AbortCode::VALVE_ACK_TIMEOUT;
        }}
        const float p_hi = interp_limit(t_s, kEnvelopeTimeS, kEnvelopePcHighBar, kEnvelopePoints);
        const float p_lo = interp_limit(t_s, kEnvelopeTimeS, kEnvelopePcLowBar, kEnvelopePoints);
        if (pc_bar > p_hi) {{
            return AbortCode::STEADY_OVER_PRESSURE;
        }}
        if (p_lo > 0.0f && pc_bar < p_lo) {{
            return AbortCode::FLAMEOUT_UNDER_PRESSURE;
        }}
    }}
    if (t_wall_K > kTWallAbortK) {{
        return AbortCode::WALL_OVER_TEMP;
    }}
    if (kHasTransientEnvelope && t_s <= kBurnTimeS) {{
        const float tw_hi = interp_limit(t_s, kEnvelopeTimeS, kEnvelopeTWallHighK, kEnvelopePoints);
        if (t_wall_K > tw_hi) {{
            return AbortCode::WALL_OVER_TEMP;
        }}
    }}
    if (dT_dt_K_s > kDtDtMaxKPerS) {{
        return AbortCode::THERMAL_RUNAWAY_DT_DT;
    }}
    return AbortCode::NOMINAL;
}}

}}  // namespace polecat_redlines

#endif  // POLECAT_REDLINES_{guard}_H
"""


def render_micropython_redlines(envelope: RedlineEnvelope) -> str:
    """Render standalone MicroPython / Raspberry Pi redline abort module."""
    n = len(envelope.t_knots_s)
    tw_curve = (
        envelope.t_wall_high_K
        if len(envelope.t_wall_high_K) == n
        else tuple(round(envelope.t_wall_abort_K, 3) for _ in range(n))
    )
    return f'''"""Auto-generated by Polecat Works Stage 19 / Stage 35 Hardware Redline Compiler.

Run ID: {envelope.run_id} | Uncertainty Band: +/- 3*sigma (rel={envelope.sigma_pc_rel:.4f})
"""

BURN_TIME_S = {envelope.burn_time_s:.4f}
IGNITION_WINDOW_S = {envelope.ignition_window_s:.4f}
HAS_TRANSIENT_ENVELOPE = {envelope.has_transient_envelope!r}
STARTUP_PHASE_END_S = {envelope.startup_phase_end_s:.4f}
SHUTDOWN_PHASE_START_S = {envelope.shutdown_phase_start_s:.4f}

PC_IGNITION_MAX_BAR = {envelope.pc_ignition_max_bar:.4f}
PC_STEADY_MAX_BAR = {envelope.pc_steady_max_bar:.4f}
PC_STEADY_MIN_BAR = {envelope.pc_steady_min_bar:.4f}
DT_DT_MAX_K_S = {envelope.dt_dt_max_K_s:.3f}
T_WALL_ABORT_K = {envelope.t_wall_abort_K:.2f}
T_THROAT_ABORT_K = {envelope.t_throat_abort_K:.2f}
T_VALVE_ACK_MAX_MS = {envelope.t_valve_ack_max_ms:.2f}

ENVELOPE_T_S = {envelope.t_knots_s!r}
ENVELOPE_PC_HIGH_BAR = {envelope.pc_high_bar!r}
ENVELOPE_PC_LOW_BAR = {envelope.pc_low_bar!r}
ENVELOPE_T_WALL_HIGH_K = {tw_curve!r}


class AbortCode:
    NOMINAL = 0
    IGNITION_HARD_START = 1
    STEADY_OVER_PRESSURE = 2
    FLAMEOUT_UNDER_PRESSURE = 3
    THERMAL_RUNAWAY_DT_DT = 4
    WALL_OVER_TEMP = 5
    VALVE_ACK_TIMEOUT = 6


def interp_limit(t_s, xs, ys):
    if t_s <= xs[0]:
        return ys[0]
    if t_s >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= t_s <= xs[i + 1]:
            den = xs[i + 1] - xs[i]
            frac = (t_s - xs[i]) / den if den > 1.0e-6 else 0.0
            return ys[i] + frac * (ys[i + 1] - ys[i])
    return ys[-1]


def check_abort(t_s, pc_bar, t_wall_k, dt_dt_k_s, valve_elapsed_ms):
    if t_s <= IGNITION_WINDOW_S and pc_bar > PC_IGNITION_MAX_BAR:
        return AbortCode.IGNITION_HARD_START
    if t_s <= BURN_TIME_S:
        if (
            t_s > (T_VALVE_ACK_MAX_MS * 1.0e-3)
            and pc_bar < 1.2
            and valve_elapsed_ms > T_VALVE_ACK_MAX_MS
        ):
            return AbortCode.VALVE_ACK_TIMEOUT
        p_hi = interp_limit(t_s, ENVELOPE_T_S, ENVELOPE_PC_HIGH_BAR)
        p_lo = interp_limit(t_s, ENVELOPE_T_S, ENVELOPE_PC_LOW_BAR)
        if pc_bar > p_hi:
            return AbortCode.STEADY_OVER_PRESSURE
        if p_lo > 0.0 and pc_bar < p_lo:
            return AbortCode.FLAMEOUT_UNDER_PRESSURE
    if t_wall_k > T_WALL_ABORT_K:
        return AbortCode.WALL_OVER_TEMP
    if HAS_TRANSIENT_ENVELOPE and t_s <= BURN_TIME_S:
        tw_hi = interp_limit(t_s, ENVELOPE_T_S, ENVELOPE_T_WALL_HIGH_K)
        if t_wall_k > tw_hi:
            return AbortCode.WALL_OVER_TEMP
    if dt_dt_k_s > DT_DT_MAX_K_S:
        return AbortCode.THERMAL_RUNAWAY_DT_DT
    return AbortCode.NOMINAL
'''


def _safe_file_stem(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", run_id.strip() or "run")


def list_compiled_redlines(db_path: str | os.PathLike[str]) -> list[CompiledRedlineRecord]:
    """List exported DAQ hardware redline bundles ordered newest-first."""
    init_redline_tables(db_path)
    with _open_wal(db_path) as conn:
        rows = conn.execute("SELECT * FROM compiled_redlines ORDER BY id DESC").fetchall()
    return [
        CompiledRedlineRecord(
            id=int(r["id"]),
            run_id=str(r["run_id"]),
            timestamp_utc=str(r["timestamp_utc"]),
            pc_ignition_max_bar=float(r["pc_ignition_max_bar"]),
            pc_steady_max_bar=float(r["pc_steady_max_bar"]),
            pc_steady_min_bar=float(r["pc_steady_min_bar"]),
            dt_dt_max_K_s=float(r["dt_dt_max_K_s"]),
            t_wall_abort_K=float(r["t_wall_abort_K"]),
            t_valve_ack_max_ms=float(r["t_valve_ack_max_ms"]),
            cpp_header_path=str(r["cpp_header_path"]),
            micropython_path=str(r["micropython_path"]),
        )
        for r in rows
    ]


def compile_and_export_redlines(
    state: EngineState,
    *,
    run_id: str = "polecat_run",
    surrogate: PolecatPhysicsSurrogate | None = None,
    t_s: Sequence[float] | None = None,
    pc_Pa: Sequence[float] | None = None,
    t_wall_K: Sequence[float] | None = None,
    transient_result: TransientStartupResult | None = None,
    output_dir: str | os.PathLike[str] = DEFAULT_DAQ_OUTPUT_DIR,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> CompiledRedlineArtifacts:
    """Compile safety abort envelopes & export ``.h`` and ``.py`` firmware files."""
    envelope = compile_redline_envelope(
        state,
        run_id=run_id,
        surrogate=surrogate,
        t_s=t_s,
        pc_Pa=pc_Pa,
        t_wall_K=t_wall_K,
        transient_result=transient_result,
        db_path=db_path,
    )
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_file_stem(run_id)

    cpp_path = out_dir / f"polecat_redlines_{stem}.h"
    mpy_path = out_dir / f"polecat_redlines_{stem}.py"

    cpp_path.write_text(render_cpp_redline_header(envelope), encoding="utf-8")
    mpy_path.write_text(render_micropython_redlines(envelope), encoding="utf-8")

    if memory_db_path is not None:
        init_redline_tables(memory_db_path)
        now_utc = datetime.datetime.now(datetime.UTC).isoformat()
        with _open_wal(memory_db_path) as conn:
            conn.execute(
                """
                INSERT INTO compiled_redlines (
                    run_id, timestamp_utc, pc_ignition_max_bar, pc_steady_max_bar,
                    pc_steady_min_bar, dt_dt_max_K_s, t_wall_abort_K, t_throat_abort_K,
                    t_valve_ack_max_ms, cpp_header_path, micropython_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now_utc,
                    envelope.pc_ignition_max_bar,
                    envelope.pc_steady_max_bar,
                    envelope.pc_steady_min_bar,
                    envelope.dt_dt_max_K_s,
                    envelope.t_wall_abort_K,
                    envelope.t_throat_abort_K,
                    envelope.t_valve_ack_max_ms,
                    str(cpp_path),
                    str(mpy_path),
                ),
            )
            conn.commit()

    return CompiledRedlineArtifacts(
        run_id=run_id,
        envelope=envelope,
        cpp_header_path=cpp_path,
        micropython_path=mpy_path,
    )
