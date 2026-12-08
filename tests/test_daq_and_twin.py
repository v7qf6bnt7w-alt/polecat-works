"""Validation suite for Stage 16A: multi-transport DAQ bridge & Digital Twin comparator."""

from __future__ import annotations

import asyncio
import shutil
import socket
from pathlib import Path

from fastapi.testclient import TestClient
from polecat_rt.api.server import create_app
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.daq.digital_twin import (
    DigitalTwinComparator,
    TestStandState,
    build_predicted_twin_envelope,
)
from polecat_rt.daq.stream_bridge import (
    DAQPacket,
    DAQStreamBridge,
    ReplaySimulatorTransport,
    UDPTransport,
    encode_binary_daq_frame,
    query_daq_telemetry,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    get_design_run,
    record_design_run,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


def _sample_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


class TestStage16ADataAcquisitionAndTwin:
    def test_udp_transport_binary_and_csv_sqlite_wal_persistence(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        mem_db = tmp_path / "udp_mem.db"
        req = _sample_req()
        sol = solve_ballistics_1d(req, db_path=db_path)
        rec = record_design_run(
            sol.state,
            run_id="design-udp-01",
            db_path=mem_db,
            propellant_db_path=db_path,
        )

        async def _run_udp() -> list[DAQPacket]:
            udp = UDPTransport(host="127.0.0.1", port=0)
            bridge = DAQStreamBridge(
                udp,
                test_run_id="daq-udp-test",
                design_run_id=rec.run_id,
                sample_rate_hz=200.0,
                db_path=mem_db,
            )
            await bridge.start()
            port = await udp.wait_ready(timeout_s=3.0)

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                for idx in range(150):
                    pkt = DAQPacket(
                        timestamp_us=1000 * (idx + 1),
                        load_cell_N=700.0 + idx,
                        pc_bar=45.0 + 0.05 * idx,
                        tc_throat_K=450.0 + idx,
                        tc_bulkhead_K=300.0 + 0.1 * idx,
                        seq_no=idx,
                    )
                    if idx % 2 == 0:
                        payload = encode_binary_daq_frame(pkt)
                    else:
                        payload = (
                            f"{pkt.timestamp_us},{pkt.load_cell_N:.2f},{pkt.pc_bar:.3f},"
                            f"{pkt.tc_throat_K:.2f},{pkt.tc_bulkhead_K:.2f}\n"
                        ).encode()
                    sock.sendto(payload, ("127.0.0.1", port))
                    if idx % 25 == 24:
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.08)
            finally:
                sock.close()

            written = await bridge.stop(state="COMPLETED")
            assert written == 150
            return query_daq_telemetry("daq-udp-test", db_path=mem_db)

        logged = asyncio.run(_run_udp())
        assert len(logged) == 150
        assert logged[0].timestamp_us == 1000
        assert logged[-1].timestamp_us == 150_000

    def test_replay_simulator_anomaly_detection_and_auto_calibration(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        local_db = tmp_path / "materials_propellants.db"
        shutil.copy2(db_path, local_db)
        mem_db = tmp_path / "twin_mem.db"
        req = _sample_req()
        sol = solve_ballistics_1d(req, db_path=local_db)
        rec = record_design_run(
            sol.state,
            run_id="design-twin-01",
            db_path=mem_db,
            propellant_db_path=local_db,
        )
        sol_loaded, env = build_predicted_twin_envelope(
            sol,
            design_run_id=rec.run_id,
            memory_db_path=mem_db,
            propellant_db_path=local_db,
        )

        # 1. Perturbed burn -> verify IGNITION alignment & Stage 6/10 calibration RMSE drop
        async def _run_clean() -> DigitalTwinComparator:
            twin = DigitalTwinComparator(
                test_run_id="daq-clean-cal",
                solution=sol_loaded,
                envelope=env,
                design_run_id=rec.run_id,
                armed=True,
                memory_db_path=mem_db,
                propellant_db_path=local_db,
                champions_dir=tmp_path / "champions",
            )
            sim = ReplaySimulatorTransport(
                state_or_solution=sol_loaded,
                sample_rate_hz=120.0,
                time_scale=80.0,
                burn_rate_bias=1.18,
                eta_bias=0.92,
                inject_anomaly=False,
                db_path=local_db,
            )
            bridge = DAQStreamBridge(
                sim,
                test_run_id="daq-clean-cal",
                design_run_id=rec.run_id,
                sample_rate_hz=120.0,
                db_path=mem_db,
            )
            bridge.add_listener(twin.ingest_packet)
            await bridge.start()
            await bridge.wait_finished()
            await twin.finalize_and_calibrate()
            return twin

        twin_clean = asyncio.run(_run_clean())
        assert twin_clean.state is TestStandState.CALIBRATED
        assert twin_clean.ignition_timestamp_us is not None
        assert twin_clean.calibration_summary is not None
        cal = twin_clean.calibration_summary
        assert cal.calibration_version == "daq-cal-daq-clean-cal"
        assert cal.pressure_rmse_after_bar < cal.pressure_rmse_before_bar
        assert cal.thrust_rmse_after_N < cal.thrust_rmse_before_N
        assert len(query_daq_telemetry("daq-clean-cal", db_path=mem_db)) >= 120

        # 2. Injected pressure & thermal spike -> verify ANOMALY_WARNING events fire
        async def _run_anomaly() -> DigitalTwinComparator:
            twin = DigitalTwinComparator(
                test_run_id="daq-anom-check",
                solution=sol_loaded,
                envelope=env,
                design_run_id=rec.run_id,
                armed=True,
                memory_db_path=mem_db,
                propellant_db_path=local_db,
                champions_dir=tmp_path / "champions",
            )
            sim = ReplaySimulatorTransport(
                state_or_solution=sol_loaded,
                sample_rate_hz=120.0,
                time_scale=80.0,
                burn_rate_bias=1.02,
                eta_bias=1.0,
                inject_anomaly=True,
                db_path=local_db,
            )
            bridge = DAQStreamBridge(
                sim,
                test_run_id="daq-anom-check",
                design_run_id=rec.run_id,
                sample_rate_hz=120.0,
                db_path=mem_db,
            )
            bridge.add_listener(twin.ingest_packet)
            await bridge.start()
            await bridge.wait_finished()
            return twin

        twin_anom = asyncio.run(_run_anomaly())
        warn_types = {w.warning_type for w in twin_anom.anomalies}
        assert "OVERPRESSURE_2SIGMA" in warn_types
        assert "THERMAL_RUNAWAY_RATE" in warn_types

    def test_fastapi_daq_start_ws_stop_and_commit(self, tmp_path: Path, db_path: Path) -> None:
        local_db = tmp_path / "materials_propellants.db"
        shutil.copy2(db_path, local_db)
        mem_db = tmp_path / "api_daq_mem.db"
        req = _sample_req()
        sol = solve_ballistics_1d(req, db_path=local_db)
        rec = record_design_run(
            sol.state,
            run_id="design-api-daq",
            db_path=mem_db,
            propellant_db_path=local_db,
        )

        api = create_app(
            outputs_root=tmp_path / "outputs",
            memory_db_path=mem_db,
            propellant_db_path=local_db,
            max_workers=1,
        )
        with TestClient(api) as client:
            start_res = client.post(
                "/api/daq/start",
                json={
                    "design_run_id": rec.run_id,
                    "transport": "replay",
                    "armed": True,
                    "sample_rate_hz": 120.0,
                    "time_scale": 60.0,
                    "burn_rate_bias": 1.15,
                    "eta_bias": 0.94,
                    "inject_anomaly": False,
                },
            )
            assert start_res.status_code == 200
            start_json = start_res.json()
            test_run_id = start_json["test_run_id"]
            assert start_json["state"] == "ARMED"
            assert len(start_json["predicted_envelope"]["pc_upper_2sigma_bar"]) > 20

            ws_frames: list[dict[str, object]] = []
            with client.websocket_connect(start_json["ws_url"]) as ws:
                for _ in range(180):
                    frame = ws.receive_json()
                    ws_frames.append(frame)
                    if frame["stream_finished"]:
                        break

            assert len(ws_frames) >= 1
            assert ws_frames[-1]["stream_finished"] is True
            assert ws_frames[-1]["calibration_summary"] is not None

            commit_res = client.post("/api/daq/commit", json={"test_run_id": test_run_id})
            assert commit_res.status_code == 200
            commit_json = commit_res.json()
            assert commit_json["committed_to_memory"] is True
            assert commit_json["pressure_rmse_improvement_pct"] > 0.0

            updated_rec = get_design_run(rec.run_id, db_path=mem_db)
            assert updated_rec.status is DesignRunStatus.STATIC_FIRE_VERIFIED
