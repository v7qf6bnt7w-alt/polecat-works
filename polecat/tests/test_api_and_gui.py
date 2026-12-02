"""Validation suite for GLB mesh exporter, FastAPI sidecar, PySide6 GUI, and Tauri v2 scaffold."""

from __future__ import annotations

import io
import json
import os
import signal
import struct
import subprocess
import threading
import zipfile
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

from polecat.api.server import create_app
from polecat.cad.generator import generate_motor_cad
from polecat.cad.mesh_exporter import export_cad_and_fea_glb
from polecat.config import DesignRequirements, MaterialId, PropellantId

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _sample_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=750.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


class TestTrimeshGLBAndVTKExporter:
    def test_exports_binary_glb_with_color0_and_vertex_attributes(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        cad = generate_motor_cad(_sample_req(), output_dir=tmp_path / "cad", db_path=db_path)
        bundle = export_cad_and_fea_glb(cad, output_dir=tmp_path / "meshes")

        assert bundle.glb_path.is_file()
        assert bundle.stress_glb_path.is_file()
        assert bundle.thermal_glb_path.is_file()
        assert bundle.vtk_path.is_file()
        assert len(bundle.stl_paths) == 6
        assert bundle.vertex_count > 100
        assert bundle.face_count > 100
        assert bundle.von_mises_max_pa > bundle.von_mises_min_pa > 0.0
        assert bundle.temp_max_k > bundle.temp_min_k >= 290.0

        # Verify binary glTF 2.0 magic header ("glTF") and vertex color attributes
        glb_bytes = bundle.glb_path.read_bytes()
        assert glb_bytes[:4] == b"glTF"
        assert b"COLOR_0" in glb_bytes

        scene = trimesh.load(bundle.glb_path, file_type="glb")
        assert isinstance(scene, trimesh.Scene | trimesh.Trimesh)

        # Verify multi-node assembly.glb has all 4 parts + stress/thermal attributes
        assert bundle.assembly_glb_path.is_file()
        asm_bytes = bundle.assembly_glb_path.read_bytes()
        assert asm_bytes[:4] == b"glTF"
        json_len = struct.unpack("<I", asm_bytes[12:16])[0]
        gltf_json = json.loads(asm_bytes[20 : 20 + json_len].decode("utf-8"))
        node_names = {n.get("name") for n in gltf_json.get("nodes", [])}
        assert {"casing", "nozzle", "forward_bulkhead", "aft_ring"} <= node_names
        first_attrs = gltf_json["meshes"][0]["primitives"][0]["attributes"]
        assert "_von_mises_pa" in first_attrs
        assert "_temp_k" in first_attrs


class TestFastAPISidecarAndWebSocket:
    def test_health_catalog_async_run_websocket_and_artifact_download(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        mem_db = tmp_path / "api_memory.db"
        out_root = tmp_path / "outputs"
        api = create_app(
            outputs_root=out_root,
            memory_db_path=mem_db,
            propellant_db_path=db_path,
            max_workers=1,
        )

        with TestClient(api) as client:
            # 1. GET /api/health
            h_res = client.get("/api/health")
            assert h_res.status_code == 200
            assert h_res.json()["status"] == "ok"

            # 2. GET /api/catalog
            c_res = client.get("/api/catalog")
            assert c_res.status_code == 200
            cat = c_res.json()
            assert {p["propellant_id"] for p in cat["propellants"]} == {"KNSO", "KNDX"}
            assert len(cat["materials"]) == 4
            assert len(cat["casing_materials"]) == 3
            assert "CNC_LATHE_MILL" in cat["manufacturing_profiles"]
            assert "METAL_LPBF" in cat["manufacturing_profiles"]

            # 3. POST /api/designs/run (fast CAD+DFM+GLB mode in ProcessPoolExecutor)
            run_res = client.post(
                "/api/designs/run",
                json={
                    "target_avg_thrust_N": 750.0,
                    "burn_time_s": 2.0,
                    "max_outer_diameter_m": 0.075,
                    "design_chamber_pressure_Pa": 5.0e6,
                    "safety_factor": 1.5,
                    "propellant_id": "KNSO",
                    "casing_material_id": "Al_6061_T6",
                    "nozzle_material_id": "Isomolded_Graphite",
                    "manufacturing_profile": "CNC_LATHE_MILL",
                    "self_learn": False,
                    "run_fea": False,
                    "run_thermal": False,
                },
            )
            assert run_res.status_code == 200
            sub = run_res.json()
            run_id = sub["run_id"]
            assert sub["status"] == "QUEUED"

            # 4. WS /ws/runs/{run_id} streams progress frames until terminal CONVERGED status
            events: list[dict[str, object]] = []
            with client.websocket_connect(sub["ws_url"]) as ws:
                for _ in range(30):
                    frame = ws.receive_json()
                    events.append(frame)
                    if frame["status"] in ("CONVERGED", "ERROR", "DFM_FAIL", "FEA_STRESS_FAIL"):
                        break

            assert len(events) >= 3
            assert events[-1]["status"] == "CONVERGED"
            assert events[-1]["progress_pct"] == 100.0

            # 5. GET /api/memory/runs & /api/memory/champions
            m_res = client.get("/api/memory/runs")
            assert m_res.status_code == 200
            runs_list = m_res.json()
            assert any(r["run_id"] == run_id for r in runs_list)

            ch_res = client.get("/api/memory/champions")
            assert ch_res.status_code == 200
            assert len(ch_res.json()) >= 1

            # 6. GET /api/artifacts/{run_id}/motor_telemetry.glb & assembly.glb
            art_res = client.get(f"/api/artifacts/{run_id}/motor_telemetry.glb")
            assert art_res.status_code == 200
            assert art_res.content[:4] == b"glTF"

            asm_res = client.get(f"/api/artifacts/{run_id}/assembly.glb")
            assert asm_res.status_code == 200
            assert asm_res.content[:4] == b"glTF"

            # 7. GET /api/runs/{run_id}/summary
            sum_res = client.get(f"/api/runs/{run_id}/summary")
            assert sum_res.status_code == 200
            summary_json = sum_res.json()
            assert len(summary_json["t_s"]) > 5
            assert len(summary_json["Pc_bar"]) == len(summary_json["t_s"])
            assert len(summary_json["dfm_checks"]) >= 4
            assert len(summary_json["mc_sampled_fos"]) == 200
            assert summary_json["fos_actual"] > 0.0

            # 8. GET /api/artifacts/{run_id}/manufacturing-pack & POST /export-pack
            expected_pack_files = {
                "casing.step",
                "nozzle.step",
                "forward_bulkhead.step",
                "aft_ring.step",
                "motor_assembly.step",
                "casing.dxf",
                "nozzle.dxf",
                "forward_bulkhead.dxf",
                "aft_ring.dxf",
                "motor_assembly.dxf",
                f"fabrication_pack_{run_id}.pdf",
                "assembly.glb",
                "summary.json",
                "dfm_audit.json",
            }

            pack_res = client.get(f"/api/artifacts/{run_id}/manufacturing-pack")
            assert pack_res.status_code == 200
            assert pack_res.headers["content-type"] == "application/zip"
            with zipfile.ZipFile(io.BytesIO(pack_res.content)) as zf:
                assert expected_pack_files <= set(zf.namelist())

            export_res = client.post(f"/api/artifacts/{run_id}/export-pack")
            assert export_res.status_code == 200
            assert export_res.headers["content-type"] == "application/zip"
            with zipfile.ZipFile(io.BytesIO(export_res.content)) as zf:
                assert expected_pack_files <= set(zf.namelist())

            pdf_res = client.get(f"/api/artifacts/{run_id}/fabrication_pack_{run_id}.pdf")
            assert pdf_res.status_code == 200
            assert pdf_res.content.startswith(b"%PDF-")

            dxf_res = client.get(f"/api/artifacts/{run_id}/nozzle.dxf")
            assert dxf_res.status_code == 200
            assert b"DIMENSIONS" in dxf_res.content

            # 9. POST /api/runs/{run_id}/flight & POST /api/runs/{run_id}/cfd
            fl_res = client.post(
                f"/api/runs/{run_id}/flight",
                json={
                    "airframe_mass_kg": 3.0,
                    "caliber_m": 0.085,
                    "length_m": 1.65,
                    "nose_length_m": 0.32,
                    "fin_count": 4,
                    "rail_length_m": 3.0,
                    "launch_altitude_m": 250.0,
                },
            )
            assert fl_res.status_code == 200
            fl_json = fl_res.json()
            assert fl_json["apogee_m"] > 300.0
            assert fl_json["rail_exit_velocity_m_s"] > 15.0
            assert len(fl_json["altitude_m"]) == len(fl_json["t_s"])

            cfd_res = client.post(f"/api/runs/{run_id}/cfd")
            assert cfd_res.status_code == 200
            cfd_json = cfd_res.json()
            assert cfd_json["Cf_cfd"] > 0.8
            assert 0.5 < cfd_json["eta_nozzle_cfd"] <= 1.15
            assert isinstance(cfd_json["flow_separation_detected"], bool)

            mach_res = client.get(f"/api/artifacts/{run_id}/mach_contour.png")
            assert mach_res.status_code == 200
            assert mach_res.content[:4] == b"\x89PNG"


class TestPySide6NativeGUIAndTauriScaffold:
    def test_headless_pyside6_main_window_viewport_modes_and_worker(
        self, tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from polecat.gui.main_window import PolecatMainWindow
        from polecat.gui.viewport_3d import VIEWPORT_MODES

        app = QApplication.instance() or QApplication([])
        mem_db = tmp_path / "gui_mem.db"
        win = PolecatMainWindow(
            output_dir=tmp_path / "gui_out",
            memory_db_path=mem_db,
            propellant_db_path=db_path,
        )

        req = win.current_design_requirements()
        assert req.target_avg_thrust_N == pytest.approx(800.0)

        # Execute worker off-thread (fast CAD+DFM+GLB pass) and wait for completion signal
        worker = win.trigger_pipeline_run(run_fea=False, run_thermal=False)
        assert worker.wait(30_000)
        app.processEvents()

        assert win.viewport_3d.mesh_bundle is not None
        for mode in VIEWPORT_MODES:
            win.viewport_3d.set_view_mode(mode)
            assert win.viewport_3d.active_mode == mode

        # Clicking the recorded run in the memory table reloads it into the GUI
        records = win.telemetry_tabs.refresh_memory_table()
        assert len(records) == 1
        win.load_historical_run(records[0].run_id)
        win.close()
        app.processEvents()

    def test_install_desktop_script_and_tauri_v2_configuration(self, tmp_path: Path) -> None:
        script_path = REPO_ROOT / "scripts" / "install_desktop.sh"
        assert script_path.is_file()
        env = os.environ.copy()
        env["DESKTOP_ENTRY_DIR"] = str(tmp_path / "apps")
        proc = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True)
        assert proc.returncode == 0
        desktop_file = tmp_path / "apps" / "polecat-works.desktop"
        assert desktop_file.is_file()
        desktop_text = desktop_file.read_text(encoding="utf-8")
        assert "Name=Polecat Works\n" in desktop_text
        assert "TAS Engineering" not in desktop_text

        # Verify Tauri v2 & React dark workstation files
        tauri_conf = json.loads(
            (REPO_ROOT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
        )
        assert tauri_conf["productName"] == "Polecat Works"
        assert tauri_conf["identifier"] == "engineering.tas.polecat"
        assert "binaries/polecat-server" in tauri_conf["bundle"]["externalBin"]

        lib_rs = (REPO_ROOT / "desktop" / "src-tauri" / "src" / "lib.rs").read_text(
            encoding="utf-8"
        )
        assert "SidecarState" in lib_rs
        assert "killpg" in lib_rs
        assert "/api/health" in lib_rs
        assert "export_manufacturing_pack" in lib_rs
        assert "tauri_plugin_dialog" in lib_rs
        assert "/export-pack" in lib_rs

        cargo_toml = (REPO_ROOT / "desktop" / "src-tauri" / "Cargo.toml").read_text(
            encoding="utf-8"
        )
        assert "tauri-plugin-dialog" in cargo_toml

        caps_default = json.loads(
            (REPO_ROOT / "desktop" / "src-tauri" / "capabilities" / "default.json").read_text(
                encoding="utf-8"
            )
        )
        assert "dialog:allow-save" in caps_default["permissions"]

        app_tsx = (REPO_ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
        assert "#0B0F19" in app_tsx
        assert "#111827" in app_tsx
        assert "Viewport3D" in app_tsx
        assert "AnalyticsDrawer" in app_tsx

        viewport_tsx = (REPO_ROOT / "desktop" / "src" / "components" / "Viewport3D.tsx").read_text(
            encoding="utf-8"
        )
        assert "@react-three/fiber" in viewport_tsx
        assert "@react-three/drei" in viewport_tsx
        assert "localClippingEnabled" in viewport_tsx
        assert "GizmoHelper" in viewport_tsx

        analytics_tsx = (
            REPO_ROOT / "desktop" / "src" / "components" / "AnalyticsDrawer.tsx"
        ).read_text(encoding="utf-8")
        assert "echarts-for-react" in analytics_tsx
        assert "@tauri-apps/plugin-dialog" in analytics_tsx
        assert "/export-pack" in analytics_tsx
        assert "Flight &amp; Nozzle CFD" in analytics_tsx
        assert "mach_contour.png" in analytics_tsx
        assert "Export STEP & Manufacturing Pack" in analytics_tsx

        test_stand_tsx = (
            REPO_ROOT / "desktop" / "src" / "components" / "TestStandLive.tsx"
        ).read_text(encoding="utf-8")
        assert "IGNITION_DETECTED" in test_stand_tsx
        assert "POST_BURN_CALIBRATING" in test_stand_tsx
        assert "Commit Static Fire to Retroactive Memory" in test_stand_tsx
        assert "Test Stand Live" in app_tsx

    def test_thread_safe_signal_guard_and_worker_traceback(
        self, tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from polecat.gui.main_window import PolecatMainWindow
        from polecat.gui.worker import install_thread_safe_signal_guard

        install_thread_safe_signal_guard()

        # Worker threads calling signal.signal must no-op instead of raising ValueError
        thread_errors: list[BaseException] = []
        thread_returns: list[object] = []

        def _worker_probe() -> None:
            try:
                thread_returns.append(signal.signal(signal.SIGINT, signal.SIG_DFL))
            except BaseException as exc:
                thread_errors.append(exc)

        probe = threading.Thread(target=_worker_probe)
        probe.start()
        probe.join(timeout=5.0)
        assert not thread_errors
        assert thread_returns == [None]

        # Main thread still delegates to real signal.signal
        prev_handler = signal.getsignal(signal.SIGINT)
        try:
            returned = signal.signal(signal.SIGINT, prev_handler)
            assert returned is not None
        finally:
            signal.signal(signal.SIGINT, prev_handler)

        # Injected worker exception must emit full traceback to console_log
        app = QApplication.instance() or QApplication([])
        win = PolecatMainWindow(
            output_dir=tmp_path / "gui_tb_out",
            memory_db_path=tmp_path / "gui_tb_mem.db",
            propellant_db_path=db_path,
        )
        failures: list[str] = []

        def _boom(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError("injected-worker-boom")

        monkeypatch.setattr("polecat.gui.worker.solve_ballistics_1d", _boom)
        worker = win.trigger_pipeline_run(run_fea=False, run_thermal=False)
        worker.runFailed.connect(failures.append)
        assert worker.wait(30_000)
        app.processEvents()

        assert len(failures) == 1
        assert "Traceback (most recent call last):" in failures[0]
        assert "injected-worker-boom" in failures[0]
        console_text = win.console_log.toPlainText()
        assert "Traceback (most recent call last):" in console_text
        assert "injected-worker-boom" in console_text
        win.close()
        app.processEvents()

    def test_gui_app_preinit_and_worker_stage3_through_fea_and_viewport(
        self, tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        import matplotlib
        from PySide6.QtWidgets import QApplication

        import polecat.gui.app as gui_app
        from polecat.gui.main_window import PolecatMainWindow

        assert os.environ.get("MPLBACKEND") == "Agg"
        assert matplotlib.get_backend().lower() == "agg"
        assert gui_app.main(["polecat-gui", "--smoke-test"]) == 0

        app = QApplication.instance()
        assert app is not None
        assert app.applicationName() == "Polecat Works"

        win = PolecatMainWindow(
            output_dir=tmp_path / "gui_e2e_out",
            memory_db_path=tmp_path / "gui_e2e_mem.db",
            propellant_db_path=db_path,
        )
        win.self_learn_checkbox.setChecked(True)

        stages: list[str] = []
        failures: list[str] = []
        worker = win.trigger_pipeline_run(run_fea=True, run_thermal=False)
        worker.progressChanged.connect(lambda stage, _pct, _msg: stages.append(stage))
        worker.runFailed.connect(failures.append)
        assert worker.wait(120_000)
        app.processEvents()

        assert failures == []
        assert any("Stage 3: Surrogate NSGA-II Optimizer" in s for s in stages)
        assert any("Stage 4: Headless 3D B-Rep CAD" in s for s in stages)
        assert any("Stage 5: Gmsh C3D10 + CalculiX FEA" in s for s in stages)
        assert win.viewport_3d.mesh_bundle is not None
        assert win.viewport_3d.mesh_bundle.vtk_path.is_file()
        win.viewport_3d.set_view_mode("stress")
        assert str(win.viewport_3d.active_mode) == "stress"
        win.viewport_3d.set_view_mode("assembly")
        assert str(win.viewport_3d.active_mode) == "assembly"
        win.close()
        app.processEvents()
