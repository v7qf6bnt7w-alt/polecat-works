"""End-to-end verification suite for Polecat Works v1.2.0 bugfixes."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

import polecat_rt
import polecat_sk
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.blueprint_generator import (
    QualificationPackRequest,
    build_complete_manufacturing_qualification_pack,
)
from polecat_rt.cad_bridge.kernel_router import (
    GeometryKernelMode,
    PicoGKPreset,
    build_picogk_voxel_assembly,
    inspect_and_load_vdb,
    is_picogk_available,
)
from polecat_rt.config import (
    DesignRequirements,
    HybridMotorConfig,
    LiquidEngineConfig,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import ensure_database
from polecat_rt.external_solvers.rocketpy_twin import simulate_flight_mission
from polecat_rt.external_solvers.su2_nozzle import run_nozzle_cfd
from polecat_rt.memory.design_store import DesignRunStatus, init_memory_db, record_design_run
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


REPO_ROOT = Path(__file__).resolve().parents[1]


def _setup_dbs(tmp_path: Path) -> tuple[Path, Path]:
    prop_db = ensure_database(tmp_path / "propellants.db")
    mem_db = init_memory_db(tmp_path / "memory.db")
    return prop_db, mem_db


def _seed_solid_run(run_id: str, out_root: Path, prop_db: Path, mem_db: Path) -> None:
    req = DesignRequirements(
        target_avg_thrust_N=900.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.6,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.SOLID,
        nozzle_architecture=NozzleArchitecture.RAO_BELL,
    )
    sol = solve_ballistics_1d(req, db_path=prop_db)
    record_design_run(
        sol.state,
        status=DesignRunStatus.CONVERGED,
        fea_iterations=1,
        wall_clock_s=0.1,
        thermal_soak_margin=0.4,
        dfm_passed=True,
        run_id=run_id,
        db_path=mem_db,
    )
    (out_root / "runs" / run_id).mkdir(parents=True, exist_ok=True)


def _seed_liquid_aerospike_summary(run_id: str, out_root: Path) -> None:
    req = DesignRequirements(
        target_avg_thrust_N=5000.0,
        burn_time_s=8.0,
        max_outer_diameter_m=0.16,
        design_chamber_pressure_Pa=3.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        nozzle_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        nozzle_architecture=NozzleArchitecture.TOROIDAL_AEROSPIKE,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.65,
        ),
    )
    rdir = out_root / "runs" / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "propulsion_regime": "LIQUID_REGEN",
                "nozzle_architecture": "TOROIDAL_AEROSPIKE",
                "dry_mass_kg": 4.2,
                "fos_actual": 1.8,
                "requirements": json.loads(req.model_dump_json()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_version_strictly_1_2_0(tmp_path: Path) -> None:
    assert polecat_rt.__version__ == "1.2.0"
    assert '"version": "1.2.0"' in (REPO_ROOT / "polecatworks_app" / "package.json").read_text()
    assert '"version": "1.2.0"' in (
        REPO_ROOT / "polecatworks_app" / "src-tauri" / "tauri.conf.json"
    ).read_text()
    assert 'version = "1.2.0"' in (REPO_ROOT / "pyproject.toml").read_text()
    assert 'version = "1.2.0"' in (REPO_ROOT / "polecat_gk" / "Cargo.toml").read_text()
    assert 'version = "1.2.0"' in (REPO_ROOT / "polecat_sk" / "Cargo.toml").read_text()
    assert 'version = "1.2.0"' in (REPO_ROOT / "polecat_rt" / "rust_compute" / "Cargo.toml").read_text()

    prop_db, mem_db = _setup_dbs(tmp_path)
    app = create_app(outputs_root=tmp_path / "outputs", memory_db_path=mem_db, propellant_db_path=prop_db)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["version"] == "1.2.0"


def test_step_manufacturing_and_cam_pack_exports(tmp_path: Path) -> None:
    prop_db, mem_db = _setup_dbs(tmp_path)
    out_root = tmp_path / "outputs"
    _seed_solid_run("solid_exp_01", out_root, prop_db, mem_db)
    _seed_liquid_aerospike_summary("aero_exp_02", out_root)

    app = create_app(outputs_root=out_root, memory_db_path=mem_db, propellant_db_path=prop_db)
    with TestClient(app) as client:
        for rid in ("solid_exp_01", "aero_exp_02"):
            r_pack = client.post(f"/api/artifacts/{rid}/export-pack")
            assert r_pack.status_code == 200, r_pack.text
            zip_file = tmp_path / f"{rid}_pack.zip"
            zip_file.write_bytes(r_pack.content)
            with zipfile.ZipFile(zip_file) as zf:
                names = zf.namelist()
                step_hits = [n for n in names if n.endswith(".step")]
                ngc_hits = [n for n in names if n.endswith(".ngc")]
                cli_hits = [n for n in names if n.endswith(".cli")]
                assert step_hits and zf.getinfo(step_hits[0]).file_size > 128
                assert "ISO-10303-21" in zf.read(step_hits[0]).decode("utf-8", errors="ignore")
                assert ngc_hits and zf.getinfo(ngc_hits[0]).file_size > 32
                assert cli_hits and zf.getinfo(cli_hits[0]).file_size > 32
                assert "manufacturing_specs.json" in names
                specs = json.loads(zf.read("manufacturing_specs.json").decode("utf-8"))
                assert specs["polecat_version"] == "1.2.0"

            r_cam = client.post(f"/api/artifacts/{rid}/export-cam-pack")
            assert r_cam.status_code == 200, r_cam.text
            cam_zip = tmp_path / f"{rid}_cam.zip"
            cam_zip.write_bytes(r_cam.content)
            with zipfile.ZipFile(cam_zip) as zf:
                cam_names = zf.namelist()
                assert "lpbf_slices.cli" in cam_names
                assert "post_machining_ports_flanges.ngc" in cam_names

            r_local = client.post(
                "/api/export/save-local",
                json={
                    "artifact_url": f"/api/artifacts/{rid}/export-pack",
                    "filename": f"{rid}_local.zip",
                },
            )
            assert r_local.status_code == 200, r_local.text
            local_path = Path(r_local.json()["saved_path"])
            assert local_path.is_file() and local_path.stat().st_size > 512


def test_complete_qualification_pack_all_regimes_and_folders(tmp_path: Path) -> None:
    prop_db, _ = _setup_dbs(tmp_path)
    out_root = tmp_path / "qual_out"

    cases = [
        QualificationPackRequest(
            propulsion_regime=PropulsionRegime.SOLID,
            nozzle_architecture=NozzleArchitecture.CONICAL,
            propellant_id=PropellantId.KNSO,
            liner_material="Al_6061_T6",
            casing_material_id=MaterialId.AL_6061_T6,
            voxel_size_mm=2.2,
            part_number="PCW-CON-01",
        ),
        QualificationPackRequest(
            propulsion_regime=PropulsionRegime.HYBRID,
            nozzle_architecture=NozzleArchitecture.RAO_BELL,
            propellant_pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
            of_ratio=2.8,
            liner_material="SS_316L",
            casing_material_id=MaterialId.SS_316L,
            voxel_size_mm=2.2,
            part_number="PCW-HYB-02",
        ),
        QualificationPackRequest(
            propulsion_regime=PropulsionRegime.LIQUID_REGEN,
            nozzle_architecture=NozzleArchitecture.TOROIDAL_AEROSPIKE,
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.65,
            liner_material="CuCrZr_Inconel625_Bimetallic",
            casing_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
            voxel_size_mm=2.2,
            part_number="PCW-AKL-03",
        ),
    ]

    for req in cases:
        res = build_complete_manufacturing_qualification_pack(
            req, output_root=out_root, db_path=prop_db
        )
        assert res.zip_path.is_file()
        with zipfile.ZipFile(res.zip_path) as zf:
            names = zf.namelist()
            for folder in (
                "01_CAD_BRep_STEP/",
                "02_Manufacturing_CAM_LPBF/",
                "03_Blueprints_2D/",
                "04_Physics_FEA_FMEA_Dossier/",
            ):
                assert any(n.startswith(folder) for n in names), f"Missing folder {folder} in {names}"
            assert "01_CAD_BRep_STEP/engine_analytical.step" in names
            assert "01_CAD_BRep_STEP/engine_monolithic.vdb" in names
            assert "02_Manufacturing_CAM_LPBF/lpbf_slices.cli" in names
            assert "02_Manufacturing_CAM_LPBF/post_machining_ports_flanges.ngc" in names
            assert "03_Blueprints_2D/blueprints_workshop_light.pdf" in names
            assert "03_Blueprints_2D/blueprints_publication_dark.pdf" in names
            assert "03_Blueprints_2D/engine_blueprint.dxf" in names
            assert "04_Physics_FEA_FMEA_Dossier/polecat_redlines.h" in names
            assert "04_Physics_FEA_FMEA_Dossier/fmea_certification_report.json" in names
            assert "04_Physics_FEA_FMEA_Dossier/qualification_dossier.html" in names
            assert zf.read("03_Blueprints_2D/blueprints_workshop_light.pdf").startswith(b"%PDF")
            assert struct.unpack_from("<Q", zf.read("01_CAD_BRep_STEP/engine_monolithic.vdb"), 0)[0] == 0x56444220


def test_openvdb_export_validity_and_vdb_viewer_roundtrip(tmp_path: Path) -> None:
    prop_db, mem_db = _setup_dbs(tmp_path)
    out_root = tmp_path / "vdb_out"

    # 1. Pure native export_vdb must still emit valid OpenVDB header + leaf topology
    res_native = build_picogk_voxel_assembly(
        preset=PicoGKPreset.HOLLOW_NOZZLE,
        kernel_mode=GeometryKernelMode.POLECAT_NATIVE,
        voxel_size_mm=1.8,
        run_fem=False,
        export_vdb=True,
        output_root=out_root,
        db_path=prop_db,
    )
    assert res_native.vdb_path is not None and res_native.vdb_path.is_file()
    magic = struct.unpack_from("<Q", res_native.vdb_path.read_bytes(), 0)[0]
    assert magic == 0x56444220
    hdr = polecat_sk.inspect_vdb_file(str(res_native.vdb_path))
    assert hdr["grid_type"] == "Tree_float_5_4_3"
    assert hdr["active_voxel_count"] > 100

    # 2. If picogk.26.so is installed, verify real C++ OpenVDB v13 accepts our exported .vdb
    if is_picogk_available():
        from polecat_rt.cad_bridge.kernel_router import _get_picogk_runtime

        rt = _get_picogk_runtime()
        assert rt is not None
        mesh_pk, vol_pk, names_pk = rt.load_vdb_to_trimesh(res_native.vdb_path, voxel_size_mm=1.8)
        assert len(mesh_pk.vertices) > 100
        assert vol_pk > 1.0
        assert names_pk

    # 3. Built-in VDB inspector/loader produces a non-empty .glb via both function & HTTP
    loaded = inspect_and_load_vdb(res_native.vdb_path, output_root=out_root)
    assert loaded["triangle_count"] > 100
    assert Path(loaded["glb_path"]).is_file()

    app = create_app(outputs_root=out_root, memory_db_path=mem_db, propellant_db_path=prop_db)
    with TestClient(app) as client:
        r_path = client.post("/api/vdb/inspect-path", json={"path": str(res_native.vdb_path)})
        assert r_path.status_code == 200, r_path.text
        assert r_path.json()["triangle_count"] > 100

        r_up = client.post(
            "/api/vdb/inspect?filename=test_nozzle.vdb",
            content=res_native.vdb_path.read_bytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        assert r_up.status_code == 200, r_up.text
        assert r_up.json()["grid_info"]["grid_name"] == hdr["grid_name"]


def test_su2_and_axisymmetric_nozzle_cfd_across_regimes(tmp_path: Path) -> None:
    prop_db, mem_db = _setup_dbs(tmp_path)
    out_root = tmp_path / "cfd_out"
    _seed_solid_run("cfd_solid_01", out_root, prop_db, mem_db)
    _seed_liquid_aerospike_summary("cfd_aero_02", out_root)

    req_solid = DesignRequirements(
        target_avg_thrust_N=900.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.6,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )
    cfd_res = run_nozzle_cfd(req_solid, output_dir=tmp_path / "direct_cfd", db_path=prop_db)
    assert cfd_res.Cf_cfd > 0.5
    assert cfd_res.thrust_coeff_cf == cfd_res.Cf_cfd
    assert cfd_res.max_mach > 1.2
    assert len(cfd_res.mach_field) > 20
    assert len(cfd_res.pressure_field) > 20
    assert len(cfd_res.temperature_field) > 20
    assert len(cfd_res.wall_contours) >= 3
    assert cfd_res.mach_contour_path.read_bytes().startswith(b"\x89PNG")

    app = create_app(outputs_root=out_root, memory_db_path=mem_db, propellant_db_path=prop_db)
    with TestClient(app) as client:
        for rid in ("cfd_solid_01", "cfd_aero_02"):
            r = client.post(f"/api/runs/{rid}/cfd")
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["Cf_cfd"] > 0.5
            assert data["max_mach"] > 1.2
            assert len(data["mach_field"]) > 20
            assert len(data["pressure_field"]) > 20
            img = client.get(data["mach_contour_url"])
            assert img.status_code == 200
            assert img.content.startswith(b"\x89PNG")


def test_6dof_flight_across_solid_hybrid_and_liquid_aerospike(tmp_path: Path) -> None:
    prop_db, mem_db = _setup_dbs(tmp_path)
    out_root = tmp_path / "flight_out"
    _seed_solid_run("flt_solid_01", out_root, prop_db, mem_db)
    _seed_liquid_aerospike_summary("flt_aero_02", out_root)

    req_hybrid = DesignRequirements(
        target_avg_thrust_N=1800.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.11,
        design_chamber_pressure_Pa=3.2e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.HYBRID,
        nozzle_architecture=NozzleArchitecture.RAO_BELL,
        hybrid_config=HybridMotorConfig(
            propellant_pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
            of_ratio_target=2.8,
        ),
    )
    res_hyb = simulate_flight_mission(req_hybrid, output_dir=tmp_path / "hyb_mission", db_path=prop_db)
    assert res_hyb.apogee_m > 100.0
    assert res_hyb.max_mach > 0.2
    assert res_hyb.max_g > 1.0
    assert len(res_hyb.altitude_m) > 10
    assert len(res_hyb.downrange_m) == len(res_hyb.t_s)
    assert len(res_hyb.pitch_deg) == len(res_hyb.t_s)
    assert len(res_hyb.gimbal_pitch_deg) == len(res_hyb.t_s)
    assert (tmp_path / "hyb_mission" / "thrust_curve.csv").is_file()

    app = create_app(outputs_root=out_root, memory_db_path=mem_db, propellant_db_path=prop_db)
    with TestClient(app) as client:
        for rid in ("flt_solid_01", "flt_aero_02"):
            r = client.post(f"/api/runs/{rid}/flight")
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["apogee_m"] > 50.0
            assert data["max_mach"] > 0.1
            assert data["max_g"] > 1.0
            assert len(data["t_s"]) > 10
            assert len(data["altitude_m"]) == len(data["t_s"])
            assert len(data["downrange_m"]) == len(data["t_s"])
