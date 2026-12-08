"""Stage 36 & v1.0.2 verification: Rust ICP 3D metrology, pre-fire GO/NO-GO & GUI upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polecat_rt_core
import pytest
from polecat_rt.config import (
    DesignRequirements,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.daq.as_built_verifier import (
    CmmStationMeasurement,
    ORingGlandSpec,
    build_nominal_motor_sdf,
    generate_synthetic_scan_from_field,
    verify_as_built_hardware,
)
from polecat_rt.database import build_database
from polecat_rt.geom_sdf import align_scan_to_sdf, perturb_sdf_as_built
from polecat_rt.memory.design_store import init_memory_db
from polecat_rt.reasoning.empirical_law_learner import list_experimental_observations
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d

import polecat_rt
import polecat_sk


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "materials_propellants.db"
    build_database(db_file)
    return db_file


def _sample_solid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=650.0,
        burn_time_s=1.8,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def _write_ascii_stl(path: Path, points: np.ndarray) -> None:
    """Write ASCII STL triangles covering all axial stations so `.stl` loader sees full scan."""
    pts = np.asarray(points, dtype=np.float64)
    n_tris = len(pts) // 3
    lines = ["solid metrology_scan"]
    for i in range(n_tris):
        p0, p1, p2 = pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        lines.append(f"      vertex {p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}")
        lines.append(f"      vertex {p1[0]:.6f} {p1[1]:.6f} {p1[2]:.6f}")
        lines.append(f"      vertex {p2[0]:.6f} {p2[1]:.6f} {p2[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid metrology_scan")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_stage36_rust_icp_xyz_stl_wall_thinning_and_oring_audit(
    tmp_path: Path,
    seeded_db: Path,
) -> None:
    sol = solve_ballistics_1d(_sample_solid_req(), db_path=seeded_db)
    nom_field = build_nominal_motor_sdf(sol.state, voxel_size_mm=1.2)

    # 1) Misaligned nominal .xyz scan -> Horn ICP aligns closely & exports .glb heatmap
    xyz_pts = generate_synthetic_scan_from_field(
        nom_field,
        translation_mm=(2.5, -1.8, 3.2),
        rotation_deg=(1.5, -2.0, 2.5),
    )
    xyz_path = tmp_path / "hardware_scan.xyz"
    xyz_path.write_text(
        "\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in xyz_pts),
        encoding="utf-8",
    )
    glands = [[0.015, 1.6, 3.2, 0.05]]
    rep_xyz = align_scan_to_sdf(nom_field, scan_file_path=xyz_path, oring_glands=glands)
    assert rep_xyz.icp_converged
    assert rep_xyz.rms_deviation_mm < 0.35
    assert rep_xyz.oring_glands_compliant
    glb_path = tmp_path / "metrology_heatmap.glb"
    rep_xyz.export_glb(glb_path)
    assert glb_path.is_file()
    assert glb_path.stat().st_size > 200

    # 2) STL scan with severe local wall thinning & O-ring gland violation
    defect_pts = generate_synthetic_scan_from_field(
        nom_field,
        translation_mm=(1.0, 0.5, -1.2),
        rotation_deg=(0.4, 0.5, -0.6),
        radial_wall_bias_mm=-1.8,
        oring_z_m=0.015,
        oring_bias_mm=0.22,
    )
    stl_path = tmp_path / "defect_scan.stl"
    _write_ascii_stl(stl_path, np.asarray(defect_pts, dtype=np.float64))
    rep_stl = align_scan_to_sdf(nom_field, scan_file_path=stl_path, oring_glands=glands)
    assert rep_stl.point_count > 100
    assert rep_stl.oring_max_deviation_mm > 0.05
    assert not rep_stl.oring_glands_compliant

    perturbed = perturb_sdf_as_built(
        nom_field,
        rep_stl.aligned_points_m,
        rep_stl.point_deviations_mm,
        influence_radius_mm=10.0,
        reinit_iters=2,
    )
    assert perturbed.active_brick_count > 0


def test_stage36_as_built_verifier_go_vs_nogo_and_empirical_feedback(
    tmp_path: Path,
    seeded_db: Path,
) -> None:
    mem_db = tmp_path / "polecat_memory.db"
    init_memory_db(mem_db)
    sol = solve_ballistics_1d(_sample_solid_req(), db_path=seeded_db)
    state = sol.state
    assert state.casing is not None
    assert state.nozzle is not None

    r_c = 0.5 * state.casing.inner_diameter_m
    t_nom = state.casing.wall_thickness_m
    l_cham = state.casing.length_m
    r_t_nom = 0.5 * state.nozzle.throat_diameter_m
    glands = (ORingGlandSpec(name="fwd_seal", z_center_m=0.012, tolerance_mm=0.05),)

    # Nominal hardware inspection -> GO_FOR_HOT_FIRE + Stage 24 empirical observation logged
    nom_cmm = (
        CmmStationMeasurement(
            z_m=0.012,
            r_inner_actual_m=r_c,
            t_wall_actual_m=t_nom,
            r_throat_actual_m=r_t_nom,
            oring_gland_depth_actual_m=1.605e-3,
        ),
        CmmStationMeasurement(
            z_m=0.5 * l_cham,
            r_inner_actual_m=r_c,
            t_wall_actual_m=t_nom,
            r_throat_actual_m=r_t_nom,
        ),
    )
    cert_go = verify_as_built_hardware(
        state,
        run_id="run_go",
        cmm_stations=nom_cmm,
        oring_glands=glands,
        voxel_size_mm=1.3,
        fem_cell_size_mm=4.5,
        output_dir=tmp_path / "cert_go",
        memory_db_path=mem_db,
        propellant_db_path=seeded_db,
    )
    assert cert_go.verdict == "GO_FOR_HOT_FIRE"
    assert cert_go.oring_glands_compliant
    assert cert_go.as_built_fos_structural >= state.requirements.safety_factor
    assert cert_go.empirical_entry_id is not None
    obs = list_experimental_observations(db_path=mem_db)
    assert any(o.entry_id == cert_go.empirical_entry_id for o in obs)

    # Rejectable hardware: 45% wall thinning + shrunk throat (+Pc spike) + O-ring groove out of spec
    bad_cmm = (
        CmmStationMeasurement(
            z_m=0.012,
            r_inner_actual_m=r_c,
            t_wall_actual_m=0.45 * t_nom,
            r_throat_actual_m=0.82 * r_t_nom,
            oring_gland_depth_actual_m=1.95e-3,
        ),
        CmmStationMeasurement(
            z_m=0.5 * l_cham,
            r_inner_actual_m=r_c,
            t_wall_actual_m=0.45 * t_nom,
            r_throat_actual_m=0.82 * r_t_nom,
        ),
    )
    cert_no = verify_as_built_hardware(
        state,
        run_id="run_nogo",
        cmm_stations=bad_cmm,
        oring_glands=glands,
        voxel_size_mm=1.3,
        fem_cell_size_mm=4.5,
        output_dir=tmp_path / "cert_nogo",
        memory_db_path=mem_db,
        propellant_db_path=seeded_db,
    )
    assert cert_no.verdict == "NO_GO_REJECT"
    assert cert_no.predicted_pc_actual_Pa > cert_no.nominal_pc_max_Pa
    assert cert_no.as_built_fos_structural < cert_go.as_built_fos_structural
    assert len(cert_no.rejection_reasons) >= 2


def test_v102_desktop_selectors_camera_xray_clipping_and_api_multi_regime(
    tmp_path: Path,
    seeded_db: Path,
) -> None:
    """Verify v1.0.2 desktop React/Three.js camera, X-Ray, clipping & FastAPI multi-regime."""
    from fastapi.testclient import TestClient
    from polecat_rt.api.server import create_app

    assert polecat_rt.__version__ == "1.1.0"
    assert polecat_sk.version() == "1.1.0"
    assert polecat_rt_core.version() == "1.1.0"

    repo_root = Path(__file__).resolve().parent.parent
    app_tsx = (repo_root / "polecatworks_app" / "src" / "App.tsx").read_text(encoding="utf-8")
    vp_tsx = (repo_root / "polecatworks_app" / "src" / "components" / "Viewport3D.tsx").read_text(
        encoding="utf-8"
    )
    assert "PropulsionRegime" in app_tsx or "propulsion_regime" in app_tsx
    assert "NozzleArchitecture" in app_tsx or "nozzle_architecture" in app_tsx
    assert "resetCamera" in vp_tsx or "Reset View" in vp_tsx
    assert "localClippingEnabled" in vp_tsx
    assert "XZ" in vp_tsx
    assert "XY" in vp_tsx

    api_app = create_app(
        outputs_root=tmp_path / "api_out",
        memory_db_path=tmp_path / "api_mem.db",
        propellant_db_path=seeded_db,
    )
    with TestClient(api_app) as client:
        catalog = client.get("/api/catalog").json()
        assert "SOLID" in catalog["propulsion_regimes"]
        assert "HYBRID" in catalog["propulsion_regimes"]
        assert "LIQUID_REGEN" in catalog["propulsion_regimes"]
        assert set(catalog["nozzle_architectures"]) >= {
            "CONICAL",
            "RAO_BELL",
            "TOROIDAL_AEROSPIKE",
        }

        sub = client.post(
            "/api/designs/run",
            json={
                "target_avg_thrust_N": 4000.0,
                "burn_time_s": 5.0,
                "max_outer_diameter_m": 0.14,
                "design_chamber_pressure_Pa": 5.0e6,
                "safety_factor": 1.5,
                "propulsion_regime": PropulsionRegime.LIQUID_REGEN.value,
                "propellant_pair_id": PropellantPairId.LOX_ETHANOL_E100.value,
                "nozzle_architecture": NozzleArchitecture.TOROIDAL_AEROSPIKE.value,
                "aerospike_truncation_fraction": 0.30,
                "aerospike_expansion_ratio": 20.0,
            },
        ).json()
        with client.websocket_connect(sub["ws_url"]) as ws:
            final_evt = None
            while True:
                evt = ws.receive_json()
                if evt["status"] != "RUNNING":
                    final_evt = evt
                    break
        assert final_evt is not None
        assert final_evt["status"] == "CONVERGED"
        assert final_evt["intermediate_metrics"]["nozzle_architecture"] == "TOROIDAL_AEROSPIKE"
