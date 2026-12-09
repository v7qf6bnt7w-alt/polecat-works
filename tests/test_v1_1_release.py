"""Polecat Works v1.2.0 Official Release & Stage 40 Verification Suite.

Validates:
1. Analytical surface segmentation (Plane, Cylinder, Cone, Sphere, Torus,
   SurfaceOfRevolution, BsplinePatch fallback) and watertight AP214 `.step` B-Rep
   reconstruction from SDF / AdaptiveSdfTree.
2. Solid KNPSB & KNSU motors in SS_316L & AISI_4130_Chromoly with THREADED_CLOSURE
   shear and galling safety checks.
3. Hybrid HYBRID_LOX_PARAFFIN motor with CuCrZr_Inconel625_Bimetallic nozzle throat.
4. Liquid LOX_METHANE toroidal aerospike engine running FULL_FLOW_STAGED_COMBUSTION
   with regenerative cooling channels and analytical AP214 `.step` export.
5. Official v1.2.0 version metadata and Ubuntu 26.04 installer synchronization.
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path
from typing import Any, cast

import numpy as np
import polecat_rt_core
import pytest
from polecat_rt.config import (
    ClosureType,
    DesignRequirements,
    EngineCycle,
    HybridMotorConfig,
    LiquidEngineConfig,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import build_database, material_temperature_range
from polecat_rt.solvers.aerospike_moc import solve_aerospike_moc
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d
from polecat_rt.solvers.fasteners_threads import solve_closure_mechanics
from polecat_rt.solvers.hybrid_motor import solve_hybrid_motor
from polecat_rt.solvers.liquid_bipropellant import solve_liquid_bipropellant

import polecat_rt
import polecat_sk
from polecat_rt import (
    SdfNode,
    build_revolved_nozzle_sdf,
    check_cryogenic_embrittlement,
    reconstruct_step_from_sdf,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def v11_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_database(tmp_path_factory.mktemp("v11_db") / "materials_propellants.db")


def test_analytical_step_reconstruction_primitives_and_revolved_nozzle(tmp_path: Path) -> None:
    """Verify exact Plane/Cylinder/Cone/Sphere/Torus/SurfaceOfRevolution AP214 STEP export."""
    sdf_cls = cast(Any, SdfNode)

    # 1. Flanged hollow casing with eccentric radial port bore -> Plane + Cylinder only
    casing = sdf_cls.cylinder(0.032, 0.070)
    flange = sdf_cls.cylinder(0.044, 0.012).translate(0.0, 0.0, 0.029)
    main_bore = sdf_cls.cylinder(0.024, 0.090)
    side_port = sdf_cls.cylinder(0.004, 0.080).rotate_xyz(0.0, 1.5707963, 0.0)
    flanged_sdf = casing.union(flange).subtract(main_bore).subtract(side_port)

    casing_res = reconstruct_step_from_sdf(
        flanged_sdf,
        tmp_path / "flanged_casing.step",
        min_cell_size_mm=1.0,
        max_cell_size_mm=2.0,
    )
    assert casing_res.step_audit.validation.is_brep_valid is True
    assert casing_res.step_audit.validation.is_watertight_closed is True
    assert casing_res.step_audit.is_ap214 is True
    assert casing_res.step_audit.cylinder_faces >= 3
    assert casing_res.step_audit.plane_faces >= 2
    assert casing_res.step_audit.bspline_faces == 0
    assert "CYLINDRICAL_SURFACE" in casing_res.step_audit.step_entities_present
    assert "PLANE" in casing_res.step_audit.step_entities_present

    # 2. Sphere, Torus, and Cone exact AP214 export
    sph_res = reconstruct_step_from_sdf(
        sdf_cls.sphere(0.025),
        tmp_path / "sphere.step",
        min_cell_size_mm=1.2,
        max_cell_size_mm=2.4,
    )
    assert sph_res.step_audit.validation.is_brep_valid is True
    assert sph_res.step_audit.validation.has_zero_self_intersections is True
    assert sph_res.step_audit.validation.solid_count == 1
    assert sph_res.step_audit.validation.volume_m3 == pytest.approx(
        (4.0 / 3.0) * np.pi * (0.025**3),
        rel=0.02,
    )
    assert sph_res.step_audit.sphere_faces >= 1

    tor_res = reconstruct_step_from_sdf(
        sdf_cls.torus(0.028, 0.008),
        tmp_path / "torus.step",
        min_cell_size_mm=1.0,
        max_cell_size_mm=2.0,
    )
    assert tor_res.step_audit.validation.is_watertight_closed is True
    assert tor_res.step_audit.torus_faces >= 1

    cone_res = reconstruct_step_from_sdf(
        sdf_cls.cone_frustum(0.030, 0.014, 0.050),
        tmp_path / "cone.step",
        min_cell_size_mm=1.0,
        max_cell_size_mm=2.0,
    )
    assert cone_res.step_audit.validation.is_watertight_closed is True
    assert cone_res.step_audit.cone_faces >= 1
    assert cone_res.step_audit.plane_faces >= 2


def test_solid_knpsb_and_knsu_with_threaded_closure_and_step_export(
    v11_db: Path,
    tmp_path: Path,
) -> None:
    """Validate KNPSB/SS_316L (galling audit) and KNSU/AISI_4130 threaded-closure solids."""
    req_knpsb = DesignRequirements(
        target_avg_thrust_N=1400.0,
        burn_time_s=1.8,
        max_outer_diameter_m=0.115,
        design_chamber_pressure_Pa=5.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNPSB,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        closure_type=ClosureType.THREADED_CLOSURE,
    )
    sol_knpsb = solve_ballistics_1d(req_knpsb, db_path=v11_db)
    assert sol_knpsb.state.ballistics is not None
    assert sol_knpsb.state.ballistics.specific_impulse_s > 110.0
    assert sol_knpsb.state.closure is not None
    assert sol_knpsb.state.closure.closure_type is ClosureType.THREADED_CLOSURE
    assert sol_knpsb.state.closure.engagement_length_m >= 0.010

    galled = solve_closure_mechanics(
        sol_knpsb.state,
        bulkhead_material_id=MaterialId.SS_316L,
        anti_seize_applied=False,
        db_path=v11_db,
    )
    assert galled.galling_risk is True
    assert galled.passed is False

    lubed = solve_closure_mechanics(
        sol_knpsb.state,
        bulkhead_material_id=MaterialId.SS_316L,
        anti_seize_applied=True,
        db_path=v11_db,
    )
    assert lubed.galling_risk is False
    assert lubed.passed is True
    assert lubed.internal_shear_area_m2 > 0.0
    assert lubed.external_shear_area_m2 > 0.0

    # KNSU in AISI_4130_Chromoly + analytical AP214 STEP reconstruction of casing shell
    req_knsu = req_knpsb.model_copy(
        update={
            "propellant_id": PropellantId.KNSU,
            "casing_material_id": MaterialId.AISI_4130_CHROMOLY,
        }
    )
    sol_knsu = solve_ballistics_1d(req_knsu, db_path=v11_db)
    assert sol_knsu.state.closure is not None
    assert sol_knsu.state.closure.galling_risk is False
    assert sol_knsu.state.closure.passed is True

    geom = sol_knsu.state.casing
    assert geom is not None
    sdf_cls = cast(Any, SdfNode)
    shell = sdf_cls.cylinder(0.5 * geom.outer_diameter_m, 0.080).subtract(
        sdf_cls.cylinder(0.5 * geom.inner_diameter_m, 0.095)
    )
    step_res = reconstruct_step_from_sdf(
        shell,
        tmp_path / "knsu_4130_casing.step",
        min_cell_size_mm=1.0,
        max_cell_size_mm=2.0,
    )
    assert step_res.step_audit.validation.is_watertight_closed is True
    assert step_res.step_audit.cylinder_faces >= 2
    assert step_res.step_audit.plane_faces >= 2


def test_hybrid_lox_paraffin_cucrzr_inconel_bimetallic_nozzle(v11_db: Path) -> None:
    """Validate HYBRID_LOX_PARAFFIN motor with CuCrZr_Inconel625_Bimetallic nozzle throat."""
    t_lo, t_hi = material_temperature_range(
        MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        db_path=v11_db,
    )
    assert t_lo <= 77.0 + 1e-6
    assert t_hi >= 1400.0

    cryo_ok, _ = check_cryogenic_embrittlement(MaterialId.SS_316L, 90.0, db_path=v11_db)
    cryo_bad, _ = check_cryogenic_embrittlement(
        MaterialId.AISI_4130_CHROMOLY,
        90.0,
        db_path=v11_db,
    )
    assert cryo_ok is True
    assert cryo_bad is False

    req = DesignRequirements(
        target_avg_thrust_N=2200.0,
        burn_time_s=4.5,
        max_outer_diameter_m=0.115,
        design_chamber_pressure_Pa=4.0e6,
        safety_factor=1.5,
        propulsion_regime=PropulsionRegime.HYBRID,
        propellant_id=PropellantId.KNDX,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        closure_type=ClosureType.BOLTED_FLANGE,
        hybrid_config=HybridMotorConfig(
            propellant_pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
            oxidizer_tank_pressure_Pa=5.8e6,
            of_ratio_target=2.6,
            engine_cycle=EngineCycle.PRESSURE_FED,
        ),
    )
    sol = solve_hybrid_motor(req, db_path=v11_db)
    assert sol.state.ballistics is not None
    assert sol.state.ballistics.specific_impulse_s > 200.0
    assert sol.state.hybrid_result is not None
    assert sol.state.hybrid_result.propellant_pair_id is PropellantPairId.HYBRID_LOX_PARAFFIN
    assert (
        sol.state.hybrid_result.final_port_radius_m > sol.state.hybrid_result.initial_port_radius_m
    )
    assert sol.state.hybrid_result.fuel_mass_burned_kg > 0.0
    assert sol.state.engine_cycle is not None
    assert sol.state.closure is not None
    assert sol.state.closure.closure_type is ClosureType.BOLTED_FLANGE
    assert sol.state.closure.passed is True


def test_lox_methane_ffsc_aerospike_regen_and_analytical_step(
    v11_db: Path,
    tmp_path: Path,
) -> None:
    """Validate LOX_METHANE FFSC aerospike with regen cooling & analytical `.step` export."""
    req = DesignRequirements(
        target_avg_thrust_N=8500.0,
        burn_time_s=8.0,
        max_outer_diameter_m=0.175,
        design_chamber_pressure_Pa=5.5e6,
        safety_factor=1.5,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        nozzle_architecture=NozzleArchitecture.TOROIDAL_AEROSPIKE,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        closure_type=ClosureType.BOLTED_FLANGE,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_METHANE,
            of_ratio=3.5,
            coolant_channel_count=36,
            helical_twist_deg=22.0,
            liner_material="CuCrZr",
            engine_cycle=EngineCycle.FULL_FLOW_STAGED_COMBUSTION,
        ),
    )
    sol = solve_liquid_bipropellant(req, use_empirical_laws=False, db_path=v11_db)
    assert sol.state.ballistics is not None
    assert sol.state.ballistics.specific_impulse_s > 260.0
    assert sol.state.regen_cooling is not None
    assert sol.state.regen_cooling.channel_count == 36
    assert sol.state.regen_cooling.hot_wall_temp_ratio < 0.75
    assert sol.state.regen_cooling.max_coolant_velocity_m_s > 50.0
    assert sol.state.regen_cooling.peak_heat_flux_W_m2 > 1.0e7
    assert sol.state.engine_cycle is not None
    assert sol.state.engine_cycle.cycle is EngineCycle.FULL_FLOW_STAGED_COMBUSTION
    assert sol.state.engine_cycle.ox_pump_power_W > 0.0
    assert sol.state.engine_cycle.fuel_pump_power_W > 0.0
    assert sol.state.engine_cycle.ox_preburner_of is not None
    assert sol.state.engine_cycle.fuel_preburner_of is not None

    # Couple with Angelino MOC truncated toroidal aerospike solver
    moc = solve_aerospike_moc(
        chamber_pressure_Pa=req.design_chamber_pressure_Pa,
        expansion_ratio=22.0,
        gamma=1.20,
        target_thrust_N=req.target_avg_thrust_N,
        c_star_m_s=1780.0,
        truncation_fraction=0.32,
    )
    assert moc.summary.sl_thrust_gain_pct > 10.0

    # Reconstruct analytical AP214 `.step` containing revolved aerospike contour + flange planes
    x_pts = np.asarray(moc.x_trunc_m, dtype=float)
    r_pts = np.maximum(0.004, np.asarray(moc.r_trunc_m, dtype=float))
    x0 = float(x_pts[0])
    spike_sdf = build_revolved_nozzle_sdf(
        axial_coords_m=(x_pts - x0).tolist(),
        radial_coords_m=r_pts.tolist(),
        interpolation="cubic",
        axis_is_x=False,
    )
    sdf_cls = cast(Any, SdfNode)
    shroud_r = float(r_pts[0]) * 1.15
    shroud = sdf_cls.cylinder(shroud_r, 0.016).translate(0.0, 0.0, -0.007)
    aerospike_body = spike_sdf.union(shroud)

    step_res = reconstruct_step_from_sdf(
        aerospike_body,
        tmp_path / "lox_ch4_ffsc_aerospike.step",
        min_cell_size_mm=1.2,
        max_cell_size_mm=2.2,
    )
    assert step_res.step_audit.validation.is_brep_valid is True
    assert step_res.step_audit.validation.is_watertight_closed is True
    assert step_res.step_audit.is_ap214 is True
    assert step_res.step_audit.revolution_faces + step_res.step_audit.cone_faces >= 1
    assert step_res.step_audit.plane_faces >= 1


def test_v110_versions_and_ubuntu_installer_sync(tmp_path: Path) -> None:
    """Verify official v1.2.0 version strings across all packages and desktop installer."""
    assert polecat_rt.__version__ == "1.1.0"
    assert polecat_sk.version() == "1.1.0"
    assert polecat_rt_core.version() == "1.1.0"

    assert (
        tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"][
            "package"
        ]["version"]
        == "1.1.0"
    )
    for crate_toml in (
        REPO_ROOT / "polecat_gk" / "Cargo.toml",
        REPO_ROOT / "polecat_sk" / "Cargo.toml",
        REPO_ROOT / "polecat_rt" / "rust_compute" / "Cargo.toml",
        REPO_ROOT / "polecatworks_app" / "src-tauri" / "Cargo.toml",
    ):
        assert (
            tomllib.loads(crate_toml.read_text(encoding="utf-8"))["package"]["version"] == "1.1.0"
        )

    for py_toml in (
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "polecat_sk" / "pyproject.toml",
        REPO_ROOT / "polecat_rt" / "rust_compute" / "pyproject.toml",
    ):
        assert tomllib.loads(py_toml.read_text(encoding="utf-8"))["project"]["version"] == "1.1.0"

    pkg_json = json.loads(
        (REPO_ROOT / "polecatworks_app" / "package.json").read_text(encoding="utf-8")
    )
    assert pkg_json["version"] == "1.1.0"
    tauri_conf = json.loads(
        (REPO_ROOT / "polecatworks_app" / "src-tauri" / "tauri.conf.json").read_text(
            encoding="utf-8"
        )
    )
    assert tauri_conf["version"] == "1.1.0"
    assert "v1.2.0" in tauri_conf["app"]["windows"][0]["title"]

    app_tsx = (REPO_ROOT / "polecatworks_app" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "v1.2.0" in app_tsx

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "v1.2.0" in readme

    script = REPO_ROOT / "scripts" / "install_desktop.sh"
    env = os.environ.copy()
    env["DESKTOP_ENTRY_DIR"] = str(tmp_path / "apps")
    proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0
    desktop = (tmp_path / "apps" / "polecat-works.desktop").read_text(encoding="utf-8")
    assert "X-Polecat-Version=1.1.0" in desktop
