"""Validation suite for Stage 21 Multi-Stage Co-Optimization, Interstage CAD & 3D Stack."""

from __future__ import annotations

from pathlib import Path

import pytest
from polecat_rt.cad_bridge.generator import generate_motor_cad, validate_step_file
from polecat_rt.cad_bridge.interstage_generator import (
    export_full_stack_meshes,
    generate_interstage_cad,
)
from polecat_rt.config import (
    MaterialId,
    PropellantId,
)
from polecat_rt.external_solvers.multistage_optimizer import (
    MultiStageMissionRequirements,
    list_multistage_runs,
    optimize_multistage_vehicle,
)


def _vehicle_requirements() -> MultiStageMissionRequirements:
    return MultiStageMissionRequirements(
        payload_mass_kg=1.2,
        target_apogee_m=2800.0,
        max_vehicle_diameter_m=0.110,
        max_total_length_m=3.2,
        max_accel_g=22.0,
        min_rail_exit_velocity_m_s=22.0,
        min_static_margin_calibers=1.5,
        max_static_margin_calibers=3.0,
        max_q_limit_Pa=140_000.0,
        rail_length_m=4.0,
        booster_propellant_id=PropellantId.KNSO,
        sustainer_propellant_id=PropellantId.KNDX,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def test_multistage_co_optimization_and_rocketpy_flight(tmp_path: Path, db_path: Path) -> None:
    req = _vehicle_requirements()
    mem_db = tmp_path / "polecat_memory.db"
    res = optimize_multistage_vehicle(
        req,
        run_id="stage21_test_01",
        pop_size=24,
        n_generations=10,
        seed=7,
        memory_db_path=mem_db,
        db_path=db_path,
    )

    c = res.champion
    assert res.total_evaluations >= 200
    assert len(res.pareto_front) >= 1
    assert c.booster.propellant_mass_kg > 0.5
    assert c.sustainer.propellant_mass_kg > 0.3
    assert c.sustainer.expansion_ratio > c.booster.expansion_ratio
    assert c.t_coast_s >= 0.5
    assert 0.15 < c.delta_v_split_booster_frac < 0.85
    assert (
        c.glow_kg
        > c.booster.propellant_mass_kg + c.sustainer.propellant_mass_kg + req.payload_mass_kg
    )

    # Verify verified Sustainer vacuum nozzle > Booster sea-level nozzle
    assert res.sustainer_solution.state.nozzle is not None
    assert res.booster_solution.state.nozzle is not None
    assert (
        res.sustainer_solution.state.nozzle.expansion_ratio
        > res.booster_solution.state.nozzle.expansion_ratio
    )

    fl = res.flight
    assert fl.rail_exit_velocity_m_s >= 22.0
    assert fl.apogee_m > 900.0
    assert fl.separation_time_s > 1.0
    assert fl.drag_cd_post_staging < fl.drag_cd_pre_staging
    assert fl.full_stack_static_margin_min_cal >= 1.5
    assert fl.full_stack_static_margin_max_cal <= 3.0
    assert fl.post_staging_static_margin_min_cal >= 1.5
    assert fl.post_staging_static_margin_max_cal <= 3.0

    # Dual parachute recovery dispersion metrics
    assert fl.booster_recovery.dispersion_3sigma_radius_m > 0.0
    assert fl.sustainer_recovery.dispersion_3sigma_radius_m > 0.0
    assert len(fl.booster_recovery.sample_impacts_xy_m) == 25
    assert len(fl.sustainer_recovery.sample_impacts_xy_m) == 25
    assert fl.booster_sustainer_landing_separation_m >= 0.0

    # SQLite WAL memory persistence
    runs = list_multistage_runs(db_path=mem_db)
    assert len(runs) == 1
    assert runs[0].run_id == "stage21_test_01"
    assert runs[0].glow_kg == pytest.approx(c.glow_kg)


def test_interstage_cad_beso_pockets_and_full_stack_meshes(tmp_path: Path, db_path: Path) -> None:

    req = _vehicle_requirements()
    res = optimize_multistage_vehicle(
        req,
        run_id="stage21_cad_01",
        pop_size=18,
        n_generations=8,
        seed=11,
        db_path=db_path,
    )

    b_cad = generate_motor_cad(
        res.booster_solution.state,
        output_dir=tmp_path / "booster_cad",
        db_path=db_path,
    )
    s_cad = generate_motor_cad(
        res.sustainer_solution.state,
        output_dir=tmp_path / "sustainer_cad",
        db_path=db_path,
    )
    inter_cad = generate_interstage_cad(
        res.booster_solution.state,
        res.sustainer_solution.state,
        output_dir=tmp_path / "interstage_cad",
        max_q_Pa=max(30_000.0, res.flight.max_dynamic_pressure_Pa),
        max_accel_g=max(8.0, res.flight.max_accel_g),
        safety_factor=req.safety_factor,
        db_path=db_path,
    )

    rep_collar = validate_step_file(inter_cad.parts["interstage_collar"].step_path)
    rep_mounts = validate_step_file(inter_cad.parts["separation_mounts"].step_path)
    assert rep_collar.is_valid_solid is True
    assert rep_mounts.is_valid_solid is True
    assert inter_cad.beso.mass_saved_pct > 5.0
    assert inter_cad.beso.optimized_shell_mass_kg < inter_cad.beso.initial_shell_mass_kg
    assert inter_cad.beso.keep_out_elements > 0
    assert inter_cad.glb_path.is_file()

    stack = export_full_stack_meshes(
        b_cad,
        inter_cad,
        s_cad,
        output_dir=tmp_path / "full_stack",
        nose_length_m=0.26,
    )
    assert stack.full_stack_glb_path.is_file()
    assert stack.stage2_z_offset_m > stack.interstage_z_offset_m
    assert stack.total_length_m > stack.stage2_z_offset_m
    assert "nosecone" in stack.stage2_stl_paths
    assert stack.interstage_stl_paths["interstage_collar"].is_file()
