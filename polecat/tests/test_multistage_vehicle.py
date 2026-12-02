"""Validation suite for Stage 21 Multi-Stage Co-Optimization, Interstage CAD & 3D Stack."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from polecat.cad.generator import generate_motor_cad, validate_step_file
from polecat.cad.interstage_generator import (
    export_full_stack_meshes,
    generate_interstage_cad,
)
from polecat.config import (
    MaterialId,
    PropellantId,
)
from polecat.mission.multistage_optimizer import (
    MultiStageMissionRequirements,
    list_multistage_runs,
    optimize_multistage_vehicle,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

_QAPP_HOLDER: list[object] = []


def _get_qapp() -> QApplication:
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        if not _QAPP_HOLDER:
            _QAPP_HOLDER.append(existing)
        return existing
    app = QApplication([])
    _QAPP_HOLDER.append(app)
    return app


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


def test_interstage_cad_beso_pockets_and_full_stack_viewport(tmp_path: Path, db_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from polecat.gui.viewport_3d import VIEWPORT_MODES, Polecat3DViewport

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

    # Headless PySide6 3D full-stack assembly inspection: stage X-ray, slice & separation
    assert "multistage" in VIEWPORT_MODES
    app = _get_qapp()
    vp = Polecat3DViewport()
    vp.load_full_stack_bundle(stack)
    assert vp.active_mode == "multistage"
    actors = vp.actor_state
    assert "stage1_casing" in actors
    assert "interstage_collar" in actors
    assert "separation_mounts" in actors
    assert "stage2_casing" in actors
    assert "stage2_nosecone" in actors

    # Stage-by-stage X-Ray opacity controls
    vp.set_stage1_opacity_pct(25)
    vp.set_interstage_opacity_pct(65)
    vp.set_stage2_opacity_pct(80)
    actors = vp.actor_state
    assert actors["stage1_casing"]["opacity"] == pytest.approx(0.25)
    assert actors["interstage_collar"]["opacity"] == pytest.approx(0.65)
    assert actors["stage2_casing"]["opacity"] == pytest.approx(0.80)

    # Axial cross-section slice across stacked 2-stage assembly
    vp.set_section_slice_pct(50)
    assert vp.actor_state["stage1_casing"]["clipped"] is True
    assert vp.actor_state["interstage_collar"]["clipped"] is True

    # Staging separation animation slider moves Stage 1 aft and Stage 2 forward
    vp.set_section_slice_pct(0)
    vp.set_staging_separation_pct(75)
    sep_actors = vp.actor_state
    assert sep_actors["stage1_casing"]["translation_z_m"] < 0.0
    assert sep_actors["interstage_collar"]["translation_z_m"] == pytest.approx(0.0)
    assert sep_actors["stage2_casing"]["translation_z_m"] > 0.0

    vp.close()
    app.processEvents()
