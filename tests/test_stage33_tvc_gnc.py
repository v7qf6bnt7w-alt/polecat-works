"""Stage 33 Verification Suite: TVC EMA Sizing, LQR Wind-Gust GNC, Cardan CAD & GUI."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from polecat.cad.generator import generate_motor_cad
from polecat.cad.gimbal_generator import generate_tvc_gimbal_cad
from polecat.config import DesignRequirements, MaterialId, PropellantId
from polecat.gui.main_window import PolecatMainWindow
from polecat.gui.tvc_gnc_panel import PolecatTvcGncPanel
from polecat.mission.rocketpy_twin import simulate_tvc_controlled_mission
from polecat.solvers.ballistics_1d import solve_ballistics_1d
from polecat.solvers.tvc_dynamics import (
    TvcDesignSpec,
    WindGustConfig,
    size_tvc_actuators,
)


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


def _qapp() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def test_gimbal_inertia_torque_and_ema_sizing(tmp_path: Path) -> None:
    """Verify CAD-derived gimbal inertia, torque breakdown, and dual-axis EMA sizing."""
    req = _sample_req()
    sol = solve_ballistics_1d(req)
    cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad")

    inert_full, act_full = size_tvc_actuators(
        sol.state,
        cad_result=cad,
        spec=TvcDesignSpec(
            gimbal_mode="whole_engine",
            max_gimbal_angle_deg=7.0,
            max_slew_rate_deg_s=25.0,
        ),
    )
    inert_noz, act_noz = size_tvc_actuators(
        sol.state,
        cad_result=cad,
        spec=TvcDesignSpec(
            gimbal_mode="nozzle_only",
            max_gimbal_angle_deg=7.0,
            max_slew_rate_deg_s=25.0,
        ),
    )

    assert inert_full.gimbaled_mass_kg > inert_noz.gimbaled_mass_kg
    assert inert_full.I_yy_kg_m2 > inert_noz.I_yy_kg_m2
    assert inert_full.I_yy_kg_m2 == pytest.approx(inert_full.I_zz_kg_m2, rel=1e-6)
    assert inert_full.cg_offset_m > 0.0
    assert act_full.tau_req_Nm == pytest.approx(
        act_full.tau_inertia_Nm + act_full.tau_friction_Nm + act_full.tau_aero_plume_Nm,
        rel=1e-6,
    )
    assert act_full.tau_design_Nm >= 1.49 * act_full.tau_req_Nm
    assert act_full.linear_stroke_m > 0.0
    assert act_full.peak_actuator_force_N > 0.0
    assert act_full.dual_axis_peak_elec_power_W > act_full.peak_elec_power_per_axis_W
    assert act_full.peak_bus_current_A > 0.0
    assert act_noz.tau_req_Nm > 0.0


def test_lqr_gain_schedule_and_rocketpy_wind_gust_dispersion_reduction(tmp_path: Path) -> None:
    """Couple RocketPy 6-DoF burn states with gain-scheduled ARE LQR under wind gusts."""
    req = _sample_req()
    sol = solve_ballistics_1d(req)
    cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad")

    flight, bundle = simulate_tvc_controlled_mission(
        sol,
        cad_result=cad,
        tvc_spec=TvcDesignSpec(max_gimbal_angle_deg=7.5, max_slew_rate_deg_s=28.0),
        gust_cfg=WindGustConfig(step_gust_m_s=12.0, dryden_sigma_m_s=4.0, seed=7),
        output_dir=tmp_path / "mission",
    )

    assert flight.apogee_m > 0.0
    assert bundle.lqr_schedule.all_stations_stable is True
    assert len(bundle.lqr_schedule.stations) >= 3
    assert bundle.lqr_schedule.min_damping_ratio >= 0.40
    assert bundle.lqr_schedule.pid_equiv_kp > 0.0
    assert bundle.lqr_schedule.pid_equiv_kd > 0.0
    assert bundle.simulation.tvc_dispersion_m < bundle.simulation.passive_dispersion_m
    assert bundle.simulation.dispersion_reduction_pct >= 35.0
    assert bundle.simulation.max_pitch_closed_deg < bundle.simulation.max_pitch_open_deg
    assert bundle.simulation.peak_gimbal_angle_deg <= bundle.spec.max_gimbal_angle_deg + 0.1
    assert 0.0 < bundle.simulation.actuator_duty_cycle_pct <= 100.0
    assert bundle.simulation.total_energy_Wh > 0.0


def test_cardan_gimbal_and_beso_actuator_clevis_cad(tmp_path: Path) -> None:
    """Build Cardan gimbal B-Rep assembly + CalculiX C3D8 BESO actuator clevis bracket."""
    req = _sample_req()
    sol = solve_ballistics_1d(req)
    cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad")
    _, actuator = size_tvc_actuators(sol.state, cad_result=cad)

    gimbal_cad = generate_tvc_gimbal_cad(
        cad,
        actuator,
        output_dir=tmp_path / "gimbal_cad",
        material_id=req.casing_material_id,
        run_bracket_topology_opt=True,
    )

    assert gimbal_cad.step_valid is True
    assert gimbal_cad.clearance_ok is True
    assert gimbal_cad.assembly_step_path.is_file()
    assert gimbal_cad.cardan_ring_step_path.is_file()
    assert gimbal_cad.thrust_mount_step_path.is_file()
    assert gimbal_cad.clevis_bracket_step_path.is_file()
    assert gimbal_cad.total_gimbal_mass_kg > 0.0
    assert gimbal_cad.bracket_topology is not None
    assert gimbal_cad.bracket_topology.converged is True
    assert gimbal_cad.bracket_topology.mass_saved_pct >= 15.0
    assert gimbal_cad.bracket_topology.stl_path.is_file()
    assert gimbal_cad.bracket_topology.stl_path.stat().st_size > 100


def test_gui_tvc_gnc_stability_panel(tmp_path: Path) -> None:
    """Verify Stage 33 TVC & GNC Stability GUI tab updates KPIs, curves, and sizing table."""
    _ = _qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=tmp_path / "polecat_mem.sqlite",
    )
    try:
        tab_titles = [win.telemetry_tabs.tabText(i) for i in range(win.telemetry_tabs.count())]
        assert "TVC & GNC Stability" in tab_titles
        assert isinstance(win.telemetry_tabs.tvc_gnc_panel, PolecatTvcGncPanel)

        bundle, cad_res = win.run_tvc_gnc_study(build_gimbal_cad=False)
        assert cad_res is None
        assert bundle.lqr_schedule.all_stations_stable is True
        assert bundle.simulation.dispersion_reduction_pct >= 35.0
        assert "Dispersion Reduction" in win.telemetry_tabs.tvc_gnc_panel._disp_badge.text()
        assert win.telemetry_tabs.tvc_gnc_panel._table.rowCount() >= 7
    finally:
        win.close()
