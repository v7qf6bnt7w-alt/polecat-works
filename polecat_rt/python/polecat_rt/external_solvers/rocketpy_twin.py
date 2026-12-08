"""6-DoF flight mission simulation using RocketPy coupled to Polecat Works motors.

Accepts a vehicle airframe configuration and a solved
:class:`~polecat_rt.solvers.ballistics_1d.Ballistics1DSolution` (and optional
:class:`~polecat_rt.cad_bridge.generator.CADAssemblyResult`), builds a full
``rocketpy.SolidMotor``, ``rocketpy.Rocket``, and ``rocketpy.Flight`` twin under
an offline ICAO standard atmosphere, and extracts flight KPIs and profiles.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import rocketpy

from polecat_rt.cad_bridge.generator import CADAssemblyResult
from polecat_rt.config import DesignRequirements, EngineState
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d

if TYPE_CHECKING:
    from polecat_rt.solvers.aerospike_moc import AerospikeMOCSolution
    from polecat_rt.solvers.tvc_dynamics import TvcDesignSpec, TvcGncAnalysisBundle, WindGustConfig

__all__ = [
    "DEFAULT_MISSION_OUTPUT_DIR",
    "AerospikeVsRaoComparison",
    "FlightMissionResult",
    "VehicleAirframeConfig",
    "compare_aerospike_vs_rao_mission",
    "simulate_flight_mission",
    "simulate_tvc_controlled_mission",
]

DEFAULT_MISSION_OUTPUT_DIR: Final[Path] = Path("outputs/mission")


@dataclass(frozen=True, slots=True)
class VehicleAirframeConfig:
    """Airframe & launch-rail configuration for 6-DoF RocketPy flight evaluation (SI)."""

    airframe_mass_kg: float = 3.2
    caliber_m: float = 0.085
    length_m: float = 1.65
    nose_length_m: float = 0.32
    fin_count: int = 4
    fin_root_chord_m: float = 0.18
    fin_tip_chord_m: float = 0.07
    fin_span_m: float = 0.085
    rail_length_m: float = 3.0
    launch_altitude_m: float = 250.0
    inclination_deg: float = 86.0
    heading_deg: float = 90.0
    base_power_off_cd: float = 0.42
    base_power_on_cd: float = 0.38


@dataclass(frozen=True, slots=True)
class FlightMissionResult:
    """Extracted 6-DoF RocketPy flight KPIs and time-series trajectory profiles."""

    airframe: VehicleAirframeConfig
    apogee_m: float
    apogee_asl_m: float
    apogee_time_s: float
    max_mach: float
    max_velocity_m_s: float
    max_acceleration_m_s2: float
    max_dynamic_pressure_Pa: float
    rail_exit_velocity_m_s: float
    min_static_margin_calibers: float
    max_static_margin_calibers: float
    burnout_time_s: float
    total_impulse_Ns: float
    t_s: tuple[float, ...]
    altitude_m: tuple[float, ...]
    velocity_m_s: tuple[float, ...]
    acceleration_m_s2: tuple[float, ...]
    mach_profile: tuple[float, ...]
    dynamic_pressure_Pa: tuple[float, ...]
    static_margin_calibers: tuple[float, ...]
    thrust_curve_csv_path: Path | None = None


def _build_drag_curve(base_cd: float) -> list[tuple[float, float]]:
    return [
        (0.0, float(base_cd)),
        (0.75, float(base_cd * 1.06)),
        (0.95, float(base_cd * 1.32)),
        (1.08, float(base_cd * 1.68)),
        (1.35, float(base_cd * 1.48)),
        (2.20, float(base_cd * 1.24)),
        (4.00, float(base_cd * 1.08)),
    ]


def simulate_flight_mission(
    motor_source: Ballistics1DSolution | EngineState | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    airframe: VehicleAirframeConfig | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> FlightMissionResult:
    """Run a full 6-DoF RocketPy flight simulation driven by Polecat's motor solution."""
    if isinstance(motor_source, Ballistics1DSolution):
        sol = motor_source
    elif isinstance(motor_source, DesignRequirements):
        sol = solve_ballistics_1d(motor_source, db_path=db_path)
    else:
        sol = solve_ballistics_1d(motor_source, db_path=db_path)

    state = cad_result.state if cad_result is not None else sol.state
    assert state.casing is not None
    assert state.nozzle is not None
    assert state.grain is not None
    assert state.propellant is not None
    assert state.ballistics is not None

    cfg = (
        airframe
        if airframe is not None
        else VehicleAirframeConfig(caliber_m=max(0.080, state.casing.outer_diameter_m + 6.0e-3))
    )
    eff_caliber = max(cfg.caliber_m, state.casing.outer_diameter_m + 1.0e-3)

    # Strictly monotonic non-negative thrust curve starting at t=0
    t_arr = np.asarray(sol.t, dtype=np.float64)
    f_arr = np.maximum(0.0, np.asarray(sol.F_thrust, dtype=np.float64))
    thrust_pairs: list[tuple[float, float]] = [(0.0, float(max(0.1, f_arr[0])))]
    for t_val, f_val in zip(t_arr[1:], f_arr[1:], strict=True):
        tv = float(t_val)
        if tv > thrust_pairs[-1][0] + 1.0e-6:
            thrust_pairs.append((tv, float(f_val)))
    if thrust_pairs[-1][1] > 0.0:
        thrust_pairs.append((thrust_pairs[-1][0] + 0.02, 0.0))
    burn_end_s = float(thrust_pairs[-1][0])

    thrust_csv_path: Path | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        thrust_csv_path = out_dir / "thrust_curve.csv"
        with thrust_csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            for tv, fv in thrust_pairs:
                writer.writerow([f"{tv:.6f}", f"{fv:.4f}"])

    if cad_result is not None:
        dry_mass_kg = float(cad_result.total_dry_mass_kg)
    elif state.mass is not None:
        dry_mass_kg = float(state.mass.total_mass_kg - state.mass.propellant_mass_kg)
    else:
        r_i = 0.5 * float(state.casing.inner_diameter_m)
        r_o = 0.5 * float(state.casing.outer_diameter_m)
        casing_vol = math.pi * (r_o * r_o - r_i * r_i) * float(state.casing.length_m)
        dry_mass_kg = max(0.25, casing_vol * 2700.0 + 0.35)
    motor_len = max(0.08, float(state.casing.length_m))
    motor_r_out = 0.5 * float(state.casing.outer_diameter_m)
    i_motor_trans = (dry_mass_kg / 12.0) * (3.0 * motor_r_out * motor_r_out + motor_len * motor_len)
    i_motor_axial = 0.5 * dry_mass_kg * motor_r_out * motor_r_out

    r_grain_out = 0.5 * float(state.grain.outer_diameter_m)
    r_grain_in = min(r_grain_out - 5.0e-4, 0.5 * float(state.grain.core_diameter_m))
    dry_cog_pos = 0.45 * motor_len
    grains_cog_pos = 0.54 * motor_len

    motor = rocketpy.SolidMotor(
        thrust_source=thrust_pairs,
        dry_mass=dry_mass_kg,
        dry_inertia=(i_motor_trans, i_motor_trans, i_motor_axial),
        nozzle_radius=max(1.0e-3, 0.5 * float(state.nozzle.exit_diameter_m)),
        grain_number=int(state.grain.segment_count),
        grain_density=float(state.propellant.density_kg_m3),
        grain_outer_radius=r_grain_out,
        grain_initial_inner_radius=max(1.0e-3, r_grain_in),
        grain_initial_height=max(5.0e-3, float(state.grain.segment_length_m)),
        grain_separation=0.002,
        grains_center_of_mass_position=grains_cog_pos,
        center_of_dry_mass_position=dry_cog_pos,
        nozzle_position=0.0,
        burn_time=burn_end_s,
        throat_radius=max(1.0e-3, 0.5 * float(state.nozzle.throat_diameter_m)),
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    body_r = 0.5 * eff_caliber
    af_len = max(cfg.length_m, motor_len + cfg.nose_length_m + 0.15)
    af_mass = max(0.5, float(cfg.airframe_mass_kg))
    i_af_trans = (af_mass / 12.0) * (3.0 * body_r * body_r + af_len * af_len)
    i_af_axial = 0.5 * af_mass * body_r * body_r

    rocket = rocketpy.Rocket(
        radius=body_r,
        mass=af_mass,
        inertia=(i_af_trans, i_af_trans, i_af_axial),
        power_off_drag=_build_drag_curve(cfg.base_power_off_cd),
        power_on_drag=_build_drag_curve(cfg.base_power_on_cd),
        center_of_mass_without_motor=0.54 * af_len,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.0)
    rocket.add_nose(
        length=min(cfg.nose_length_m, 0.45 * af_len),
        kind="von karman",
        position=af_len,
    )
    fin_pos = min(0.30, cfg.fin_root_chord_m + 0.02)
    rocket.add_trapezoidal_fins(
        n=max(3, int(cfg.fin_count)),
        root_chord=cfg.fin_root_chord_m,
        tip_chord=cfg.fin_tip_chord_m,
        span=cfg.fin_span_m,
        position=fin_pos,
        cant_angle=0.0,
    )

    env = rocketpy.Environment(
        latitude=0.0,
        longitude=0.0,
        elevation=float(cfg.launch_altitude_m),
    )
    env.set_atmospheric_model(type="standard_atmosphere")

    flight = rocketpy.Flight(
        rocket=rocket,
        environment=env,
        rail_length=float(cfg.rail_length_m),
        inclination=float(cfg.inclination_deg),
        heading=float(cfg.heading_deg),
        terminate_on_apogee=True,
        verbose=False,
    )

    apogee_time_s = float(flight.apogee_time)
    t_samples = np.linspace(0.0, apogee_time_s, 140, dtype=np.float64)
    alt_vals: list[float] = []
    vel_vals: list[float] = []
    acc_vals: list[float] = []
    mach_vals: list[float] = []
    q_vals: list[float] = []
    sm_vals: list[float] = []

    for tv in t_samples:
        t_f = float(tv)
        z_agl = float(flight.z(t_f)) - float(cfg.launch_altitude_m)
        spd = float(flight.speed(t_f))
        acc = float(flight.az(t_f))
        m_val = float(flight.mach_number(t_f))
        q_val = float(flight.dynamic_pressure(t_f))
        sm_val = float(rocket.static_margin(min(t_f, burn_end_s)))
        alt_vals.append(max(0.0, z_agl))
        vel_vals.append(spd)
        acc_vals.append(acc)
        mach_vals.append(m_val)
        q_vals.append(q_val)
        sm_vals.append(sm_val)

    return FlightMissionResult(
        airframe=cfg,
        apogee_m=float(flight.apogee) - float(cfg.launch_altitude_m),
        apogee_asl_m=float(flight.apogee),
        apogee_time_s=apogee_time_s,
        max_mach=float(flight.max_mach_number),
        max_velocity_m_s=float(flight.max_speed),
        max_acceleration_m_s2=float(max(acc_vals)) if acc_vals else 0.0,
        max_dynamic_pressure_Pa=float(flight.max_dynamic_pressure),
        rail_exit_velocity_m_s=float(flight.out_of_rail_velocity),
        min_static_margin_calibers=float(min(sm_vals)) if sm_vals else 0.0,
        max_static_margin_calibers=float(max(sm_vals)) if sm_vals else 0.0,
        burnout_time_s=burn_end_s,
        total_impulse_Ns=float(sol.total_impulse_Ns),
        t_s=tuple(round(float(v), 4) for v in t_samples),
        altitude_m=tuple(round(v, 3) for v in alt_vals),
        velocity_m_s=tuple(round(v, 3) for v in vel_vals),
        acceleration_m_s2=tuple(round(v, 3) for v in acc_vals),
        mach_profile=tuple(round(v, 4) for v in mach_vals),
        dynamic_pressure_Pa=tuple(round(v, 2) for v in q_vals),
        static_margin_calibers=tuple(round(v, 4) for v in sm_vals),
        thrust_curve_csv_path=thrust_csv_path,
    )


@dataclass(frozen=True, slots=True)
class AerospikeVsRaoComparison:
    """Side-by-side 6-DoF RocketPy flight benchmark comparing Aerospike vs Rao Bell."""

    aerospike_apogee_m: float
    rao_bell_apogee_m: float
    apogee_gain_m: float
    apogee_gain_pct: float
    aerospike_max_mach: float
    rao_bell_max_mach: float
    sl_thrust_gain_pct: float


def compare_aerospike_vs_rao_mission(
    aerospike_sol: AerospikeMOCSolution,
    *,
    burn_time_s: float = 6.0,
    dry_motor_mass_kg: float = 4.5,
    airframe: VehicleAirframeConfig | None = None,
) -> AerospikeVsRaoComparison:
    """Compare altitude-compensated aerospike thrust against an equivalent Rao bell in RocketPy."""
    cfg = airframe or VehicleAirframeConfig(
        airframe_mass_kg=5.5,
        caliber_m=max(0.11, 2.0 * aerospike_sol.summary.outer_lip_radius_m + 0.015),
        length_m=2.1,
        nose_length_m=0.40,
        fin_count=4,
        fin_root_chord_m=0.22,
        fin_tip_chord_m=0.09,
        fin_span_m=0.10,
        rail_length_m=4.0,
        launch_altitude_m=150.0,
    )
    prop_mass = float(aerospike_sol.mdot_kg_s * burn_time_s)
    r_lip = max(0.02, aerospike_sol.summary.outer_lip_radius_m)
    r_grain = max(0.035, 0.5 * cfg.caliber_m - 6.0e-3)
    l_grain = max(0.20, prop_mass / (850.0 * math.pi * (r_grain**2 - (0.3 * r_grain) ** 2)))

    def _run_case(
        thrust_arr: np.ndarray, alt_grid: np.ndarray, t_burn: float
    ) -> tuple[float, float]:
        # Evaluate mean launch-band thrust across first 0..10 km boost phase
        t_grid = np.linspace(0.0, t_burn, 40)
        h_est = (
            0.5
            * float(thrust_arr[0] / max(5.0, dry_motor_mass_kg + cfg.airframe_mass_kg))
            * (t_grid**2)
            * 0.35
        )
        f_curve = np.interp(h_est, alt_grid, thrust_arr)
        pairs: list[tuple[float, float]] = [(0.0, float(max(1.0, f_curve[0])))]
        for tv, fv in zip(t_grid[1:-1], f_curve[1:-1], strict=True):
            pairs.append((float(tv), float(max(0.5, fv))))
        pairs.append((float(t_burn), 0.0))

        motor = rocketpy.SolidMotor(
            thrust_source=pairs,
            dry_mass=float(dry_motor_mass_kg),
            dry_inertia=(0.08, 0.08, 0.004),
            nozzle_radius=r_lip,
            grain_number=1,
            grain_density=850.0,
            grain_outer_radius=r_grain,
            grain_initial_inner_radius=0.3 * r_grain,
            grain_initial_height=l_grain,
            grain_separation=0.0,
            grains_center_of_mass_position=0.5 * l_grain,
            center_of_dry_mass_position=0.45 * l_grain,
            nozzle_position=0.0,
            burn_time=float(t_burn),
            throat_radius=max(2.0e-3, 0.5 * aerospike_sol.summary.throat_gap_m),
            coordinate_system_orientation="nozzle_to_combustion_chamber",
        )
        af_r = 0.5 * cfg.caliber_m
        i_tr = (cfg.airframe_mass_kg / 12.0) * (3.0 * af_r**2 + cfg.length_m**2)
        rocket = rocketpy.Rocket(
            radius=af_r,
            mass=cfg.airframe_mass_kg,
            inertia=(i_tr, i_tr, 0.5 * cfg.airframe_mass_kg * af_r**2),
            power_off_drag=_build_drag_curve(cfg.base_power_off_cd),
            power_on_drag=_build_drag_curve(cfg.base_power_on_cd),
            center_of_mass_without_motor=0.52 * cfg.length_m,
            coordinate_system_orientation="tail_to_nose",
        )
        rocket.add_motor(motor, position=0.0)
        rocket.add_nose(length=cfg.nose_length_m, kind="von karman", position=cfg.length_m)
        rocket.add_trapezoidal_fins(
            n=cfg.fin_count,
            root_chord=cfg.fin_root_chord_m,
            tip_chord=cfg.fin_tip_chord_m,
            span=cfg.fin_span_m,
            position=0.25,
            cant_angle=0.0,
        )
        env = rocketpy.Environment(latitude=0.0, longitude=0.0, elevation=cfg.launch_altitude_m)
        env.set_atmospheric_model(type="standard_atmosphere")
        flight = rocketpy.Flight(
            rocket=rocket,
            environment=env,
            rail_length=cfg.rail_length_m,
            inclination=cfg.inclination_deg,
            heading=cfg.heading_deg,
            terminate_on_apogee=True,
            verbose=False,
        )
        return float(flight.apogee) - float(cfg.launch_altitude_m), float(flight.max_mach_number)

    ap_spike, m_spike = _run_case(
        aerospike_sol.F_aerospike_N, aerospike_sol.altitude_m, burn_time_s
    )
    ap_bell, m_bell = _run_case(aerospike_sol.F_rao_bell_N, aerospike_sol.altitude_m, burn_time_s)
    gain_m = ap_spike - ap_bell
    gain_pct = 100.0 * gain_m / max(1.0, ap_bell)
    return AerospikeVsRaoComparison(
        aerospike_apogee_m=ap_spike,
        rao_bell_apogee_m=ap_bell,
        apogee_gain_m=gain_m,
        apogee_gain_pct=gain_pct,
        aerospike_max_mach=m_spike,
        rao_bell_max_mach=m_bell,
        sl_thrust_gain_pct=aerospike_sol.summary.sl_thrust_gain_pct,
    )


def simulate_tvc_controlled_mission(
    motor_source: Ballistics1DSolution | EngineState | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    airframe: VehicleAirframeConfig | None = None,
    tvc_spec: TvcDesignSpec | None = None,
    gust_cfg: WindGustConfig | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[FlightMissionResult, TvcGncAnalysisBundle]:
    """Run RocketPy 6-DoF mission coupled with gain-scheduled LQR TVC wind-gust control."""
    from polecat_rt.solvers.tvc_dynamics import (
        simulate_tvc_wind_gust_flight,
        size_tvc_actuators,
        synthesize_lqr_gain_schedule,
    )

    if isinstance(motor_source, Ballistics1DSolution):
        sol = motor_source
    else:
        sol = solve_ballistics_1d(motor_source, db_path=db_path)

    flight = simulate_flight_mission(
        sol,
        cad_result=cad_result,
        airframe=airframe,
        output_dir=output_dir,
        db_path=db_path,
    )
    state = cad_result.state if cad_result is not None else sol.state
    inertia, actuator = size_tvc_actuators(
        state,
        cad_result=cad_result,
        spec=tvc_spec,
        db_path=db_path,
    )
    schedule = synthesize_lqr_gain_schedule(
        flight,
        sol,
        actuator=actuator,
        actuator_time_constant_s=tvc_spec.actuator_time_constant_s
        if tvc_spec is not None
        else 0.025,
    )
    sim = simulate_tvc_wind_gust_flight(
        flight,
        sol,
        actuator=actuator,
        lqr_schedule=schedule,
        gust_cfg=gust_cfg,
        actuator_time_constant_s=tvc_spec.actuator_time_constant_s
        if tvc_spec is not None
        else 0.025,
    )
    from polecat_rt.solvers.tvc_dynamics import TvcDesignSpec, TvcGncAnalysisBundle

    bundle = TvcGncAnalysisBundle(
        spec=tvc_spec or TvcDesignSpec(),
        inertia=inertia,
        actuator=actuator,
        lqr_schedule=schedule,
        simulation=sim,
    )
    return flight, bundle
