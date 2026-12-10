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

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid  # type: ignore[attr-defined]

import rocketpy

from polecat_rt.cad_bridge.generator import CADAssemblyResult
from polecat_rt.config import DesignRequirements, EngineState, PropulsionRegime
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d
from polecat_rt.solvers.base_propulsion import PropulsionSolution, solve_propulsion

if TYPE_CHECKING:
    from polecat_rt.solvers.aerospike_moc import AerospikeMOCSolution
    from polecat_rt.solvers.tvc_dynamics import TvcDesignSpec, TvcGncAnalysisBundle, WindGustConfig

__all__ = [
    "DEFAULT_MISSION_OUTPUT_DIR",
    "AerospikeVsRaoComparison",
    "FlightMissionResult",
    "VehicleAirframeConfig",
    "compare_aerospike_vs_rao_mission",
    "simulate_6dof_rk4_flight",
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
    downrange_m: tuple[float, ...] = ()
    downrange_at_apogee_m: float = 0.0
    max_g: float = 0.0
    pitch_deg: tuple[float, ...] = ()
    yaw_deg: tuple[float, ...] = ()
    gimbal_pitch_deg: tuple[float, ...] = ()
    gimbal_yaw_deg: tuple[float, ...] = ()
    solver_backend: str = "rk4_6dof"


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


def _us76_atmosphere(altitude_m: float) -> tuple[float, float, float]:
    """Return US Standard Atmosphere 1976 ``(rho_kg_m3, sound_speed_m_s, pressure_Pa)``."""
    h = max(0.0, min(85000.0, float(altitude_m)))
    if h <= 11000.0:
        t_k = 288.15 - 0.0065 * h
        p_pa = 101325.0 * math.pow(t_k / 288.15, 5.255877)
    elif h <= 20000.0:
        t_k = 216.65
        p_pa = 22632.06 * math.exp(-9.80665 * (h - 11000.0) / (287.053 * t_k))
    elif h <= 32000.0:
        t_k = 216.65 + 0.001 * (h - 20000.0)
        p_pa = 5474.889 * math.pow(216.65 / t_k, 34.16319)
    else:
        t_k = 228.65 + 0.0028 * min(15000.0, h - 32000.0)
        p_pa = max(12.0, 868.0187 * math.pow(228.65 / t_k, 12.20114))
    rho = p_pa / (287.053 * t_k)
    a_s = math.sqrt(1.4 * 287.053 * t_k)
    return rho, a_s, p_pa


def simulate_6dof_rk4_flight(
    *,
    t_thrust_s: np.ndarray,
    f_thrust_N: np.ndarray,
    mdot_kg_s: np.ndarray,
    dry_motor_mass_kg: float,
    propellant_mass_kg: float,
    motor_length_m: float,
    motor_outer_radius_m: float,
    total_impulse_Ns: float,
    airframe: VehicleAirframeConfig,
    output_dir: str | os.PathLike[str] | None = None,
    tvc_enabled: bool = True,
) -> FlightMissionResult:
    """Deterministic closed-loop 6-DoF rigid-body RK4 trajectory solver across all propulsion regimes."""
    t_curve = np.asarray(t_thrust_s, dtype=np.float64)
    f_curve = np.maximum(0.0, np.asarray(f_thrust_N, dtype=np.float64))
    m_curve = np.maximum(0.0, np.asarray(mdot_kg_s, dtype=np.float64))
    if len(t_curve) < 2:
        t_curve = np.array([0.0, 2.0, 2.02], dtype=np.float64)
        f_curve = np.array([float(f_curve[0]) if len(f_curve) else 1000.0, 1000.0, 0.0])
        m_curve = np.array([0.5, 0.5, 0.0])
    if f_curve[-1] > 0.0:
        t_curve = np.append(t_curve, t_curve[-1] + 0.02)
        f_curve = np.append(f_curve, 0.0)
        m_curve = np.append(m_curve, 0.0)
    burn_end_s = float(t_curve[-1])

    thrust_csv_path: Path | None = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        thrust_csv_path = out_dir / "thrust_curve.csv"
        with thrust_csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            for tv, fv in zip(t_curve, f_curve, strict=True):
                writer.writerow([f"{float(tv):.6f}", f"{float(fv):.4f}"])

    # Cumulative propellant burned mass m_burned(t)
    cumulative_prop = np.zeros_like(t_curve)
    for idx in range(1, len(t_curve)):
        dt_seg = max(0.0, float(t_curve[idx] - t_curve[idx - 1]))
        cumulative_prop[idx] = cumulative_prop[idx - 1] + 0.5 * float(m_curve[idx] + m_curve[idx - 1]) * dt_seg
    if cumulative_prop[-1] > 1.0e-6:
        cumulative_prop *= float(propellant_mass_kg) / float(cumulative_prop[-1])
    else:
        cumulative_prop = float(propellant_mass_kg) * (t_curve / max(1.0e-4, burn_end_s))

    eff_cal = max(airframe.caliber_m, 2.0 * motor_outer_radius_m + 1.0e-3)
    body_r = 0.5 * eff_cal
    a_ref = math.pi * body_r * body_r
    af_len = max(airframe.length_m, motor_length_m + airframe.nose_length_m + 0.15)
    dry_total = max(0.8, float(airframe.airframe_mass_kg) + float(dry_motor_mass_kg))
    m_wet = dry_total + max(0.0, float(propellant_mass_kg))

    cd_off_pts = np.asarray(_build_drag_curve(airframe.base_power_off_cd), dtype=np.float64)
    cd_on_pts = np.asarray(_build_drag_curve(airframe.base_power_on_cd), dtype=np.float64)

    theta_nom = math.radians(max(45.0, min(90.0, float(airframe.inclination_deg))))
    heading = math.radians(float(airframe.heading_deg))
    theta_0 = math.pi / 2.0 - theta_nom  # zenith tilt angle from vertical

    # Reference inertia, CP/CG lever arm & restoring stiffness
    def _mass_props(t_val: float) -> tuple[float, float, float, float]:
        burned = float(np.interp(t_val, t_curve, cumulative_prop))
        m_prop_rem = max(0.0, float(propellant_mass_kg) - burned)
        m_tot = dry_total + m_prop_rem
        z_cg = (
            float(airframe.airframe_mass_kg) * (0.54 * af_len)
            + float(dry_motor_mass_kg) * (0.45 * motor_length_m)
            + m_prop_rem * (0.52 * motor_length_m)
        ) / max(0.5, m_tot)
        z_cp = 0.25 * af_len + 0.56 * af_len * 0.35
        if z_cp >= z_cg:
            z_cp = max(0.08 * af_len, z_cg - 1.65 * eff_cal)
        static_margin_cal = max(0.9, (z_cg - z_cp) / eff_cal)
        i_trans = (m_tot / 12.0) * (3.0 * body_r * body_r + af_len * af_len)
        l_tvc = max(0.15 * af_len, z_cg)
        return m_tot, static_margin_cal, i_trans, l_tvc

    # State y = [x_e, y_e, z_agl, vx, vy, vz, pitch_err, pitch_rate, yaw_err, yaw_rate]
    u_x0 = math.sin(theta_0) * math.sin(heading)
    u_y0 = math.sin(theta_0) * math.cos(heading)
    u_z0 = math.cos(theta_0)
    y_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, theta_0, 0.0, 0.0, 0.0], dtype=np.float64)

    g_accel = 9.80665
    dt = 0.01
    t_val = 0.0
    t_max = 320.0
    max_gimbal_rad = math.radians(6.0)

    def _rhs(t_cur: float, st: np.ndarray) -> tuple[np.ndarray, float, float, float, float, float, float]:
        x_e, y_e, z_agl, vx, vy, vz, p_ang, p_rate, y_ang, y_rate = st
        m_tot, sm_cal, i_trans, l_tvc = _mass_props(t_cur)
        thrust = float(np.interp(t_cur, t_curve, f_curve)) if t_cur <= burn_end_s else 0.0
        rho, a_sound, _ = _us76_atmosphere(airframe.launch_altitude_m + max(0.0, z_agl))

        # Body forward unit axis (vertical zenith when p_ang == y_ang == 0)
        b_x = math.sin(p_ang) * math.sin(heading) + math.sin(y_ang) * math.cos(heading)
        b_y = math.sin(p_ang) * math.cos(heading) - math.sin(y_ang) * math.sin(heading)
        b_z = math.sqrt(max(0.01, 1.0 - min(0.95, b_x * b_x + b_y * b_y)))

        # Crosswind gust pulse between 1.0 s and 4.0 s
        wind_x = 3.5 * math.exp(-((t_cur - 2.2) / 0.85) ** 2)
        wind_y = 1.8 * math.exp(-((t_cur - 2.6) / 0.90) ** 2)
        v_rel_x = vx - wind_x
        v_rel_y = vy - wind_y
        v_rel_z = vz
        v_mag = math.sqrt(v_rel_x * v_rel_x + v_rel_y * v_rel_y + v_rel_z * v_rel_z)
        mach = v_mag / max(100.0, a_sound)
        q_dyn = 0.5 * rho * v_mag * v_mag

        pts = cd_on_pts if thrust > 1.0 else cd_off_pts
        cd_val = float(np.interp(mach, pts[:, 0], pts[:, 1]))
        f_drag = q_dyn * a_ref * cd_val

        # Closed-loop TVC gimbal stabilization targeting nominal launch inclination
        if tvc_enabled and thrust > 1.0:
            delta_p = max(
                -max_gimbal_rad,
                min(max_gimbal_rad, -2.4 * (p_ang - theta_0) - 0.65 * p_rate),
            )
            delta_y = max(
                -max_gimbal_rad,
                min(max_gimbal_rad, -2.4 * y_ang - 0.65 * y_rate),
            )
        else:
            delta_p = 0.0
            delta_y = 0.0

        s_dist = math.sqrt(x_e * x_e + y_e * y_e + z_agl * z_agl)
        on_rail = s_dist < airframe.rail_length_m and z_agl >= 0.0 and vz >= -0.5

        if on_rail:
            f_axial = thrust - f_drag - m_tot * g_accel * u_z0
            acc_mag = max(0.0, f_axial / m_tot) if vz <= 0.05 else f_axial / m_tot
            ax = acc_mag * u_x0
            ay = acc_mag * u_y0
            az = acc_mag * u_z0
            dp_dt = 0.0
            dy_dt = 0.0
            p_rate_eff = 0.0
            y_rate_eff = 0.0
        else:
            inv_v = 1.0 / max(0.5, v_mag)
            dir_vx, dir_vy, dir_vz = v_rel_x * inv_v, v_rel_y * inv_v, v_rel_z * inv_v
            ax = (thrust * b_x - f_drag * dir_vx) / m_tot
            ay = (thrust * b_y - f_drag * dir_vy) / m_tot
            az = (thrust * b_z - f_drag * dir_vz) / m_tot - g_accel

            alpha_p = p_ang - math.atan2(v_rel_x * math.sin(heading) + v_rel_y * math.cos(heading), max(1.0, v_rel_z))
            alpha_y = y_ang - math.atan2(v_rel_x * math.cos(heading) - v_rel_y * math.sin(heading), max(1.0, v_rel_z))
            k_aero = 8.5 * q_dyn * a_ref * sm_cal * eff_cal
            damping = 0.18 * (rho * max(5.0, v_mag) * a_ref * af_len * af_len) + 0.05 * i_trans
            tau_p = -k_aero * alpha_p - damping * p_rate + thrust * l_tvc * math.sin(delta_p)
            tau_y = -k_aero * alpha_y - damping * y_rate + thrust * l_tvc * math.sin(delta_y)
            dp_dt = tau_p / max(1.0e-3, i_trans)
            dy_dt = tau_y / max(1.0e-3, i_trans)
            p_rate_eff = p_rate
            y_rate_eff = y_rate

        deriv = np.array(
            [vx, vy, vz, ax, ay, az, p_rate_eff, dp_dt, y_rate_eff, dy_dt],
            dtype=np.float64,
        )
        return deriv, az, mach, q_dyn, sm_cal, delta_p, delta_y

    hist_t: list[float] = []
    hist_alt: list[float] = []
    hist_vel: list[float] = []
    hist_acc: list[float] = []
    hist_mach: list[float] = []
    hist_q: list[float] = []
    hist_sm: list[float] = []
    hist_dr: list[float] = []
    hist_pitch: list[float] = []
    hist_yaw: list[float] = []
    hist_gp: list[float] = []
    hist_gy: list[float] = []

    rail_exit_v = 0.0
    rail_recorded = False
    apogee_m = 0.0
    apogee_time_s = 0.0

    while t_val <= t_max:
        k1, az_k, m_k, q_k, sm_k, gp_k, gy_k = _rhs(t_val, y_state)
        spd = float(math.sqrt(y_state[3] ** 2 + y_state[4] ** 2 + y_state[5] ** 2))
        dr = float(math.hypot(y_state[0], y_state[1]))

        hist_t.append(t_val)
        hist_alt.append(max(0.0, float(y_state[2])))
        hist_vel.append(spd)
        hist_acc.append(float(az_k))
        hist_mach.append(float(m_k))
        hist_q.append(float(q_k))
        hist_sm.append(float(sm_k))
        hist_dr.append(dr)
        hist_pitch.append(math.degrees(float(y_state[6])))
        hist_yaw.append(math.degrees(float(y_state[8])))
        hist_gp.append(math.degrees(float(gp_k)))
        hist_gy.append(math.degrees(float(gy_k)))

        if y_state[2] > apogee_m:
            apogee_m = float(y_state[2])
            apogee_time_s = t_val

        s_mag = math.sqrt(y_state[0] ** 2 + y_state[1] ** 2 + y_state[2] ** 2)
        if not rail_recorded and s_mag >= airframe.rail_length_m:
            rail_exit_v = spd
            rail_recorded = True

        # Terminate cleanly once post-burnout apogee is reached
        if t_val > max(0.15, burn_end_s) and y_state[5] <= 0.0:
            break
        if t_val > 0.5 and y_state[2] < -1.0:
            break

        k2, *_ = _rhs(t_val + 0.5 * dt, y_state + 0.5 * dt * k1)
        k3, *_ = _rhs(t_val + 0.5 * dt, y_state + 0.5 * dt * k2)
        k4, *_ = _rhs(t_val + dt, y_state + dt * k3)
        y_state = y_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_val += dt

    if not rail_recorded:
        rail_exit_v = float(max(hist_vel)) if hist_vel else 0.0

    n_pts = len(hist_t)
    sample_idx = (
        np.unique(np.linspace(0, n_pts - 1, min(140, n_pts), dtype=int))
        if n_pts > 0
        else np.array([], dtype=int)
    )
    max_g = max(abs(a) / g_accel for a in hist_acc) if hist_acc else 0.0

    return FlightMissionResult(
        airframe=airframe,
        apogee_m=float(apogee_m),
        apogee_asl_m=float(apogee_m + airframe.launch_altitude_m),
        apogee_time_s=float(apogee_time_s),
        max_mach=float(max(hist_mach)) if hist_mach else 0.0,
        max_velocity_m_s=float(max(hist_vel)) if hist_vel else 0.0,
        max_acceleration_m_s2=float(max(hist_acc)) if hist_acc else 0.0,
        max_dynamic_pressure_Pa=float(max(hist_q)) if hist_q else 0.0,
        rail_exit_velocity_m_s=float(rail_exit_v),
        min_static_margin_calibers=float(min(hist_sm)) if hist_sm else 1.5,
        max_static_margin_calibers=float(max(hist_sm)) if hist_sm else 2.0,
        burnout_time_s=burn_end_s,
        total_impulse_Ns=float(total_impulse_Ns),
        t_s=tuple(round(hist_t[i], 4) for i in sample_idx),
        altitude_m=tuple(round(hist_alt[i], 3) for i in sample_idx),
        velocity_m_s=tuple(round(hist_vel[i], 3) for i in sample_idx),
        acceleration_m_s2=tuple(round(hist_acc[i], 3) for i in sample_idx),
        mach_profile=tuple(round(hist_mach[i], 4) for i in sample_idx),
        dynamic_pressure_Pa=tuple(round(hist_q[i], 2) for i in sample_idx),
        static_margin_calibers=tuple(round(hist_sm[i], 4) for i in sample_idx),
        thrust_curve_csv_path=thrust_csv_path,
        downrange_m=tuple(round(hist_dr[i], 2) for i in sample_idx),
        downrange_at_apogee_m=round(hist_dr[-1], 2) if hist_dr else 0.0,
        max_g=round(float(max_g), 2),
        pitch_deg=tuple(round(hist_pitch[i], 3) for i in sample_idx),
        yaw_deg=tuple(round(hist_yaw[i], 3) for i in sample_idx),
        gimbal_pitch_deg=tuple(round(hist_gp[i], 3) for i in sample_idx),
        gimbal_yaw_deg=tuple(round(hist_gy[i], 3) for i in sample_idx),
        solver_backend="rk4_6dof",
    )


def simulate_flight_mission(
    motor_source: PropulsionSolution | Ballistics1DSolution | EngineState | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    airframe: VehicleAirframeConfig | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> FlightMissionResult:
    """Run a 6-DoF RocketPy + RK4 flight simulation across Solid, Hybrid, Liquid, and Aerospike engines."""
    prop_sol: PropulsionSolution | None = None
    solid_sol: Ballistics1DSolution | None = None
    if isinstance(motor_source, PropulsionSolution):
        prop_sol = motor_source
        state = prop_sol.state
        t_arr = np.asarray(prop_sol.t_s, dtype=np.float64)
        f_arr = np.maximum(0.0, np.asarray(prop_sol.F_thrust_N, dtype=np.float64))
        mdot_arr = np.maximum(0.0, np.asarray(prop_sol.mdot_kg_s, dtype=np.float64))
    elif isinstance(motor_source, Ballistics1DSolution):
        solid_sol = motor_source
        state = cad_result.state if cad_result is not None else solid_sol.state
        t_arr = np.asarray(solid_sol.t, dtype=np.float64)
        f_arr = np.maximum(0.0, np.asarray(solid_sol.F_thrust, dtype=np.float64))
        mdot_arr = (
            solid_sol.mdot_kg_s
            if hasattr(solid_sol, "mdot_kg_s")
            else np.full_like(
                t_arr,
                float(solid_sol.propellant_mass_kg) / max(0.2, float(t_arr[-1])),
            )
        )
    elif isinstance(motor_source, DesignRequirements):
        if motor_source.propulsion_regime is PropulsionRegime.SOLID:
            solid_sol = solve_ballistics_1d(motor_source, db_path=db_path)
            state = cad_result.state if cad_result is not None else solid_sol.state
            t_arr = np.asarray(solid_sol.t, dtype=np.float64)
            f_arr = np.maximum(0.0, np.asarray(solid_sol.F_thrust, dtype=np.float64))
            mdot_arr = np.full_like(
                t_arr,
                float(solid_sol.propellant_mass_kg) / max(0.2, float(t_arr[-1])),
            )
        else:
            prop_sol = solve_propulsion(motor_source, db_path=db_path)
            state = prop_sol.state
            t_arr = np.asarray(prop_sol.t_s, dtype=np.float64)
            f_arr = np.maximum(0.0, np.asarray(prop_sol.F_thrust_N, dtype=np.float64))
            mdot_arr = np.maximum(0.0, np.asarray(prop_sol.mdot_kg_s, dtype=np.float64))
    else:
        state = cad_result.state if cad_result is not None else motor_source
        if state.propulsion_regime is PropulsionRegime.SOLID:
            solid_sol = solve_ballistics_1d(state, db_path=db_path)
            state = cad_result.state if cad_result is not None else solid_sol.state
            t_arr = np.asarray(solid_sol.t, dtype=np.float64)
            f_arr = np.maximum(0.0, np.asarray(solid_sol.F_thrust, dtype=np.float64))
            mdot_arr = np.full_like(
                t_arr,
                float(solid_sol.propellant_mass_kg) / max(0.2, float(t_arr[-1])),
            )
        else:
            prop_sol = solve_propulsion(state.requirements, db_path=db_path)
            state = prop_sol.state
            t_arr = np.asarray(prop_sol.t_s, dtype=np.float64)
            f_arr = np.maximum(0.0, np.asarray(prop_sol.F_thrust_N, dtype=np.float64))
            mdot_arr = np.maximum(0.0, np.asarray(prop_sol.mdot_kg_s, dtype=np.float64))

    req = state.requirements
    outer_diam_m = (
        float(state.casing.outer_diameter_m)
        if state.casing is not None
        else (
            2.0 * float(state.cad_descriptor.chamber_outer_radius_m)
            if state.cad_descriptor is not None
            else float(req.max_outer_diameter_m)
        )
    )
    motor_len = (
        max(0.08, float(state.casing.length_m))
        if state.casing is not None
        else (
            max(0.10, float(state.cad_descriptor.chamber_length_m) + float(state.cad_descriptor.nozzle_length_m))
            if state.cad_descriptor is not None
            else 0.28
        )
    )
    cfg = (
        airframe
        if airframe is not None
        else VehicleAirframeConfig(caliber_m=max(0.080, outer_diam_m + 6.0e-3))
    )
    eff_caliber = max(cfg.caliber_m, outer_diam_m + 1.0e-3)
    if airframe is not None and eff_caliber != cfg.caliber_m:
        cfg = VehicleAirframeConfig(
            airframe_mass_kg=cfg.airframe_mass_kg,
            caliber_m=eff_caliber,
            length_m=cfg.length_m,
            nose_length_m=cfg.nose_length_m,
            fin_count=cfg.fin_count,
            fin_root_chord_m=cfg.fin_root_chord_m,
            fin_tip_chord_m=cfg.fin_tip_chord_m,
            fin_span_m=cfg.fin_span_m,
            rail_length_m=cfg.rail_length_m,
            launch_altitude_m=cfg.launch_altitude_m,
            inclination_deg=cfg.inclination_deg,
            heading_deg=cfg.heading_deg,
            base_power_off_cd=cfg.base_power_off_cd,
            base_power_on_cd=cfg.base_power_on_cd,
        )

    if cad_result is not None:
        dry_mass_kg = float(cad_result.total_dry_mass_kg)
    elif state.mass is not None:
        dry_mass_kg = max(0.35, float(state.mass.total_mass_kg - state.mass.propellant_mass_kg))
    else:
        dry_mass_kg = max(0.45, 0.08 * motor_len * 18.0)

    prop_mass_kg = (
        float(solid_sol.propellant_mass_kg)
        if solid_sol is not None
        else (float(state.mass.propellant_mass_kg) if state.mass is not None else float(np.trapezoid(mdot_arr, t_arr)))
    )
    total_impulse_ns = (
        float(solid_sol.total_impulse_Ns)
        if solid_sol is not None
        else (
            float(state.ballistics.total_impulse_Ns)
            if state.ballistics is not None
            else float(np.trapezoid(f_arr, t_arr))
        )
    )

    rk4_res = simulate_6dof_rk4_flight(
        t_thrust_s=t_arr,
        f_thrust_N=f_arr,
        mdot_kg_s=mdot_arr,
        dry_motor_mass_kg=dry_mass_kg,
        propellant_mass_kg=prop_mass_kg,
        motor_length_m=motor_len,
        motor_outer_radius_m=0.5 * outer_diam_m,
        total_impulse_Ns=total_impulse_ns,
        airframe=cfg,
        output_dir=output_dir,
        tvc_enabled=(state.propulsion_regime is not PropulsionRegime.SOLID),
    )

    if (
        state.propulsion_regime is not PropulsionRegime.SOLID
        or state.casing is None
        or state.nozzle is None
        or state.grain is None
        or state.propellant is None
    ):
        return rk4_res

    # Solid motor: also solve with RocketPy 6-DoF twin, merging RK4 downrange/attitude/gimbal telemetry
    try:
        thrust_pairs: list[tuple[float, float]] = [(0.0, float(max(0.1, f_arr[0])))]
        for t_val, f_val in zip(t_arr[1:], f_arr[1:], strict=True):
            tv = float(t_val)
            if tv > thrust_pairs[-1][0] + 1.0e-6:
                thrust_pairs.append((tv, float(f_val)))
        if thrust_pairs[-1][1] > 0.0:
            thrust_pairs.append((thrust_pairs[-1][0] + 0.02, 0.0))
        burn_end_s = float(thrust_pairs[-1][0])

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
        dr_vals: list[float] = []

        for tv in t_samples:
            t_f = float(tv)
            z_agl = float(flight.z(t_f)) - float(cfg.launch_altitude_m)
            x_e = float(flight.x(t_f))
            y_e = float(flight.y(t_f))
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
            dr_vals.append(math.hypot(x_e, y_e))

        max_g_rp = max((abs(a) / 9.80665 for a in acc_vals), default=rk4_res.max_g)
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
            total_impulse_Ns=total_impulse_ns,
            t_s=tuple(round(float(v), 4) for v in t_samples),
            altitude_m=tuple(round(v, 3) for v in alt_vals),
            velocity_m_s=tuple(round(v, 3) for v in vel_vals),
            acceleration_m_s2=tuple(round(v, 3) for v in acc_vals),
            mach_profile=tuple(round(v, 4) for v in mach_vals),
            dynamic_pressure_Pa=tuple(round(v, 2) for v in q_vals),
            static_margin_calibers=tuple(round(v, 4) for v in sm_vals),
            thrust_curve_csv_path=rk4_res.thrust_curve_csv_path,
            downrange_m=tuple(round(v, 2) for v in dr_vals),
            downrange_at_apogee_m=round(dr_vals[-1], 2) if dr_vals else rk4_res.downrange_at_apogee_m,
            max_g=round(float(max_g_rp), 2),
            pitch_deg=rk4_res.pitch_deg,
            yaw_deg=rk4_res.yaw_deg,
            gimbal_pitch_deg=rk4_res.gimbal_pitch_deg,
            gimbal_yaw_deg=rk4_res.gimbal_yaw_deg,
            solver_backend="rocketpy+rk4_6dof",
        )
    except Exception:
        return rk4_res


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
