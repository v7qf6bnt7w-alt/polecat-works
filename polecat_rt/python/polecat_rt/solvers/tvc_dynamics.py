"""Stage 33: Thrust Vector Control (TVC) Sizing, Gain-Scheduled LQR & Wind-Gust GNC.

Couples motor CAD inertia properties and internal ballistics with:
1. Gimbaled mass, CG offset from pivot plane, and pitch/yaw inertia (``I_yy``, ``I_zz``).
2. Peak gimbal torque (``tau_req = I * alpha_max + tau_friction + tau_aero_plume``) and
   dual-axis electromechanical linear actuator sizing (stroke, force, power, energy).
3. Gain-scheduled continuous-time LQR attitude control across burn stations via
   ``scipy.linalg.solve_continuous_are`` coupled with ``rocketpy_twin`` flight states
   under synthetic Dryden turbulence + step wind gusts.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import scipy.linalg

from polecat_rt.config import DesignRequirements, EngineState
from polecat_rt.database import get_material_props
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.generator import CADAssemblyResult, MotorCADSpec
    from polecat_rt.external_solvers.rocketpy_twin import FlightMissionResult, VehicleAirframeConfig

__all__ = [
    "ActuatorSizingResult",
    "GimbalInertiaSummary",
    "GimbalMode",
    "LqrGainSchedule",
    "LqrGainStation",
    "TvcClosedLoopSimResult",
    "TvcDesignSpec",
    "TvcGncAnalysisBundle",
    "WindGustConfig",
    "compute_gimbaled_inertia",
    "generate_dryden_step_wind_gust",
    "run_tvc_gnc_analysis",
    "simulate_tvc_wind_gust_flight",
    "size_tvc_actuators",
    "synthesize_lqr_gain_schedule",
]

FloatArray = npt.NDArray[np.float64]
type GimbalMode = Literal["whole_engine", "nozzle_only"]


@dataclass(frozen=True, slots=True)
class TvcDesignSpec:
    """Kinematic, mechanical, and electrical design inputs for a 2-axis TVC system (SI)."""

    gimbal_mode: GimbalMode = "whole_engine"
    max_gimbal_angle_deg: float = 7.0
    max_slew_rate_deg_s: float = 25.0
    max_angular_accel_deg_s2: float = 220.0
    actuator_moment_arm_m: float | None = None
    bearing_friction_coeff: float = 0.08
    plume_aero_stiffness_ratio: float = 0.015
    bus_voltage_V: float = 28.0
    drivetrain_efficiency: float = 0.78
    torque_safety_factor: float = 1.5
    actuator_time_constant_s: float = 0.025


@dataclass(frozen=True, slots=True)
class GimbalInertiaSummary:
    """Gimbaled mass, CG offset from pivot plane, and principal inertia tensor (SI)."""

    gimbal_mode: GimbalMode
    gimbaled_mass_kg: float
    pivot_z_m: float
    cog_z_m: float
    cg_offset_m: float
    I_yy_kg_m2: float
    I_zz_kg_m2: float
    I_xx_kg_m2: float
    peak_thrust_N: float
    nozzle_exit_lever_m: float


@dataclass(frozen=True, slots=True)
class ActuatorSizingResult:
    """Required gimbal torque breakdown and dual-axis linear EMA electromechanical budget."""

    max_gimbal_angle_deg: float
    max_slew_rate_deg_s: float
    actuator_moment_arm_m: float
    tau_inertia_Nm: float
    tau_friction_Nm: float
    tau_aero_plume_Nm: float
    tau_req_Nm: float
    tau_design_Nm: float
    linear_stroke_m: float
    peak_actuator_force_N: float
    peak_linear_velocity_m_s: float
    peak_mech_power_per_axis_W: float
    peak_elec_power_per_axis_W: float
    dual_axis_peak_elec_power_W: float
    peak_bus_current_A: float
    estimated_energy_Wh: float


@dataclass(frozen=True, slots=True)
class LqrGainStation:
    """Gain-scheduled continuous ARE LQR gains & closed-loop pole metrics at one burn time."""

    time_s: float
    thrust_N: float
    dynamic_pressure_Pa: float
    vehicle_I_trans_kg_m2: float
    tvc_lever_arm_m: float
    k_angle: float
    k_rate: float
    k_gimbal: float
    closed_loop_damping_ratio: float
    closed_loop_omega_n_rad_s: float
    is_stable: bool


@dataclass(frozen=True, slots=True)
class LqrGainSchedule:
    """Full burn-time LQR gain schedule & equivalent fixed-point PID gains."""

    stations: tuple[LqrGainStation, ...]
    all_stations_stable: bool
    min_damping_ratio: float
    pid_equiv_kp: float
    pid_equiv_ki: float
    pid_equiv_kd: float


@dataclass(frozen=True, slots=True)
class WindGustConfig:
    """Synthetic MIL-HDBK-1797 Dryden turbulence + lateral step wind-gust specification."""

    step_gust_m_s: float = 10.0
    step_start_s: float = 0.45
    step_duration_s: float = 0.90
    dryden_sigma_m_s: float = 3.5
    dryden_scale_length_m: float = 45.0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class TvcClosedLoopSimResult:
    """Open-loop vs closed-loop LQR TVC wind-gust disturbance rejection time series & KPIs."""

    t_s: tuple[float, ...]
    wind_gust_x_m_s: tuple[float, ...]
    wind_gust_y_m_s: tuple[float, ...]
    pitch_open_deg: tuple[float, ...]
    pitch_closed_deg: tuple[float, ...]
    yaw_open_deg: tuple[float, ...]
    yaw_closed_deg: tuple[float, ...]
    gimbal_pitch_deg: tuple[float, ...]
    gimbal_yaw_deg: tuple[float, ...]
    actuator_power_W: tuple[float, ...]
    lateral_drift_open_m: tuple[float, ...]
    lateral_drift_closed_m: tuple[float, ...]
    passive_dispersion_m: float
    tvc_dispersion_m: float
    dispersion_reduction_pct: float
    max_pitch_open_deg: float
    max_pitch_closed_deg: float
    max_yaw_open_deg: float
    max_yaw_closed_deg: float
    peak_gimbal_angle_deg: float
    peak_slew_rate_deg_s: float
    actuator_duty_cycle_pct: float
    rms_actuator_power_W: float
    total_energy_Wh: float
    apogee_m: float


@dataclass(frozen=True, slots=True)
class TvcGncAnalysisBundle:
    """Complete coupled Stage 33 TVC actuation + LQR + wind-gust GNC analysis package."""

    spec: TvcDesignSpec
    inertia: GimbalInertiaSummary
    actuator: ActuatorSizingResult
    lqr_schedule: LqrGainSchedule
    simulation: TvcClosedLoopSimResult


def _hollow_cylinder_inertia(
    mass_kg: float,
    r_inner_m: float,
    r_outer_m: float,
    length_m: float,
    z_center_m: float,
    pivot_z_m: float,
) -> tuple[float, float]:
    """Return ``(I_trans_pivot, I_axial)`` [kg·m^2] via hollow cylinder + parallel axis theorem."""
    ri = max(0.0, r_inner_m)
    ro = max(ri + 1.0e-4, r_outer_m)
    l_eff = max(1.0e-3, length_m)
    i_trans_cm = (mass_kg / 12.0) * (3.0 * (ri * ri + ro * ro) + l_eff * l_eff)
    dz = z_center_m - pivot_z_m
    i_trans_piv = i_trans_cm + mass_kg * dz * dz
    i_axial = 0.5 * mass_kg * (ri * ri + ro * ro)
    return i_trans_piv, i_axial


def compute_gimbaled_inertia(
    state: EngineState,
    *,
    cad_result: CADAssemblyResult | None = None,
    gimbal_mode: GimbalMode = "whole_engine",
    db_path: str | os.PathLike[str] | None = None,
) -> GimbalInertiaSummary:
    """Compute gimbaled mass, pivot offset, and ``I_yy``, ``I_zz``, ``I_xx`` from CAD properties."""
    if (
        state.casing is None
        or state.nozzle is None
        or state.grain is None
        or state.ballistics is None
    ):
        raise ValueError("EngineState must have solved casing, nozzle, grain, and ballistics.")

    from polecat_rt.cad_bridge.generator import derive_motor_cad_spec

    spec: MotorCADSpec = (
        cad_result.spec if cad_result is not None else derive_motor_cad_spec(state, db_path=db_path)
    )
    z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
    z_noz_exit = spec.casing_length_m + 0.35 * spec.nozzle_insert_length_m

    if cad_result is not None:
        m_casing = float(cad_result.casing.mass_kg)
        z_casing = float(cad_result.casing.cog_m[2])
        m_nozzle = float(cad_result.nozzle.mass_kg)
        z_nozzle = float(cad_result.nozzle.cog_m[2])
        m_fwd = float(cad_result.forward_bulkhead.mass_kg)
        z_fwd = float(cad_result.forward_bulkhead.cog_m[2])
        m_aft = float(cad_result.aft_ring.mass_kg)
        z_aft = float(cad_result.aft_ring.cog_m[2])
    else:
        casing_mat = get_material_props(
            spec.casing_material_id, spec.wall_temperature_K, db_path=db_path
        )
        noz_mat = get_material_props(
            spec.nozzle_material_id, spec.wall_temperature_K, db_path=db_path
        )
        vol_cas = math.pi * (spec.r_outer_m**2 - spec.r_inner_m**2) * spec.casing_length_m
        m_casing = max(0.05, vol_cas * casing_mat.density_kg_m3)
        z_casing = 0.5 * spec.casing_length_m

        noz_len = max(0.015, z_noz_exit - z_noz_start)
        r_noz_avg = 0.5 * (spec.r_inner_m + spec.r_throat_m)
        vol_noz = math.pi * max(1.0e-5, spec.r_inner_m**2 - r_noz_avg**2) * noz_len
        m_nozzle = max(0.04, vol_noz * noz_mat.density_kg_m3)
        z_nozzle = z_noz_start + 0.55 * noz_len

        m_fwd = max(0.03, 0.28 * m_casing)
        z_fwd = -0.005
        m_aft = max(0.02, 0.14 * m_casing)
        z_aft = spec.casing_length_m - 0.5 * spec.aft_ring_length_m

    prop_mass = float(state.mass.propellant_mass_kg) if state.mass is not None else 0.35
    r_grain_out = 0.5 * float(state.grain.outer_diameter_m)
    r_grain_in = 0.5 * float(state.grain.core_diameter_m)
    z_grain = spec.fwd_insert_length_m + 0.5 * spec.chamber_length_m

    if gimbal_mode == "whole_engine":
        # Cardan gimbal ring embraces forward motor collar (~18% downstream of forward face)
        pivot_z = 0.18 * spec.casing_length_m
        components = [
            (m_casing, spec.r_inner_m, spec.r_outer_m, spec.casing_length_m, z_casing),
            (
                m_nozzle,
                spec.r_throat_m,
                spec.nozzle_shoulder_radius_m,
                max(0.02, z_noz_exit - z_noz_start),
                z_nozzle,
            ),
            (
                m_fwd,
                0.0,
                spec.r_outer_m,
                spec.fwd_insert_length_m + spec.fwd_flange_length_m,
                z_fwd,
            ),
            (m_aft, spec.nozzle_shoulder_radius_m, spec.r_inner_m, spec.aft_ring_length_m, z_aft),
            (0.65 * prop_mass, r_grain_in, r_grain_out, spec.grain_length_m, z_grain),
        ]
    else:
        pivot_z = z_noz_start + 0.35 * spec.nozzle_insert_length_m
        components = [
            (
                m_nozzle,
                spec.r_throat_m,
                spec.r_exit_m + spec.nozzle_exit_lip_thickness_m,
                max(0.02, z_noz_exit - z_noz_start),
                z_nozzle,
            ),
            (m_aft, spec.nozzle_shoulder_radius_m, spec.r_inner_m, spec.aft_ring_length_m, z_aft),
        ]

    total_m = sum(m for m, *_ in components)
    cog_z = sum(m * z for m, _, _, _, z in components) / max(1.0e-6, total_m)
    i_trans = 0.0
    i_ax = 0.0
    for m, ri, ro, length, zc in components:
        it_part, ia_part = _hollow_cylinder_inertia(m, ri, ro, length, zc, pivot_z)
        i_trans += it_part
        i_ax += ia_part

    p_ratio = float(
        state.ballistics.max_chamber_pressure_Pa
        / max(1.0, state.ballistics.avg_chamber_pressure_Pa)
    )
    peak_thrust = float(
        max(state.ballistics.avg_thrust_N * p_ratio, state.ballistics.avg_thrust_N, 10.0)
    )
    nozzle_lever = max(0.03, z_noz_exit - pivot_z)

    return GimbalInertiaSummary(
        gimbal_mode=gimbal_mode,
        gimbaled_mass_kg=total_m,
        pivot_z_m=pivot_z,
        cog_z_m=cog_z,
        cg_offset_m=cog_z - pivot_z,
        I_yy_kg_m2=i_trans,
        I_zz_kg_m2=i_trans,
        I_xx_kg_m2=i_ax,
        peak_thrust_N=peak_thrust,
        nozzle_exit_lever_m=nozzle_lever,
    )


def size_tvc_actuators(
    state: EngineState,
    *,
    cad_result: CADAssemblyResult | None = None,
    spec: TvcDesignSpec | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[GimbalInertiaSummary, ActuatorSizingResult]:
    """Size dual-axis TVC electromechanical linear actuators and compute torque/power budget."""
    cfg = spec or TvcDesignSpec()
    inertia = compute_gimbaled_inertia(
        state,
        cad_result=cad_result,
        gimbal_mode=cfg.gimbal_mode,
        db_path=db_path,
    )
    assert state.casing is not None
    assert state.nozzle is not None
    assert state.ballistics is not None

    delta_max_rad = math.radians(max(1.0, cfg.max_gimbal_angle_deg))
    omega_max_rad_s = math.radians(max(1.0, cfg.max_slew_rate_deg_s))
    alpha_max_rad_s2 = math.radians(max(10.0, cfg.max_angular_accel_deg_s2))

    # Required torque breakdown: tau_req = I * alpha_max + tau_friction + tau_aero_plume
    tau_inertia = inertia.I_yy_kg_m2 * alpha_max_rad_s2

    d_outer = float(state.casing.outer_diameter_m)
    d_throat = float(state.nozzle.throat_diameter_m)
    r_trunnion = max(0.010, 0.25 * d_outer)
    tau_friction = cfg.bearing_friction_coeff * inertia.peak_thrust_N * r_trunnion
    tau_aero_plume = (
        cfg.plume_aero_stiffness_ratio
        * inertia.peak_thrust_N
        * max(0.015, d_throat)
        * math.sin(delta_max_rad)
    )
    tau_req = tau_inertia + tau_friction + tau_aero_plume
    tau_design = cfg.torque_safety_factor * tau_req

    moment_arm = (
        float(cfg.actuator_moment_arm_m)
        if cfg.actuator_moment_arm_m is not None
        else max(0.065, 0.72 * d_outer + 0.042)
    )
    linear_stroke = 2.0 * moment_arm * math.sin(delta_max_rad)
    peak_force = tau_design / moment_arm
    peak_vel = moment_arm * omega_max_rad_s
    peak_mech_w = peak_force * peak_vel
    eta = max(0.25, min(0.98, cfg.drivetrain_efficiency))
    peak_elec_w = peak_mech_w / eta
    dual_elec_w = 2.0 * peak_elec_w
    bus_v = max(12.0, cfg.bus_voltage_V)
    peak_current_a = dual_elec_w / bus_v
    burn_s = max(0.5, float(state.ballistics.burn_time_s))
    est_wh = dual_elec_w * 0.30 * burn_s / 3600.0

    sizing = ActuatorSizingResult(
        max_gimbal_angle_deg=cfg.max_gimbal_angle_deg,
        max_slew_rate_deg_s=cfg.max_slew_rate_deg_s,
        actuator_moment_arm_m=moment_arm,
        tau_inertia_Nm=tau_inertia,
        tau_friction_Nm=tau_friction,
        tau_aero_plume_Nm=tau_aero_plume,
        tau_req_Nm=tau_req,
        tau_design_Nm=tau_design,
        linear_stroke_m=linear_stroke,
        peak_actuator_force_N=peak_force,
        peak_linear_velocity_m_s=peak_vel,
        peak_mech_power_per_axis_W=peak_mech_w,
        peak_elec_power_per_axis_W=peak_elec_w,
        dual_axis_peak_elec_power_W=dual_elec_w,
        peak_bus_current_A=peak_current_a,
        estimated_energy_Wh=est_wh,
    )
    return inertia, sizing


def _vehicle_pitch_properties(
    flight_result: FlightMissionResult,
    motor_sol: Ballistics1DSolution,
    t_val: float,
) -> tuple[float, float, float, float, float]:
    """Return ``(thrust_N, m_vehicle_kg, I_trans_kg_m2, q_Pa, static_margin_cal)`` at ``t_val``."""
    cfg = flight_result.airframe
    state = motor_sol.state
    assert state.casing is not None

    t_motor = np.asarray(motor_sol.t, dtype=np.float64)
    f_motor = np.asarray(motor_sol.F_thrust, dtype=np.float64)
    thrust_n = float(np.interp(t_val, t_motor, f_motor, left=float(f_motor[0]), right=0.0))

    m_prop = float(state.mass.propellant_mass_kg) if state.mass is not None else 0.4
    m_dry_motor = float(state.mass.total_mass_kg - m_prop) if state.mass is not None else 0.65
    burn_frac = max(0.0, min(1.0, t_val / max(0.1, flight_result.burnout_time_s)))
    m_veh = max(1.0, cfg.airframe_mass_kg + m_dry_motor + m_prop * (1.0 - burn_frac))

    body_r = 0.5 * max(cfg.caliber_m, state.casing.outer_diameter_m)
    i_trans = (m_veh / 12.0) * (3.0 * body_r * body_r + cfg.length_m * cfg.length_m)

    t_fl = np.asarray(flight_result.t_s, dtype=np.float64)
    q_fl = np.asarray(flight_result.dynamic_pressure_Pa, dtype=np.float64)
    sm_fl = np.asarray(flight_result.static_margin_calibers, dtype=np.float64)
    q_pa = float(np.interp(t_val, t_fl, q_fl))
    sm_cal = float(np.interp(t_val, t_fl, sm_fl))
    return thrust_n, m_veh, i_trans, q_pa, sm_cal


def synthesize_lqr_gain_schedule(
    flight_result: FlightMissionResult,
    motor_sol: Ballistics1DSolution,
    *,
    actuator: ActuatorSizingResult,
    actuator_time_constant_s: float = 0.025,
    n_stations: int = 8,
) -> LqrGainSchedule:
    """Synthesize gain-scheduled 3-state LQR attitude gains across the motor burn."""
    cfg = flight_result.airframe
    t_burn = max(0.3, flight_result.burnout_time_s)
    times = np.linspace(0.02 * t_burn, 0.96 * t_burn, max(3, n_stations))
    tau_act = max(0.005, actuator_time_constant_s)
    c_n_alpha = 2.0 * math.pi * 0.45
    s_ref = math.pi * (0.5 * cfg.caliber_m) ** 2
    lever_arm = 0.48 * cfg.length_m

    q_mat = np.diag([480.0, 55.0, 2.0])
    r_mat = np.array([[4.5]], dtype=np.float64)

    stations: list[LqrGainStation] = []
    for tv in times:
        t_f = float(tv)
        thrust_n, _m_veh, i_veh, q_pa, sm_cal = _vehicle_pitch_properties(
            flight_result, motor_sol, t_f
        )
        eff_thrust = max(25.0, thrust_n)
        # Weathercock aero restoring stiffness: positive SM resists angle-of-attack
        m_alpha = q_pa * s_ref * c_n_alpha * (max(0.4, sm_cal) * cfg.caliber_m)
        m_q_damp = 0.06 * q_pa * s_ref * cfg.length_m + 0.05 * eff_thrust * lever_arm
        b_delta = (eff_thrust * lever_arm) / max(0.05, i_veh)

        # Plant state x = [theta, theta_dot, delta], control u = delta_cmd
        a_mat = np.array(
            [
                [0.0, 1.0, 0.0],
                [-m_alpha / max(0.05, i_veh), -m_q_damp / max(0.05, i_veh), b_delta],
                [0.0, 0.0, -1.0 / tau_act],
            ],
            dtype=np.float64,
        )
        b_vec = np.array([[0.0], [0.0], [1.0 / tau_act]], dtype=np.float64)

        p_ric = scipy.linalg.solve_continuous_are(a_mat, b_vec, q_mat, r_mat)
        k_vec = scipy.linalg.solve(r_mat, b_vec.T @ p_ric).ravel()

        a_cl = a_mat - b_vec @ k_vec.reshape(1, 3)
        eigs = np.linalg.eigvals(a_cl)
        all_neg = bool(np.all(np.real(eigs) < -1.0e-4))
        # Attitude complex/real poles (exclude fastest pure actuator pole if separated)
        sorted_by_wn = sorted(eigs, key=lambda lam: abs(lam))
        att_poles = sorted_by_wn[:2]
        zetas = [float(-np.real(lam) / max(1.0e-9, abs(lam))) for lam in att_poles]
        wns = [float(abs(lam)) for lam in att_poles]

        stations.append(
            LqrGainStation(
                time_s=round(t_f, 4),
                thrust_N=round(eff_thrust, 2),
                dynamic_pressure_Pa=round(q_pa, 2),
                vehicle_I_trans_kg_m2=round(i_veh, 4),
                tvc_lever_arm_m=round(lever_arm, 4),
                k_angle=float(k_vec[0]),
                k_rate=float(k_vec[1]),
                k_gimbal=float(k_vec[2]),
                closed_loop_damping_ratio=min(zetas),
                closed_loop_omega_n_rad_s=float(np.mean(wns)),
                is_stable=all_neg,
            )
        )

    _ = actuator
    mid = stations[len(stations) // 2]
    return LqrGainSchedule(
        stations=tuple(stations),
        all_stations_stable=all(st.is_stable for st in stations),
        min_damping_ratio=min(st.closed_loop_damping_ratio for st in stations),
        pid_equiv_kp=round(mid.k_angle, 4),
        pid_equiv_ki=round(0.25 * mid.k_angle, 4),
        pid_equiv_kd=round(mid.k_rate, 4),
    )


def generate_dryden_step_wind_gust(
    t_arr: FloatArray,
    v_arr: FloatArray,
    gust_cfg: WindGustConfig,
) -> tuple[FloatArray, FloatArray]:
    """Synthesize MIL-HDBK-1797 Dryden turbulence + lateral step wind gust on pitch & yaw axes."""
    rng = np.random.default_rng(gust_cfg.seed)
    n = t_arr.size
    wx = np.zeros(n, dtype=np.float64)
    wy = np.zeros(n, dtype=np.float64)
    length_scale = max(5.0, gust_cfg.dryden_scale_length_m)
    sigma = max(0.0, gust_cfg.dryden_sigma_m_s)

    for i in range(1, n):
        dt = max(1.0e-4, float(t_arr[i] - t_arr[i - 1]))
        v_eff = max(12.0, float(v_arr[i]))
        tau_g = length_scale / v_eff
        phi = math.exp(-dt / tau_g)
        gain = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
        wx[i] = phi * wx[i - 1] + gain * float(rng.standard_normal())
        wy[i] = phi * wy[i - 1] + gain * float(rng.standard_normal())

    step_mask = (t_arr >= gust_cfg.step_start_s) & (
        t_arr <= gust_cfg.step_start_s + gust_cfg.step_duration_s
    )
    wx[step_mask] += gust_cfg.step_gust_m_s
    wy[step_mask] += 0.45 * gust_cfg.step_gust_m_s
    return wx, wy


def simulate_tvc_wind_gust_flight(
    flight_result: FlightMissionResult,
    motor_sol: Ballistics1DSolution,
    *,
    actuator: ActuatorSizingResult,
    lqr_schedule: LqrGainSchedule,
    gust_cfg: WindGustConfig | None = None,
    actuator_time_constant_s: float = 0.025,
) -> TvcClosedLoopSimResult:
    """Integrate 2-axis open-loop vs LQR TVC closed-loop pitch/yaw + dispersion under wind gusts."""
    g_cfg = gust_cfg or WindGustConfig()
    cfg = flight_result.airframe
    t_burn = max(0.3, flight_result.burnout_time_s)
    t_sim_end = min(flight_result.apogee_time_s, t_burn)
    dt = 0.005
    n_steps = max(40, round(t_sim_end / dt) + 1)
    t_arr = np.linspace(0.0, t_sim_end, n_steps, dtype=np.float64)

    t_fl = np.asarray(flight_result.t_s, dtype=np.float64)
    v_fl = np.asarray(flight_result.velocity_m_s, dtype=np.float64)
    v_arr = np.maximum(10.0, np.interp(t_arr, t_fl, v_fl))
    wx_arr, wy_arr = generate_dryden_step_wind_gust(t_arr, v_arr, g_cfg)

    st_t = np.array([s.time_s for s in lqr_schedule.stations], dtype=np.float64)
    st_ka = np.array([s.k_angle for s in lqr_schedule.stations], dtype=np.float64)
    st_kr = np.array([s.k_rate for s in lqr_schedule.stations], dtype=np.float64)
    st_kg = np.array([s.k_gimbal for s in lqr_schedule.stations], dtype=np.float64)

    delta_max = math.radians(actuator.max_gimbal_angle_deg)
    omega_max = math.radians(actuator.max_slew_rate_deg_s)
    tau_act = max(0.005, actuator_time_constant_s)
    c_n_alpha = 2.0 * math.pi * 0.45
    s_ref = math.pi * (0.5 * cfg.caliber_m) ** 2
    lever_arm = 0.48 * cfg.length_m

    # State: [theta, theta_dot, lat_y, lat_vy] open-loop; + [delta, th_int] closed-loop
    p_open = np.zeros(4, dtype=np.float64)
    y_open = np.zeros(4, dtype=np.float64)
    p_cl = np.zeros(6, dtype=np.float64)
    y_cl = np.zeros(6, dtype=np.float64)

    pitch_open_deg = np.zeros(n_steps, dtype=np.float64)
    pitch_closed_deg = np.zeros(n_steps, dtype=np.float64)
    yaw_open_deg = np.zeros(n_steps, dtype=np.float64)
    yaw_closed_deg = np.zeros(n_steps, dtype=np.float64)
    gim_p_deg = np.zeros(n_steps, dtype=np.float64)
    gim_y_deg = np.zeros(n_steps, dtype=np.float64)
    pwr_w = np.zeros(n_steps, dtype=np.float64)
    drift_open_m = np.zeros(n_steps, dtype=np.float64)
    drift_closed_m = np.zeros(n_steps, dtype=np.float64)
    active_ticks = 0
    peak_slew_deg_s = 0.0

    for idx in range(n_steps):
        t_cur = float(t_arr[idx])
        v_cur = float(v_arr[idx])
        thrust_n, m_veh, i_veh, q_pa, sm_cal = _vehicle_pitch_properties(
            flight_result, motor_sol, t_cur
        )
        k_alpha = (q_pa * s_ref * c_n_alpha * max(0.4, sm_cal) * cfg.caliber_m) / max(0.05, i_veh)
        k_q = (0.06 * q_pa * s_ref * cfg.length_m + 0.05 * thrust_n * lever_arm) / max(0.05, i_veh)
        b_del = (thrust_n * lever_arm) / max(0.05, i_veh)
        a_n_q = (q_pa * s_ref * c_n_alpha) / m_veh

        ka = float(np.interp(t_cur, st_t, st_ka))
        kr = float(np.interp(t_cur, st_t, st_kr))
        kg = float(np.interp(t_cur, st_t, st_kg))

        for _axis_open, st_o, w_g in (
            (0, p_open, float(wx_arr[idx])),
            (1, y_open, float(wy_arr[idx])),
        ):
            th, thd, pos, vel = st_o
            # Weathercock into wind: +x wind turns nose toward -x (alpha = th + alpha_wind)
            alpha_wind = (w_g - vel) / max(10.0, v_cur)
            thdd = -k_alpha * (th + alpha_wind) - k_q * thd
            acc_lat = (thrust_n / m_veh) * math.sin(th) + a_n_q * (alpha_wind + th)
            st_o[0] += dt * thd
            st_o[1] += dt * thdd
            st_o[2] += dt * vel
            st_o[3] += dt * acc_lat

        axis_pwr = 0.0
        for st_c, w_g, store_g in (
            (p_cl, float(wx_arr[idx]), gim_p_deg),
            (y_cl, float(wy_arr[idx]), gim_y_deg),
        ):
            th, thd, pos, vel, delta, th_int = st_c
            alpha_wind = (w_g - vel) / max(10.0, v_cur)
            th_int_next = float(th_int)
            if thrust_n > 5.0:
                th_ref_lim = min(0.30 * delta_max, math.radians(1.0))
                th_ref = max(-th_ref_lim, min(th_ref_lim, -(0.035 * vel + 0.010 * pos)))
                th_err = th - th_ref
                th_int_next = max(-0.08, min(0.08, th_int_next + dt * th_err))
                u_cmd = max(
                    -delta_max,
                    min(delta_max, -(ka * th_err + kr * thd + kg * delta + 2.0 * ka * th_int_next)),
                )
            else:
                u_cmd = 0.0
            delta_dot = max(-omega_max, min(omega_max, (u_cmd - delta) / tau_act))
            next_delta = max(-delta_max, min(delta_max, delta + dt * delta_dot))
            actual_dot = (next_delta - delta) / dt

            thdd = -k_alpha * (th + alpha_wind) - k_q * thd + b_del * next_delta
            acc_lat = (thrust_n / m_veh) * math.sin(th - next_delta) + a_n_q * (alpha_wind + th)

            st_c[0] += dt * thd
            st_c[1] += dt * thdd
            st_c[2] += dt * vel
            st_c[3] += dt * acc_lat
            st_c[4] = next_delta
            st_c[5] = th_int_next
            store_g[idx] = math.degrees(next_delta)

            slew_mag = abs(math.degrees(actual_dot))
            peak_slew_deg_s = max(peak_slew_deg_s, slew_mag)
            f_axis = (
                abs(next_delta) / delta_max
            ) * actuator.peak_actuator_force_N * 0.65 + 0.15 * actuator.peak_actuator_force_N
            vel_lin = actuator.actuator_moment_arm_m * abs(actual_dot)
            axis_pwr += (f_axis * vel_lin + 4.5) / 0.78

        if abs(p_cl[4]) > math.radians(0.15) or abs(y_cl[4]) > math.radians(0.15):
            active_ticks += 1

        pitch_open_deg[idx] = math.degrees(p_open[0])
        yaw_open_deg[idx] = math.degrees(y_open[0])
        pitch_closed_deg[idx] = math.degrees(p_cl[0])
        yaw_closed_deg[idx] = math.degrees(y_cl[0])
        drift_open_m[idx] = math.hypot(p_open[2], y_open[2])
        drift_closed_m[idx] = math.hypot(p_cl[2], y_cl[2])
        pwr_w[idx] = axis_pwr

    # Extrapolate residual ballistic drift up to apogee using terminal burn velocity
    t_coast = max(0.0, flight_result.apogee_time_s - t_sim_end)
    v_open_term = math.hypot(p_open[3], y_open[3])
    v_cl_term = math.hypot(p_cl[3], y_cl[3])
    passive_disp = float(drift_open_m[-1]) + 0.65 * v_open_term * t_coast
    tvc_disp = float(drift_closed_m[-1]) + 0.65 * v_cl_term * t_coast
    reduction_pct = (
        100.0 * (passive_disp - tvc_disp) / max(1.0e-3, passive_disp)
        if passive_disp > 1.0e-3
        else 0.0
    )

    duty_pct = 100.0 * active_ticks / max(1, n_steps)
    rms_pwr = float(np.sqrt(np.mean(pwr_w * pwr_w)))
    total_wh = float(np.trapezoid(pwr_w, t_arr)) / 3600.0

    # Downsample to 140 points cleanly for GUI plots
    sample_idx = np.linspace(0, n_steps - 1, min(140, n_steps), dtype=int)
    return TvcClosedLoopSimResult(
        t_s=tuple(round(float(t_arr[i]), 4) for i in sample_idx),
        wind_gust_x_m_s=tuple(round(float(wx_arr[i]), 3) for i in sample_idx),
        wind_gust_y_m_s=tuple(round(float(wy_arr[i]), 3) for i in sample_idx),
        pitch_open_deg=tuple(round(float(pitch_open_deg[i]), 4) for i in sample_idx),
        pitch_closed_deg=tuple(round(float(pitch_closed_deg[i]), 4) for i in sample_idx),
        yaw_open_deg=tuple(round(float(yaw_open_deg[i]), 4) for i in sample_idx),
        yaw_closed_deg=tuple(round(float(yaw_closed_deg[i]), 4) for i in sample_idx),
        gimbal_pitch_deg=tuple(round(float(gim_p_deg[i]), 4) for i in sample_idx),
        gimbal_yaw_deg=tuple(round(float(gim_y_deg[i]), 4) for i in sample_idx),
        actuator_power_W=tuple(round(float(pwr_w[i]), 2) for i in sample_idx),
        lateral_drift_open_m=tuple(round(float(drift_open_m[i]), 4) for i in sample_idx),
        lateral_drift_closed_m=tuple(round(float(drift_closed_m[i]), 4) for i in sample_idx),
        passive_dispersion_m=passive_disp,
        tvc_dispersion_m=tvc_disp,
        dispersion_reduction_pct=reduction_pct,
        max_pitch_open_deg=float(np.max(np.abs(pitch_open_deg))),
        max_pitch_closed_deg=float(np.max(np.abs(pitch_closed_deg))),
        max_yaw_open_deg=float(np.max(np.abs(yaw_open_deg))),
        max_yaw_closed_deg=float(np.max(np.abs(yaw_closed_deg))),
        peak_gimbal_angle_deg=float(max(np.max(np.abs(gim_p_deg)), np.max(np.abs(gim_y_deg)))),
        peak_slew_rate_deg_s=peak_slew_deg_s,
        actuator_duty_cycle_pct=duty_pct,
        rms_actuator_power_W=rms_pwr,
        total_energy_Wh=total_wh,
        apogee_m=flight_result.apogee_m,
    )


def run_tvc_gnc_analysis(
    motor_source: Ballistics1DSolution | EngineState | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    airframe: VehicleAirframeConfig | None = None,
    spec: TvcDesignSpec | None = None,
    gust_cfg: WindGustConfig | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> TvcGncAnalysisBundle:
    """Run complete coupled motor -> RocketPy 6-DoF -> EMA sizing -> LQR wind-gust simulation."""
    from polecat_rt.external_solvers.rocketpy_twin import simulate_flight_mission

    tvc_spec = spec or TvcDesignSpec()
    if isinstance(motor_source, Ballistics1DSolution):
        sol = motor_source
    else:
        sol = solve_ballistics_1d(motor_source, db_path=db_path)

    state = cad_result.state if cad_result is not None else sol.state
    inertia, actuator = size_tvc_actuators(
        state,
        cad_result=cad_result,
        spec=tvc_spec,
        db_path=db_path,
    )
    flight = simulate_flight_mission(
        sol,
        cad_result=cad_result,
        airframe=airframe,
        output_dir=output_dir,
        db_path=db_path,
    )
    schedule = synthesize_lqr_gain_schedule(
        flight,
        sol,
        actuator=actuator,
        actuator_time_constant_s=tvc_spec.actuator_time_constant_s,
    )
    sim = simulate_tvc_wind_gust_flight(
        flight,
        sol,
        actuator=actuator,
        lqr_schedule=schedule,
        gust_cfg=gust_cfg,
        actuator_time_constant_s=tvc_spec.actuator_time_constant_s,
    )
    return TvcGncAnalysisBundle(
        spec=tvc_spec,
        inertia=inertia,
        actuator=actuator,
        lqr_schedule=schedule,
        simulation=sim,
    )
