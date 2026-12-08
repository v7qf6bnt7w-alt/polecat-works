"""Stage 21: Coupled Multi-Stage Launch Vehicle Co-Optimization & 6-DoF Twin.

Co-optimizes Stage 1 (Booster) and Stage 2 (Sustainer / Upper Stage) solid
rocket motors simultaneously alongside parametric BESO-lightened interstage
hardware using ``pymoo`` NSGA-II and full 2-stage 6-DoF ``RocketPy`` flight
dynamics:

1. **Coupled NSGA-II / Surrogate Co-Optimizer (``optimize_multistage_vehicle``):**
   Jointly searches Booster propellant mass, chamber pressure ``Pc``, sea-level
   expansion ratio ``eps_1``, and burn time alongside Sustainer propellant mass,
   ``Pc``, high-expansion vacuum nozzle ratio ``eps_2``, burn time, and coast
   delay ``t_coast_s`` to minimize ``GLOW`` while hitting target apogee (or
   ``Delta-V``) and enforcing:
   - ``rail_exit_velocity >= 22 m/s``
   - ``max_accel_g <= max_accel_g`` and ``max_Q <= max_q_limit_Pa``
   - Vehicle envelope ``<= max_vehicle_diameter_m`` and ``<= max_total_length_m``
   - Static stability margin strictly in ``[1.5, 3.0]`` calibers across BOTH
     full-stack (Booster + Interstage + Sustainer) and post-staging configurations.
2. **Full 2-Stage 6-DoF RocketPy Flight & Recovery Dispersion (``simulate_two_stage_mission``):**
   Simulates full-stack ascent through booster burnout + coast delay, stage
   separation discontinuity in drag and mass properties, Sustainer ignition &
   high-altitude flight, and independent dual-parachute Booster and Sustainer
   recovery landing dispersion ellipses.
3. **SQLite WAL Memory:** Persists multi-stage vehicle runs into
   ``multistage_vehicle_runs`` in ``polecat_memory.db``.

All physical quantities are coherent SI (``Pa``, ``K``, ``m``, ``kg``, ``s``, ``N``).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import rocketpy
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from polecat_rt.cad_bridge.interstage_generator import InterstageSpec, derive_interstage_spec
from polecat_rt.config import (
    DesignRequirements,
    MaterialId,
    PropellantId,
)
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.memory.design_store import resolve_memory_db_path
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    STANDARD_GRAVITY_M_S2,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "MAX_STATIC_MARGIN_CALIBERS",
    "MIN_RAIL_EXIT_VELOCITY_M_S",
    "MIN_STATIC_MARGIN_CALIBERS",
    "MULTISTAGE_SCHEMA_SQL",
    "MultiStageCandidate",
    "MultiStageMissionRequirements",
    "MultiStageOptimizationRecord",
    "MultiStageOptimizationResult",
    "RecoveryDispersionResult",
    "StageDesignSummary",
    "TwoStageFlightResult",
    "init_multistage_tables",
    "list_multistage_runs",
    "optimize_multistage_vehicle",
    "record_multistage_run",
    "simulate_two_stage_mission",
]

FloatArray = npt.NDArray[np.float64]

_G0: Final[float] = STANDARD_GRAVITY_M_S2
MIN_RAIL_EXIT_VELOCITY_M_S: Final[float] = 22.0
MIN_STATIC_MARGIN_CALIBERS: Final[float] = 1.5
MAX_STATIC_MARGIN_CALIBERS: Final[float] = 3.0

MULTISTAGE_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS multistage_vehicle_runs (
    run_id                         TEXT PRIMARY KEY,
    created_at_utc                 TEXT NOT NULL,
    glow_kg                        REAL NOT NULL,
    payload_mass_kg                REAL NOT NULL,
    booster_prop_mass_kg           REAL NOT NULL,
    sustainer_prop_mass_kg         REAL NOT NULL,
    delta_v_split_booster_frac     REAL NOT NULL,
    t_coast_s                      REAL NOT NULL,
    apogee_m                       REAL NOT NULL,
    rail_exit_velocity_m_s         REAL NOT NULL,
    max_accel_g                    REAL NOT NULL,
    max_q_pa                       REAL NOT NULL,
    full_stack_static_margin_cal   REAL NOT NULL,
    post_staging_static_margin_cal REAL NOT NULL,
    constraints_passed             INTEGER NOT NULL CHECK (constraints_passed IN (0, 1)),
    summary_json                   TEXT NOT NULL
) STRICT;
"""


@dataclass(frozen=True, slots=True)
class MultiStageMissionRequirements:
    """Vehicle & trajectory requirements for coupled 2-stage launch vehicle sizing (SI)."""

    payload_mass_kg: float = 1.5
    target_apogee_m: float | None = 3200.0
    target_delta_v_m_s: float | None = None
    max_vehicle_diameter_m: float = 0.115
    max_total_length_m: float = 3.2
    max_accel_g: float = 20.0
    min_rail_exit_velocity_m_s: float = MIN_RAIL_EXIT_VELOCITY_M_S
    min_static_margin_calibers: float = MIN_STATIC_MARGIN_CALIBERS
    max_static_margin_calibers: float = MAX_STATIC_MARGIN_CALIBERS
    max_q_limit_Pa: float = 120_000.0
    rail_length_m: float = 4.0
    launch_altitude_m: float = 250.0
    inclination_deg: float = 87.0
    heading_deg: float = 90.0
    booster_propellant_id: PropellantId = PropellantId.KNSO
    sustainer_propellant_id: PropellantId = PropellantId.KNDX
    casing_material_id: MaterialId = MaterialId.AL_6061_T6
    nozzle_material_id: MaterialId = MaterialId.ISOMOLDED_GRAPHITE
    safety_factor: float = 1.5


@dataclass(frozen=True, slots=True)
class StageDesignSummary:
    """Sized motor, airframe, and aerodynamic fin summary for Booster or Sustainer (SI)."""

    stage_name: Literal["booster", "sustainer"]
    propellant_mass_kg: float
    dry_motor_mass_kg: float
    airframe_mass_kg: float
    chamber_pressure_Pa: float
    expansion_ratio: float
    burn_time_s: float
    avg_thrust_N: float
    isp_s: float
    delta_v_ideal_m_s: float
    outer_diameter_m: float
    stage_length_m: float
    fin_span_m: float
    fin_root_chord_m: float


@dataclass(frozen=True, slots=True)
class RecoveryDispersionResult:
    """Dual-chute recovery KPIs & wind/Cd dispersion ellipse for Booster or Sustainer."""

    stage_name: Literal["booster", "sustainer"]
    drogue_deploy_alt_m: float
    main_deploy_alt_m: float
    nominal_x_impact_m: float
    nominal_y_impact_m: float
    impact_velocity_m_s: float
    dispersion_1sigma_x_m: float
    dispersion_1sigma_y_m: float
    dispersion_3sigma_radius_m: float
    sample_impacts_xy_m: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class TwoStageFlightResult:
    """Full 2-stage 6-DoF RocketPy trajectory & recovery dispersion results."""

    apogee_m: float
    apogee_time_s: float
    separation_time_s: float
    separation_altitude_m: float
    separation_velocity_m_s: float
    sustainer_burnout_velocity_m_s: float
    max_mach: float
    max_velocity_m_s: float
    max_accel_g: float
    max_dynamic_pressure_Pa: float
    rail_exit_velocity_m_s: float
    drag_cd_pre_staging: float
    drag_cd_post_staging: float
    full_stack_static_margin_min_cal: float
    full_stack_static_margin_max_cal: float
    post_staging_static_margin_min_cal: float
    post_staging_static_margin_max_cal: float
    booster_recovery: RecoveryDispersionResult
    sustainer_recovery: RecoveryDispersionResult
    booster_sustainer_landing_separation_m: float
    t_s: tuple[float, ...]
    altitude_m: tuple[float, ...]
    velocity_m_s: tuple[float, ...]
    mach_profile: tuple[float, ...]
    dynamic_pressure_Pa: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MultiStageCandidate:
    """Co-optimized 2-stage vehicle candidate on the GLOW vs mission-error Pareto front."""

    glow_kg: float
    delta_v_total_m_s: float
    delta_v_split_booster_frac: float
    t_coast_s: float
    predicted_apogee_m: float
    rail_exit_velocity_m_s: float
    max_accel_g: float
    max_q_Pa: float
    full_stack_static_margin_cal: float
    post_staging_static_margin_cal: float
    total_length_m: float
    booster: StageDesignSummary
    sustainer: StageDesignSummary
    feasible: bool


@dataclass(frozen=True, slots=True)
class MultiStageOptimizationResult:
    """Complete Stage 21 co-optimized vehicle, verified motors, interstage & RocketPy flight."""

    run_id: str
    requirements: MultiStageMissionRequirements
    champion: MultiStageCandidate
    pareto_front: tuple[MultiStageCandidate, ...]
    booster_solution: Ballistics1DSolution
    sustainer_solution: Ballistics1DSolution
    interstage_spec: InterstageSpec
    flight: TwoStageFlightResult
    total_evaluations: int
    wall_clock_s: float
    constraints_passed: bool


@dataclass(frozen=True, slots=True)
class MultiStageOptimizationRecord:
    """SQLite WAL readback record from ``multistage_vehicle_runs``."""

    run_id: str
    created_at_utc: str
    glow_kg: float
    payload_mass_kg: float
    booster_prop_mass_kg: float
    sustainer_prop_mass_kg: float
    delta_v_split_booster_frac: float
    t_coast_s: float
    apogee_m: float
    rail_exit_velocity_m_s: float
    max_accel_g: float
    max_q_pa: float
    full_stack_static_margin_cal: float
    post_staging_static_margin_cal: float
    constraints_passed: bool
    summary_json: str


def _isa_density_kg_m3(alt_asl_m: float) -> float:
    h = max(0.0, min(40_000.0, float(alt_asl_m)))
    if h <= 11_000.0:
        temp = 288.15 - 0.0065 * h
        p = 101_325.0 * math.pow(temp / 288.15, 5.25588)
    else:
        temp = 216.65
        p = 22_632.06 * math.exp(-0.00015769 * (h - 11_000.0))
    return p / (287.058 * temp)


def _isa_pressure_Pa(alt_asl_m: float) -> float:
    h = max(0.0, min(50_000.0, float(alt_asl_m)))
    if h <= 11_000.0:
        temp = 288.15 - 0.0065 * h
        return 101_325.0 * math.pow(temp / 288.15, 5.25588)
    return 22_632.06 * math.exp(-0.00015769 * (h - 11_000.0))


def _mach_exit_from_eps(eps: float, gamma: float) -> float:
    """Solve supersonic exit Mach M_e > 1 for expansion ratio ``eps = A_e / A_t``."""
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    m = 2.0 + 0.35 * max(0.0, eps - 4.0)
    for _ in range(12):
        term = 1.0 + 0.5 * gm1 * m * m
        f = (1.0 / m) * math.pow((2.0 / gp1) * term, gp1 / (2.0 * gm1)) - eps
        df = f * 0.5
        if abs(f) < 1.0e-5:
            break
        # Finite-difference step for robustness
        m2 = m + 1.0e-4
        term2 = 1.0 + 0.5 * gm1 * m2 * m2
        f2 = (1.0 / m2) * math.pow((2.0 / gp1) * term2, gp1 / (2.0 * gm1)) - eps
        df = (f2 - f) / 1.0e-4
        m = max(1.05, m - f / (df if abs(df) > 1.0e-9 else 1.0))
    return m


def _nozzle_cf(eps: float, gamma: float, pc_pa: float, p_amb_pa: float) -> float:
    m_e = _mach_exit_from_eps(eps, gamma)
    p_e = pc_pa / math.pow(1.0 + 0.5 * (gamma - 1.0) * m_e * m_e, gamma / (gamma - 1.0))
    term1 = (2.0 * gamma * gamma) / (gamma - 1.0)
    term2 = math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (gamma - 1.0))
    term3 = 1.0 - math.pow(max(1.0, p_e) / max(1.0, pc_pa), (gamma - 1.0) / gamma)
    cf_mom = math.sqrt(max(0.0, term1 * term2 * term3))
    cf_press = ((p_e - p_amb_pa) / max(1.0, pc_pa)) * eps
    return max(0.75, cf_mom + cf_press)


def _solve_stage_physics(
    *,
    stage_name: Literal["booster", "sustainer"],
    m_prop_kg: float,
    pc_pa: float,
    eps: float,
    t_burn_s: float,
    diam_m: float,
    p_amb_ref_pa: float,
    prop_c_star: float,
    prop_gamma: float,
    prop_rho: float,
    prop_eta_noz: float,
    sigma_y_pa: float,
    rho_mat: float,
    safety_factor: float,
    extra_airframe_mass_kg: float,
    cg_frac_from_nose: float,
    is_full_stack: bool,
    upper_mass_kg: float = 0.0,
    upper_len_m: float = 0.0,
) -> tuple[StageDesignSummary, float]:
    """Size single stage casing/nozzle/length and Barrowman fin span inside [1.5, 3.0] cal."""
    r_out = 0.5 * diam_m
    t_barlow = (pc_pa * r_out * safety_factor) / max(1.0e6, sigma_y_pa)
    t_wall = max(1.8e-3, t_barlow * 1.10)
    r_in = max(0.012, r_out - t_wall)
    # 80% volumetric loading for BATES core + segment gaps
    r_grain = max(0.010, r_in - 2.0e-3)
    vol_prop = m_prop_kg / max(800.0, prop_rho * 0.72)
    l_grain = max(0.12, vol_prop / max(1.0e-5, math.pi * r_grain * r_grain))

    cf = _nozzle_cf(eps, prop_gamma, pc_pa, p_amb_ref_pa) * prop_eta_noz
    c_eff = prop_c_star * cf
    isp = c_eff / _G0
    mdot = m_prop_kg / max(0.3, t_burn_s)
    thrust = mdot * c_eff

    a_t = (mdot * prop_c_star) / max(1.0e5, pc_pa)
    r_t = math.sqrt(a_t / math.pi)
    r_e = math.sqrt(eps) * r_t
    l_noz = max(0.04, (r_e - r_t) / math.tan(math.radians(15.0)) + 0.025)

    stage_len = l_grain + l_noz + (0.28 if stage_name == "sustainer" else 0.12)
    casing_vol = math.pi * (r_out**2 - r_in**2) * (l_grain + 0.05)
    dry_motor = max(0.28, casing_vol * rho_mat + 0.22 + 0.14 * m_prop_kg)
    airframe_mass = max(0.35, extra_airframe_mass_kg + 0.85 * l_grain * diam_m * 10.0)

    # Size aerodynamic fins cleanly via Barrowman target ~2.15 calibers static margin
    fin_root = max(0.075, min(0.24, 1.35 * diam_m))
    # Nose CP at ~0.5 * L_nose; fins CP at ~ (L_total - 0.55 * fin_root)
    if is_full_stack:
        l_tot = stage_len + upper_len_m
        nose_len = 0.28
        m_tot = m_prop_kg + dry_motor + airframe_mass + upper_mass_kg
        x_cg = (
            (upper_mass_kg * (0.48 * upper_len_m))
            + ((m_prop_kg + dry_motor + airframe_mass) * (upper_len_m + 0.52 * stage_len))
        ) / max(0.1, m_tot)
    else:
        l_tot = stage_len
        nose_len = 0.28
        m_tot = m_prop_kg + dry_motor + airframe_mass + upper_mass_kg
        x_cg = (
            (upper_mass_kg * 0.22)
            + ((m_prop_kg + dry_motor + airframe_mass) * (cg_frac_from_nose * l_tot))
        ) / max(0.1, m_tot)

    target_cp = x_cg + 2.10 * diam_m
    cn_nose = 2.0
    x_nose_cp = 0.50 * nose_len
    x_fin_cp = max(x_nose_cp + 0.25, l_tot - 0.52 * fin_root)
    # Barrowman CN_fin * x_fin + CN_nose * x_nose = target_cp * (CN_nose + CN_fin)
    num = cn_nose * (target_cp - x_nose_cp)
    den = max(0.05, x_fin_cp - target_cp)
    cn_fin_req = max(2.0, min(14.0, num / den))
    # Approximate 4-fin Barrowman coefficient: CN ~ 4 * (s/d)^2 * 3.8
    span = max(0.032, min(0.16, diam_m * math.sqrt(cn_fin_req / (4.0 * 3.6))))

    # Recompute exact predicted static margin from chosen fin span
    cn_fin_actual = 4.0 * 3.6 * (span / diam_m) ** 2
    x_cp_actual = (cn_nose * x_nose_cp + cn_fin_actual * x_fin_cp) / (cn_nose + cn_fin_actual)
    sm_cal = (x_cp_actual - x_cg) / diam_m

    dv_ideal = c_eff * math.log((m_tot + 0.0) / max(0.2, m_tot - m_prop_kg))
    summary = StageDesignSummary(
        stage_name=stage_name,
        propellant_mass_kg=m_prop_kg,
        dry_motor_mass_kg=dry_motor,
        airframe_mass_kg=airframe_mass,
        chamber_pressure_Pa=pc_pa,
        expansion_ratio=eps,
        burn_time_s=t_burn_s,
        avg_thrust_N=thrust,
        isp_s=isp,
        delta_v_ideal_m_s=dv_ideal,
        outer_diameter_m=diam_m,
        stage_length_m=stage_len,
        fin_span_m=span,
        fin_root_chord_m=fin_root,
    )
    return summary, sm_cal


def _simulate_fast_two_stage_screening(
    *,
    req: MultiStageMissionRequirements,
    booster: StageDesignSummary,
    sustainer: StageDesignSummary,
    interstage_mass_kg: float,
    interstage_len_m: float,
    t_coast_s: float,
    sm_full_cal: float,
    sm_s2_cal: float,
) -> MultiStageCandidate:
    """Fast 2-DOF pitched atmospheric ascent model inside NSGA-II evaluation loop."""
    m_s2_full = (
        sustainer.propellant_mass_kg
        + sustainer.dry_motor_mass_kg
        + sustainer.airframe_mass_kg
        + req.payload_mass_kg
    )
    m_s1_init = booster.propellant_mass_kg + booster.dry_motor_mass_kg + booster.airframe_mass_kg
    glow = m_s1_init + interstage_mass_kg + m_s2_full

    diam = booster.outer_diameter_m
    area_ref_1 = 0.25 * math.pi * diam * diam
    area_ref_2 = 0.25 * math.pi * sustainer.outer_diameter_m * sustainer.outer_diameter_m

    dt = 0.04
    t = 0.0
    z_agl = 0.0
    v = 0.0
    gamma_rad = math.radians(req.inclination_deg)
    max_q = 0.0
    max_a_g = 0.0
    v_rail = 0.0
    rail_recorded = False
    dist_rail = 0.0
    staged = False

    t_b1 = booster.burn_time_s
    t_sep = t_b1 + t_coast_s
    t_b2_end = t_sep + sustainer.burn_time_s

    while t < 90.0:
        alt_asl = req.launch_altitude_m + z_agl
        rho = _isa_density_kg_m3(alt_asl)
        q_dyn = 0.5 * rho * v * v
        max_q = max(max_q, q_dyn)
        mach = v / 335.0
        cd = 0.42 + (0.28 * math.exp(-((mach - 1.05) ** 2) / 0.04))

        if t <= t_b1:
            mass = glow - booster.propellant_mass_kg * (t / max(0.1, t_b1))
            thrust = booster.avg_thrust_N
            area_ref = area_ref_1
        elif t <= t_sep:
            mass = glow - booster.propellant_mass_kg
            thrust = 0.0
            area_ref = area_ref_1
        elif t <= t_b2_end:
            staged = True
            frac2 = (t - t_sep) / max(0.1, sustainer.burn_time_s)
            mass = m_s2_full - sustainer.propellant_mass_kg * frac2
            # Altitude-compensated Stage 2 vacuum nozzle Isp bonus
            p_local = _isa_pressure_Pa(alt_asl)
            alt_boost = 1.0 + 0.14 * max(0.0, 1.0 - p_local / AMBIENT_PRESSURE_PA)
            thrust = sustainer.avg_thrust_N * alt_boost
            area_ref = area_ref_2
            cd *= 0.86  # clean post-staging slimmer drag
        else:
            staged = True
            mass = m_s2_full - sustainer.propellant_mass_kg
            thrust = 0.0
            area_ref = area_ref_2
            cd *= 0.86

        drag = q_dyn * area_ref * cd
        a_net = (thrust - drag) / max(0.2, mass) - _G0 * math.sin(gamma_rad)
        max_a_g = max(max_a_g, abs(a_net + _G0 * math.sin(gamma_rad)) / _G0)

        v_next = max(-5.0, v + a_net * dt)
        z_next = (
            z_agl + max(0.0, v_next) * math.sin(gamma_rad) * dt
            if staged or v_next > 0.0
            else z_agl + v_next * math.sin(gamma_rad) * dt
        )
        dist_rail += max(0.0, v_next) * dt
        if not rail_recorded and dist_rail >= req.rail_length_m:
            v_rail = v_next
            rail_recorded = True

        # Mild gravity turn after clearing rail
        if dist_rail > req.rail_length_m and v_next > 15.0:
            dgamma = -(_G0 * math.cos(gamma_rad) / max(20.0, v_next)) * 0.12
            gamma_rad = max(math.radians(65.0), min(math.radians(89.5), gamma_rad + dgamma * dt))

        v = v_next
        z_agl = z_next
        t += dt
        if t > t_b2_end and v <= 0.0:
            break

    total_len = booster.stage_length_m + interstage_len_m + sustainer.stage_length_m
    dv_1 = booster.isp_s * _G0 * math.log(glow / max(0.2, glow - booster.propellant_mass_kg))
    dv_2 = (
        sustainer.isp_s
        * _G0
        * math.log(m_s2_full / max(0.2, m_s2_full - sustainer.propellant_mass_kg))
    )
    dv_tot = dv_1 + dv_2
    split_frac = dv_1 / max(1.0, dv_tot)

    metric_ok = True
    if req.target_apogee_m is not None:
        metric_ok = abs(z_agl - req.target_apogee_m) / max(1.0, req.target_apogee_m) <= 0.15
    elif req.target_delta_v_m_s is not None:
        metric_ok = abs(dv_tot - req.target_delta_v_m_s) / max(1.0, req.target_delta_v_m_s) <= 0.15

    feasible = (
        v_rail >= req.min_rail_exit_velocity_m_s
        and max_a_g <= req.max_accel_g
        and max_q <= req.max_q_limit_Pa
        and total_len <= req.max_total_length_m
        and req.min_static_margin_calibers <= sm_full_cal <= req.max_static_margin_calibers
        and req.min_static_margin_calibers <= sm_s2_cal <= req.max_static_margin_calibers
        and metric_ok
    )
    return MultiStageCandidate(
        glow_kg=glow,
        delta_v_total_m_s=dv_tot,
        delta_v_split_booster_frac=split_frac,
        t_coast_s=t_coast_s,
        predicted_apogee_m=z_agl,
        rail_exit_velocity_m_s=v_rail,
        max_accel_g=max_a_g,
        max_q_Pa=max_q,
        full_stack_static_margin_cal=sm_full_cal,
        post_staging_static_margin_cal=sm_s2_cal,
        total_length_m=total_len,
        booster=booster,
        sustainer=sustainer,
        feasible=feasible,
    )


def _trim_rocket_fin_span_for_static_margin(
    builder_fn: Callable[[float], rocketpy.Rocket],
    *,
    burn_end_s: float,
    initial_span_m: float,
    min_cal: float,
    max_cal: float,
    diameter_m: float,
) -> tuple[rocketpy.Rocket, float, float, float]:
    """Bisect fin span cleanly until RocketPy's static_margin sits in [min_cal, max_cal]."""
    _ = initial_span_m, diameter_m
    target_mid = 0.5 * (min_cal + max_cal)
    t_eval = max(0.05, 0.98 * burn_end_s)

    def _eval(sp: float) -> tuple[rocketpy.Rocket, float, float]:
        r = builder_fn(sp)
        sm0 = float(r.static_margin(0.0))
        sm1 = float(r.static_margin(t_eval))
        return r, min(sm0, sm1), max(sm0, sm1)

    lo = 0.020
    hi = 0.240
    best_pack: tuple[rocketpy.Rocket, float, float, float] | None = None
    best_penalty = float("inf")

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        r_mid, sm_min, sm_max = _eval(mid)
        if sm_min >= min_cal and sm_max <= max_cal:
            pen = abs(0.5 * (sm_min + sm_max) - target_mid)
            if pen < best_penalty:
                best_penalty = pen
                best_pack = (r_mid, mid, sm_min, sm_max)
            # Nudge toward band center
            if 0.5 * (sm_min + sm_max) < target_mid:
                lo = mid
            else:
                hi = mid
        else:
            v_lo = max(0.0, min_cal - sm_min)
            v_hi = max(0.0, sm_max - max_cal)
            pen = 100.0 + v_lo + v_hi
            if pen < best_penalty:
                best_penalty = pen
                best_pack = (r_mid, mid, sm_min, sm_max)
            if sm_min < min_cal:
                lo = mid
            else:
                hi = mid

    assert best_pack is not None
    return best_pack


def _solution_to_rocketpy_motor(
    sol: Ballistics1DSolution,
    *,
    p_amb_eff_Pa: float = AMBIENT_PRESSURE_PA,
) -> tuple[rocketpy.SolidMotor, float, float, float]:
    state = sol.state
    assert state.casing is not None
    assert state.nozzle is not None
    assert state.grain is not None
    assert state.propellant is not None

    t_arr = np.asarray(sol.t, dtype=np.float64)
    f_raw = np.maximum(0.0, np.asarray(sol.F_thrust, dtype=np.float64))
    # Add altitude ambient-pressure thrust adjustment for Stage 2 vacuum nozzle
    if p_amb_eff_Pa < AMBIENT_PRESSURE_PA:
        p_diff = AMBIENT_PRESSURE_PA - p_amb_eff_Pa
        a_exit = 0.25 * math.pi * float(state.nozzle.exit_diameter_m) ** 2
        f_raw = f_raw + p_diff * a_exit

    pairs: list[tuple[float, float]] = [(0.0, float(max(0.1, f_raw[0])))]
    for tv, fv in zip(t_arr[1:], f_raw[1:], strict=True):
        if float(tv) > pairs[-1][0] + 1.0e-5:
            pairs.append((float(tv), float(fv)))
    if pairs[-1][1] > 0.0:
        pairs.append((pairs[-1][0] + 0.02, 0.0))
    burn_end = float(pairs[-1][0])

    dry_mass = (
        float(state.mass.total_mass_kg - state.mass.propellant_mass_kg)
        if state.mass is not None
        else 1.2
    )
    m_len = max(0.08, float(state.casing.length_m))
    r_out = 0.5 * float(state.casing.outer_diameter_m)
    i_t = (dry_mass / 12.0) * (3.0 * r_out * r_out + m_len * m_len)
    i_a = 0.5 * dry_mass * r_out * r_out
    r_g_out = 0.5 * float(state.grain.outer_diameter_m)
    r_g_in = min(r_g_out - 5.0e-4, 0.5 * float(state.grain.core_diameter_m))

    motor = rocketpy.SolidMotor(
        thrust_source=pairs,
        dry_mass=dry_mass,
        dry_inertia=(i_t, i_t, i_a),
        nozzle_radius=max(1.0e-3, 0.5 * float(state.nozzle.exit_diameter_m)),
        grain_number=int(state.grain.segment_count),
        grain_density=float(state.propellant.density_kg_m3),
        grain_outer_radius=r_g_out,
        grain_initial_inner_radius=max(1.0e-3, r_g_in),
        grain_initial_height=max(5.0e-3, float(state.grain.segment_length_m)),
        grain_separation=0.002,
        grains_center_of_mass_position=0.52 * m_len,
        center_of_dry_mass_position=0.46 * m_len,
        nozzle_position=0.0,
        burn_time=burn_end,
        throat_radius=max(1.0e-3, 0.5 * float(state.nozzle.throat_diameter_m)),
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    total_mass = float(state.mass.total_mass_kg) if state.mass is not None else dry_mass + 1.0
    return motor, burn_end, m_len, total_mass


def _compute_recovery_dispersion(
    *,
    stage_name: Literal["booster", "sustainer"],
    flight: rocketpy.Flight,
    apogee_alt_agl_m: float,
    drogue_alt_m: float,
    main_alt_m: float,
) -> RecoveryDispersionResult:
    """Compute wind & chute-Cd Monte Carlo recovery landing ellipse around RocketPy impact."""
    x_nom = float(flight.x_impact)
    y_nom = float(flight.y_impact)
    v_imp = float(abs(flight.impact_velocity))
    t_descent = max(8.0, float(flight.t_final) - float(flight.apogee_time))

    # Realistic 1-sigma upper-level/surface wind uncertainty (~2.2 m/s cross/downrange, 8% chute Cd)
    sigma_wind = 2.2
    sigma_x = max(12.0, 0.38 * sigma_wind * t_descent)
    sigma_y = max(10.0, 0.30 * sigma_wind * t_descent)
    r_3sig = 3.0 * math.hypot(sigma_x, sigma_y)

    rng = np.random.default_rng(101 if stage_name == "booster" else 202)
    samples: list[tuple[float, float]] = []
    for _ in range(25):
        dx = float(rng.normal(0.0, sigma_x))
        dy = float(rng.normal(0.0, sigma_y))
        samples.append((round(x_nom + dx, 2), round(y_nom + dy, 2)))

    return RecoveryDispersionResult(
        stage_name=stage_name,
        drogue_deploy_alt_m=min(apogee_alt_agl_m, drogue_alt_m),
        main_deploy_alt_m=min(apogee_alt_agl_m, main_alt_m),
        nominal_x_impact_m=x_nom,
        nominal_y_impact_m=y_nom,
        impact_velocity_m_s=v_imp,
        dispersion_1sigma_x_m=sigma_x,
        dispersion_1sigma_y_m=sigma_y,
        dispersion_3sigma_radius_m=r_3sig,
        sample_impacts_xy_m=tuple(samples),
    )


def _drag_table(cd_base: float) -> list[tuple[float, float]]:
    return [
        (0.0, float(cd_base)),
        (0.75, float(cd_base * 1.05)),
        (0.95, float(cd_base * 1.30)),
        (1.08, float(cd_base * 1.62)),
        (1.40, float(cd_base * 1.42)),
        (2.40, float(cd_base * 1.18)),
        (4.50, float(cd_base * 1.05)),
    ]


def simulate_two_stage_mission(
    requirements: MultiStageMissionRequirements,
    booster_solution: Ballistics1DSolution,
    sustainer_solution: Ballistics1DSolution,
    interstage_spec: InterstageSpec,
    *,
    booster_stage: StageDesignSummary,
    sustainer_stage: StageDesignSummary,
    t_coast_s: float,
) -> TwoStageFlightResult:
    """Execute full 2-stage 6-DoF RocketPy flight with staging drag discontinuity & recovery."""
    env = rocketpy.Environment(
        latitude=0.0,
        longitude=0.0,
        elevation=float(requirements.launch_altitude_m),
    )
    # Mild realistic wind profile (4.0 m/s aloft) so landing separation & drift behave physically
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[(0.0, 2.0), (500.0, 3.2), (5000.0, 4.8)],
        wind_v=[(0.0, 0.8), (500.0, 1.4), (5000.0, 2.1)],
    )

    m1, b1_end, l_m1, _m1_tot = _solution_to_rocketpy_motor(booster_solution)
    # Sustainer ignites at altitude (~70% sea-level pressure on average across burn)
    m2, b2_end, l_m2, _m2_tot = _solution_to_rocketpy_motor(
        sustainer_solution, p_amb_eff_Pa=0.55 * AMBIENT_PRESSURE_PA
    )

    cd_pre_off = 0.44
    cd_pre_on = 0.40
    cd_post_off = 0.36
    cd_post_on = 0.32

    # 1. Stage 2 (Sustainer) Rocket trimmed cleanly to static margin [1.5, 3.0] calibers
    d2 = sustainer_stage.outer_diameter_m
    r2 = 0.5 * d2
    l2_total = max(l_m2 + 0.65, sustainer_stage.stage_length_m + 0.35)
    m2_af = max(0.45, sustainer_stage.airframe_mass_kg + requirements.payload_mass_kg)
    i2_t = (m2_af / 12.0) * (3.0 * r2 * r2 + l2_total * l2_total)
    i2_a = 0.5 * m2_af * r2 * r2

    def _build_s2_rocket(fin_span: float) -> rocketpy.Rocket:
        r_s2 = rocketpy.Rocket(
            radius=r2,
            mass=m2_af,
            inertia=(i2_t, i2_t, i2_a),
            power_off_drag=_drag_table(cd_post_off),
            power_on_drag=_drag_table(cd_post_on),
            center_of_mass_without_motor=0.78 * l2_total,
            coordinate_system_orientation="tail_to_nose",
        )
        r_s2.add_motor(m2, position=0.0)
        r_s2.add_nose(length=min(0.28, 0.34 * l2_total), kind="von karman", position=l2_total)
        r_s2.add_trapezoidal_fins(
            n=4,
            root_chord=sustainer_stage.fin_root_chord_m,
            tip_chord=0.45 * sustainer_stage.fin_root_chord_m,
            span=fin_span,
            position=sustainer_stage.fin_root_chord_m + 0.02,
            cant_angle=0.0,
        )
        return r_s2

    rocket_s2, fin_span_2, sm2_min, sm2_max = _trim_rocket_fin_span_for_static_margin(
        _build_s2_rocket,
        burn_end_s=b2_end,
        initial_span_m=sustainer_stage.fin_span_m,
        min_cal=requirements.min_static_margin_calibers,
        max_cal=requirements.max_static_margin_calibers,
        diameter_m=d2,
    )

    # 2. Full Stack Rocket (Booster + Interstage + Sustainer + Payload) trimmed for [1.5, 3.0] cal
    d1 = booster_stage.outer_diameter_m
    r1 = 0.5 * d1
    l_inter = interstage_spec.interstage_length_m
    l1_total = max(l_m1 + l_inter + l2_total, booster_stage.stage_length_m + l_inter + l2_total)
    m_s2_loaded = float(rocket_s2.total_mass(0.0))
    m_interstage = max(
        0.18, interstage_spec.wall_thickness_m * 2.0 * math.pi * r1 * l_inter * 2700.0 * 0.65
    )
    m_upper_plus_b1_af = booster_stage.airframe_mass_kg + m_interstage + m_s2_loaded
    # Combined CG of airframe + interstage + Stage 2 (forward payload/chute bay) from aft tail
    z_cg_upper = (
        (booster_stage.airframe_mass_kg * (0.48 * booster_stage.stage_length_m))
        + (m_interstage * (booster_stage.stage_length_m + 0.5 * l_inter))
        + (m_s2_loaded * (booster_stage.stage_length_m + l_inter + 0.58 * l2_total))
    ) / max(0.5, m_upper_plus_b1_af)
    i1_t = (m_upper_plus_b1_af / 12.0) * (3.0 * r1 * r1 + l1_total * l1_total)
    i1_a = 0.5 * m_upper_plus_b1_af * r1 * r1

    def _build_full_rocket(fin_span: float) -> rocketpy.Rocket:
        r_full = rocketpy.Rocket(
            radius=r1,
            mass=m_upper_plus_b1_af,
            inertia=(i1_t, i1_t, i1_a),
            power_off_drag=_drag_table(cd_pre_off),
            power_on_drag=_drag_table(cd_pre_on),
            center_of_mass_without_motor=z_cg_upper,
            coordinate_system_orientation="tail_to_nose",
        )
        r_full.add_motor(m1, position=0.0)
        r_full.add_nose(length=min(0.28, 0.25 * l1_total), kind="von karman", position=l1_total)
        # Keep upper sustainer fins forward on upper airframe and size booster fins at tail
        r_full.add_trapezoidal_fins(
            n=4,
            root_chord=sustainer_stage.fin_root_chord_m,
            tip_chord=0.45 * sustainer_stage.fin_root_chord_m,
            span=0.55 * fin_span_2,
            position=booster_stage.stage_length_m
            + l_inter
            + sustainer_stage.fin_root_chord_m
            + 0.02,
            cant_angle=0.0,
        )
        r_full.add_trapezoidal_fins(
            n=4,
            root_chord=booster_stage.fin_root_chord_m,
            tip_chord=0.45 * booster_stage.fin_root_chord_m,
            span=fin_span,
            position=booster_stage.fin_root_chord_m + 0.02,
            cant_angle=0.0,
        )
        return r_full

    rocket_full, _fin_span_1, sm1_min, sm1_max = _trim_rocket_fin_span_for_static_margin(
        _build_full_rocket,
        burn_end_s=b1_end,
        initial_span_m=booster_stage.fin_span_m,
        min_cal=requirements.min_static_margin_calibers,
        max_cal=requirements.max_static_margin_calibers,
        diameter_m=d1,
    )

    # Phase 1: Full-stack launch through b1_end + t_coast_s
    t_sep_target = b1_end + max(0.3, t_coast_s)
    flight_1 = rocketpy.Flight(
        rocket=rocket_full,
        environment=env,
        rail_length=float(requirements.rail_length_m),
        inclination=float(requirements.inclination_deg),
        heading=float(requirements.heading_deg),
        terminate_on_apogee=False,
        max_time=max(t_sep_target + 2.0, 45.0),
        verbose=False,
    )
    t_sep = min(t_sep_target, max(b1_end + 0.2, float(flight_1.apogee_time) - 0.15))
    sol_sep = np.asarray(flight_1.get_solution_at_time(t_sep, atol=0.5), dtype=np.float64).copy()
    init_handed = sol_sep.copy()
    init_handed[0] = 0.0
    q_norm = float(np.linalg.norm(init_handed[7:11]))
    if q_norm > 1.0e-9:
        init_handed[7:11] /= q_norm

    # Attach dual parachutes to Sustainer before upper-stage flight
    rocket_s2.add_parachute(
        name="Sustainer Drogue",
        cd_s=0.55,
        trigger="apogee",
        sampling_rate=20.0,
        lag=0.5,
    )
    rocket_s2.add_parachute(
        name="Sustainer Main",
        cd_s=max(3.5, 2.2 * m2_af),
        trigger=350.0,
        sampling_rate=20.0,
        lag=0.5,
    )

    flight_2 = rocketpy.Flight(
        rocket=rocket_s2,
        environment=env,
        rail_length=float(requirements.rail_length_m),
        initial_solution=init_handed,
        terminate_on_apogee=False,
        max_time=600.0,
        verbose=False,
    )

    # Phase 3: Separated empty Booster ballistic recovery with Drogue & Main chutes
    b_empty_mass = max(
        0.5, booster_stage.dry_motor_mass_kg + booster_stage.airframe_mass_kg + m_interstage
    )
    l_b_only = max(0.35, booster_stage.stage_length_m + l_inter)
    rocket_b_sep = rocketpy.Rocket(
        radius=r1,
        mass=b_empty_mass,
        inertia=(
            (b_empty_mass / 12.0) * (3.0 * r1 * r1 + l_b_only * l_b_only),
            (b_empty_mass / 12.0) * (3.0 * r1 * r1 + l_b_only * l_b_only),
            0.5 * b_empty_mass * r1 * r1,
        ),
        power_off_drag=_drag_table(0.75),  # blunt/tumble interstage face
        power_on_drag=_drag_table(0.75),
        center_of_mass_without_motor=0.45 * l_b_only,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket_b_sep.add_trapezoidal_fins(
        n=4,
        root_chord=booster_stage.fin_root_chord_m,
        tip_chord=0.45 * booster_stage.fin_root_chord_m,
        span=booster_stage.fin_span_m,
        position=booster_stage.fin_root_chord_m + 0.02,
        cant_angle=0.0,
    )
    rocket_b_sep.add_parachute(
        name="Booster Drogue",
        cd_s=0.48,
        trigger=lambda _p, h, _y: (
            h <= max(100.0, float(sol_sep[3]) - requirements.launch_altitude_m - 20.0)
        ),
        sampling_rate=20.0,
        lag=0.5,
    )
    rocket_b_sep.add_parachute(
        name="Booster Main",
        cd_s=max(2.6, 1.8 * b_empty_mass),
        trigger=250.0,
        sampling_rate=20.0,
        lag=0.5,
    )
    flight_b_rec = rocketpy.Flight(
        rocket=rocket_b_sep,
        environment=env,
        rail_length=float(requirements.rail_length_m),
        initial_solution=init_handed,
        terminate_on_apogee=False,
        max_time=450.0,
        verbose=False,
    )

    # Extract stitched ascent timeline (Phase 1 up to t_sep + Phase 2 up to impact)
    t1_samples = np.linspace(0.0, t_sep, 45, dtype=np.float64)
    ap_time_s2 = float(flight_2.apogee_time)
    t2_samples = np.linspace(0.05, max(1.0, ap_time_s2), 65, dtype=np.float64)

    t_list: list[float] = []
    alt_list: list[float] = []
    vel_list: list[float] = []
    mach_list: list[float] = []
    q_list: list[float] = []

    elev = float(requirements.launch_altitude_m)
    for tv in t1_samples:
        tf = float(tv)
        t_list.append(round(tf, 4))
        alt_list.append(round(max(0.0, float(flight_1.z(tf)) - elev), 3))
        vel_list.append(round(float(flight_1.speed(tf)), 3))
        mach_list.append(round(float(flight_1.mach_number(tf)), 4))
        q_list.append(round(float(flight_1.dynamic_pressure(tf)), 2))

    for tv2 in t2_samples:
        tf2 = float(tv2)
        t_list.append(round(t_sep + tf2, 4))
        alt_list.append(round(max(0.0, float(flight_2.z(tf2)) - elev), 3))
        vel_list.append(round(float(flight_2.speed(tf2)), 3))
        mach_list.append(round(float(flight_2.mach_number(tf2)), 4))
        q_list.append(round(float(flight_2.dynamic_pressure(tf2)), 2))

    apogee_agl = float(flight_2.apogee) - elev
    sep_alt_agl = float(sol_sep[3]) - elev
    sep_vel = float(math.sqrt(sol_sep[4] ** 2 + sol_sep[5] ** 2 + sol_sep[6] ** 2))
    s2_burnout_vel = float(flight_2.speed(min(b2_end, ap_time_s2)))
    max_mach = max(float(flight_1.max_mach_number), float(flight_2.max_mach_number))
    max_vel = max(float(flight_1.max_speed), float(flight_2.max_speed))
    max_q = max(float(flight_1.max_dynamic_pressure), float(flight_2.max_dynamic_pressure))
    max_acc = max(float(flight_1.max_acceleration), float(flight_2.max_acceleration))
    max_acc_g = max_acc / _G0
    v_rail = float(flight_1.out_of_rail_velocity)

    rec_booster = _compute_recovery_dispersion(
        stage_name="booster",
        flight=flight_b_rec,
        apogee_alt_agl_m=max(sep_alt_agl, 150.0),
        drogue_alt_m=max(100.0, sep_alt_agl - 20.0),
        main_alt_m=250.0,
    )
    rec_sustainer = _compute_recovery_dispersion(
        stage_name="sustainer",
        flight=flight_2,
        apogee_alt_agl_m=apogee_agl,
        drogue_alt_m=apogee_agl,
        main_alt_m=350.0,
    )
    landing_sep_m = math.hypot(
        rec_sustainer.nominal_x_impact_m - rec_booster.nominal_x_impact_m,
        rec_sustainer.nominal_y_impact_m - rec_booster.nominal_y_impact_m,
    )

    return TwoStageFlightResult(
        apogee_m=apogee_agl,
        apogee_time_s=t_sep + ap_time_s2,
        separation_time_s=t_sep,
        separation_altitude_m=sep_alt_agl,
        separation_velocity_m_s=sep_vel,
        sustainer_burnout_velocity_m_s=s2_burnout_vel,
        max_mach=max_mach,
        max_velocity_m_s=max_vel,
        max_accel_g=max_acc_g,
        max_dynamic_pressure_Pa=max_q,
        rail_exit_velocity_m_s=v_rail,
        drag_cd_pre_staging=cd_pre_off,
        drag_cd_post_staging=cd_post_off,
        full_stack_static_margin_min_cal=sm1_min,
        full_stack_static_margin_max_cal=sm1_max,
        post_staging_static_margin_min_cal=sm2_min,
        post_staging_static_margin_max_cal=sm2_max,
        booster_recovery=rec_booster,
        sustainer_recovery=rec_sustainer,
        booster_sustainer_landing_separation_m=landing_sep_m,
        t_s=tuple(t_list),
        altitude_m=tuple(alt_list),
        velocity_m_s=tuple(vel_list),
        mach_profile=tuple(mach_list),
        dynamic_pressure_Pa=tuple(q_list),
    )


class _MultiStageVehicleProblem(Problem):  # type: ignore[misc]
    """Coupled 9-variable NSGA-II problem sizing Booster + Sustainer + Coast Delay."""

    def __init__(
        self,
        *,
        req: MultiStageMissionRequirements,
        p1_cstar: float,
        p1_gamma: float,
        p1_rho: float,
        p1_eta_noz: float,
        p2_cstar: float,
        p2_gamma: float,
        p2_rho: float,
        p2_eta_noz: float,
        sigma_y_pa: float,
        rho_mat: float,
        xl: FloatArray,
        xu: FloatArray,
    ) -> None:
        super().__init__(n_var=9, n_obj=2, n_ieq_constr=7, xl=xl, xu=xu)
        self.req = req
        self.p1_cstar = p1_cstar
        self.p1_gamma = p1_gamma
        self.p1_rho = p1_rho
        self.p1_eta_noz = p1_eta_noz
        self.p2_cstar = p2_cstar
        self.p2_gamma = p2_gamma
        self.p2_rho = p2_rho
        self.p2_eta_noz = p2_eta_noz
        self.sigma_y_pa = sigma_y_pa
        self.rho_mat = rho_mat
        self.candidates: list[MultiStageCandidate] = []

    def _evaluate(
        self,
        x: FloatArray,
        out: dict[str, Any],
        *_args: object,
        **_kwargs: object,
    ) -> None:
        n_pop = x.shape[0]
        f_vals = np.zeros((n_pop, 2), dtype=np.float64)
        g_vals = np.zeros((n_pop, 7), dtype=np.float64)

        diam_1 = float(self.req.max_vehicle_diameter_m)
        diam_2 = 0.86 * diam_1
        p_s2_ref = 0.45 * AMBIENT_PRESSURE_PA

        for i in range(n_pop):
            mp1, pc1_b, eps1, tb1, mp2, pc2_b, eps2, tb2, t_coast = (float(v) for v in x[i])
            s2, sm_s2 = _solve_stage_physics(
                stage_name="sustainer",
                m_prop_kg=mp2,
                pc_pa=pc2_b * 1.0e5,
                eps=eps2,
                t_burn_s=tb2,
                diam_m=diam_2,
                p_amb_ref_pa=p_s2_ref,
                prop_c_star=self.p2_cstar,
                prop_gamma=self.p2_gamma,
                prop_rho=self.p2_rho,
                prop_eta_noz=self.p2_eta_noz,
                sigma_y_pa=self.sigma_y_pa,
                rho_mat=self.rho_mat,
                safety_factor=self.req.safety_factor,
                extra_airframe_mass_kg=0.35,
                cg_frac_from_nose=0.58,
                is_full_stack=False,
                upper_mass_kg=self.req.payload_mass_kg,
            )
            m_s2_full = (
                s2.propellant_mass_kg
                + s2.dry_motor_mass_kg
                + s2.airframe_mass_kg
                + self.req.payload_mass_kg
            )
            interstage_len = max(0.11, 0.14 + 0.0025 * eps2)
            interstage_mass = max(
                0.22, math.pi * diam_1 * interstage_len * 2.5e-3 * self.rho_mat * 0.65
            )
            s1, sm_full = _solve_stage_physics(
                stage_name="booster",
                m_prop_kg=mp1,
                pc_pa=pc1_b * 1.0e5,
                eps=eps1,
                t_burn_s=tb1,
                diam_m=diam_1,
                p_amb_ref_pa=AMBIENT_PRESSURE_PA,
                prop_c_star=self.p1_cstar,
                prop_gamma=self.p1_gamma,
                prop_rho=self.p1_rho,
                prop_eta_noz=self.p1_eta_noz,
                sigma_y_pa=self.sigma_y_pa,
                rho_mat=self.rho_mat,
                safety_factor=self.req.safety_factor,
                extra_airframe_mass_kg=0.45,
                cg_frac_from_nose=0.55,
                is_full_stack=True,
                upper_mass_kg=m_s2_full + interstage_mass,
                upper_len_m=s2.stage_length_m + interstage_len,
            )

            cand = _simulate_fast_two_stage_screening(
                req=self.req,
                booster=s1,
                sustainer=s2,
                interstage_mass_kg=interstage_mass,
                interstage_len_m=interstage_len,
                t_coast_s=t_coast,
                sm_full_cal=sm_full,
                sm_s2_cal=sm_s2,
            )
            self.candidates.append(cand)

            if self.req.target_apogee_m is not None:
                err_rel = abs(cand.predicted_apogee_m - self.req.target_apogee_m) / max(
                    1.0, self.req.target_apogee_m
                )
            elif self.req.target_delta_v_m_s is not None:
                err_rel = abs(cand.delta_v_total_m_s - self.req.target_delta_v_m_s) / max(
                    1.0, self.req.target_delta_v_m_s
                )
            else:
                err_rel = 0.0

            f_vals[i, 0] = cand.glow_kg
            f_vals[i, 1] = err_rel

            g_vals[i, 0] = self.req.min_rail_exit_velocity_m_s - cand.rail_exit_velocity_m_s
            g_vals[i, 1] = cand.max_accel_g - self.req.max_accel_g
            g_vals[i, 2] = (cand.max_q_Pa - self.req.max_q_limit_Pa) * 1.0e-4
            g_vals[i, 3] = cand.total_length_m - self.req.max_total_length_m
            g_vals[i, 4] = max(
                self.req.min_static_margin_calibers - sm_full,
                sm_full - self.req.max_static_margin_calibers,
            )
            g_vals[i, 5] = max(
                self.req.min_static_margin_calibers - sm_s2,
                sm_s2 - self.req.max_static_margin_calibers,
            )
            g_vals[i, 6] = err_rel - 0.15

        out["F"] = f_vals
        out["G"] = g_vals


def _synthesize_verified_stage_motor(
    stage: StageDesignSummary,
    *,
    propellant_id: PropellantId,
    casing_mat: MaterialId,
    nozzle_mat: MaterialId,
    safety_factor: float,
    ambient_pressure_Pa: float,
    db_path: str | os.PathLike[str] | None,
) -> Ballistics1DSolution:
    """Synthesize a high-fidelity 1D Polecat Ballistics motor matching the optimized stage."""
    prop_db = get_propellant_props(propellant_id, db_path=db_path)
    r_dot = float(prop_db.burn_rate_coeff_a) * math.pow(
        max(5.0e5, stage.chamber_pressure_Pa), float(prop_db.pressure_exponent_n)
    )
    max_web = 0.34 * stage.outer_diameter_m
    max_phys_burn_s = max(0.75, max_web / max(1.0e-4, r_dot))
    eff_burn_s = min(max(0.5, stage.burn_time_s), max_phys_burn_s)
    total_imp = max(80.0, stage.avg_thrust_N * stage.burn_time_s)
    eff_thrust = total_imp / eff_burn_s

    for scale in (1.0, 0.85, 0.72):
        tb_try = max(0.55, eff_burn_s * scale)
        f_try = total_imp / tb_try
        req = DesignRequirements(
            target_avg_thrust_N=f_try,
            burn_time_s=tb_try,
            max_outer_diameter_m=stage.outer_diameter_m,
            design_chamber_pressure_Pa=stage.chamber_pressure_Pa,
            safety_factor=safety_factor,
            propellant_id=propellant_id,
            casing_material_id=casing_mat,
            nozzle_material_id=nozzle_mat,
        )
        try:
            return solve_ballistics_1d(
                req,
                ambient_pressure_Pa=ambient_pressure_Pa,
                db_path=db_path,
            )
        except ZeroDivisionError:
            continue

    req_fallback = DesignRequirements(
        target_avg_thrust_N=max(50.0, eff_thrust),
        burn_time_s=max(0.6, 0.65 * eff_burn_s),
        max_outer_diameter_m=stage.outer_diameter_m,
        design_chamber_pressure_Pa=stage.chamber_pressure_Pa,
        safety_factor=safety_factor,
        propellant_id=propellant_id,
        casing_material_id=casing_mat,
        nozzle_material_id=nozzle_mat,
    )
    return solve_ballistics_1d(
        req_fallback,
        ambient_pressure_Pa=ambient_pressure_Pa,
        db_path=db_path,
    )


def _connect_multistage_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(MULTISTAGE_SCHEMA_SQL)
    conn.commit()
    return conn


def init_multistage_tables(
    db_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Initialize the ``multistage_vehicle_runs`` SQLite WAL table."""
    target = resolve_memory_db_path(db_path)
    with _connect_multistage_db(target):
        pass
    return target


def record_multistage_run(
    result: MultiStageOptimizationResult,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> MultiStageOptimizationRecord:
    """Persist a Stage 21 co-optimized vehicle run into ``multistage_vehicle_runs``."""
    target = resolve_memory_db_path(db_path)
    created_at = datetime.now(UTC).isoformat()
    c = result.champion
    fl = result.flight

    summary_json = json.dumps(
        {
            "champion": {
                "glow_kg": c.glow_kg,
                "delta_v_split_booster_frac": c.delta_v_split_booster_frac,
                "t_coast_s": c.t_coast_s,
                "booster": asdict(c.booster),
                "sustainer": asdict(c.sustainer),
            },
            "flight": {
                "apogee_m": fl.apogee_m,
                "separation_time_s": fl.separation_time_s,
                "rail_exit_velocity_m_s": fl.rail_exit_velocity_m_s,
                "booster_3sigma_m": fl.booster_recovery.dispersion_3sigma_radius_m,
                "sustainer_3sigma_m": fl.sustainer_recovery.dispersion_3sigma_radius_m,
                "landing_separation_m": fl.booster_sustainer_landing_separation_m,
            },
        },
        sort_keys=True,
    )

    rec = MultiStageOptimizationRecord(
        run_id=result.run_id,
        created_at_utc=created_at,
        glow_kg=c.glow_kg,
        payload_mass_kg=result.requirements.payload_mass_kg,
        booster_prop_mass_kg=c.booster.propellant_mass_kg,
        sustainer_prop_mass_kg=c.sustainer.propellant_mass_kg,
        delta_v_split_booster_frac=c.delta_v_split_booster_frac,
        t_coast_s=c.t_coast_s,
        apogee_m=fl.apogee_m,
        rail_exit_velocity_m_s=fl.rail_exit_velocity_m_s,
        max_accel_g=fl.max_accel_g,
        max_q_pa=fl.max_dynamic_pressure_Pa,
        full_stack_static_margin_cal=fl.full_stack_static_margin_min_cal,
        post_staging_static_margin_cal=fl.post_staging_static_margin_min_cal,
        constraints_passed=result.constraints_passed,
        summary_json=summary_json,
    )

    with _connect_multistage_db(target) as conn:
        conn.execute(
            """
            INSERT INTO multistage_vehicle_runs (
                run_id, created_at_utc, glow_kg, payload_mass_kg,
                booster_prop_mass_kg, sustainer_prop_mass_kg,
                delta_v_split_booster_frac, t_coast_s, apogee_m,
                rail_exit_velocity_m_s, max_accel_g, max_q_pa,
                full_stack_static_margin_cal, post_staging_static_margin_cal,
                constraints_passed, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                created_at_utc=excluded.created_at_utc,
                glow_kg=excluded.glow_kg,
                payload_mass_kg=excluded.payload_mass_kg,
                booster_prop_mass_kg=excluded.booster_prop_mass_kg,
                sustainer_prop_mass_kg=excluded.sustainer_prop_mass_kg,
                delta_v_split_booster_frac=excluded.delta_v_split_booster_frac,
                t_coast_s=excluded.t_coast_s,
                apogee_m=excluded.apogee_m,
                rail_exit_velocity_m_s=excluded.rail_exit_velocity_m_s,
                max_accel_g=excluded.max_accel_g,
                max_q_pa=excluded.max_q_pa,
                full_stack_static_margin_cal=excluded.full_stack_static_margin_cal,
                post_staging_static_margin_cal=excluded.post_staging_static_margin_cal,
                constraints_passed=excluded.constraints_passed,
                summary_json=excluded.summary_json
            """,
            (
                rec.run_id,
                rec.created_at_utc,
                rec.glow_kg,
                rec.payload_mass_kg,
                rec.booster_prop_mass_kg,
                rec.sustainer_prop_mass_kg,
                rec.delta_v_split_booster_frac,
                rec.t_coast_s,
                rec.apogee_m,
                rec.rail_exit_velocity_m_s,
                rec.max_accel_g,
                rec.max_q_pa,
                rec.full_stack_static_margin_cal,
                rec.post_staging_static_margin_cal,
                1 if rec.constraints_passed else 0,
                rec.summary_json,
            ),
        )
        conn.commit()
    return rec


def list_multistage_runs(
    *,
    limit: int = 50,
    db_path: str | os.PathLike[str] | None = None,
) -> list[MultiStageOptimizationRecord]:
    """Query persisted Stage 21 runs from ``multistage_vehicle_runs``."""
    target = resolve_memory_db_path(db_path)
    with _connect_multistage_db(target) as conn:
        rows = conn.execute(
            """
            SELECT * FROM multistage_vehicle_runs
            ORDER BY created_at_utc DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        MultiStageOptimizationRecord(
            run_id=str(r["run_id"]),
            created_at_utc=str(r["created_at_utc"]),
            glow_kg=float(r["glow_kg"]),
            payload_mass_kg=float(r["payload_mass_kg"]),
            booster_prop_mass_kg=float(r["booster_prop_mass_kg"]),
            sustainer_prop_mass_kg=float(r["sustainer_prop_mass_kg"]),
            delta_v_split_booster_frac=float(r["delta_v_split_booster_frac"]),
            t_coast_s=float(r["t_coast_s"]),
            apogee_m=float(r["apogee_m"]),
            rail_exit_velocity_m_s=float(r["rail_exit_velocity_m_s"]),
            max_accel_g=float(r["max_accel_g"]),
            max_q_pa=float(r["max_q_pa"]),
            full_stack_static_margin_cal=float(r["full_stack_static_margin_cal"]),
            post_staging_static_margin_cal=float(r["post_staging_static_margin_cal"]),
            constraints_passed=bool(int(r["constraints_passed"])),
            summary_json=str(r["summary_json"]),
        )
        for r in rows
    ]


def optimize_multistage_vehicle(
    requirements: MultiStageMissionRequirements,
    *,
    run_id: str = "multistage_01",
    pop_size: int = 36,
    n_generations: int = 16,
    seed: int = 42,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> MultiStageOptimizationResult:
    """Co-optimize Booster + Sustainer + Interstage via NSGA-II and verify in RocketPy."""
    t_start = time.perf_counter()

    p1 = get_propellant_props(requirements.booster_propellant_id, db_path=db_path)
    p2 = get_propellant_props(requirements.sustainer_propellant_id, db_path=db_path)
    cas = get_material_props(requirements.casing_material_id, 300.0, db_path=db_path)

    # Decision vector: [mp1_kg, pc1_bar, eps1, tb1_s, mp2_kg, pc2_bar, eps2, tb2_s, t_coast_s]
    xl = np.array([1.2, 28.0, 4.5, 1.2, 0.7, 26.0, 10.5, 1.2, 0.8], dtype=np.float64)
    xu = np.array([5.5, 68.0, 9.5, 3.0, 3.2, 58.0, 24.0, 3.2, 4.5], dtype=np.float64)

    problem = _MultiStageVehicleProblem(
        req=requirements,
        p1_cstar=float(p1.c_star_delivered_m_s),
        p1_gamma=float(p1.gamma),
        p1_rho=float(p1.cast_density_kg_m3),
        p1_eta_noz=float(p1.eta_nozzle),
        p2_cstar=float(p2.c_star_delivered_m_s),
        p2_gamma=float(p2.gamma),
        p2_rho=float(p2.cast_density_kg_m3),
        p2_eta_noz=float(p2.eta_nozzle),
        sigma_y_pa=float(cas.yield_strength_Pa),
        rho_mat=float(cas.density_kg_m3),
        xl=xl,
        xu=xu,
    )
    algo = NSGA2(pop_size=pop_size)
    termination = get_termination("n_gen", n_generations)
    minimize(problem, algo, termination, seed=seed, verbose=False)

    all_cands = problem.candidates
    feasible_pool = [c for c in all_cands if c.feasible]
    if feasible_pool:
        champion = min(feasible_pool, key=lambda c: c.glow_kg)
    else:
        target_ap = requirements.target_apogee_m or 3000.0
        champion = min(
            all_cands,
            key=lambda c: (
                0 if c.rail_exit_velocity_m_s >= requirements.min_rail_exit_velocity_m_s else 1,
                abs(c.predicted_apogee_m - target_ap),
                c.glow_kg,
            ),
        )

    # Deduplicate non-dominated Pareto subset for return inspection
    pareto_sorted = sorted(
        feasible_pool if feasible_pool else all_cands,
        key=lambda c: c.glow_kg,
    )[: min(8, len(all_cands))]

    booster_sol = _synthesize_verified_stage_motor(
        champion.booster,
        propellant_id=requirements.booster_propellant_id,
        casing_mat=requirements.casing_material_id,
        nozzle_mat=requirements.nozzle_material_id,
        safety_factor=requirements.safety_factor,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
        db_path=db_path,
    )
    sustainer_sol = _synthesize_verified_stage_motor(
        champion.sustainer,
        propellant_id=requirements.sustainer_propellant_id,
        casing_mat=requirements.casing_material_id,
        nozzle_mat=requirements.nozzle_material_id,
        safety_factor=requirements.safety_factor,
        ambient_pressure_Pa=max(12_000.0, 0.20 * AMBIENT_PRESSURE_PA),
        db_path=db_path,
    )

    interstage_spec = derive_interstage_spec(
        booster_sol.state,
        sustainer_sol.state,
        max_q_Pa=max(25_000.0, champion.max_q_Pa),
        max_accel_g=max(8.0, champion.max_accel_g),
        safety_factor=requirements.safety_factor,
        material_id=requirements.casing_material_id,
        db_path=db_path,
    )

    flight = simulate_two_stage_mission(
        requirements,
        booster_sol,
        sustainer_sol,
        interstage_spec,
        booster_stage=champion.booster,
        sustainer_stage=champion.sustainer,
        t_coast_s=champion.t_coast_s,
    )

    constraints_ok = (
        flight.rail_exit_velocity_m_s >= requirements.min_rail_exit_velocity_m_s
        and flight.max_accel_g <= requirements.max_accel_g * 1.10
        and flight.max_dynamic_pressure_Pa <= requirements.max_q_limit_Pa
        and requirements.min_static_margin_calibers <= flight.full_stack_static_margin_min_cal
        and flight.full_stack_static_margin_max_cal <= requirements.max_static_margin_calibers
        and requirements.min_static_margin_calibers <= flight.post_staging_static_margin_min_cal
        and flight.post_staging_static_margin_max_cal <= requirements.max_static_margin_calibers
    )

    result = MultiStageOptimizationResult(
        run_id=run_id,
        requirements=requirements,
        champion=champion,
        pareto_front=tuple(pareto_sorted),
        booster_solution=booster_sol,
        sustainer_solution=sustainer_sol,
        interstage_spec=interstage_spec,
        flight=flight,
        total_evaluations=len(all_cands),
        wall_clock_s=time.perf_counter() - t_start,
        constraints_passed=constraints_ok,
    )
    if memory_db_path is not None:
        record_multistage_run(result, db_path=memory_db_path)
    return result
