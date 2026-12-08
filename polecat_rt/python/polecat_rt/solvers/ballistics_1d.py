"""1D internal ballistics, nozzle sizing, BATES grain ODE, and preliminary casing solver.

Implements a deterministic 1D solid-rocket motor design pipeline in strict SI units:

1. **Nozzle sizing** (:func:`solve_expansion_ratio`, :func:`size_nozzle`):
   Solves the isentropic area ratio ``A_e / A_t`` for optimal expansion
   (``P_e = P_a``) via :func:`scipy.optimize.brentq`, then computes the delivered
   thrust coefficient ``C_f``, throat/exit geometry (``A_t``, ``r_t``, ``r_e``),
   specific impulse ``I_sp``, and nominal mass flow rate ``mdot``.
2. **Multi-segment BATES grain sizing & time-marching ODE**
   (:func:`size_bates_grain`, :func:`simulate_bates_ode`):
   Sizes an outer-inhibited hollow-cylinder BATES grain stack constrained inside
   ``max_outer_diameter_m`` after deducting the structural casing wall and
   thermal liner thickness, then integrates ``dr/dt = a * P_c(t)^n`` with
   ``P_c(t) = (rho_p * A_b(t) * a * c_star_actual / A_t)**(1 / (1 - n))`` over
   ``burn_time_s`` using :func:`scipy.integrate.solve_ivp` (``RK45``).
3. **Preliminary structural wall sizing** (:func:`size_casing_wall`):
   Computes minimum cylindrical casing wall thickness from ``max_Pc_Pa``,
   ``safety_factor``, and temperature-derated yield strength ``sigma_y(T)`` from
   :mod:`polecat_rt.database` via Barlow's formula
   ``t_barlow = (P_max * r_inner * FoS) / sigma_y(T)`` plus a standard O-ring
   groove depth allowance.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.optimize import brentq

from polecat_rt.config import (
    BallisticsResult,
    CasingGeometry,
    DesignRequirements,
    EngineState,
    GrainGeometry,
    MaterialId,
    NozzleGeometry,
    PropellantState,
    StructuralResult,
)
from polecat_rt.database import (
    get_material_props,
    get_propellant_props,
)
from polecat_rt.solvers.fasteners_threads import solve_closure_mechanics

if TYPE_CHECKING:
    from polecat_rt.reasoning.empirical_law_learner import EmpiricalLawBundle

__all__ = [
    "AMBIENT_PRESSURE_PA",
    "DEFAULT_CASING_WALL_TEMP_K",
    "DEFAULT_CONVERGENCE_HALF_ANGLE_RAD",
    "DEFAULT_DIVERGENCE_HALF_ANGLE_RAD",
    "DEFAULT_ORING_GROOVE_ALLOWANCE_M",
    "DEFAULT_THERMAL_LINER_THICKNESS_M",
    "STANDARD_GRAVITY_M_S2",
    "Ballistics1DSolution",
    "BallisticsOdeResult",
    "CasingSizingResult",
    "NozzleSizingResult",
    "bates_burning_area_m2",
    "bates_propellant_volume_m3",
    "plot_ballistics_preview",
    "simulate_bates_ode",
    "size_bates_grain",
    "size_casing_wall",
    "size_nozzle",
    "solve_ballistics_1d",
    "solve_expansion_ratio",
]

# --------------------------------------------------------------------------- #
# Physical & engineering constants (strict SI)
# --------------------------------------------------------------------------- #
STANDARD_GRAVITY_M_S2: Final[float] = 9.80665
AMBIENT_PRESSURE_PA: Final[float] = 101_325.0
DEFAULT_THERMAL_LINER_THICKNESS_M: Final[float] = 1.5e-3  # 1.5 mm EPDM/phenolic liner
DEFAULT_ORING_GROOVE_ALLOWANCE_M: Final[float] = 1.5e-3  # AS568 radial O-ring groove allowance
DEFAULT_CASING_WALL_TEMP_K: Final[float] = 350.0  # Elevated operating wall temperature [K]
DEFAULT_CONVERGENCE_HALF_ANGLE_RAD: Final[float] = math.radians(45.0)
DEFAULT_DIVERGENCE_HALF_ANGLE_RAD: Final[float] = math.radians(15.0)
DEFAULT_THROAT_FILLET_FACTOR: Final[float] = 1.5

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- #
# 1. Nozzle sizing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class NozzleSizingResult:
    """Isentropic nozzle sizing outputs (coherent SI units)."""

    expansion_ratio: float
    C_f_ideal: float
    C_f: float
    A_t: float
    A_e: float
    r_t: float
    r_e: float
    mdot: float
    c_star_actual_m_s: float
    effective_exhaust_velocity_m_s: float
    specific_impulse_s: float
    exit_pressure_Pa: float
    ambient_pressure_Pa: float

    @property
    def throat_diameter_m(self) -> float:
        return 2.0 * self.r_t

    @property
    def exit_diameter_m(self) -> float:
        return 2.0 * self.r_e

    def to_nozzle_geometry(
        self,
        *,
        convergence_half_angle_rad: float = DEFAULT_CONVERGENCE_HALF_ANGLE_RAD,
        divergence_half_angle_rad: float = DEFAULT_DIVERGENCE_HALF_ANGLE_RAD,
        throat_fillet_factor: float = DEFAULT_THROAT_FILLET_FACTOR,
    ) -> NozzleGeometry:
        """Build an immutable :class:`~polecat_rt.config.NozzleGeometry`."""
        return NozzleGeometry(
            throat_diameter_m=self.throat_diameter_m,
            exit_diameter_m=self.exit_diameter_m,
            convergence_half_angle_rad=convergence_half_angle_rad,
            divergence_half_angle_rad=divergence_half_angle_rad,
            throat_fillet_factor=throat_fillet_factor,
        )


def _isentropic_throat_to_exit_area_ratio(pressure_ratio_Pe_Pc: float, gamma: float) -> float:
    """Return ``A_t / A_e`` from the isentropic Saint-Venant/Wantzel relation."""
    term1 = math.pow(0.5 * (gamma + 1.0), 1.0 / (gamma - 1.0))
    term2 = math.pow(pressure_ratio_Pe_Pc, 1.0 / gamma)
    term3 = math.sqrt(
        ((gamma + 1.0) / (gamma - 1.0))
        * (1.0 - math.pow(pressure_ratio_Pe_Pc, (gamma - 1.0) / gamma))
    )
    return term1 * term2 * term3


def solve_expansion_ratio(
    design_chamber_pressure_Pa: float,
    gamma: float,
    ambient_pressure_Pa: float = AMBIENT_PRESSURE_PA,
) -> float:
    """Solve supersonic expansion ratio ``A_e / A_t`` for ``P_e = P_a`` via ``brentq``.

    Solves the root problem ``f(eps) = 1 / eps - (A_t / A_e)_isentropic(P_a / P_c, gamma) = 0``
    on ``eps in [1.0, 1e4]`` using :func:`scipy.optimize.brentq`.
    """
    if gamma <= 1.0 or gamma > 5.0 / 3.0:
        raise ValueError(f"gamma must lie in (1, 5/3], got {gamma}")
    if ambient_pressure_Pa <= 0.0:
        raise ValueError(f"ambient_pressure_Pa must be positive, got {ambient_pressure_Pa}")

    critical_pressure_ratio = math.pow(2.0 / (gamma + 1.0), gamma / (gamma - 1.0))
    pressure_ratio = ambient_pressure_Pa / design_chamber_pressure_Pa
    if pressure_ratio >= critical_pressure_ratio:
        raise ValueError(
            f"design_chamber_pressure_Pa={design_chamber_pressure_Pa:.6g} Pa is below the "
            f"choked supersonic threshold for ambient_pressure_Pa={ambient_pressure_Pa:.6g} Pa"
        )

    target_inv_eps = _isentropic_throat_to_exit_area_ratio(pressure_ratio, gamma)

    def residual(eps: float) -> float:
        return (1.0 / eps) - target_inv_eps

    root = float(brentq(residual, 1.0, 1.0e4, xtol=1.0e-12, rtol=1.0e-12))
    return root


def size_nozzle(
    *,
    design_chamber_pressure_Pa: float,
    target_avg_thrust_N: float,
    gamma: float,
    c_star_ideal_m_s: float,
    eta_c_star: float,
    eta_nozzle: float,
    ambient_pressure_Pa: float = AMBIENT_PRESSURE_PA,
) -> NozzleSizingResult:
    """Size a converging-diverging nozzle for optimal sea-level expansion (``P_e = P_a``)."""
    if target_avg_thrust_N <= 0.0:
        raise ValueError(f"target_avg_thrust_N must be positive, got {target_avg_thrust_N}")
    if c_star_ideal_m_s <= 0.0:
        raise ValueError(f"c_star_ideal_m_s must be positive, got {c_star_ideal_m_s}")
    if not (0.0 < eta_c_star <= 1.0):
        raise ValueError(f"eta_c_star must lie in (0, 1], got {eta_c_star}")
    if not (0.0 < eta_nozzle <= 1.0):
        raise ValueError(f"eta_nozzle must lie in (0, 1], got {eta_nozzle}")

    expansion_ratio = solve_expansion_ratio(
        design_chamber_pressure_Pa=design_chamber_pressure_Pa,
        gamma=gamma,
        ambient_pressure_Pa=ambient_pressure_Pa,
    )
    exit_pressure_Pa = ambient_pressure_Pa
    pressure_ratio = exit_pressure_Pa / design_chamber_pressure_Pa

    momentum_term = math.sqrt(
        (2.0 * gamma * gamma / (gamma - 1.0))
        * math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (gamma - 1.0))
        * (1.0 - math.pow(pressure_ratio, (gamma - 1.0) / gamma))
    )
    pressure_term = ((exit_pressure_Pa - ambient_pressure_Pa) / design_chamber_pressure_Pa) * (
        expansion_ratio
    )
    c_f_ideal = momentum_term + pressure_term
    c_f = eta_nozzle * c_f_ideal

    a_t = target_avg_thrust_N / (c_f * design_chamber_pressure_Pa)
    a_e = expansion_ratio * a_t
    r_t = math.sqrt(a_t / math.pi)
    r_e = math.sqrt(a_e / math.pi)

    c_star_actual = eta_c_star * c_star_ideal_m_s
    mdot = (design_chamber_pressure_Pa * a_t) / c_star_actual
    v_e = c_star_actual * c_f
    isp = v_e / STANDARD_GRAVITY_M_S2

    return NozzleSizingResult(
        expansion_ratio=expansion_ratio,
        C_f_ideal=c_f_ideal,
        C_f=c_f,
        A_t=a_t,
        A_e=a_e,
        r_t=r_t,
        r_e=r_e,
        mdot=mdot,
        c_star_actual_m_s=c_star_actual,
        effective_exhaust_velocity_m_s=v_e,
        specific_impulse_s=isp,
        exit_pressure_Pa=exit_pressure_Pa,
        ambient_pressure_Pa=ambient_pressure_Pa,
    )


# --------------------------------------------------------------------------- #
# 2. Multi-segment BATES grain geometry & time-marching ODE
# --------------------------------------------------------------------------- #
def bates_burning_area_m2(
    core_radius_m: float,
    *,
    outer_radius_m: float,
    initial_core_radius_m: float,
    initial_segment_length_m: float,
    segment_count: int,
    outer_surface_inhibited: bool = True,
) -> float:
    """Instantaneous burning surface area ``A_b(r)`` [m^2] of a BATES grain stack.

    Each cylindrical segment burns radially outward from ``r = initial_core_radius_m``
    to ``outer_radius_m`` while both flat annular end faces regress axially by
    ``w = r - initial_core_radius_m`` each (so ``L_seg(r) = L_seg,0 - 2*w``).
    """
    if not outer_surface_inhibited:
        raise NotImplementedError("Only outer-surface-inhibited BATES grains are supported")

    web_burned = max(0.0, core_radius_m - initial_core_radius_m)
    max_web = outer_radius_m - initial_core_radius_m
    seg_length = initial_segment_length_m - 2.0 * web_burned
    if web_burned >= max_web or seg_length <= 0.0:
        return 0.0

    r = min(max(core_radius_m, initial_core_radius_m), outer_radius_m)
    core_area = 2.0 * math.pi * r * seg_length
    ends_area = 2.0 * math.pi * (outer_radius_m * outer_radius_m - r * r)
    return float(segment_count) * (core_area + ends_area)


def bates_propellant_volume_m3(
    core_radius_m: float,
    *,
    outer_radius_m: float,
    initial_core_radius_m: float,
    initial_segment_length_m: float,
    segment_count: int,
) -> float:
    """Remaining propellant volume [m^3] at instantaneous core radius ``core_radius_m``."""
    web_burned = max(0.0, core_radius_m - initial_core_radius_m)
    max_web = outer_radius_m - initial_core_radius_m
    seg_length = initial_segment_length_m - 2.0 * web_burned
    if web_burned >= max_web or seg_length <= 0.0:
        return 0.0
    r = min(max(core_radius_m, initial_core_radius_m), outer_radius_m)
    return float(segment_count) * math.pi * (outer_radius_m * outer_radius_m - r * r) * seg_length


def _instantaneous_chamber_pressure_Pa(
    burning_area_m2: float,
    *,
    rho_p_kg_m3: float,
    burn_rate_coeff_a: float,
    pressure_exponent_n: float,
    c_star_actual_m_s: float,
    throat_area_m2: float,
) -> float:
    """Quasi-steady equilibrium chamber pressure [Pa].

    ``P_c(t) = (rho_p * A_b(t) * a * c_star_actual / A_t) ** (1 / (1 - n))``.
    """
    if burning_area_m2 <= 0.0:
        return 0.0
    base = rho_p_kg_m3 * burning_area_m2 * burn_rate_coeff_a * c_star_actual_m_s / throat_area_m2
    return math.pow(base, 1.0 / (1.0 - pressure_exponent_n))


def size_bates_grain(
    *,
    max_outer_diameter_m: float,
    casing_wall_thickness_m: float,
    thermal_liner_thickness_m: float = DEFAULT_THERMAL_LINER_THICKNESS_M,
    burn_time_s: float,
    design_chamber_pressure_Pa: float,
    throat_area_m2: float,
    rho_p_kg_m3: float,
    burn_rate_coeff_a: float,
    pressure_exponent_n: float,
    c_star_actual_m_s: float,
) -> GrainGeometry:
    """Size a multi-segment hollow-cylinder BATES grain inside ``max_outer_diameter_m``.

    The grain outer radius is ``r_o = max_outer_diameter_m / 2 - casing_wall - liner``.
    The propellant volume is matched to the design mass flow rate over ``burn_time_s``
    (``V_p = mdot_design * burn_time_s / rho_p``), the segment count is chosen near
    the BATES neutral aspect ratio ``L_seg / (2*r_o) ~ (3*r_o + r_i0) / (2*r_o)``,
    and the web thickness ``w_b = r_o - r_i0`` is calibrated via ``brentq`` so that
    radial burnout ``r(t) = r_o`` coincides with ``t = burn_time_s``.
    """
    r_o = 0.5 * max_outer_diameter_m - casing_wall_thickness_m - thermal_liner_thickness_m
    if r_o <= 0.0:
        raise ValueError(
            f"Non-positive grain outer radius ({r_o:.6g} m): max_outer_diameter_m="
            f"{max_outer_diameter_m:.6g} m cannot accommodate casing wall "
            f"({casing_wall_thickness_m:.6g} m) + liner ({thermal_liner_thickness_m:.6g} m)"
        )

    r_dot_design = burn_rate_coeff_a * math.pow(design_chamber_pressure_Pa, pressure_exponent_n)
    w_nominal = r_dot_design * burn_time_s
    min_core_radius_m = max(1.0e-3, 0.05 * r_o)
    if w_nominal >= r_o - min_core_radius_m:
        min_od = 2.0 * (
            w_nominal + min_core_radius_m + casing_wall_thickness_m + thermal_liner_thickness_m
        )
        raise ValueError(
            f"Required propellant web ({w_nominal * 1e3:.2f} mm) for burn_time_s={burn_time_s} s "
            f"exceeds available grain radius ({r_o * 1e3:.2f} mm); increase max_outer_diameter_m "
            f"to at least {min_od:.4f} m or reduce burn_time_s / design_chamber_pressure_Pa."
        )

    mdot_design = (design_chamber_pressure_Pa * throat_area_m2) / c_star_actual_m_s
    target_volume_m3 = (mdot_design * burn_time_s) / rho_p_kg_m3

    r_i_nom = r_o - w_nominal
    total_len_nom = target_volume_m3 / (math.pi * (r_o * r_o - r_i_nom * r_i_nom))
    neutral_seg_len = 3.0 * r_o + r_i_nom
    n_ideal = max(1, round(total_len_nom / neutral_seg_len))
    # Require L_seg,0 >= 2.15 * w_b so axial burning never extinguishes before radial burnout.
    n_max = max(1, int(total_len_nom // (2.15 * w_nominal)))
    segment_count = max(1, min(n_ideal, n_max))

    def burnout_time_s(web_m: float) -> float:
        r_i0 = r_o - web_m
        seg_len0 = target_volume_m3 / (float(segment_count) * math.pi * (r_o * r_o - r_i0 * r_i0))

        def inv_burn_rate(r: float) -> float:
            ab = bates_burning_area_m2(
                r,
                outer_radius_m=r_o,
                initial_core_radius_m=r_i0,
                initial_segment_length_m=seg_len0,
                segment_count=segment_count,
            )
            pc = _instantaneous_chamber_pressure_Pa(
                ab,
                rho_p_kg_m3=rho_p_kg_m3,
                burn_rate_coeff_a=burn_rate_coeff_a,
                pressure_exponent_n=pressure_exponent_n,
                c_star_actual_m_s=c_star_actual_m_s,
                throat_area_m2=throat_area_m2,
            )
            return 1.0 / (burn_rate_coeff_a * math.pow(pc, pressure_exponent_n))

        val, _ = quad(inv_burn_rate, r_i0, r_o, epsabs=1.0e-10, epsrel=1.0e-10, limit=100)
        return float(val)

    w_lo = max(1.0e-5, 0.85 * w_nominal)
    w_hi = min(r_o - min_core_radius_m, 1.15 * w_nominal)
    f_lo = burnout_time_s(w_lo) - burn_time_s
    f_hi = burnout_time_s(w_hi) - burn_time_s
    if f_lo * f_hi < 0.0:
        web_m = float(
            brentq(
                lambda w: burnout_time_s(w) - burn_time_s,
                w_lo,
                w_hi,
                xtol=1.0e-11,
                rtol=1.0e-11,
            )
        )
    else:
        web_m = w_nominal

    r_i0 = r_o - web_m
    seg_len0 = target_volume_m3 / (float(segment_count) * math.pi * (r_o * r_o - r_i0 * r_i0))

    return GrainGeometry(
        outer_diameter_m=2.0 * r_o,
        core_diameter_m=2.0 * r_i0,
        segment_length_m=seg_len0,
        segment_count=segment_count,
        outer_surface_inhibited=True,
    )


@dataclass(frozen=True, slots=True)
class BallisticsOdeResult:
    """Time-marching RK45 internal ballistics trajectory and peak/integral metrics."""

    t: FloatArray
    P_c: FloatArray
    F_thrust: FloatArray
    K_n: FloatArray
    web_remaining: FloatArray
    core_radius_m: FloatArray
    burning_area_m2: FloatArray
    mass_flow_kg_s: FloatArray
    max_Pc_Pa: float
    avg_Pc_Pa: float
    max_thrust_N: float
    avg_thrust_N: float
    total_impulse_Ns: float
    burn_time_s: float
    specific_impulse_s: float
    initial_propellant_mass_kg: float
    propellant_mass_burned_kg: float
    peak_mass_flow_kg_s: float
    initial_kn: float

    def to_ballistics_result(self) -> BallisticsResult:
        """Convert summary scalars into a validated :class:`BallisticsResult`."""
        return BallisticsResult(
            max_chamber_pressure_Pa=self.max_Pc_Pa,
            avg_chamber_pressure_Pa=self.avg_Pc_Pa,
            avg_thrust_N=self.avg_thrust_N,
            total_impulse_Ns=self.total_impulse_Ns,
            burn_time_s=self.burn_time_s,
            specific_impulse_s=self.specific_impulse_s,
            peak_mass_flow_kg_s=self.peak_mass_flow_kg_s,
            initial_kn=self.initial_kn,
        )


def simulate_bates_ode(
    *,
    grain: GrainGeometry,
    nozzle: NozzleSizingResult,
    burn_time_s: float,
    rho_p_kg_m3: float,
    burn_rate_coeff_a: float,
    pressure_exponent_n: float,
    throat_erosion_total_m: float = 0.0,
    num_time_points: int = 401,
) -> BallisticsOdeResult:
    """Integrate BATES grain regression over ``[0, burn_time_s]`` with ``solve_ivp`` (RK45)."""
    if burn_time_s <= 0.0:
        raise ValueError(f"burn_time_s must be positive, got {burn_time_s}")
    if num_time_points < 11:
        raise ValueError(f"num_time_points must be >= 11, got {num_time_points}")

    r_o = 0.5 * grain.outer_diameter_m
    r_i0 = 0.5 * grain.core_diameter_m
    seg_len0 = grain.segment_length_m
    seg_count = grain.segment_count
    dr_t_total = max(0.0, float(throat_erosion_total_m))

    def _instant_throat_area(t_curr: float) -> float:
        if dr_t_total <= 0.0:
            return nozzle.A_t
        frac = min(1.0, max(0.0, t_curr / burn_time_s))
        r_t_t = nozzle.r_t + dr_t_total * frac
        return math.pi * r_t_t * r_t_t

    def ode_rhs(t_curr: float, y: FloatArray) -> list[float]:
        r = float(y[0])
        if r >= r_o:
            return [0.0]
        ab = bates_burning_area_m2(
            r,
            outer_radius_m=r_o,
            initial_core_radius_m=r_i0,
            initial_segment_length_m=seg_len0,
            segment_count=seg_count,
            outer_surface_inhibited=grain.outer_surface_inhibited,
        )
        if ab <= 0.0:
            return [0.0]
        a_t_t = _instant_throat_area(t_curr)
        pc = _instantaneous_chamber_pressure_Pa(
            ab,
            rho_p_kg_m3=rho_p_kg_m3,
            burn_rate_coeff_a=burn_rate_coeff_a,
            pressure_exponent_n=pressure_exponent_n,
            c_star_actual_m_s=nozzle.c_star_actual_m_s,
            throat_area_m2=a_t_t,
        )
        dr_dt = burn_rate_coeff_a * math.pow(pc, pressure_exponent_n)
        return [dr_dt]

    t_eval = np.linspace(0.0, burn_time_s, num_time_points, dtype=np.float64)
    sol = solve_ivp(
        ode_rhs,
        t_span=(0.0, burn_time_s),
        y0=np.array([r_i0], dtype=np.float64),
        method="RK45",
        t_eval=t_eval,
        rtol=1.0e-9,
        atol=1.0e-11,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp (RK45) failed during internal ballistics: {sol.message}")

    t_arr: FloatArray = np.asarray(sol.t, dtype=np.float64)
    r_arr: FloatArray = np.clip(np.asarray(sol.y[0], dtype=np.float64), r_i0, r_o)
    web_rem_arr: FloatArray = np.maximum(0.0, r_o - r_arr)

    ab_list: list[float] = []
    pc_list: list[float] = []
    at_list: list[float] = []
    for t_val, r_val in zip(t_arr, r_arr, strict=True):
        # At the terminal sample r -> r_o, evaluate the limiting active burning surface
        # before web extinguishment so the burnout pressure trace stays continuous.
        r_active = min(float(r_val), math.nextafter(r_o, r_i0))
        a_t_val = _instant_throat_area(float(t_val))
        ab_val = bates_burning_area_m2(
            r_active,
            outer_radius_m=r_o,
            initial_core_radius_m=r_i0,
            initial_segment_length_m=seg_len0,
            segment_count=seg_count,
            outer_surface_inhibited=grain.outer_surface_inhibited,
        )
        pc_val = _instantaneous_chamber_pressure_Pa(
            ab_val,
            rho_p_kg_m3=rho_p_kg_m3,
            burn_rate_coeff_a=burn_rate_coeff_a,
            pressure_exponent_n=pressure_exponent_n,
            c_star_actual_m_s=nozzle.c_star_actual_m_s,
            throat_area_m2=a_t_val,
        )
        ab_list.append(ab_val)
        pc_list.append(pc_val)
        at_list.append(a_t_val)

    ab_arr: FloatArray = np.asarray(ab_list, dtype=np.float64)
    pc_arr: FloatArray = np.asarray(pc_list, dtype=np.float64)
    at_arr: FloatArray = np.asarray(at_list, dtype=np.float64)
    kn_arr: FloatArray = ab_arr / at_arr
    f_arr: FloatArray = nozzle.C_f * pc_arr * at_arr
    mdot_arr: FloatArray = (pc_arr * at_arr) / nozzle.c_star_actual_m_s

    total_impulse = float(trapezoid(f_arr, t_arr))
    avg_pc = float(trapezoid(pc_arr, t_arr) / burn_time_s)
    avg_thrust = total_impulse / burn_time_s
    max_pc = float(np.max(pc_arr))
    max_thrust = float(np.max(f_arr))
    peak_mdot = float(np.max(mdot_arr))

    v_initial = bates_propellant_volume_m3(
        r_i0,
        outer_radius_m=r_o,
        initial_core_radius_m=r_i0,
        initial_segment_length_m=seg_len0,
        segment_count=seg_count,
    )
    v_final = bates_propellant_volume_m3(
        float(r_arr[-1]),
        outer_radius_m=r_o,
        initial_core_radius_m=r_i0,
        initial_segment_length_m=seg_len0,
        segment_count=seg_count,
    )
    m_initial = rho_p_kg_m3 * v_initial
    m_burned_geom = rho_p_kg_m3 * (v_initial - v_final)
    isp_delivered = (
        total_impulse / (m_burned_geom * STANDARD_GRAVITY_M_S2)
        if m_burned_geom > 0.0
        else nozzle.specific_impulse_s
    )

    return BallisticsOdeResult(
        t=t_arr,
        P_c=pc_arr,
        F_thrust=f_arr,
        K_n=kn_arr,
        web_remaining=web_rem_arr,
        core_radius_m=r_arr,
        burning_area_m2=ab_arr,
        mass_flow_kg_s=mdot_arr,
        max_Pc_Pa=max_pc,
        avg_Pc_Pa=avg_pc,
        max_thrust_N=max_thrust,
        avg_thrust_N=avg_thrust,
        total_impulse_Ns=total_impulse,
        burn_time_s=burn_time_s,
        specific_impulse_s=isp_delivered,
        initial_propellant_mass_kg=m_initial,
        propellant_mass_burned_kg=m_burned_geom,
        peak_mass_flow_kg_s=peak_mdot,
        initial_kn=float(kn_arr[0]),
    )


# --------------------------------------------------------------------------- #
# 3. Preliminary structural wall sizing (Barlow + O-ring groove allowance)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CasingSizingResult:
    """Preliminary structural casing thickness and stress audit (SI units)."""

    material_id: MaterialId
    wall_temperature_K: float
    yield_strength_Pa: float
    ultimate_strength_Pa: float
    max_Pc_Pa: float
    safety_factor: float
    r_inner_m: float
    r_outer_m: float
    barlow_thickness_m: float
    o_ring_groove_allowance_m: float
    total_wall_thickness_m: float
    length_m: float
    hoop_stress_Pa: float
    axial_stress_Pa: float
    von_mises_stress_Pa: float
    burst_pressure_Pa: float
    margin_of_safety: float

    def to_casing_geometry(self) -> CasingGeometry:
        return CasingGeometry(
            inner_diameter_m=2.0 * self.r_inner_m,
            wall_thickness_m=self.total_wall_thickness_m,
            length_m=self.length_m,
        )

    def to_structural_result(self) -> StructuralResult:
        return StructuralResult(
            governing_pressure_Pa=self.max_Pc_Pa,
            wall_temperature_K=self.wall_temperature_K,
            hoop_stress_Pa=self.hoop_stress_Pa,
            axial_stress_Pa=self.axial_stress_Pa,
            von_mises_stress_Pa=self.von_mises_stress_Pa,
            allowable_stress_Pa=self.yield_strength_Pa,
            burst_pressure_Pa=self.burst_pressure_Pa,
            margin_of_safety=self.margin_of_safety,
        )


def size_casing_wall(
    *,
    max_Pc_Pa: float,
    safety_factor: float,
    casing_material_id: MaterialId | str,
    r_inner_m: float | None = None,
    max_outer_diameter_m: float | None = None,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    o_ring_groove_allowance_m: float = DEFAULT_ORING_GROOVE_ALLOWANCE_M,
    length_m: float = 0.2,
    empirical_kt_multiplier: float = 1.0,
    db_path: str | os.PathLike[str] | None = None,
) -> CasingSizingResult:
    """Compute minimum cylindrical casing wall thickness via Barlow's formula + O-ring groove.

    Uses ``t_barlow = (empirical_kt * P_max * r_inner * FoS) / sigma_y(T)`` and
    ``t_total = t_barlow + o_ring_groove_allowance_m``.
    Either ``r_inner_m`` or ``max_outer_diameter_m`` must be supplied. When
    ``max_outer_diameter_m`` is supplied (and ``r_inner_m`` is omitted),
    ``r_inner_m`` is solved analytically so that
    ``r_inner_m + t_barlow(r_inner_m) + o_ring_groove_allowance_m == max_outer_diameter_m / 2``.
    """
    if max_Pc_Pa <= 0.0:
        raise ValueError(f"max_Pc_Pa must be positive, got {max_Pc_Pa}")
    if safety_factor < 1.0:
        raise ValueError(f"safety_factor must be >= 1.0, got {safety_factor}")
    if o_ring_groove_allowance_m < 0.0:
        raise ValueError(
            f"o_ring_groove_allowance_m must be >= 0.0, got {o_ring_groove_allowance_m}"
        )

    kt_eff = max(1.0, float(empirical_kt_multiplier))
    mat_props = get_material_props(casing_material_id, wall_temperature_K, db_path=db_path)
    sigma_y = mat_props.yield_strength_Pa
    sigma_u = mat_props.ultimate_strength_Pa
    alpha = (kt_eff * max_Pc_Pa * safety_factor) / sigma_y

    if r_inner_m is None:
        if max_outer_diameter_m is None:
            raise ValueError("Provide either r_inner_m or max_outer_diameter_m")
        r_outer_limit = 0.5 * max_outer_diameter_m
        if r_outer_limit <= o_ring_groove_allowance_m:
            raise ValueError(
                f"max_outer_diameter_m/2 ({r_outer_limit:.6g} m) must exceed "
                f"o_ring_groove_allowance_m ({o_ring_groove_allowance_m:.6g} m)"
            )
        r_inner = (r_outer_limit - o_ring_groove_allowance_m) / (1.0 + alpha)
        t_barlow = (kt_eff * max_Pc_Pa * r_inner * safety_factor) / sigma_y
        t_total = t_barlow + o_ring_groove_allowance_m
        while (2.0 * r_inner) + (2.0 * t_total) > max_outer_diameter_m:
            r_inner = math.nextafter(r_inner, 0.0)
            t_barlow = (kt_eff * max_Pc_Pa * r_inner * safety_factor) / sigma_y
            t_total = t_barlow + o_ring_groove_allowance_m
    else:
        if r_inner_m <= 0.0:
            raise ValueError(f"r_inner_m must be positive, got {r_inner_m}")
        r_inner = r_inner_m
        t_barlow = (kt_eff * max_Pc_Pa * r_inner * safety_factor) / sigma_y
        t_total = t_barlow + o_ring_groove_allowance_m

    r_outer = r_inner + t_total

    hoop_stress = kt_eff * (max_Pc_Pa * r_inner) / t_barlow
    axial_stress = 0.5 * hoop_stress
    von_mises_stress = (math.sqrt(3.0) / 2.0) * hoop_stress
    burst_pressure = (sigma_u * t_barlow) / (kt_eff * r_inner)
    # Margin of safety on governing Barlow hoop criterion (and >= 0 for von Mises as well).
    margin_of_safety = (sigma_y / (safety_factor * hoop_stress)) - 1.0

    return CasingSizingResult(
        material_id=mat_props.material_id,
        wall_temperature_K=wall_temperature_K,
        yield_strength_Pa=sigma_y,
        ultimate_strength_Pa=sigma_u,
        max_Pc_Pa=max_Pc_Pa,
        safety_factor=safety_factor,
        r_inner_m=r_inner,
        r_outer_m=r_outer,
        barlow_thickness_m=t_barlow,
        o_ring_groove_allowance_m=o_ring_groove_allowance_m,
        total_wall_thickness_m=t_total,
        length_m=length_m,
        hoop_stress_Pa=hoop_stress,
        axial_stress_Pa=axial_stress,
        von_mises_stress_Pa=von_mises_stress,
        burst_pressure_Pa=burst_pressure,
        margin_of_safety=max(0.0, margin_of_safety),
    )


# --------------------------------------------------------------------------- #
# 4. Coupled 1D ballistics pipeline & plotting
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Ballistics1DSolution:
    """Complete 1D internal ballistics solution with time-series and updated EngineState."""

    state: EngineState
    nozzle_sizing: NozzleSizingResult
    grain: GrainGeometry
    ode: BallisticsOdeResult
    casing_sizing: CasingSizingResult

    # Direct convenience aliases for time-series and peak metrics required by callers.
    @property
    def t(self) -> FloatArray:
        return self.ode.t

    @property
    def P_c(self) -> FloatArray:
        return self.ode.P_c

    @property
    def F_thrust(self) -> FloatArray:
        return self.ode.F_thrust

    @property
    def K_n(self) -> FloatArray:
        return self.ode.K_n

    @property
    def web_remaining(self) -> FloatArray:
        return self.ode.web_remaining

    @property
    def max_Pc_Pa(self) -> float:
        return self.ode.max_Pc_Pa

    @property
    def max_thrust_N(self) -> float:
        return self.ode.max_thrust_N

    @property
    def total_impulse_Ns(self) -> float:
        return self.ode.total_impulse_Ns


def solve_ballistics_1d(
    state_or_requirements: EngineState | DesignRequirements,
    *,
    ambient_pressure_Pa: float = AMBIENT_PRESSURE_PA,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    thermal_liner_thickness_m: float = DEFAULT_THERMAL_LINER_THICKNESS_M,
    o_ring_groove_allowance_m: float = DEFAULT_ORING_GROOVE_ALLOWANCE_M,
    num_time_points: int = 401,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> Ballistics1DSolution:
    """Execute the coupled 1D nozzle, BATES grain ODE, and Barlow casing sizing pipeline."""
    if isinstance(state_or_requirements, DesignRequirements):
        state = EngineState(requirements=state_or_requirements)
    else:
        state = state_or_requirements
    req = state.requirements

    prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
    laws: EmpiricalLawBundle | None = None
    if use_empirical_laws:
        from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

        laws = load_active_empirical_laws(memory_db_path)

    eta_c_star_eff = prop_db.eta_c_star
    if laws is not None and laws.discharge_efficiency is not None:
        prelim_noz = size_nozzle(
            design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
            target_avg_thrust_N=req.target_avg_thrust_N,
            gamma=prop_db.gamma,
            c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
            eta_c_star=prop_db.eta_c_star,
            eta_nozzle=prop_db.eta_nozzle,
            ambient_pressure_Pa=ambient_pressure_Pa,
        )
        mu_gas = 6.5e-5 * math.pow(max(300.0, prop_db.flame_temp_K) / 1800.0, 0.65)
        re_est = (4.0 * prelim_noz.mdot) / (math.pi * prelim_noz.throat_diameter_m * mu_gas)
        l_star_over_dt = 0.85 / max(1.0e-4, prelim_noz.throat_diameter_m)
        eta_c_star_eff = laws.predict_eta_c_star(
            l_star_over_dt, re_est, fallback_eta=prop_db.eta_c_star
        )

    nozzle_res = size_nozzle(
        design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
        target_avg_thrust_N=req.target_avg_thrust_N,
        gamma=prop_db.gamma,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=eta_c_star_eff,
        eta_nozzle=prop_db.eta_nozzle,
        ambient_pressure_Pa=ambient_pressure_Pa,
    )

    delta_r_t_m = 0.0
    if laws is not None and laws.throat_erosion is not None:
        t_melt_noz = 3300.0 if req.nozzle_material_id is MaterialId.ISOMOLDED_GRAPHITE else 1600.0
        delta_r_t_m = laws.predict_throat_erosion_m(
            req.design_chamber_pressure_Pa,
            req.burn_time_s,
            prop_db.flame_temp_K,
            t_melt_noz,
        )

    # Coupled fixed-point loop between peak chamber pressure (from RK45 ODE)
    # and preliminary Barlow + O-ring casing wall thickness inside max_outer_diameter_m.
    governing_pc = req.design_chamber_pressure_Pa
    casing_res: CasingSizingResult | None = None
    grain: GrainGeometry | None = None
    ode_res: BallisticsOdeResult | None = None
    kt_empirical = 1.0

    for _ in range(5):
        if laws is not None and laws.stress_concentration is not None:
            t_wall_est = casing_res.total_wall_thickness_m if casing_res is not None else 3.0e-3
            kt_empirical = laws.predict_stress_concentration_kt(
                max(0.5e-3, o_ring_groove_allowance_m), 0.40e-3, t_wall_est
            )
        prelim_casing = size_casing_wall(
            max_Pc_Pa=governing_pc,
            safety_factor=req.safety_factor,
            casing_material_id=req.casing_material_id,
            max_outer_diameter_m=req.max_outer_diameter_m,
            wall_temperature_K=wall_temperature_K,
            o_ring_groove_allowance_m=o_ring_groove_allowance_m,
            empirical_kt_multiplier=kt_empirical,
            db_path=db_path,
        )
        grain = size_bates_grain(
            max_outer_diameter_m=req.max_outer_diameter_m,
            casing_wall_thickness_m=prelim_casing.total_wall_thickness_m,
            thermal_liner_thickness_m=thermal_liner_thickness_m,
            burn_time_s=req.burn_time_s,
            design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
            throat_area_m2=nozzle_res.A_t,
            rho_p_kg_m3=prop_db.density_kg_m3,
            burn_rate_coeff_a=prop_db.burn_rate_coeff_a,
            pressure_exponent_n=prop_db.pressure_exponent_n,
            c_star_actual_m_s=nozzle_res.c_star_actual_m_s,
        )
        ode_res = simulate_bates_ode(
            grain=grain,
            nozzle=nozzle_res,
            burn_time_s=req.burn_time_s,
            rho_p_kg_m3=prop_db.density_kg_m3,
            burn_rate_coeff_a=prop_db.burn_rate_coeff_a,
            pressure_exponent_n=prop_db.pressure_exponent_n,
            throat_erosion_total_m=delta_r_t_m,
            num_time_points=num_time_points,
        )
        if laws is not None and laws.stress_concentration is not None:
            kt_empirical = laws.predict_stress_concentration_kt(
                max(0.5e-3, o_ring_groove_allowance_m),
                0.40e-3,
                prelim_casing.total_wall_thickness_m,
            )
        casing_res = size_casing_wall(
            max_Pc_Pa=ode_res.max_Pc_Pa,
            safety_factor=req.safety_factor,
            casing_material_id=req.casing_material_id,
            max_outer_diameter_m=req.max_outer_diameter_m,
            wall_temperature_K=wall_temperature_K,
            o_ring_groove_allowance_m=o_ring_groove_allowance_m,
            length_m=grain.total_length_m * 1.10,  # 10% axial margin for closures/retention
            empirical_kt_multiplier=kt_empirical,
            db_path=db_path,
        )
        if abs(ode_res.max_Pc_Pa - governing_pc) / ode_res.max_Pc_Pa < 1.0e-11:
            break
        governing_pc = ode_res.max_Pc_Pa

    assert grain is not None
    assert ode_res is not None
    assert casing_res is not None

    prop_state = PropellantState(
        propellant_id=prop_db.propellant_id,
        density_kg_m3=prop_db.density_kg_m3,
        burn_rate_coeff_a=prop_db.burn_rate_coeff_a,
        pressure_exponent_n=prop_db.pressure_exponent_n,
        c_star_m_s=nozzle_res.c_star_actual_m_s,
        gamma=prop_db.gamma,
        flame_temp_K=prop_db.flame_temp_K,
        molar_mass_kg_mol=prop_db.molar_mass_kg_mol,
        eta_c_star=eta_c_star_eff,
        eta_nozzle=prop_db.eta_nozzle,
    )

    law_note = (
        f"; empirical_laws(eta_c*={eta_c_star_eff:.3f}, dr_t={delta_r_t_m * 1e3:.3f}mm, "
        f"Kt={kt_empirical:.3f})"
        if laws is not None and len(laws.all_laws()) > 0
        else ""
    )
    updated_state = state.with_log(
        "ballistics_1d",
        (
            f"Sized {grain.segment_count}-segment BATES grain & nozzle "
            f"(eps={nozzle_res.expansion_ratio:.2f}, Cf={nozzle_res.C_f:.3f}, "
            f"max_Pc={ode_res.max_Pc_Pa * 1e-6:.3f} MPa, "
            f"It={ode_res.total_impulse_Ns:.1f} N*s{law_note})"
        ),
        propellant=prop_state,
        grain=grain,
        nozzle=nozzle_res.to_nozzle_geometry(
            convergence_half_angle_rad=state.theta_conv_rad,
            throat_fillet_factor=state.r_fillet,
        ),
        casing=casing_res.to_casing_geometry(),
        ballistics=ode_res.to_ballistics_result(),
        structural=casing_res.to_structural_result(),
        iteration=state.iteration + 1,
        converged=True,
    )
    updated_state = updated_state.evolve(
        closure=solve_closure_mechanics(updated_state, db_path=db_path)
    )

    return Ballistics1DSolution(
        state=updated_state,
        nozzle_sizing=nozzle_res,
        grain=grain,
        ode=ode_res,
        casing_sizing=casing_res,
    )


def plot_ballistics_preview(
    solution: Ballistics1DSolution,
    output_path: str | os.PathLike[str] = "outputs/ballistics_preview.png",
) -> Path:
    """Render chamber pressure ``P_c(t)`` and thrust ``F(t)`` to ``output_path``."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_p, ax_f) = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True, dpi=150)

    t = solution.t
    pc_mpa = solution.P_c * 1.0e-6
    design_pc_mpa = solution.state.requirements.design_chamber_pressure_Pa * 1.0e-6

    ax_p.plot(t, pc_mpa, color="#1f77b4", linewidth=2.2, label="$P_c(t)$")
    ax_p.axhline(
        design_pc_mpa,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Design $P_c$ ({design_pc_mpa:.2f} MPa)",
    )
    ax_p.set_ylabel("Chamber Pressure $P_c$ [MPa]")
    ax_p.set_title(
        f"1D Internal Ballistics ({solution.state.requirements.propellant_id.value}, "
        f"{solution.grain.segment_count}-segment BATES, "
        f"$I_t = {solution.total_impulse_Ns:.1f}$ N·s)"
    )
    ax_p.grid(True, linestyle=":", alpha=0.6)
    ax_p.legend(loc="best")

    target_f = solution.state.requirements.target_avg_thrust_N
    ax_f.plot(
        t, solution.F_thrust, color="#d62728", linewidth=2.2, label="$F_{\\mathrm{thrust}}(t)$"
    )
    ax_f.axhline(
        target_f,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Target $F_{{\\mathrm{{avg}}}}$ ({target_f:.1f} N)",
    )
    ax_f.set_xlabel("Time $t$ [s]")
    ax_f.set_ylabel("Thrust $F$ [N]")
    ax_f.grid(True, linestyle=":", alpha=0.6)
    ax_f.legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
