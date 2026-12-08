"""Axisymmetric Method of Characteristics (MOC) solver for truncated toroidal aerospikes.

Implements the Angelino / Lee-Thompson axisymmetric Prandtl-Meyer expansion-fan
design method for annular toroidal aerospike nozzles:
1. Solves the design exit Mach ``M_e`` for a given area ratio ``epsilon = A_e / A_t``
   and Prandtl-Meyer turning angle ``nu(M_e)`` setting the canted throat angle.
2. Marches straight left-running characteristics from the annular sonic throat
   lip (``M = 1.0``) across the expansion fan to ``M_e`` to produce exact ``(x, r)``
   spike contour coordinates and local wall static pressure ``P_wall(x)``.
3. Applies plug truncation (e.g. ``20%`` to ``40%`` retained spike length), adds
   secondary base-bleed pressure recovery ``F_base``, and evaluates altitude-compensated
   thrust ``F(h)`` from sea level (``0 km``) to vacuum (``100 km``) against an
   equivalent fixed-expansion Rao bell nozzle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from polecat_rt.config import AerospikeResult, NozzleArchitecture
from polecat_rt.solvers.ballistics_1d import AMBIENT_PRESSURE_PA

__all__ = [
    "AerospikeMOCSolution",
    "mach_from_area_ratio",
    "mach_from_prandtl_meyer",
    "prandtl_meyer_rad",
    "solve_aerospike_moc",
    "standard_atmosphere_pressure_Pa",
]

FloatArray = npt.NDArray[np.float64]

_DEFAULT_TRUNCATION: Final[float] = 0.32  # 32% truncated plug length (in 20-40% band)


@dataclass(frozen=True, slots=True)
class AerospikeMOCSolution:
    """Complete axisymmetric MOC aerospike contour and 0-100 km altitude thrust curves."""

    summary: AerospikeResult
    chamber_pressure_Pa: float
    gamma: float
    c_star_m_s: float
    throat_area_m2: float
    exit_area_m2: float
    mdot_kg_s: float
    x_full_m: FloatArray
    r_full_m: FloatArray
    P_wall_full_Pa: FloatArray
    x_trunc_m: FloatArray
    r_trunc_m: FloatArray
    P_wall_trunc_Pa: FloatArray
    mach_trunc: FloatArray
    altitude_m: FloatArray
    P_ambient_Pa: FloatArray
    F_aerospike_N: FloatArray
    F_base_N: FloatArray
    F_rao_bell_N: FloatArray
    Cf_aerospike: FloatArray
    Cf_rao_bell: FloatArray


def prandtl_meyer_rad(mach: float, gamma: float) -> float:
    """Exact Prandtl-Meyer function ``nu(M)`` [rad] for supersonic ideal gas ``M >= 1``."""
    m = max(1.0, float(mach))
    if m <= 1.0 + 1.0e-9:
        return 0.0
    gp1_gm1 = (gamma + 1.0) / (gamma - 1.0)
    term_sqrt = math.sqrt(gp1_gm1)
    m2_m1 = math.sqrt(max(0.0, m * m - 1.0))
    return term_sqrt * math.atan(m2_m1 / term_sqrt) - math.atan(m2_m1)


def mach_from_prandtl_meyer(nu_rad: float, gamma: float) -> float:
    """Invert ``nu(M) = nu_rad`` for supersonic ``M >= 1`` via Brent's method."""
    if nu_rad <= 1.0e-11:
        return 1.0
    nu_max = 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
    target = min(float(nu_rad), nu_max - 1.0e-6)
    return float(
        brentq(
            lambda m: prandtl_meyer_rad(m, gamma) - target,
            1.0,
            40.0,
            xtol=1.0e-10,
            rtol=1.0e-10,
        )
    )


def mach_from_area_ratio(area_ratio: float, gamma: float) -> float:
    """Solve supersonic isentropic area-Mach relation ``A/A* = epsilon >= 1``."""
    eps = max(1.0, float(area_ratio))
    if eps <= 1.0 + 1.0e-9:
        return 1.0
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    exp_ = gp1 / (2.0 * gm1)

    def resid(m: float) -> float:
        return (1.0 / m) * math.pow((2.0 / gp1) * (1.0 + 0.5 * gm1 * m * m), exp_) - eps

    return float(brentq(resid, 1.0 + 1.0e-8, 30.0, xtol=1.0e-10, rtol=1.0e-10))


def standard_atmosphere_pressure_Pa(altitude_m: float) -> float:
    """US Standard Atmosphere ambient pressure from 0 m to 100 km [Pa]."""
    h = max(0.0, float(altitude_m))
    if h <= 11_000.0:
        return AMBIENT_PRESSURE_PA * math.pow(1.0 - (0.0065 * h) / 288.15, 5.25588)
    if h <= 20_000.0:
        p11 = 22_632.06
        return p11 * math.exp(-((h - 11_000.0) / 6_341.62))
    if h <= 47_000.0:
        p20 = 5_474.89
        return p20 * math.exp(-((h - 20_000.0) / 6_900.0))
    if h <= 86_000.0:
        p47 = 110.906
        return p47 * math.exp(-((h - 47_000.0) / 7_200.0))
    p86 = 0.491
    return max(0.01, p86 * math.exp(-((h - 86_000.0) / 5_800.0)))


def solve_aerospike_moc(
    *,
    chamber_pressure_Pa: float,
    expansion_ratio: float = 18.0,
    gamma: float = 1.21,
    target_thrust_N: float = 2500.0,
    c_star_m_s: float = 1650.0,
    truncation_fraction: float = _DEFAULT_TRUNCATION,
    base_bleed_fraction: float = 0.015,
    eta_nozzle: float = 0.96,
) -> AerospikeMOCSolution:
    """Solve axisymmetric Angelino MOC aerospike contour and 0-100 km altitude thrust."""
    pc = float(chamber_pressure_Pa)
    eps = max(3.0, float(expansion_ratio))
    g = float(gamma)
    trunc = max(0.15, min(0.85, float(truncation_fraction)))
    eta = float(eta_nozzle)

    m_e = mach_from_area_ratio(eps, g)
    nu_e = prandtl_meyer_rad(m_e, g)
    theta_cant_deg = math.degrees(nu_e)

    # Ideal vacuum thrust coefficient at design expansion ratio for sizing throat area
    pe_pc = math.pow(1.0 + 0.5 * (g - 1.0) * m_e * m_e, -g / (g - 1.0))
    cf_vac_ideal = (
        math.sqrt(
            (2.0 * g * g / (g - 1.0))
            * math.pow(2.0 / (g + 1.0), (g + 1.0) / (g - 1.0))
            * (1.0 - math.pow(pe_pc, (g - 1.0) / g))
        )
        + pe_pc * eps
    )
    cf_sl_bell_est = max(0.75, eta * (cf_vac_ideal - (AMBIENT_PRESSURE_PA / pc) * eps))
    cf_sl_spike_est = max(cf_sl_bell_est, 0.94 * eta * cf_vac_ideal)

    a_t = float(target_thrust_N) / (cf_sl_spike_est * pc)
    a_e = eps * a_t
    r_e = math.sqrt(a_e / math.pi)
    mdot = (pc * a_t) / float(c_star_m_s)

    # March Angelino axisymmetric Prandtl-Meyer expansion fan from M=1.0 to M=M_e
    n_pts = 96
    m_arr = np.linspace(1.0 + 1.0e-4, m_e, n_pts, dtype=np.float64)
    r_raw = np.empty(n_pts, dtype=np.float64)
    x_raw = np.empty(n_pts, dtype=np.float64)
    p_wall = np.empty(n_pts, dtype=np.float64)

    gp1 = g + 1.0
    gm1 = g - 1.0
    exp_area = gp1 / (2.0 * gm1)
    exp_p = -g / gm1

    for i, mi in enumerate(m_arr):
        m_val = float(mi)
        nu_i = prandtl_meyer_rad(m_val, g)
        theta_i = max(0.0, nu_e - nu_i)
        mu_i = math.asin(min(1.0, 1.0 / m_val))
        a_over_at = (1.0 / m_val) * math.pow(
            (2.0 / gp1) * (1.0 + 0.5 * gm1 * m_val * m_val), exp_area
        )

        sin_ratio = math.sin(min(math.pi - 1.0e-4, mu_i + theta_i)) / max(1.0e-6, math.sin(mu_i))
        inner_sq = max(0.0, 1.0 - (a_over_at / eps) * sin_ratio)
        r_i = r_e * math.sqrt(inner_sq)
        angle_ray = min(math.pi - 1.0e-3, max(1.0e-3, mu_i + theta_i))
        x_i = (r_e - r_i) / math.tan(angle_ray)

        r_raw[i] = r_i
        x_raw[i] = x_i
        p_wall[i] = pc * math.pow(1.0 + 0.5 * gm1 * m_val * m_val, exp_p)

    # Shift axial origin to start at inner throat radius (x = 0) and enforce monotonicity
    x_full = x_raw - x_raw[0]
    for i in range(1, n_pts):
        x_full[i] = max(x_full[i], x_full[i - 1] + 1.0e-6)
        r_raw[i] = min(r_raw[i], r_raw[i - 1])
    r_full = r_raw
    r_full[-1] = 0.0
    l_full = float(x_full[-1])

    # Canted annular throat gap at sonic plane
    r_throat_inner = float(r_full[0])
    throat_gap = max(1.0e-4, r_e - r_throat_inner)

    # Apply truncation fraction (retain front 0 .. trunc * L_full)
    l_trunc = trunc * l_full
    n_trunc = max(16, int(np.sum(x_full <= l_trunc)) + 1)
    x_trunc = np.linspace(0.0, l_trunc, n_trunc, dtype=np.float64)
    r_trunc = np.interp(x_trunc, x_full, r_full)
    p_wall_trunc = np.interp(x_trunc, x_full, p_wall)
    m_trunc = np.interp(x_trunc, x_full, m_arr)

    r_base = float(r_trunc[-1])
    a_base = math.pi * r_base * r_base

    # 1D + MOC altitude-compensated thrust curve over h = 0 km .. 100 km
    alt_arr = np.linspace(0.0, 100_000.0, 101, dtype=np.float64)
    p_amb_arr = np.array([standard_atmosphere_pressure_Pa(h) for h in alt_arr], dtype=np.float64)

    # Axial component of sonic throat momentum + pressure
    p_t = pc * math.pow(2.0 / gp1, g / gm1)
    momentum_throat_vac = (
        mdot * float(c_star_m_s) * math.sqrt(2.0 * g * g / gp1) * math.pow(2.0 / gp1, 0.0)
    )
    # Exact sonic impulse at M=1: I_sonic = P_t * A_t * (1 + g)
    f_sonic_vac = (1.0 + g) * p_t * a_t * math.cos(nu_e)
    _ = momentum_throat_vac

    f_spike = np.empty_like(alt_arr)
    f_base = np.empty_like(alt_arr)
    f_bell = np.empty_like(alt_arr)

    # Differential projected radial area rings along truncated spike: dA = -2*pi*r*dr (> 0)
    dr_pos = -np.diff(r_trunc)
    r_mid = 0.5 * (r_trunc[:-1] + r_trunc[1:])
    d_area = 2.0 * math.pi * r_mid * np.maximum(0.0, dr_pos)
    p_wall_mid = 0.5 * (p_wall_trunc[:-1] + p_wall_trunc[1:])

    # Base-bleed wake recovery boost (~1.5% secondary mass bleed pressurizes open wake at low h)
    bleed_dp_open = float(base_bleed_fraction) * 0.65 * pc * (1.0 - 0.5 * trunc)
    p_e_bell = float(p_wall[-1])
    f_vac_bell = eta * cf_vac_ideal * pc * a_t

    for k, p_amb in enumerate(p_amb_arr):
        p_a = float(p_amb)
        # Self-compensating aerospike: outer ambient jet boundary clips local expansion at P_amb
        f_throat_gauge = max(0.0, (f_sonic_vac - p_a * a_t * math.cos(nu_e)))
        f_ramp_gauge = float(np.sum(np.maximum(0.0, p_wall_mid - p_a) * d_area))

        # Base pressure: open wake at low altitude (P_amb + bleed boost), closed wake in vacuum
        p_base_closed = 0.14 * float(p_wall_trunc[-1]) + 0.35 * bleed_dp_open
        if p_a >= p_base_closed * 0.8:
            p_base = p_a + bleed_dp_open * min(1.0, p_a / AMBIENT_PRESSURE_PA + 0.15)
        else:
            p_base = p_base_closed + bleed_dp_open * 0.25
        fb_k = eta * (p_base - p_a) * a_base

        f_spike[k] = eta * (f_throat_gauge + f_ramp_gauge) + fb_k
        f_base[k] = fb_k

        # Equivalent fixed-expansion Rao bell nozzle (with Summerfield separation cap below 0.35 Pa)
        if p_e_bell >= 0.35 * p_a or p_a < 500.0:
            f_bell[k] = max(0.0, f_vac_bell - p_a * a_e)
        else:
            # Separated bell exhaust loses ~18% from oblique shock & asymmetric flow
            f_bell[k] = max(0.0, 0.82 * (f_vac_bell - p_a * a_e))

    cf_spike = f_spike / (pc * a_t)
    cf_bell = f_bell / (pc * a_t)

    f_sl = float(f_spike[0])
    f_vac = float(f_spike[-1])
    f_bell_sl = float(f_bell[0])
    gain_pct = 100.0 * (f_sl - f_bell_sl) / max(1.0, f_bell_sl)

    summary = AerospikeResult(
        nozzle_architecture=NozzleArchitecture.TOROIDAL_AEROSPIKE,
        expansion_ratio=eps,
        truncation_fraction=trunc,
        outer_lip_radius_m=float(r_e),
        throat_gap_m=float(throat_gap),
        throat_cant_angle_deg=float(theta_cant_deg),
        design_mach=float(m_e),
        full_spike_length_m=float(l_full),
        truncated_spike_length_m=float(l_trunc),
        base_radius_m=float(r_base),
        sea_level_thrust_N=f_sl,
        vacuum_thrust_N=f_vac,
        base_bleed_thrust_sl_N=float(f_base[0]),
        sea_level_cf=float(cf_spike[0]),
        vacuum_cf=float(cf_spike[-1]),
        rao_sea_level_thrust_N=f_bell_sl,
        sl_thrust_gain_pct=float(gain_pct),
    )

    return AerospikeMOCSolution(
        summary=summary,
        chamber_pressure_Pa=pc,
        gamma=g,
        c_star_m_s=float(c_star_m_s),
        throat_area_m2=float(a_t),
        exit_area_m2=float(a_e),
        mdot_kg_s=float(mdot),
        x_full_m=x_full,
        r_full_m=r_full,
        P_wall_full_Pa=p_wall,
        x_trunc_m=x_trunc,
        r_trunc_m=r_trunc,
        P_wall_trunc_Pa=p_wall_trunc,
        mach_trunc=m_trunc,
        altitude_m=alt_arr,
        P_ambient_Pa=p_amb_arr,
        F_aerospike_N=f_spike,
        F_base_N=f_base,
        F_rao_bell_N=f_bell,
        Cf_aerospike=cf_spike,
        Cf_rao_bell=cf_bell,
    )
