"""Stage 35: Cryogenic chill-down, MOC-coupled ignition surge, and shutdown tail-off transients.

Provides two coupled transient physics engines for liquid bipropellant propulsion:
1. **Cryogenic Line & Manifold Chill-Down (``simulate_cryo_chilldown``):**
   Tracks boiling heat transfer across film (Bromley), transition, nucleate
   (Rohsenow/Zuber), and single-phase liquid regimes for ``LOX`` and ``LN2``
   against warm metallic manifolds (`SS_304L`, `Inconel_625`, `CuCrZr`, etc.),
   computing chill-down time, propellant boil-off mass budget, and transient
   thermal-shock stress gradients across the injector plate and chamber liner.
2. **Ignition Surge, MOC Valve Timing & Shutdown Tail-Off (``simulate_ignition_and_shutdown``):**
   Couples valve lead/lag timing (`t_fuel_valve_open_s` vs. `t_ox_valve_open_s` +
   igniter firing window) with 1D Method-of-Characteristics (MOC) feed-line
   hydraulics from :mod:`polecat_rt.fluids.feed_network` to detect ox-rich or
   ignition-delay hard-start pressure spikes (`Pc_peak_transient_Pa`), optimize
   fuel-lead valve ramp rates (`optimize_valve_ramp_sequence`), and simulate
   mainstage burn and ox-first shutdown tail-off decay (`Pc(t)`, `T_wall(t)`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from polecat_rt.config import (
    DesignRequirements,
    LiquidEngineConfig,
    MaterialId,
    PropulsionRegime,
)
from polecat_rt.database import (
    BipropellantPairInfo,
    get_bipropellant_pair_info,
    get_material_props,
)
from polecat_rt.fluids.feed_network import (
    FeedNetworkAnalysis,
    _resolve_fluid_spec,
    analyze_feed_network,
    simulate_valve_moc_transient,
)
from polecat_rt.solvers.ballistics_1d import STANDARD_GRAVITY_M_S2
from polecat_rt.solvers.base_propulsion import PropulsionSolution
from polecat_rt.solvers.liquid_bipropellant import LINER_MATERIALS

__all__ = [
    "CRYO_FLUID_SPECS",
    "CryoChilldownConfig",
    "CryoChilldownResult",
    "CryoFluidSpec",
    "TransientStartupResult",
    "ValveOptimizationResult",
    "ValveSequenceSpec",
    "optimize_valve_ramp_sequence",
    "simulate_cryo_chilldown",
    "simulate_ignition_and_shutdown",
]

type BoilingRegime = Literal["FILM", "TRANSITION", "NUCLEATE", "LIQUID"]
type IgnitionClassification = Literal[
    "FUEL_RICH_SMOOTH",
    "FUEL_RICH_HARD_START",
    "OX_RICH_HARD_START",
    "IGNITION_DELAY_HARD_START",
]

_GAS_R_MOL: Final[float] = 8.314_462_618
_P_ATM: Final[float] = 101_325.0


@dataclass(frozen=True, slots=True)
class CryoFluidSpec:
    """Thermophysical saturation and boiling properties for cryogenic propellants/simulants."""

    name: str
    t_sat_1atm_K: float
    t_crit_K: float
    p_crit_Pa: float
    h_fg_J_kg: float
    rho_l_kg_m3: float
    rho_v_1atm_kg_m3: float
    cp_l_J_kgK: float
    cp_v_J_kgK: float
    k_l_W_mK: float
    k_v_W_mK: float
    mu_l_Pa_s: float
    mu_v_Pa_s: float
    sigma_N_m: float
    molar_mass_kg_mol: float
    dT_leidenfrost_K: float
    dT_chf_K: float


CRYO_FLUID_SPECS: Final[dict[str, CryoFluidSpec]] = {
    "LOX": CryoFluidSpec(
        name="LOX",
        t_sat_1atm_K=90.19,
        t_crit_K=154.58,
        p_crit_Pa=5.043e6,
        h_fg_J_kg=213_000.0,
        rho_l_kg_m3=1141.0,
        rho_v_1atm_kg_m3=4.47,
        cp_l_J_kgK=1699.0,
        cp_v_J_kgK=945.0,
        k_l_W_mK=0.151,
        k_v_W_mK=0.0085,
        mu_l_Pa_s=1.95e-4,
        mu_v_Pa_s=6.8e-6,
        sigma_N_m=0.0132,
        molar_mass_kg_mol=0.032,
        dT_leidenfrost_K=62.0,
        dT_chf_K=11.0,
    ),
    "LN2": CryoFluidSpec(
        name="LN2",
        t_sat_1atm_K=77.36,
        t_crit_K=126.19,
        p_crit_Pa=3.396e6,
        h_fg_J_kg=199_200.0,
        rho_l_kg_m3=806.0,
        rho_v_1atm_kg_m3=4.61,
        cp_l_J_kgK=2042.0,
        cp_v_J_kgK=1070.0,
        k_l_W_mK=0.139,
        k_v_W_mK=0.0074,
        mu_l_Pa_s=1.58e-4,
        mu_v_Pa_s=5.5e-6,
        sigma_N_m=0.0089,
        molar_mass_kg_mol=0.028014,
        dT_leidenfrost_K=55.0,
        dT_chf_K=10.0,
    ),
}


@dataclass(frozen=True, slots=True)
class CryoChilldownConfig:
    """Configuration for pre-ignition cryogenic line & manifold chill-down."""

    cryo_fluid: Literal["LOX", "LN2"] = "LOX"
    line_length_m: float = 1.65
    line_inner_diameter_m: float = 0.018
    line_wall_thickness_m: float = 0.0020
    manifold_mass_kg: float = 1.4
    injector_plate_thickness_m: float = 0.012
    liner_thickness_m: float = 0.0018
    line_material_id: MaterialId | str = MaterialId.SS_304L
    liner_material_id: MaterialId | str = MaterialId.INCONEL_625
    initial_wall_temp_K: float = 293.15
    chill_pressure_Pa: float = 3.5e5
    cryo_bleed_mdot_kg_s: float = 0.14
    target_subcool_margin_K: float = 6.0
    max_duration_s: float = 600.0
    dt_s: float = 0.25


@dataclass(frozen=True, slots=True)
class CryoChilldownResult:
    """Transient boil-off, boiling-regime, chill time & thermal-shock results."""

    cryo_fluid: str
    t_sat_K: float
    t_s: tuple[float, ...]
    t_inner_wall_K: tuple[float, ...]
    t_outer_wall_K: tuple[float, ...]
    boiloff_cumulative_kg: tuple[float, ...]
    boiling_regime: tuple[BoilingRegime, ...]
    chilldown_time_s: float
    chilldown_complete: bool
    boiloff_mass_kg: float
    max_wall_cooling_rate_K_s: float
    peak_wall_delta_T_K: float
    peak_injector_thermal_shock_stress_Pa: float
    peak_liner_thermal_shock_stress_Pa: float
    injector_yield_strength_Pa: float
    liner_yield_strength_Pa: float
    thermal_shock_safety_factor: float
    thermal_shock_ok: bool


@dataclass(frozen=True, slots=True)
class ValveSequenceSpec:
    """Ignition & shutdown valve sequencing timings in seconds."""

    t_igniter_start_s: float = 0.05
    t_igniter_end_s: float = 0.55
    t_fuel_valve_open_s: float = 0.12
    t_ox_valve_open_s: float = 0.18
    fuel_ramp_s: float = 0.16
    ox_ramp_s: float = 0.18
    burn_duration_s: float = 3.0
    t_ox_valve_close_s: float | None = None
    t_fuel_valve_close_s: float | None = None
    shutdown_ramp_s: float = 0.15
    post_shutdown_tail_s: float = 0.65
    dt_s: float = 0.002


@dataclass(frozen=True, slots=True)
class TransientStartupResult:
    """Full ignition surge, mainstage, wall thermal, and shutdown tail-off simulation."""

    sequence: ValveSequenceSpec
    t_s: tuple[float, ...]
    pc_Pa: tuple[float, ...]
    t_wall_K: tuple[float, ...]
    dt_dt_K_s: tuple[float, ...]
    mdot_fuel_kg_s: tuple[float, ...]
    mdot_ox_kg_s: tuple[float, ...]
    of_ratio: tuple[float, ...]
    p_manifold_fuel_Pa: tuple[float, ...]
    p_manifold_ox_Pa: tuple[float, ...]
    pc_nominal_Pa: float
    pc_peak_transient_Pa: float
    ignition_overshoot_ratio: float
    t_lightoff_s: float
    startup_phase_end_s: float
    shutdown_phase_start_s: float
    hard_start_detected: bool
    ignition_classification: IgnitionClassification
    peak_wall_temp_K: float
    max_dt_dt_K_s: float
    ox_moc_surge_ratio: float
    fuel_moc_surge_ratio: float
    shutdown_tailoff_impulse_N_s: float
    chilldown: CryoChilldownResult | None = None


@dataclass(frozen=True, slots=True)
class ValveOptimizationResult:
    """Optimized fuel-lead and valve ramp profile eliminating hard-start spikes."""

    baseline: TransientStartupResult
    optimized: TransientStartupResult
    optimal_fuel_lead_s: float
    optimal_fuel_ramp_s: float
    optimal_ox_ramp_s: float
    overshoot_reduction_pct: float
    candidates_evaluated: int


def _sat_temp_cryo(spec: CryoFluidSpec, pressure_Pa: float) -> float:
    p = max(2.0e4, min(0.95 * spec.p_crit_Pa, float(pressure_Pa)))
    inv_t = (1.0 / spec.t_sat_1atm_K) - (
        _GAS_R_MOL / (spec.h_fg_J_kg * spec.molar_mass_kg_mol)
    ) * math.log(p / _P_ATM)
    return max(0.6 * spec.t_sat_1atm_K, min(0.96 * spec.t_crit_K, 1.0 / max(1.0e-4, inv_t)))


def _boiling_htc(
    spec: CryoFluidSpec,
    *,
    dT_sat_K: float,
    d_inner_m: float,
    pressure_Pa: float,
    t_sat_K: float,
    mdot_bleed_kg_s: float,
) -> tuple[float, BoilingRegime]:
    """Compute cryogenic boiling HTC [W/(m^2*K)] across film, transition, nucleate, liquid."""
    rho_v = spec.rho_v_1atm_kg_m3 * (pressure_Pa / _P_ATM) * (spec.t_sat_1atm_K / t_sat_K)
    rho_v = max(0.3, min(0.45 * spec.rho_l_kg_m3, rho_v))

    q_chf_pool = (
        0.131
        * spec.h_fg_J_kg
        * math.sqrt(rho_v)
        * math.pow(
            spec.sigma_N_m * STANDARD_GRAVITY_M_S2 * (spec.rho_l_kg_m3 - rho_v),
            0.25,
        )
    )
    h_chf = q_chf_pool / max(1.0, spec.dT_chf_K)

    # Bromley horizontal-tube film boiling correlation with convective vapor enhancement
    h_fg_eff = spec.h_fg_J_kg + 0.5 * spec.cp_v_J_kgK * max(0.0, dT_sat_K)
    h_film_base = 0.62 * math.pow(
        (
            (spec.k_v_W_mK**3)
            * rho_v
            * max(10.0, spec.rho_l_kg_m3 - rho_v)
            * STANDARD_GRAVITY_M_S2
            * h_fg_eff
        )
        / max(1.0e-12, spec.mu_v_Pa_s * max(5.0, dT_sat_K) * max(4.0e-3, d_inner_m)),
        0.25,
    )
    vel_factor = 1.0 + 1.8 * (mdot_bleed_kg_s / 0.15)
    h_film = h_film_base * vel_factor

    if dT_sat_K <= 0.5:
        area = 0.25 * math.pi * d_inner_m * d_inner_m
        vel_l = mdot_bleed_kg_s / max(1.0e-6, spec.rho_l_kg_m3 * area)
        re_l = max(500.0, spec.rho_l_kg_m3 * vel_l * d_inner_m / spec.mu_l_Pa_s)
        pr_l = spec.cp_l_J_kgK * spec.mu_l_Pa_s / spec.k_l_W_mK
        nu_l = 0.023 * math.pow(re_l, 0.8) * math.pow(pr_l, 0.4) if re_l > 2300.0 else 4.36
        return (nu_l * spec.k_l_W_mK / d_inner_m), "LIQUID"

    if dT_sat_K > spec.dT_leidenfrost_K:
        return h_film, "FILM"

    if dT_sat_K > spec.dT_chf_K:
        frac = (dT_sat_K - spec.dT_chf_K) / max(1.0, spec.dT_leidenfrost_K - spec.dT_chf_K)
        log_h = (1.0 - frac) * math.log(max(50.0, h_chf)) + frac * math.log(max(50.0, h_film))
        return math.exp(log_h), "TRANSITION"

    # Nucleate boiling ramp up to CHF
    h_nb = max(h_film, h_chf * math.pow(dT_sat_K / spec.dT_chf_K, 0.65))
    return h_nb, "NUCLEATE"


def _thermal_properties_for_shock(
    material_id: MaterialId | str,
    *,
    temp_K: float,
    db_path: str | os.PathLike[str] | None,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(E_Pa, nu, alpha_1_K, sigma_y_Pa, rho_kg_m3, k_W_mK)`` for thermal shock."""
    mat_key = material_id.value if isinstance(material_id, MaterialId) else str(material_id)
    liner_match = LINER_MATERIALS.get(mat_key)
    try:
        props = get_material_props(mat_key, temp_K, db_path=db_path)
        e_pa = props.youngs_modulus_Pa
        nu = props.poisson_ratio
        alpha = props.thermal_expansion_per_K
        sig_y = props.yield_strength_Pa
        rho = props.density_kg_m3
        k_w_mk = (
            liner_match.k_W_mK
            if liner_match is not None
            else (16.0 if "SS" in mat_key or "Inconel" in mat_key else 120.0)
        )
        return e_pa, nu, alpha, sig_y, rho, k_w_mk
    except Exception:
        if liner_match is not None:
            return (
                1.25e11,
                0.31,
                1.65e-5,
                liner_match.yield_strength_Pa,
                liner_match.density_kg_m3,
                liner_match.k_W_mK,
            )
        return (1.93e11, 0.29, 1.65e-5, 2.15e8, 7950.0, 15.0)


def simulate_cryo_chilldown(
    config: CryoChilldownConfig | None = None,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> CryoChilldownResult:
    """Simulate pre-ignition LOX/LN2 chill-down time, boil-off mass, and thermal shock."""
    cfg = config or CryoChilldownConfig()
    spec = CRYO_FLUID_SPECS.get(cfg.cryo_fluid.upper())
    if spec is None:
        raise ValueError(f"Unsupported cryo_fluid '{cfg.cryo_fluid}'; choose 'LOX' or 'LN2'")

    t_sat = _sat_temp_cryo(spec, cfg.chill_pressure_Pa)

    e_line, nu_line, alpha_line, sig_y_line, rho_line, k_line = _thermal_properties_for_shock(
        cfg.line_material_id, temp_K=0.5 * (cfg.initial_wall_temp_K + t_sat), db_path=db_path
    )
    e_liner, nu_liner, alpha_liner, sig_y_liner, _rho_liner, k_liner = (
        _thermal_properties_for_shock(
            cfg.liner_material_id, temp_K=0.5 * (cfg.initial_wall_temp_K + t_sat), db_path=db_path
        )
    )

    cp_metal = 470.0  # J/(kg*K) effective cryogenic-integrated alloy specific heat
    d_in = max(4.0e-3, cfg.line_inner_diameter_m)
    area_wet = math.pi * d_in * cfg.line_length_m + 0.038  # line + manifold wet area
    vol_line_wall = (
        math.pi * (d_in + cfg.line_wall_thickness_m) * cfg.line_wall_thickness_m * cfg.line_length_m
    )
    total_cold_mass = vol_line_wall * rho_line + max(0.1, cfg.manifold_mass_kg)
    c_in = 0.42 * total_cold_mass * cp_metal
    c_out = 0.58 * total_cold_mass * cp_metal
    g_cond = (k_line * area_wet) / max(4.0e-4, 0.5 * cfg.line_wall_thickness_m)

    t_in = float(cfg.initial_wall_temp_K)
    t_out = float(cfg.initial_wall_temp_K)
    target_temp = t_sat + cfg.target_subcool_margin_K

    dt = max(0.05, float(cfg.dt_s))
    n_steps = max(10, math.ceil(cfg.max_duration_s / dt))

    t_hist: list[float] = [0.0]
    tin_hist: list[float] = [t_in]
    tout_hist: list[float] = [t_out]
    boil_hist: list[float] = [0.0]
    regime_hist: list[BoilingRegime] = [
        "FILM" if (t_in - t_sat) > spec.dT_leidenfrost_K else "LIQUID"
    ]

    boiloff_kg = 0.0
    max_cool_rate = 0.0
    peak_dT_wall = 0.0
    peak_sigma_inj = 0.0
    peak_sigma_liner = 0.0
    chilldown_done = False
    chilldown_t = float(cfg.max_duration_s)

    n_substeps = 10
    sub_dt = dt / float(n_substeps)

    for step in range(1, n_steps + 1):
        t_curr = step * dt
        step_cool_rate = 0.0
        regime: BoilingRegime = "FILM"

        for _ in range(n_substeps):
            dT_sat = t_in - t_sat
            h_b, regime = _boiling_htc(
                spec,
                dT_sat_K=dT_sat,
                d_inner_m=d_in,
                pressure_Pa=cfg.chill_pressure_Pa,
                t_sat_K=t_sat,
                mdot_bleed_kg_s=cfg.cryo_bleed_mdot_kg_s,
            )

            q_conv = h_b * area_wet * max(0.0, dT_sat)
            max_heat_bleed = cfg.cryo_bleed_mdot_kg_s * (
                spec.h_fg_J_kg + 0.45 * spec.cp_v_J_kgK * max(0.0, dT_sat)
            )
            q_conv = min(q_conv, 1.35 * max_heat_bleed)

            q_cond = g_cond * (t_out - t_in)
            dt_in_dt = (-q_conv + q_cond) / c_in
            dt_out_dt = (-q_cond) / c_out

            t_in_next = max(t_sat + 0.1, t_in + dt_in_dt * sub_dt)
            t_out_next = max(t_in_next, t_out + dt_out_dt * sub_dt)
            actual_q = ((t_in - t_in_next) * c_in + (t_out - t_out_next) * c_out) / sub_dt

            step_cool_rate = max(step_cool_rate, max(0.0, (t_in - t_in_next) / sub_dt))
            delta_wall = max(0.0, t_out_next - t_in_next)
            peak_dT_wall = max(peak_dT_wall, delta_wall)

            bi_inj = (h_b * cfg.injector_plate_thickness_m) / max(1.0, k_line)
            dT_inj = max(delta_wall, dT_sat * (bi_inj / (1.0 + bi_inj)) * 0.42)
            sigma_inj = (e_line * alpha_line * dT_inj) / max(0.1, 1.0 - nu_line)
            peak_sigma_inj = max(peak_sigma_inj, sigma_inj)

            bi_liner = (h_b * cfg.liner_thickness_m) / max(1.0, k_liner)
            dT_liner = dT_sat * (bi_liner / (1.0 + bi_liner)) * 0.48
            sigma_liner = (e_liner * alpha_liner * dT_liner) / max(0.1, 1.0 - nu_liner)
            peak_sigma_liner = max(peak_sigma_liner, sigma_liner)

            h_vap_eff = spec.h_fg_J_kg + 0.25 * spec.cp_v_J_kgK * max(0.0, dT_sat)
            boiloff_kg += max(0.0, actual_q / h_vap_eff) * sub_dt

            t_in = t_in_next
            t_out = t_out_next

        max_cool_rate = max(max_cool_rate, step_cool_rate)

        t_hist.append(t_curr)
        tin_hist.append(t_in)
        tout_hist.append(t_out)
        boil_hist.append(boiloff_kg)
        regime_hist.append(regime)

        if t_out <= target_temp:
            chilldown_done = True
            chilldown_t = t_curr
            break

    sf_inj = sig_y_line / max(1.0, peak_sigma_inj)
    sf_liner = sig_y_liner / max(1.0, peak_sigma_liner)
    sf_min = min(sf_inj, sf_liner)

    return CryoChilldownResult(
        cryo_fluid=spec.name,
        t_sat_K=t_sat,
        t_s=tuple(t_hist),
        t_inner_wall_K=tuple(tin_hist),
        t_outer_wall_K=tuple(tout_hist),
        boiloff_cumulative_kg=tuple(boil_hist),
        boiling_regime=tuple(regime_hist),
        chilldown_time_s=chilldown_t,
        chilldown_complete=chilldown_done,
        boiloff_mass_kg=boiloff_kg,
        max_wall_cooling_rate_K_s=max_cool_rate,
        peak_wall_delta_T_K=peak_dT_wall,
        peak_injector_thermal_shock_stress_Pa=peak_sigma_inj,
        peak_liner_thermal_shock_stress_Pa=peak_sigma_liner,
        injector_yield_strength_Pa=sig_y_line,
        liner_yield_strength_Pa=sig_y_liner,
        thermal_shock_safety_factor=sf_min,
        thermal_shock_ok=sf_min >= 1.15,
    )


def _valve_opening(
    t: float, t_open: float, ramp_open: float, t_close: float, ramp_close: float
) -> float:
    """Smooth S-curve valve opening factor in ``[0, 1]``."""
    if t < t_open:
        return 0.0
    if t < t_open + ramp_open:
        u = (t - t_open) / max(1.0e-4, ramp_open)
        return u * u * (3.0 - 2.0 * u)
    if t < t_close:
        return 1.0
    if t < t_close + ramp_close:
        u = 1.0 - (t - t_close) / max(1.0e-4, ramp_close)
        return max(0.0, u * u * (3.0 - 2.0 * u))
    return 0.0


def _moc_manifold_pressure_profile(
    t_grid: np.ndarray,
    *,
    t_open: float,
    ramp_open: float,
    t_close: float,
    ramp_close: float,
    p_steady_man_Pa: float,
    moc_t: np.ndarray,
    moc_p: np.ndarray,
    moc_p_steady: float,
) -> tuple[np.ndarray, float]:
    """Map MOC water-hammer acoustic waves onto pressurized upstream valve manifold."""
    n = len(t_grid)
    out = np.full(n, p_steady_man_Pa, dtype=np.float64)
    if len(moc_t) >= 2 and moc_p_steady > 1.0:
        moc_ratio = moc_p / moc_p_steady
        t_span_moc = float(moc_t[-1] - moc_t[0])
    else:
        moc_ratio = np.ones(2, dtype=np.float64)
        t_span_moc = 0.05

    for idx, t in enumerate(t_grid):
        surge_mult = 1.0
        if t_open <= t <= t_open + t_span_moc * 2.5:
            t_rel = (float(t) - t_open) % max(1.0e-4, t_span_moc)
            r_raw = float(np.interp(t_rel, moc_t, moc_ratio))
            damp = math.exp(-(float(t) - t_open) / max(0.03, ramp_open))
            surge_mult = 1.0 + (r_raw - 1.0) * damp * min(1.0, 0.08 / max(0.03, ramp_open))
        elif t_close <= t <= t_close + t_span_moc * 2.5:
            t_rel = (float(t) - t_close) % max(1.0e-4, t_span_moc)
            r_raw = float(np.interp(t_rel, moc_t, moc_ratio))
            damp = math.exp(-(float(t) - t_close) / max(0.03, ramp_close))
            surge_mult = 1.0 + 0.65 * (r_raw - 1.0) * damp
        out[idx] = max(1.01325e5, p_steady_man_Pa * surge_mult)

    peak_surge = float(np.max(out) / max(1.0e5, p_steady_man_Pa))
    return out, peak_surge


def simulate_ignition_and_shutdown(
    solution: PropulsionSolution,
    sequence: ValveSequenceSpec | None = None,
    *,
    feed_network: FeedNetworkAnalysis | None = None,
    chilldown: CryoChilldownResult | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> TransientStartupResult:
    """Couple valve sequencing & MOC feed hydraulics with chamber ignition/shutdown ODEs."""
    if solution.regime is not PropulsionRegime.LIQUID_REGEN:
        raise ValueError(
            f"Transient startup simulator requires LIQUID_REGEN solution, got {solution.regime}"
        )

    state = solution.state
    inj = state.liquid_injector
    rc = state.regen_cooling
    bal = state.ballistics
    assert inj is not None
    assert rc is not None
    assert bal is not None

    req: DesignRequirements = state.requirements
    lcfg = req.liquid_config or LiquidEngineConfig()
    pair_info: BipropellantPairInfo = get_bipropellant_pair_info(
        lcfg.propellant_pair_id, db_path=db_path
    )
    seq = sequence or ValveSequenceSpec(burn_duration_s=float(req.burn_time_s))

    net = feed_network or analyze_feed_network(solution, db_path=db_path)

    t_ox_close = (
        seq.t_ox_valve_close_s
        if seq.t_ox_valve_close_s is not None
        else seq.t_ox_valve_open_s + seq.burn_duration_s
    )
    t_fuel_close = (
        seq.t_fuel_valve_close_s if seq.t_fuel_valve_close_s is not None else t_ox_close + 0.08
    )
    t_end = max(t_ox_close, t_fuel_close) + seq.shutdown_ramp_s + seq.post_shutdown_tail_s
    dt = max(0.0005, min(0.005, float(seq.dt_s)))
    t_grid = np.arange(0.0, t_end + 0.5 * dt, dt, dtype=np.float64)

    ox_fluid = _resolve_fluid_spec(pair_info.oxidizer_name, pair_info.oxidizer_density_kg_m3)
    fuel_fluid = _resolve_fluid_spec(pair_info.fuel_name, pair_info.fuel_density_kg_m3)

    moc_ox = simulate_valve_moc_transient(
        fluid=ox_fluid,
        mdot_steady_kg_s=inj.mdot_ox_kg_s,
        pipe_diameter_m=net.oxidizer.pipe_diameter_m,
        pipe_length_m=net.oxidizer.pipe_length_m,
        upstream_pressure_Pa=net.oxidizer.cascade_pressures_Pa[-2] + 1.0e5,
        downstream_pressure_Pa=float(bal.avg_chamber_pressure_Pa) + inj.delta_p_inj_Pa,
        transient_duration_s=max(0.02, min(0.35, seq.ox_ramp_s)),
    )
    moc_fuel = simulate_valve_moc_transient(
        fluid=fuel_fluid,
        mdot_steady_kg_s=inj.mdot_fuel_kg_s,
        pipe_diameter_m=net.fuel.pipe_diameter_m,
        pipe_length_m=net.fuel.pipe_length_m,
        upstream_pressure_Pa=net.fuel.cascade_pressures_Pa[-2] + 1.0e5,
        downstream_pressure_Pa=float(bal.avg_chamber_pressure_Pa)
        + inj.delta_p_inj_Pa
        + rc.coolant_pressure_drop_Pa,
        transient_duration_s=max(0.02, min(0.35, seq.fuel_ramp_s)),
    )

    pc_nom = float(bal.avg_chamber_pressure_Pa)
    p_man_fuel_nom = pc_nom + inj.delta_p_inj_Pa
    p_man_ox_nom = pc_nom + inj.delta_p_inj_Pa

    p_man_fuel, fuel_surge = _moc_manifold_pressure_profile(
        t_grid,
        t_open=seq.t_fuel_valve_open_s,
        ramp_open=seq.fuel_ramp_s,
        t_close=t_fuel_close,
        ramp_close=seq.shutdown_ramp_s,
        p_steady_man_Pa=p_man_fuel_nom,
        moc_t=moc_fuel.t_s,
        moc_p=moc_fuel.P_manifold_Pa,
        moc_p_steady=moc_fuel.P_steady_Pa,
    )
    p_man_ox, ox_surge = _moc_manifold_pressure_profile(
        t_grid,
        t_open=seq.t_ox_valve_open_s,
        ramp_open=seq.ox_ramp_s,
        t_close=t_ox_close,
        ramp_close=seq.shutdown_ramp_s,
        p_steady_man_Pa=p_man_ox_nom,
        moc_t=moc_ox.t_s,
        moc_p=moc_ox.P_manifold_Pa,
        moc_p_steady=moc_ox.P_steady_Pa,
    )

    c_star_eff = float(solution.extra.get("c_star_eff_m_s", 1650.0))
    t_flame_nom = float(solution.extra.get("flame_temp_K", 3200.0))
    gamma = float(solution.extra.get("gamma", 1.22))
    assert state.nozzle is not None
    assert state.casing is not None
    r_throat = state.nozzle.throat_diameter_m * 0.5
    area_throat = math.pi * r_throat * r_throat
    vol_chamber = max(1.0e-5, lcfg.l_star_m * area_throat)
    of_nom = float(solution.extra.get("of_ratio", lcfg.of_ratio))
    r_specific = (
        c_star_eff
        * c_star_eff
        * gamma
        * math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (gamma - 1.0))
    ) / max(400.0, t_flame_nom)

    t_cool_in = float(rc.coolant_inlet_temp_K)
    t_wall_steady = float(rc.peak_hot_wall_temp_K)
    # Effective thermal inertia of inner hot wall layer [J/K]
    c_wall = max(80.0, 2.5e3 * (2.0 * math.pi * (0.5 * state.casing.inner_diameter_m) * 0.14))
    q_steady = max(1.0e4, float(rc.peak_heat_flux_W_m2) * 0.008)
    ua_cool_nom = q_steady / max(30.0, t_wall_steady - t_cool_in)

    n = len(t_grid)
    pc_arr = np.empty(n, dtype=np.float64)
    tw_arr = np.empty(n, dtype=np.float64)
    dtw_arr = np.empty(n, dtype=np.float64)
    mdot_f_arr = np.empty(n, dtype=np.float64)
    mdot_o_arr = np.empty(n, dtype=np.float64)
    of_arr = np.empty(n, dtype=np.float64)

    p_c = _P_ATM
    t_w = 293.15
    m_f_accum = 0.0
    m_o_accum = 0.0
    lit = False
    t_lightoff = seq.t_igniter_start_s
    flame_hold_threshold = 0.015 * (inj.mdot_fuel_kg_s + inj.mdot_ox_kg_s) * 0.02

    for idx, t_val in enumerate(t_grid):
        t = float(t_val)
        u_f = _valve_opening(
            t, seq.t_fuel_valve_open_s, seq.fuel_ramp_s, t_fuel_close, seq.shutdown_ramp_s
        )
        u_o = _valve_opening(
            t, seq.t_ox_valve_open_s, seq.ox_ramp_s, t_ox_close, seq.shutdown_ramp_s
        )

        dp_f = max(0.0, float(p_man_fuel[idx]) - p_c)
        dp_o = max(0.0, float(p_man_ox[idx]) - p_c)
        # Cavitating venturi + line resistance limits unchoked excess over steady flow into low Pc
        f_head = min(1.18, math.sqrt(dp_f / max(1.0e4, inj.delta_p_inj_Pa)))
        o_head = min(1.18, math.sqrt(dp_o / max(1.0e4, inj.delta_p_inj_Pa)))
        mdot_f = inj.mdot_fuel_kg_s * u_f * f_head
        mdot_o = inj.mdot_ox_kg_s * u_o * o_head
        mdot_tot_in = mdot_f + mdot_o

        igniter_on = seq.t_igniter_start_s <= t <= seq.t_igniter_end_s
        mdot_igniter = 0.025 * (inj.mdot_fuel_kg_s + inj.mdot_ox_kg_s) if igniter_on else 0.0

        if not lit:
            # Propellant pools into chamber until both phases meet active igniter
            m_f_accum = max(0.0, m_f_accum + mdot_f * dt - 0.15 * m_f_accum * dt / 0.05)
            m_o_accum = max(0.0, m_o_accum + mdot_o * dt - 0.15 * m_o_accum * dt / 0.05)
            if igniter_on and m_f_accum > flame_hold_threshold and m_o_accum > flame_hold_threshold:
                lit = True
                t_lightoff = t

        mdot_accum_burn = 0.0
        pool_of_spike = 1.0
        if lit and (m_f_accum > 1.0e-7 or m_o_accum > 1.0e-7):
            tau_deflag = 0.012
            burn_f = min(m_f_accum, (m_f_accum / tau_deflag) * dt)
            burn_o = min(m_o_accum, (m_o_accum / tau_deflag) * dt)
            pool_of = burn_o / max(1.0e-7, burn_f)
            # Ox-rich or large delayed propellant pools detonate with high pressure spike
            excess_pool = max(
                0.0, (m_f_accum + m_o_accum) / (0.04 * (inj.mdot_fuel_kg_s + inj.mdot_ox_kg_s))
            )
            stoich_severity = (1.65 if pool_of > 1.15 * of_nom else 1.05) * min(
                2.2, 0.9 + 0.65 * excess_pool
            )
            mdot_accum_burn = stoich_severity * (burn_f + burn_o) / dt
            pool_of_spike = 1.28 if (pool_of > 1.20 * of_nom and excess_pool > 0.4) else 1.02
            m_f_accum = max(0.0, m_f_accum - burn_f)
            m_o_accum = max(0.0, m_o_accum - burn_o)

        cur_of = mdot_o / max(1.0e-5, mdot_f) if (mdot_f > 1.0e-5 and mdot_o > 1.0e-5) else 0.0

        # Extinguish flame cleanly during shutdown once oxidizer valve closes and pool depletes
        if lit and t >= t_ox_close and mdot_o <= 0.02 * inj.mdot_ox_kg_s and m_o_accum <= 1.0e-6:
            lit = False

        if lit:
            rel_of = cur_of / max(0.2, of_nom) if cur_of > 0.0 else 0.35
            eta_of = math.exp(-0.45 * ((rel_of - 1.0) ** 2))
            t_gas = max(900.0, t_flame_nom * (0.50 + 0.50 * eta_of) * pool_of_spike)
            c_star_inst = max(750.0, c_star_eff * (0.55 + 0.45 * eta_of))
            mdot_gen = mdot_tot_in + mdot_accum_burn + mdot_igniter
            ox_rich_factor = 1.0 + 0.45 * max(0.0, rel_of - 1.25)
        else:
            t_gas = 1450.0 if igniter_on else 320.0
            c_star_inst = 950.0 if igniter_on else 360.0
            mdot_gen = 0.25 * mdot_tot_in + mdot_igniter
            ox_rich_factor = 1.0

        # Unconditionally stable exponential-Euler integration of stiff chamber pressure ODE
        g_char = (r_specific * t_gas) / vol_chamber
        b_rate = g_char * (area_throat / max(250.0, c_star_inst))
        p_eq = max(_P_ATM, _P_ATM + (mdot_gen * max(250.0, c_star_inst)) / area_throat)
        p_c = max(_P_ATM, p_eq + (p_c - p_eq) * math.exp(-b_rate * dt))

        # Transient Bartz hot-wall heating vs liquid jacket cooling (exponential-Euler)
        q_hot_now = (
            q_steady
            * math.pow(p_c / max(1.0e5, pc_nom), 0.8)
            * (t_gas / t_flame_nom)
            * ox_rich_factor
        )
        if not lit:
            q_hot_now *= 0.12 if igniter_on else 0.02
        cool_mult = math.pow(max(0.05, mdot_f / max(1.0e-4, inj.mdot_fuel_kg_s)), 0.8)
        ua_now = ua_cool_nom * cool_mult
        t_eq = t_cool_in + q_hot_now / max(1.0, ua_now)
        t_w_next = max(t_cool_in, t_eq + (t_w - t_eq) * math.exp(-(ua_now / c_wall) * dt))
        dt_w_dt = (t_w_next - t_w) / dt
        t_w = t_w_next

        pc_arr[idx] = p_c
        tw_arr[idx] = t_w
        dtw_arr[idx] = dt_w_dt
        mdot_f_arr[idx] = mdot_f
        mdot_o_arr[idx] = mdot_o
        of_arr[idx] = cur_of

    pc_peak = float(np.max(pc_arr))
    overshoot = pc_peak / max(1.0e5, pc_nom)
    startup_end = (
        max(seq.t_ox_valve_open_s + seq.ox_ramp_s, seq.t_fuel_valve_open_s + seq.fuel_ramp_s) + 0.15
    )

    startup_mask = t_grid <= startup_end
    peak_startup_of = float(np.max(of_arr[startup_mask])) if np.any(startup_mask) else of_nom

    ox_lead = seq.t_ox_valve_open_s < (seq.t_fuel_valve_open_s - 0.005)
    delayed_igniter = seq.t_igniter_start_s > (
        max(seq.t_fuel_valve_open_s, seq.t_ox_valve_open_s) + 0.03
    )

    classification: IgnitionClassification
    if ox_lead and (overshoot >= 1.15 or peak_startup_of > 1.38 * of_nom):
        classification = "OX_RICH_HARD_START"
        hard_start = True
    elif delayed_igniter and overshoot >= 1.18:
        classification = "IGNITION_DELAY_HARD_START"
        hard_start = True
    elif overshoot >= 1.25:
        classification = "FUEL_RICH_HARD_START"
        hard_start = True
    else:
        classification = "FUEL_RICH_SMOOTH"
        hard_start = False

    # Shutdown tail-off impulse [N*s]
    shutdown_mask = t_grid >= t_ox_close
    if np.any(shutdown_mask):
        cf_eff = float(bal.avg_thrust_N) / max(1.0, pc_nom * area_throat)
        f_tail = cf_eff * np.maximum(0.0, pc_arr[shutdown_mask] - _P_ATM) * area_throat
        tail_impulse = float(np.trapezoid(f_tail, t_grid[shutdown_mask]))
    else:
        tail_impulse = 0.0

    return TransientStartupResult(
        sequence=seq,
        t_s=tuple(float(v) for v in t_grid),
        pc_Pa=tuple(float(v) for v in pc_arr),
        t_wall_K=tuple(float(v) for v in tw_arr),
        dt_dt_K_s=tuple(float(v) for v in dtw_arr),
        mdot_fuel_kg_s=tuple(float(v) for v in mdot_f_arr),
        mdot_ox_kg_s=tuple(float(v) for v in mdot_o_arr),
        of_ratio=tuple(float(v) for v in of_arr),
        p_manifold_fuel_Pa=tuple(float(v) for v in p_man_fuel),
        p_manifold_ox_Pa=tuple(float(v) for v in p_man_ox),
        pc_nominal_Pa=pc_nom,
        pc_peak_transient_Pa=pc_peak,
        ignition_overshoot_ratio=overshoot,
        t_lightoff_s=float(t_lightoff),
        startup_phase_end_s=float(startup_end),
        shutdown_phase_start_s=float(t_ox_close),
        hard_start_detected=hard_start,
        ignition_classification=classification,
        peak_wall_temp_K=float(np.max(tw_arr)),
        max_dt_dt_K_s=float(np.max(np.abs(dtw_arr))),
        ox_moc_surge_ratio=ox_surge,
        fuel_moc_surge_ratio=fuel_surge,
        shutdown_tailoff_impulse_N_s=tail_impulse,
        chilldown=chilldown,
    )


def optimize_valve_ramp_sequence(
    solution: PropulsionSolution,
    *,
    baseline: TransientStartupResult | None = None,
    feed_network: FeedNetworkAnalysis | None = None,
    chilldown: CryoChilldownResult | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ValveOptimizationResult:
    """Optimize fuel-lead timing and S-curve valve ramps to suppress hard-start spikes."""
    net = feed_network or analyze_feed_network(solution, db_path=db_path)
    base_res = baseline or simulate_ignition_and_shutdown(
        solution,
        ValveSequenceSpec(
            t_igniter_start_s=0.22,
            t_igniter_end_s=0.60,
            t_fuel_valve_open_s=0.14,
            t_ox_valve_open_s=0.08,
            fuel_ramp_s=0.04,
            ox_ramp_s=0.04,
            burn_duration_s=float(solution.state.requirements.burn_time_s),
        ),
        feed_network=net,
        chilldown=chilldown,
        db_path=db_path,
    )

    burn_s = float(solution.state.requirements.burn_time_s)
    best_res: TransientStartupResult | None = None
    best_score = 1.0e12
    best_lead = 0.04
    best_fr = 0.14
    best_or = 0.16
    eval_count = 0

    for lead_s in (0.02, 0.04, 0.06, 0.08):
        for ramp_f in (0.12, 0.18, 0.24):
            for ramp_o in (0.14, 0.20, 0.26):
                t_f_open = 0.10
                t_o_open = t_f_open + lead_s
                cand_seq = ValveSequenceSpec(
                    t_igniter_start_s=0.04,
                    t_igniter_end_s=t_o_open + 0.40,
                    t_fuel_valve_open_s=t_f_open,
                    t_ox_valve_open_s=t_o_open,
                    fuel_ramp_s=ramp_f,
                    ox_ramp_s=ramp_o,
                    burn_duration_s=burn_s,
                )
                res = simulate_ignition_and_shutdown(
                    solution,
                    cand_seq,
                    feed_network=net,
                    chilldown=chilldown,
                    db_path=db_path,
                )
                eval_count += 1
                penalty = 10.0 if res.hard_start_detected else 0.0
                score = (
                    penalty
                    + 5.0 * max(0.0, res.ignition_overshoot_ratio - 1.05)
                    + 0.4 * abs(res.ignition_overshoot_ratio - 1.0)
                    + 0.15 * (ramp_f + ramp_o)
                    + 0.10 * max(0.0, max(res.ox_moc_surge_ratio, res.fuel_moc_surge_ratio) - 1.15)
                )
                if score < best_score:
                    best_score = score
                    best_res = res
                    best_lead = lead_s
                    best_fr = ramp_f
                    best_or = ramp_o

    assert best_res is not None
    base_excess = max(1.0e-4, base_res.ignition_overshoot_ratio - 1.0)
    opt_excess = max(0.0, best_res.ignition_overshoot_ratio - 1.0)
    reduction_pct = (
        100.0
        * (base_res.pc_peak_transient_Pa - best_res.pc_peak_transient_Pa)
        / base_res.pc_peak_transient_Pa
        if base_res.ignition_overshoot_ratio <= 1.02
        else 100.0 * (base_excess - opt_excess) / base_excess
    )

    return ValveOptimizationResult(
        baseline=base_res,
        optimized=best_res,
        optimal_fuel_lead_s=best_lead,
        optimal_fuel_ramp_s=best_fr,
        optimal_ox_ramp_s=best_or,
        overshoot_reduction_pct=reduction_pct,
        candidates_evaluated=eval_count,
    )
