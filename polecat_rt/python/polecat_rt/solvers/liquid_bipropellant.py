"""Liquid bipropellant chamber sizing, injector design, and 1D regenerative cooling solver.

Sizes:
1. **Combustion Chamber & Rao Nozzle:** Solves throat area ``A_t``, expansion
   ratio ``A_e / A_t``, chamber volume ``V_c = L* * A_t``, contraction ratio
   ``A_c / A_t``, and smooth Rao parabolic bell contour.
2. **Injector Plate:** Sizes either an ``IMPINGING_DOUBLET`` or ``COAXIAL_SWIRL``
   element array meeting ``delta_P_inj = 0.18 * P_c`` stiffness against chugging.
3. **1D Counter-Flow Regenerative Cooling Channels:** Marches from nozzle exit
   counter-flow to the injector face along axial stations ``x``, balancing Bartz
   hot-gas heat flux ``q_gas(x)`` through inner liner conduction ``k_wall`` into
   Dittus-Boelter fuel coolant convection, sizing channel width, height, rib
   thickness (``>= 0.7 mm``), and helical twist so ``T_wall_hot < 0.75 * T_melt``
   and coolant remains safely subcooled below its local boiling point.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, cast

if TYPE_CHECKING:
    from polecat_rt.daq.cold_flow import ColdFlowHydraulicCalibration
    from polecat_rt.reasoning.empirical_law_learner import EmpiricalLawBundle

import numpy as np
import numpy.typing as npt

from polecat_rt.config import (
    BallisticsResult,
    CADGeometryDescriptor,
    CasingGeometry,
    DesignRequirements,
    EngineState,
    InjectorType,
    LiquidEngineConfig,
    LiquidInjectorGeometry,
    MassBudget,
    PropellantPairId,
    PropulsionRegime,
    RegenCoolingResult,
    StructuralResult,
)
from polecat_rt.database import (
    BipropellantPairInfo,
    BipropellantThermochem,
    get_bipropellant_pair_info,
    get_bipropellant_thermochem,
    get_material_props,
)
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    STANDARD_GRAVITY_M_S2,
    size_nozzle,
)
from polecat_rt.solvers.base_propulsion import (
    PropulsionBackend,
    PropulsionSolution,
    build_rao_contour_points,
)
from polecat_rt.solvers.engine_cycles import solve_engine_cycle
from polecat_rt.solvers.fasteners_threads import solve_closure_mechanics

__all__ = [
    "INJECTOR_STIFFNESS_TARGET",
    "LINER_MATERIALS",
    "MAX_HOT_WALL_MELT_FRACTION",
    "MIN_COOLANT_BOILING_MARGIN_K",
    "MIN_LPBF_RIB_THICKNESS_M",
    "LinerAlloySpec",
    "LiquidBipropellantBackend",
    "TwoPhaseCoolingProfile",
    "size_liquid_injector",
    "solve_liquid_bipropellant",
    "solve_regen_cooling_1d",
    "solve_regen_cooling_two_phase",
]


@dataclass(frozen=True, slots=True)
class TwoPhaseCoolingProfile:
    """Axial two-phase coolant boiling, ONB, and Tong/Sieder-Tate CHF diagnostics."""

    coolant_id: str
    x_m: FloatArray
    t_cool_K: FloatArray
    t_sat_K: FloatArray
    t_onb_K: FloatArray
    t_wall_hot_K: FloatArray
    t_wall_cool_K: FloatArray
    p_cool_Pa: FloatArray
    v_cool_m_s: FloatArray
    x_vapor: FloatArray
    x_equilibrium: FloatArray
    h_c_W_m2K: FloatArray
    q_wall_W_m2: FloatArray
    q_chf_W_m2: FloatArray
    chf_ratio: FloatArray
    nucleate_boiling_active: tuple[bool, ...]
    burnout_risk_stations: tuple[int, ...]
    flags: tuple[str, ...]
    chf_burnout_risk: bool
    nucleate_boiling_onset_detected: bool
    max_vapor_quality: float
    peak_chf_ratio: float
    min_chf_margin_ratio: float
    worst_chf_station_idx: int
    worst_chf_x_m: float
    total_pressure_drop_Pa: float
    recommended_channel_width_scale: float
    recommended_channel_width_m: float
    recommended_helical_twist_deg: float
    recommendation_summary: str


class _PyTwoPhaseSolutionProto(Protocol):
    x_m: list[float]
    t_cool_k: list[float]
    t_sat_k: list[float]
    t_onb_k: list[float]
    t_wall_hot_k: list[float]
    t_wall_cool_k: list[float]
    p_cool_pa: list[float]
    v_cool_m_s: list[float]
    x_vapor: list[float]
    x_equilibrium: list[float]
    h_c_w_m2k: list[float]
    q_wall_w_m2: list[float]
    q_chf_w_m2: list[float]
    chf_ratio: list[float]
    nucleate_boiling_active: list[bool]
    burnout_risk_stations: list[int]
    flags: list[str]
    chf_burnout_risk: bool
    nucleate_boiling_onset_detected: bool
    max_vapor_quality: float
    peak_chf_ratio: float
    min_chf_margin_ratio: float
    worst_chf_station_idx: int
    worst_chf_x_m: float
    total_pressure_drop_pa: float
    recommended_channel_width_scale: float
    recommended_channel_width_m: float
    recommended_helical_twist_deg: float
    recommendation_summary: str


class _TwoPhaseCoreProto(Protocol):
    def solve_two_phase_regen_cooling(
        self,
        x_m: list[float],
        r_inner_m: list[float],
        h_g_w_m2k: list[float],
        t_aw_k: list[float],
        channel_count: int,
        channel_width_m: list[float],
        channel_height_m: float,
        liner_thickness_m: float,
        liner_k_w_mk: float,
        helical_twist_deg: float,
        mdot_coolant_kg_s: float,
        inlet_temp_k: float,
        inlet_pressure_pa: float,
        coolant_id: str,
        surface_roughness_m: float,
        chf_risk_fraction: float,
    ) -> _PyTwoPhaseSolutionProto: ...


def solve_regen_cooling_two_phase(
    *,
    x_m: npt.ArrayLike,
    r_inner_m: npt.ArrayLike,
    h_g_W_m2K: npt.ArrayLike,
    t_aw_K: npt.ArrayLike,
    channel_count: int,
    channel_width_m: float | npt.ArrayLike,
    channel_height_m: float,
    liner_thickness_m: float,
    liner_material: LinerAlloySpec | str = "CuCrZr",
    helical_twist_deg: float = 0.0,
    mdot_coolant_kg_s: float = 1.0,
    inlet_temp_K: float = 293.15,
    inlet_pressure_Pa: float = 3.5e6,
    coolant_name: str = "RP-1",
    surface_roughness_m: float = 6.0e-6,
    chf_risk_fraction: float = 0.75,
) -> TwoPhaseCoolingProfile:
    """Evaluate 1D counter-flow two-phase boiling & Tong/Sieder-Tate CHF via Rust kernel."""
    import polecat_rt_core

    core = cast(_TwoPhaseCoreProto, polecat_rt_core)

    x_arr = np.asarray(x_m, dtype=np.float64).ravel()
    r_arr = np.asarray(r_inner_m, dtype=np.float64).ravel()
    hg_arr = np.asarray(h_g_W_m2K, dtype=np.float64).ravel()
    taw_arr = np.asarray(t_aw_K, dtype=np.float64).ravel()
    if np.ndim(channel_width_m) == 0:
        w_arr = np.full(len(x_arr), float(cast(float, channel_width_m)), dtype=np.float64)
    else:
        w_arr = np.asarray(channel_width_m, dtype=np.float64).ravel()

    liner_spec = (
        liner_material
        if isinstance(liner_material, LinerAlloySpec)
        else LINER_MATERIALS.get(liner_material, LINER_MATERIALS["CuCrZr"])
    )

    sol = core.solve_two_phase_regen_cooling(
        x_arr.tolist(),
        r_arr.tolist(),
        hg_arr.tolist(),
        taw_arr.tolist(),
        int(channel_count),
        w_arr.tolist(),
        float(channel_height_m),
        float(liner_thickness_m),
        float(liner_spec.k_W_mK),
        float(helical_twist_deg),
        float(mdot_coolant_kg_s),
        float(inlet_temp_K),
        float(inlet_pressure_Pa),
        str(coolant_name),
        float(surface_roughness_m),
        float(chf_risk_fraction),
    )

    return TwoPhaseCoolingProfile(
        coolant_id=str(coolant_name),
        x_m=np.asarray(sol.x_m, dtype=np.float64),
        t_cool_K=np.asarray(sol.t_cool_k, dtype=np.float64),
        t_sat_K=np.asarray(sol.t_sat_k, dtype=np.float64),
        t_onb_K=np.asarray(sol.t_onb_k, dtype=np.float64),
        t_wall_hot_K=np.asarray(sol.t_wall_hot_k, dtype=np.float64),
        t_wall_cool_K=np.asarray(sol.t_wall_cool_k, dtype=np.float64),
        p_cool_Pa=np.asarray(sol.p_cool_pa, dtype=np.float64),
        v_cool_m_s=np.asarray(sol.v_cool_m_s, dtype=np.float64),
        x_vapor=np.asarray(sol.x_vapor, dtype=np.float64),
        x_equilibrium=np.asarray(sol.x_equilibrium, dtype=np.float64),
        h_c_W_m2K=np.asarray(sol.h_c_w_m2k, dtype=np.float64),
        q_wall_W_m2=np.asarray(sol.q_wall_w_m2, dtype=np.float64),
        q_chf_W_m2=np.asarray(sol.q_chf_w_m2, dtype=np.float64),
        chf_ratio=np.asarray(sol.chf_ratio, dtype=np.float64),
        nucleate_boiling_active=tuple(bool(v) for v in sol.nucleate_boiling_active),
        burnout_risk_stations=tuple(int(i) for i in sol.burnout_risk_stations),
        flags=tuple(str(f) for f in sol.flags),
        chf_burnout_risk=bool(sol.chf_burnout_risk),
        nucleate_boiling_onset_detected=bool(sol.nucleate_boiling_onset_detected),
        max_vapor_quality=float(sol.max_vapor_quality),
        peak_chf_ratio=float(sol.peak_chf_ratio),
        min_chf_margin_ratio=float(sol.min_chf_margin_ratio),
        worst_chf_station_idx=int(sol.worst_chf_station_idx),
        worst_chf_x_m=float(sol.worst_chf_x_m),
        total_pressure_drop_Pa=float(sol.total_pressure_drop_pa),
        recommended_channel_width_scale=float(sol.recommended_channel_width_scale),
        recommended_channel_width_m=float(sol.recommended_channel_width_m),
        recommended_helical_twist_deg=float(sol.recommended_helical_twist_deg),
        recommendation_summary=str(sol.recommendation_summary),
    )


FloatArray = npt.NDArray[np.float64]

INJECTOR_STIFFNESS_TARGET: Final[float] = 0.18
MAX_HOT_WALL_MELT_FRACTION: Final[float] = 0.75
MIN_COOLANT_BOILING_MARGIN_K: Final[float] = 15.0
MIN_LPBF_RIB_THICKNESS_M: Final[float] = 0.70e-3


@dataclass(frozen=True, slots=True)
class LinerAlloySpec:
    """Thermal conductivity, melting point, and structural yield of chamber liner alloys."""

    name: str
    k_W_mK: float
    T_melt_K: float
    density_kg_m3: float
    yield_strength_Pa: float


LINER_MATERIALS: Final[dict[str, LinerAlloySpec]] = {
    "CuCrZr": LinerAlloySpec(
        name="CuCrZr (GRCop-42 / C18150)",
        k_W_mK=315.0,
        T_melt_K=1350.0,
        density_kg_m3=8900.0,
        yield_strength_Pa=260.0e6,
    ),
    "GRCop-42": LinerAlloySpec(
        name="GRCop-42 Copper-Chrome-Niobium",
        k_W_mK=320.0,
        T_melt_K=1356.0,
        density_kg_m3=8850.0,
        yield_strength_Pa=240.0e6,
    ),
    "Inconel_625": LinerAlloySpec(
        name="Inconel 625 (LPBF Superalloy)",
        k_W_mK=18.0,
        T_melt_K=1563.0,
        density_kg_m3=8440.0,
        yield_strength_Pa=410.0e6,
    ),
    "SS_304L": LinerAlloySpec(
        name="Stainless Steel 304L",
        k_W_mK=19.5,
        T_melt_K=1673.0,
        density_kg_m3=8000.0,
        yield_strength_Pa=215.0e6,
    ),
    "SS_316L": LinerAlloySpec(
        name="Stainless Steel 316L",
        k_W_mK=20.0,
        T_melt_K=1673.0,
        density_kg_m3=7990.0,
        yield_strength_Pa=240.0e6,
    ),
    "SS_17_4_PH": LinerAlloySpec(
        name="17-4 PH Stainless (H900)",
        k_W_mK=22.5,
        T_melt_K=1673.0,
        density_kg_m3=7750.0,
        yield_strength_Pa=1050.0e6,
    ),
    "CuCrZr_Inconel625_Bimetallic": LinerAlloySpec(
        name="CuCrZr Inner Liner / Inconel 625 Jacket",
        k_W_mK=295.0,
        T_melt_K=1350.0,
        density_kg_m3=8750.0,
        yield_strength_Pa=410.0e6,
    ),
    "Al6061_SiC_MMC": LinerAlloySpec(
        name="Al 6061 / 25% SiC Metal Matrix Composite",
        k_W_mK=175.0,
        T_melt_K=920.0,
        density_kg_m3=2840.0,
        yield_strength_Pa=385.0e6,
    ),
    "Ti6Al4V_Al_Clad": LinerAlloySpec(
        name="Ti-6Al-4V / Al Clad Bimetallic",
        k_W_mK=42.0,
        T_melt_K=1873.0,
        density_kg_m3=4150.0,
        yield_strength_Pa=860.0e6,
    ),
    "Al_6061_T6": LinerAlloySpec(
        name="Aluminum 6061-T6",
        k_W_mK=167.0,
        T_melt_K=855.0,
        density_kg_m3=2700.0,
        yield_strength_Pa=240.0e6,
    ),
}


def _resolve_liner_spec(name: str) -> LinerAlloySpec:
    if name in LINER_MATERIALS:
        return LINER_MATERIALS[name]
    return LINER_MATERIALS["CuCrZr"]


def size_liquid_injector(
    *,
    injector_type: InjectorType,
    chamber_pressure_Pa: float,
    chamber_inner_radius_m: float,
    mdot_total_kg_s: float,
    of_ratio: float,
    pair_info: BipropellantPairInfo,
    cd_ox_override: float | None = None,
    cd_fuel_override: float | None = None,
    dp_scale: float = 1.0,
) -> LiquidInjectorGeometry:
    """Size impinging doublet or coaxial swirl injector plate with ``dP_inj = 0.18 * Pc``."""
    delta_p_nominal = INJECTOR_STIFFNESS_TARGET * float(chamber_pressure_Pa)
    delta_p = delta_p_nominal * float(dp_scale)
    mdot_fuel = float(mdot_total_kg_s) / (1.0 + float(of_ratio))
    mdot_ox = float(mdot_total_kg_s) - mdot_fuel

    if injector_type is InjectorType.IMPINGING_DOUBLET:
        cd_ox, cd_fuel = 0.72, 0.72
        fuel_per_elem = 2
    else:
        cd_ox, cd_fuel = 0.65, 0.58
        fuel_per_elem = 1
    if cd_ox_override is not None:
        cd_ox = float(cd_ox_override)
    if cd_fuel_override is not None:
        cd_fuel = float(cd_fuel_override)

    # Start with element count proportional to injector face area, bounded to ensure
    # individual orifice diameters stay manufacturable (>= 0.45 mm).
    face_area_cm2 = math.pi * (chamber_inner_radius_m * 100.0) ** 2
    target_n = int(max(12, min(64, round(1.8 * face_area_cm2))))
    if target_n % 2 == 1:
        target_n += 1

    rho_ox = pair_info.oxidizer_density_kg_m3
    rho_f = pair_info.fuel_density_kg_m3
    min_d_m = 0.45e-3

    n_elem = target_n
    d_ox_m = 0.0
    d_fuel_m = 0.0
    while n_elem >= 6:
        a_ox_elem = (mdot_ox / n_elem) / (cd_ox * math.sqrt(2.0 * rho_ox * delta_p))
        a_f_elem = (mdot_fuel / (n_elem * fuel_per_elem)) / (
            cd_fuel * math.sqrt(2.0 * rho_f * delta_p)
        )
        d_ox_m = math.sqrt(4.0 * a_ox_elem / math.pi)
        d_fuel_m = math.sqrt(4.0 * a_f_elem / math.pi)
        if min(d_ox_m, d_fuel_m) >= min_d_m or n_elem <= 8:
            break
        n_elem = max(6, n_elem - 4)

    return LiquidInjectorGeometry(
        injector_type=injector_type,
        element_count=n_elem,
        orifice_d_ox_m=d_ox_m,
        orifice_d_fuel_m=d_fuel_m,
        delta_p_inj_Pa=delta_p,
        stiffness_ratio=delta_p / float(chamber_pressure_Pa),
        mdot_ox_kg_s=mdot_ox,
        mdot_fuel_kg_s=mdot_fuel,
        cd_ox=cd_ox,
        cd_fuel=cd_fuel,
    )


def _evaluate_channel_march(
    *,
    x_m: FloatArray,
    r_m: FloatArray,
    z_throat_m: float,
    chamber_pressure_Pa: float,
    thermochem: BipropellantThermochem,
    pair_info: BipropellantPairInfo,
    liner: LinerAlloySpec,
    mdot_fuel_kg_s: float,
    r_throat_m: float,
    r_fillet_factor: float,
    n_channels: int,
    h_ch_m: float,
    t_liner_m: float,
    helical_twist_deg: float,
    coolant_inlet_temp_K: float,
    c_star_eff_m_s: float,
    f_darcy_multiplier: float = 1.0,
    f_darcy_override: float | None = None,
    hg_empirical_scale: float = 1.0,
) -> tuple[
    RegenCoolingResult,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Run one 1D exit-to-injector counter-flow march for a trial channel sizing."""
    from polecat_rt.external_solvers.thermal_coupling import compute_bartz_htc

    n_pts = len(x_m)
    cos_helix = math.cos(math.radians(helical_twist_deg))
    rho_c = pair_info.fuel_density_kg_m3
    cp_c = pair_info.coolant_cp_J_kgK
    k_c = pair_info.coolant_k_W_mK
    mu_c = pair_info.coolant_mu_Pa_s
    pr_c = (mu_c * cp_c) / k_c

    area_t = math.pi * r_throat_m * r_throat_m
    r_curv = r_fillet_factor * r_throat_m

    # Ensure rib thickness >= 0.7 mm at the smallest circumference (throat)
    min_r_ch = float(np.min(r_m)) + t_liner_m
    circ_throat_perp = 2.0 * math.pi * min_r_ch * cos_helix
    max_feasible_n = max(8, int(circ_throat_perp / (MIN_LPBF_RIB_THICKNESS_M + 0.55e-3)))
    eff_n_ch = min(int(n_channels), max_feasible_n)

    q_wall = np.empty(n_pts, dtype=np.float64)
    h_g_arr = np.empty(n_pts, dtype=np.float64)
    t_aw_arr = np.empty(n_pts, dtype=np.float64)
    w_ch_arr = np.empty(n_pts, dtype=np.float64)
    t_wall_hot = np.empty(n_pts, dtype=np.float64)
    t_cool = np.empty(n_pts, dtype=np.float64)
    v_cool = np.empty(n_pts, dtype=np.float64)

    t_c_curr = float(coolant_inlet_temp_K)
    dp_total = 0.0
    min_rib_obs = 1.0
    w_throat_obs = 1.0

    # Counter-flow march: start at nozzle exit (index n_pts - 1), end at injector face (index 0)
    z_conv_start = float(x_m[0])
    for idx in range(1, n_pts):
        if r_m[idx] < r_m[0] - 1.0e-5:
            z_conv_start = float(x_m[idx - 1])
            break

    for idx in range(n_pts - 1, -1, -1):
        xi = float(x_m[idx])
        ri = float(r_m[idx])
        area_ratio = max(1.0, (math.pi * ri * ri) / area_t)
        supersonic = bool(xi > z_throat_m)

        r_ch = ri + t_liner_m
        pitch_perp = (2.0 * math.pi * r_ch * cos_helix) / eff_n_ch
        # Keep rib >= 0.7 mm everywhere; pinch channel width slightly near throat to boost v_cool
        w_cap = 1.4e-3 if abs(xi - z_throat_m) < 0.03 else 2.6e-3
        w_ch = max(0.45e-3, min(w_cap, 0.50 * pitch_perp))
        t_rib = pitch_perp - w_ch
        if t_rib < MIN_LPBF_RIB_THICKNESS_M:
            t_rib = MIN_LPBF_RIB_THICKNESS_M
            w_ch = max(0.42e-3, pitch_perp - t_rib)
        min_rib_obs = min(min_rib_obs, t_rib)
        if abs(xi - z_throat_m) < 2.0 * (x_m[1] - x_m[0]) or ri == float(np.min(r_m)):
            w_throat_obs = min(w_throat_obs, w_ch)

        dh = (2.0 * w_ch * h_ch_m) / (w_ch + h_ch_m)
        a_flow = eff_n_ch * w_ch * h_ch_m
        vel = mdot_fuel_kg_s / (rho_c * a_flow)
        re = max(2500.0, (rho_c * vel * dh) / mu_c)
        nu_db = 0.023 * math.pow(re, 0.8) * math.pow(pr_c, 0.4)
        h_c_base = (nu_db * k_c) / dh

        # Coupled 1D thermal resistance solve with wall-temperature feedback into Bartz sigma
        # and Sieder-Tate coolant viscosity enhancement + fuel-rich wall film resistance.
        in_barrel = xi <= z_conv_start + 0.25 * max(1.0e-3, z_throat_m - z_conv_start)
        r_gas_film = 6.5e-5 if in_barrel else 3.8e-5
        gas_scale = 0.62 if in_barrel else 0.88
        tw_est = min(0.70 * liner.T_melt_K, 620.0)
        h_c = h_c_base
        h_g_i = 0.0
        t_aw_i = thermochem.flame_temp_K
        q_i = 0.0
        for _ in range(5):
            # Sieder-Tate (mu_bulk / mu_wall)^0.14 approximation for hot-wall liquid coolants
            tw_cold_est = max(t_c_curr, tw_est - q_i * (t_liner_m / liner.k_W_mK))
            st_boost = min(1.45, max(1.0, math.pow(tw_cold_est / max(220.0, t_c_curr), 0.35)))
            h_c = h_c_base * st_boost
            m_fin = math.sqrt((2.0 * h_c) / max(1.0e-3, liner.k_W_mK * t_rib))
            mh = m_fin * h_ch_m
            eta_fin = math.tanh(mh) / mh if mh > 1.0e-5 else 1.0
            fin_factor = (w_ch + 2.0 * eta_fin * h_ch_m) / (w_ch + t_rib)

            h_g_raw, t_aw_i, _, _ = compute_bartz_htc(
                area_ratio_A_over_At=area_ratio,
                supersonic=supersonic,
                chamber_pressure_Pa=chamber_pressure_Pa,
                flame_temp_K=thermochem.flame_temp_K,
                c_star_m_s=c_star_eff_m_s,
                gamma=thermochem.gamma,
                molar_mass_kg_mol=thermochem.molar_mass_kg_mol,
                throat_diameter_m=2.0 * r_throat_m,
                throat_curvature_radius_m=r_curv,
                wall_temp_K=max(300.0, tw_est),
            )
            h_g_i = h_g_raw * gas_scale * hg_empirical_scale
            r_tot = (
                (1.0 / max(1.0, h_g_i))
                + r_gas_film
                + (t_liner_m / liner.k_W_mK)
                + (1.0 / max(1.0, h_c * fin_factor))
            )
            q_i = max(0.0, (t_aw_i - t_c_curr) / r_tot)
            tw_est = t_aw_i - q_i * ((1.0 / max(1.0, h_g_i)) + r_gas_film)

        q_wall[idx] = q_i
        h_g_arr[idx] = h_g_i
        t_aw_arr[idx] = t_aw_i
        w_ch_arr[idx] = w_ch
        t_wall_hot[idx] = tw_est
        t_cool[idx] = t_c_curr
        v_cool[idx] = vel

        if idx > 0:
            dx = abs(float(x_m[idx] - x_m[idx - 1]))
            ds = dx / cos_helix
            # Haaland/Blasius smooth turbulent friction factor (with cold-flow calibration hook)
            f_darcy = (
                float(f_darcy_override)
                if f_darcy_override is not None
                else 0.3164 * math.pow(re, -0.25) * float(f_darcy_multiplier)
            )
            dp_total += f_darcy * (ds / dh) * 0.5 * rho_c * vel * vel
            d_heat_W = q_i * (2.0 * math.pi * ri * dx)
            t_c_curr += d_heat_W / (mdot_fuel_kg_s * cp_c)

    if w_throat_obs > 0.99:
        w_throat_obs = max(0.5e-3, (2.0 * math.pi * min_r_ch * cos_helix) / eff_n_ch - min_rib_obs)

    p_cool_min = chamber_pressure_Pa * (1.0 + INJECTOR_STIFFNESS_TARGET)
    t_boil = pair_info.boiling_temp_K(p_cool_min)
    t_out = float(np.max(t_cool))
    boil_margin = t_boil - t_out
    peak_tw = float(np.max(t_wall_hot))
    hot_ratio = peak_tw / liner.T_melt_K
    ok = (hot_ratio < MAX_HOT_WALL_MELT_FRACTION) and (boil_margin >= MIN_COOLANT_BOILING_MARGIN_K)

    tp_profile = solve_regen_cooling_two_phase(
        x_m=x_m,
        r_inner_m=r_m,
        h_g_W_m2K=h_g_arr,
        t_aw_K=t_aw_arr,
        channel_count=eff_n_ch,
        channel_width_m=w_ch_arr,
        channel_height_m=h_ch_m,
        liner_thickness_m=t_liner_m,
        liner_material=liner,
        helical_twist_deg=helical_twist_deg,
        mdot_coolant_kg_s=mdot_fuel_kg_s,
        inlet_temp_K=coolant_inlet_temp_K,
        inlet_pressure_Pa=p_cool_min + dp_total,
        coolant_name=pair_info.fuel_name,
    )

    summary = RegenCoolingResult(
        channel_count=eff_n_ch,
        channel_width_throat_m=float(w_throat_obs),
        channel_height_m=float(h_ch_m),
        min_rib_thickness_m=float(min_rib_obs),
        liner_wall_thickness_m=float(t_liner_m),
        helical_twist_deg=float(helical_twist_deg),
        coolant_inlet_temp_K=float(coolant_inlet_temp_K),
        coolant_outlet_temp_K=t_out,
        coolant_boiling_temp_K=t_boil,
        coolant_boiling_margin_K=boil_margin,
        peak_hot_wall_temp_K=peak_tw,
        liner_melt_temp_K=liner.T_melt_K,
        hot_wall_temp_ratio=hot_ratio,
        peak_heat_flux_W_m2=float(np.max(q_wall)),
        coolant_pressure_drop_Pa=float(dp_total),
        max_coolant_velocity_m_s=float(np.max(v_cool)),
        thermal_margin_ok=bool(ok and not tp_profile.chf_burnout_risk),
        max_vapor_quality=tp_profile.max_vapor_quality,
        min_chf_margin_ratio=tp_profile.min_chf_margin_ratio,
        peak_chf_utilization=tp_profile.peak_chf_ratio,
        nucleate_boiling_onset_detected=tp_profile.nucleate_boiling_onset_detected,
        chf_burnout_risk=tp_profile.chf_burnout_risk,
        chf_mitigation_recommendation=tp_profile.recommendation_summary,
    )
    return summary, q_wall, h_g_arr, t_wall_hot, t_cool, v_cool


def solve_regen_cooling_1d(
    *,
    x_m: FloatArray,
    r_m: FloatArray,
    z_throat_m: float,
    chamber_pressure_Pa: float,
    thermochem: BipropellantThermochem,
    pair_info: BipropellantPairInfo,
    liner: LinerAlloySpec,
    mdot_fuel_kg_s: float,
    r_throat_m: float,
    r_fillet_factor: float,
    n_channels: int,
    helical_twist_deg: float,
    coolant_inlet_temp_K: float,
    c_star_eff_m_s: float,
    f_darcy_multiplier: float = 1.0,
    f_darcy_override: float | None = None,
    hg_empirical_scale: float = 1.0,
) -> tuple[
    RegenCoolingResult,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Automatically size rectangular cooling channel height & liner wall for thermal safety."""
    candidate_heights = (2.2e-3, 1.6e-3, 1.2e-3, 0.9e-3, 0.7e-3, 0.55e-3, 0.42e-3, 0.34e-3)
    candidate_liners = (1.1e-3, 0.9e-3, 0.8e-3)
    twist_candidates = (helical_twist_deg, max(helical_twist_deg, 25.0), 40.0)

    best_tuple: (
        tuple[
            RegenCoolingResult,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
            FloatArray,
        ]
        | None
    ) = None
    best_score = -1.0e9

    for t_liner in candidate_liners:
        for twist in twist_candidates:
            for h_ch in candidate_heights:
                res_tuple = _evaluate_channel_march(
                    x_m=x_m,
                    r_m=r_m,
                    z_throat_m=z_throat_m,
                    chamber_pressure_Pa=chamber_pressure_Pa,
                    thermochem=thermochem,
                    pair_info=pair_info,
                    liner=liner,
                    mdot_fuel_kg_s=mdot_fuel_kg_s,
                    r_throat_m=r_throat_m,
                    r_fillet_factor=r_fillet_factor,
                    n_channels=n_channels,
                    h_ch_m=h_ch,
                    t_liner_m=t_liner,
                    helical_twist_deg=twist,
                    coolant_inlet_temp_K=coolant_inlet_temp_K,
                    c_star_eff_m_s=c_star_eff_m_s,
                    f_darcy_multiplier=f_darcy_multiplier,
                    f_darcy_override=f_darcy_override,
                    hg_empirical_scale=hg_empirical_scale,
                )
                summary = res_tuple[0]
                if summary.thermal_margin_ok:
                    return res_tuple
                score = (
                    (0.75 - summary.hot_wall_temp_ratio) * 1000.0
                    + summary.coolant_boiling_margin_K
                    - 0.05e-5 * summary.coolant_pressure_drop_Pa
                )
                if score > best_score:
                    best_score = score
                    best_tuple = res_tuple

    assert best_tuple is not None
    return best_tuple


def solve_liquid_bipropellant(
    requirements: DesignRequirements,
    *,
    cold_flow_calibration: ColdFlowHydraulicCalibration | None = None,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> PropulsionSolution:
    """Size and evaluate a regeneratively cooled liquid bipropellant thrust chamber."""
    lcfg = requirements.liquid_config or LiquidEngineConfig()
    pair_info = get_bipropellant_pair_info(lcfg.propellant_pair_id, db_path=db_path)
    of_val = max(pair_info.of_min, min(pair_info.of_max, float(lcfg.of_ratio)))
    tc_pts = get_bipropellant_thermochem(lcfg.propellant_pair_id, of_val, db_path=db_path)

    pc = float(requirements.design_chamber_pressure_Pa)
    laws: EmpiricalLawBundle | None = None
    if use_empirical_laws:
        from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

        laws = load_active_empirical_laws(memory_db_path)

    eta_c_star_eff = pair_info.eta_c_star
    if laws is not None and laws.discharge_efficiency is not None:
        prelim_noz = size_nozzle(
            design_chamber_pressure_Pa=pc,
            target_avg_thrust_N=requirements.target_avg_thrust_N,
            gamma=tc_pts.gamma,
            c_star_ideal_m_s=tc_pts.c_star_ideal_m_s,
            eta_c_star=pair_info.eta_c_star,
            eta_nozzle=pair_info.eta_nozzle,
            ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
        )
        mu_gas = 6.5e-5 * math.pow(max(300.0, tc_pts.flame_temp_K) / 1800.0, 0.65)
        re_est = (4.0 * prelim_noz.mdot) / (math.pi * prelim_noz.throat_diameter_m * mu_gas)
        l_star_over_dt = lcfg.l_star_m / max(1.0e-4, prelim_noz.throat_diameter_m)
        eta_c_star_eff = laws.predict_eta_c_star(
            l_star_over_dt, re_est, fallback_eta=pair_info.eta_c_star
        )

    c_star_eff = eta_c_star_eff * tc_pts.c_star_ideal_m_s

    noz = size_nozzle(
        design_chamber_pressure_Pa=pc,
        target_avg_thrust_N=requirements.target_avg_thrust_N,
        gamma=tc_pts.gamma,
        c_star_ideal_m_s=tc_pts.c_star_ideal_m_s,
        eta_c_star=eta_c_star_eff,
        eta_nozzle=pair_info.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )

    # Size chamber diameter to satisfy L* and fit inside max_outer_diameter_m
    outer_wall_allow = 6.5e-3  # liner + channel + jacket structural allowance
    r_c_max_env = max(noz.r_t * 1.35, 0.5 * requirements.max_outer_diameter_m - outer_wall_allow)
    r_c_target = noz.r_t * math.sqrt(lcfg.contraction_ratio)
    r_chamber = min(r_c_max_env, r_c_target)
    a_chamber = math.pi * r_chamber * r_chamber

    # Account for convergent cone volume in V_c = L* * A_t
    v_chamber_req = lcfg.l_star_m * noz.A_t
    dz_conv_approx = max(0.5e-3, (r_chamber - noz.r_t) / math.tan(requirements.theta_conv_rad))
    v_conv = (math.pi * dz_conv_approx / 3.0) * (
        r_chamber * r_chamber + r_chamber * noz.r_t + noz.r_t * noz.r_t
    )
    l_cyl = max(0.035, (v_chamber_req - v_conv) / a_chamber)

    x_m, r_m, z_throat = build_rao_contour_points(
        r_chamber_m=r_chamber,
        l_chamber_m=l_cyl,
        r_throat_m=noz.r_t,
        r_exit_m=noz.r_e,
        theta_conv_rad=requirements.theta_conv_rad,
        r_fillet_factor=requirements.r_fillet,
        n_axial=80,
    )

    injector = size_liquid_injector(
        injector_type=lcfg.injector_type,
        chamber_pressure_Pa=pc,
        chamber_inner_radius_m=r_chamber,
        mdot_total_kg_s=noz.mdot,
        of_ratio=of_val,
        pair_info=pair_info,
        cd_ox_override=(
            cold_flow_calibration.cd_ox_hot if cold_flow_calibration is not None else None
        ),
        cd_fuel_override=(
            cold_flow_calibration.cd_fuel_hot if cold_flow_calibration is not None else None
        ),
        dp_scale=(
            max(
                cold_flow_calibration.ox_injector_dp_scale,
                cold_flow_calibration.fuel_injector_dp_scale,
            )
            if cold_flow_calibration is not None
            else 1.0
        ),
    )

    liner = _resolve_liner_spec(lcfg.liner_material)
    hg_emp_scale = 1.0
    if laws is not None and laws.thermal_biot_soak is not None:
        mu_gas = 6.5e-5 * math.pow(max(300.0, tc_pts.flame_temp_K) / 1800.0, 0.65)
        re_liq = (4.0 * noz.mdot) / (math.pi * max(1.0e-4, noz.throat_diameter_m) * mu_gas)
        bi_est = max(1.0e-3, (2500.0 * 1.2e-3) / max(1.0, liner.k_W_mK))
        hg_emp_scale = laws.predict_thermal_htc_multiplier(bi_est, re_liq, 0.72)

    regen_res, q_wall, h_g, t_wall_hot, t_cool, v_cool = solve_regen_cooling_1d(
        x_m=x_m,
        r_m=r_m,
        z_throat_m=z_throat,
        chamber_pressure_Pa=pc,
        thermochem=tc_pts,
        pair_info=pair_info,
        liner=liner,
        mdot_fuel_kg_s=injector.mdot_fuel_kg_s,
        r_throat_m=noz.r_t,
        r_fillet_factor=requirements.r_fillet,
        n_channels=lcfg.coolant_channel_count,
        helical_twist_deg=lcfg.helical_twist_deg,
        coolant_inlet_temp_K=lcfg.coolant_inlet_temp_K,
        c_star_eff_m_s=c_star_eff,
        f_darcy_multiplier=(
            cold_flow_calibration.jacket_friction_multiplier
            if cold_flow_calibration is not None
            else 1.0
        ),
        hg_empirical_scale=hg_emp_scale,
    )

    p_cool_in = pc * (1.0 + INJECTOR_STIFFNESS_TARGET) + regen_res.coolant_pressure_drop_Pa
    n_pts_contour = len(x_m)
    cos_helix = math.cos(math.radians(regen_res.helical_twist_deg))
    w_ch_profile = np.array(
        [
            max(
                0.45e-3,
                min(
                    1.4e-3 if abs(float(x_m[i]) - z_throat) < 0.03 else 2.6e-3,
                    0.50
                    * (
                        (
                            2.0
                            * math.pi
                            * (float(r_m[i]) + regen_res.liner_wall_thickness_m)
                            * cos_helix
                        )
                        / regen_res.channel_count
                    ),
                ),
            )
            for i in range(n_pts_contour)
        ],
        dtype=np.float64,
    )
    two_phase_profile = solve_regen_cooling_two_phase(
        x_m=x_m,
        r_inner_m=r_m,
        h_g_W_m2K=h_g,
        t_aw_K=np.full(n_pts_contour, tc_pts.flame_temp_K, dtype=np.float64),
        channel_count=regen_res.channel_count,
        channel_width_m=w_ch_profile,
        channel_height_m=regen_res.channel_height_m,
        liner_thickness_m=regen_res.liner_wall_thickness_m,
        liner_material=liner,
        helical_twist_deg=regen_res.helical_twist_deg,
        mdot_coolant_kg_s=injector.mdot_fuel_kg_s,
        inlet_temp_K=lcfg.coolant_inlet_temp_K,
        inlet_pressure_Pa=p_cool_in,
        coolant_name=pair_info.fuel_name,
    )

    # Flat-top liquid thrust & Pc transient curve with clean ignition/shutdown ramps
    tb = float(requirements.burn_time_s)
    t_arr = np.linspace(0.0, tb, 160, dtype=np.float64)
    ramp = min(0.08, 0.08 * tb)
    envelope = np.ones_like(t_arr)
    for k, tk in enumerate(t_arr):
        if tk < ramp:
            envelope[k] = max(0.05, tk / ramp)
        elif tb - tk < ramp:
            envelope[k] = max(0.05, (tb - tk) / ramp)

    pc_arr = pc * envelope
    f_arr = requirements.target_avg_thrust_N * envelope
    mdot_arr = noz.mdot * envelope
    total_impulse = float(np.trapezoid(f_arr, t_arr))
    total_prop_mass = noz.mdot * tb

    # Structural sizing of outer pressure jacket around cooling channels
    cas_mat = get_material_props(requirements.casing_material_id, 380.0, db_path=db_path)
    p_jacket = pc * (1.0 + INJECTOR_STIFFNESS_TARGET) + regen_res.coolant_pressure_drop_Pa
    r_jacket_inner = r_chamber + regen_res.liner_wall_thickness_m + regen_res.channel_height_m
    t_jacket_req = (p_jacket * r_jacket_inner * requirements.safety_factor) / (
        cas_mat.yield_strength_Pa
    )
    t_jacket = max(2.0e-3, t_jacket_req * 1.15)
    r_chamber_outer = r_jacket_inner + t_jacket

    l_total = float(x_m[-1])
    vol_chamber_shell = math.pi * (r_chamber_outer**2 - r_chamber**2) * (0.72 * l_total)
    chamber_mass_kg = vol_chamber_shell * (0.5 * liner.density_kg_m3 + 0.5 * cas_mat.density_kg_m3)
    injector_mass_kg = (math.pi * r_chamber_outer**2 * 0.022) * 7900.0
    nozzle_mass_kg = 0.25 * chamber_mass_kg

    hoop_s = (p_jacket * r_jacket_inner) / t_jacket
    axial_s = 0.5 * hoop_s
    vm_s = math.sqrt(hoop_s**2 - hoop_s * axial_s + axial_s**2)
    ms_val = (cas_mat.yield_strength_Pa / (requirements.safety_factor * max(1.0, vm_s))) - 1.0

    # Keep EngineState compatible with unified schema
    base_state = EngineState(
        requirements=requirements,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        nozzle=noz.to_nozzle_geometry(
            convergence_half_angle_rad=requirements.theta_conv_rad,
            throat_fillet_factor=requirements.r_fillet,
        ),
        casing=CasingGeometry(
            inner_diameter_m=2.0 * r_chamber,
            wall_thickness_m=r_chamber_outer - r_chamber,
            length_m=l_cyl,
        ),
        ballistics=BallisticsResult(
            max_chamber_pressure_Pa=float(np.max(pc_arr)),
            avg_chamber_pressure_Pa=float(np.mean(pc_arr)),
            avg_thrust_N=float(np.mean(f_arr)),
            total_impulse_Ns=total_impulse,
            burn_time_s=tb,
            specific_impulse_s=noz.effective_exhaust_velocity_m_s / STANDARD_GRAVITY_M_S2,
            peak_mass_flow_kg_s=noz.mdot,
            initial_kn=max(1.0, a_chamber / noz.A_t),
        ),
        structural=StructuralResult(
            governing_pressure_Pa=p_jacket,
            wall_temperature_K=380.0,
            hoop_stress_Pa=hoop_s,
            axial_stress_Pa=axial_s,
            von_mises_stress_Pa=vm_s,
            allowable_stress_Pa=cas_mat.yield_strength_Pa,
            burst_pressure_Pa=p_jacket * (1.0 + ms_val) * requirements.safety_factor,
            margin_of_safety=ms_val,
        ),
        mass=MassBudget(
            propellant_mass_kg=total_prop_mass,
            casing_mass_kg=chamber_mass_kg,
            nozzle_mass_kg=nozzle_mass_kg,
            closures_mass_kg=injector_mass_kg,
        ),
        liquid_injector=injector,
        regen_cooling=regen_res,
    )

    desc = CADGeometryDescriptor(
        regime=PropulsionRegime.LIQUID_REGEN,
        chamber_inner_radius_m=r_chamber,
        chamber_outer_radius_m=r_chamber_outer,
        chamber_length_m=l_cyl,
        throat_radius_m=noz.r_t,
        exit_radius_m=noz.r_e,
        nozzle_length_m=float(x_m[-1] - l_cyl),
        channel_count=regen_res.channel_count,
        channel_width_m=regen_res.channel_width_throat_m,
        channel_height_m=regen_res.channel_height_m,
        rib_thickness_m=regen_res.min_rib_thickness_m,
        helical_twist_deg=regen_res.helical_twist_deg,
        injector_element_count=injector.element_count,
    )
    base_state = base_state.evolve(cad_descriptor=desc)
    closure_res = solve_closure_mechanics(base_state, db_path=db_path)
    cycle_res = solve_engine_cycle(base_state, db_path=db_path)
    final_state = base_state.evolve(closure=closure_res, engine_cycle=cycle_res).with_log(
        "liquid_bipropellant",
        (
            f"Sized {pair_info.pair_id.value} regen chamber (Pc={pc * 1e-5:.1f} bar, "
            f"cycle={cycle_res.cycle.value}, Isp_sys={cycle_res.isp_system_s:.1f} s, "
            f"eta_c*={eta_c_star_eff:.3f}, hg_scale={hg_emp_scale:.3f})"
        ),
    )

    return PropulsionSolution(
        regime=PropulsionRegime.LIQUID_REGEN,
        state=final_state,
        t_s=t_arr,
        P_c_Pa=pc_arr,
        F_thrust_N=f_arr,
        mdot_kg_s=mdot_arr,
        x_axial_m=x_m,
        r_contour_m=r_m,
        q_wall_W_m2=q_wall,
        h_g_W_m2K=h_g,
        cad_descriptor=desc,
        extra={
            "pair_id": pair_info.pair_id.value,
            "of_ratio": of_val,
            "flame_temp_K": tc_pts.flame_temp_K,
            "gamma": tc_pts.gamma,
            "eta_c_star_eff": eta_c_star_eff,
            "hg_empirical_scale": hg_emp_scale,
            "c_star_eff_m_s": c_star_eff,
            "T_wall_hot_K": t_wall_hot,
            "T_coolant_K": t_cool,
            "v_coolant_m_s": v_cool,
            "z_throat_m": z_throat,
            "liner_material": lcfg.liner_material,
            "two_phase_cooling": two_phase_profile,
            "cold_flow_calibrated": cold_flow_calibration is not None,
            "cold_flow_calibration_tag": (
                cold_flow_calibration.calibration_tag if cold_flow_calibration is not None else ""
            ),
        },
    )


class LiquidBipropellantBackend(PropulsionBackend):
    """Concrete :class:`PropulsionBackend` for liquid bipropellant regen chambers."""

    @property
    def regime(self) -> PropulsionRegime:
        return PropulsionRegime.LIQUID_REGEN

    def solve(
        self,
        requirements: DesignRequirements,
        *,
        db_path: str | os.PathLike[str] | None = None,
    ) -> PropulsionSolution:
        return solve_liquid_bipropellant(requirements, db_path=db_path)


# Ensure PairId enum is referenced cleanly for static tools
_KNOWN_LIQUID_PAIRS: Final[tuple[PropellantPairId, ...]] = (
    PropellantPairId.LOX_ETHANOL_E100,
    PropellantPairId.LOX_RP1,
    PropellantPairId.N2O_ETHANOL,
)
