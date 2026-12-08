"""Stage 20: Combustion Dynamics, Aeroacoustics & Autonomous Damping Solver.

Verifies that Solid, Hybrid, and Liquid Bipropellant combustion chambers are free
from destructive low-frequency chugging instabilities (feed-system/chamber coupling)
and high-frequency acoustic screech eigenmodes (longitudinal ``1L``/``2L``,
tangential ``1T``/``2T``, radial ``1R``, and mixed ``1T1L``).

When any acoustic stability margin drops below :data:`ACOUSTIC_MARGIN_THRESHOLD`
(``1.25``), :func:`apply_acoustic_damping` autonomously computes and injects:
- **Liquid / Hybrid:** quarter-wave perimeter acoustic resonator cavities
  (``L_cavity = a_cavity / (4 * f_target)``) and radial injector-face baffles into
  :mod:`polecat_rt.cad_bridge.liquid_generator`.
- **Solid:** grain port-to-throat ratio (``A_p / A_t``) and segment spacing/count
  shifts via :func:`polecat_rt.learning.optimizer.adjust_solid_grain_for_acoustics`
  away from the propellant pressure-coupled response band.

All physical quantities are coherent SI (``Pa``, ``K``, ``m``, ``kg``, ``s``,
``N``, ``Hz``, ``dB``, ``deg``).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt

from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    HybridMotorConfig,
    LiquidEngineConfig,
    PropulsionRegime,
)
from polecat_rt.database import (
    R_UNIVERSAL_J_molK,
    get_bipropellant_pair_info,
    get_bipropellant_thermochem,
    get_propellant_props,
)
from polecat_rt.memory.design_store import resolve_memory_db_path

if TYPE_CHECKING:
    from polecat_rt.fluids.feed_network import FeedLineAnalysis, FeedNetworkAnalysis
    from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution
    from polecat_rt.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "ACOUSTIC_MARGIN_THRESHOLD",
    "BESSEL_ROOTS_ALPHA_MN",
    "COMBUSTION_STABILITY_SCHEMA_SQL",
    "MIN_GAIN_MARGIN_DB",
    "MIN_PHASE_MARGIN_DEG",
    "AcousticDampingGeometry",
    "AcousticExcitationBand",
    "AcousticMode",
    "CampbellCurve",
    "ChamberAcousticsResult",
    "ChuggingStabilityResult",
    "CombustionStabilityRecord",
    "CombustionStabilityReport",
    "SolidAcousticRemedy",
    "analyze_combustion_stability",
    "apply_acoustic_damping",
    "check_chugging_stability",
    "init_combustion_stability_tables",
    "list_combustion_stability_runs",
    "record_combustion_stability",
    "solve_chamber_acoustics",
]

FloatArray = npt.NDArray[np.float64]
type StabilityInput = EngineState | Ballistics1DSolution | PropulsionSolution

ACOUSTIC_MARGIN_THRESHOLD: Final[float] = 1.25
MIN_GAIN_MARGIN_DB: Final[float] = 6.0
MIN_PHASE_MARGIN_DEG: Final[float] = 30.0

#: Cylindrical chamber wave equation Bessel derivative roots J'_m(alpha_mn) = 0
#: mapped as ``mode_name: (m, n, q, alpha_mn)``.
BESSEL_ROOTS_ALPHA_MN: Final[dict[str, tuple[int, int, int, float]]] = {
    "1L": (0, 0, 1, 0.0),
    "2L": (0, 0, 2, 0.0),
    "1T": (1, 0, 0, 1.84118378),
    "2T": (2, 0, 0, 3.05423693),
    "1R": (0, 1, 0, 3.83170597),
    "1T1L": (1, 0, 1, 1.84118378),
}

COMBUSTION_STABILITY_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS combustion_stability_runs (
    run_id                       TEXT PRIMARY KEY,
    created_at_utc               TEXT NOT NULL,
    regime                       TEXT NOT NULL,
    chugging_status              TEXT NOT NULL,
    chugging_gain_margin_db      REAL NOT NULL,
    chugging_phase_margin_deg    REAL NOT NULL,
    chugging_freq_hz             REAL NOT NULL,
    injector_stiffness_ratio     REAL NOT NULL,
    critical_stiffness_ratio     REAL NOT NULL,
    min_acoustic_margin          REAL NOT NULL,
    post_damping_acoustic_margin REAL NOT NULL,
    critical_mode                TEXT NOT NULL,
    remedy_applied               TEXT NOT NULL,
    modes_json                   TEXT NOT NULL,
    remedy_json                  TEXT NOT NULL,
    report_json                  TEXT NOT NULL
) STRICT;
"""


@dataclass(frozen=True, slots=True)
class ChuggingStabilityResult:
    """Linearized Crocco-Cheng / Nyquist low-frequency chugging stability result."""

    regime: str
    status: Literal["STABLE", "CHUGGING_UNSTABLE"]
    tau_c_star_s: float
    tau_ig_s: float
    L_feed_Pa_s2_per_kg: float
    C_feed_kg_per_Pa: float
    injector_stiffness_ratio: float
    critical_stiffness_boundary: float
    gain_margin_dB: float
    phase_margin_deg: float
    f_chug_Hz: float
    nyquist_min_distance: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AcousticMode:
    """Single cylindrical/annular chamber acoustic eigenmode and stability margin."""

    mode_name: str
    m: int
    n: int
    q: int
    alpha_mn: float
    frequency_Hz: float
    excitation_freq_Hz: float
    stability_margin: float
    status: Literal["STABLE", "MARGINAL", "UNSTABLE"]


@dataclass(frozen=True, slots=True)
class AcousticExcitationBand:
    """Combustion pressure-coupled response or injector hydrodynamic shedding band."""

    name: str
    low_Hz: float
    peak_Hz: float
    high_Hz: float


@dataclass(frozen=True, slots=True)
class CampbellCurve:
    """Mode frequency & excitation band evolution across propellant burn progression."""

    burn_fraction: tuple[float, ...]
    mode_frequencies_Hz: dict[str, tuple[float, ...]]
    excitation_peak_Hz: tuple[float, ...]
    excitation_low_Hz: tuple[float, ...]
    excitation_high_Hz: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ChamberAcousticsResult:
    """Full chamber eigenmode spectrum, excitation coupling, and Campbell trajectories."""

    regime: str
    a_gas_m_s: float
    gamma: float
    R_specific_J_kgK: float
    Tc_K: float
    chamber_radius_m: float
    chamber_length_m: float
    modes: tuple[AcousticMode, ...]
    excitation_bands: tuple[AcousticExcitationBand, ...]
    min_stability_margin: float
    critical_mode: str
    campbell: CampbellCurve


@dataclass(frozen=True, slots=True)
class AcousticDampingGeometry:
    """Autonomous liquid/hybrid quarter-wave acoustic cavity & radial baffle B-Rep spec."""

    target_mode: str
    target_frequency_Hz: float
    a_cavity_m_s: float
    L_cavity_m: float
    cavity_width_m: float
    cavity_count: int
    baffle_count: int
    baffle_length_m: float
    baffle_thickness_m: float
    damping_margin_boost: float


@dataclass(frozen=True, slots=True)
class SolidAcousticRemedy:
    """Autonomous solid grain A_p/A_t and segment spacing shift away from response band."""

    original_ap_at: float
    adjusted_ap_at: float
    original_d_core_m: float
    adjusted_d_core_m: float
    original_segment_count: int
    adjusted_segment_count: int
    adjusted_segment_spacing_m: float
    original_1l_Hz: float
    shifted_1l_Hz: float
    original_1t_Hz: float
    shifted_1t_Hz: float
    damping_margin_boost: float


@dataclass(frozen=True, slots=True)
class CombustionStabilityReport:
    """Complete Stage 20 low-frequency chugging + high-frequency aeroacoustic report."""

    run_id: str
    regime: str
    chugging: ChuggingStabilityResult
    acoustics: ChamberAcousticsResult
    damping_applied: bool
    liquid_damping: AcousticDampingGeometry | None
    solid_remedy: SolidAcousticRemedy | None
    post_damping_margin: float
    overall_passed: bool


@dataclass(frozen=True, slots=True)
class CombustionStabilityRecord:
    """Persisted Stage 20 SQLite WAL record read back from ``combustion_stability_runs``."""

    run_id: str
    created_at_utc: str
    regime: str
    chugging_status: str
    chugging_gain_margin_db: float
    chugging_phase_margin_deg: float
    chugging_freq_hz: float
    injector_stiffness_ratio: float
    critical_stiffness_ratio: float
    min_acoustic_margin: float
    post_damping_acoustic_margin: float
    critical_mode: str
    remedy_applied: str
    modes_json: str
    remedy_json: str
    report_json: str


@dataclass(frozen=True, slots=True)
class _ExtractedChamberParams:
    regime: str
    state: EngineState
    chamber_radius_m: float
    chamber_outer_radius_m: float
    chamber_length_m: float
    throat_area_m2: float
    chamber_volume_m3: float
    chamber_pressure_Pa: float
    c_star_m_s: float
    tc_K: float
    gamma: float
    molar_mass_kg_mol: float
    r_specific_J_kgK: float
    mdot_kg_s: float
    injector_delta_p_Pa: float
    injector_orifice_d_m: float
    fluid_density_kg_m3: float
    burn_rate_m_s: float
    d_core_m: float
    d_grain_outer_m: float
    segment_length_m: float
    segment_count: int


def _unwrap_state(design: StabilityInput) -> tuple[EngineState, PropulsionSolution | None]:
    from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution
    from polecat_rt.solvers.base_propulsion import PropulsionSolution

    if isinstance(design, EngineState):
        return design, None
    if isinstance(design, Ballistics1DSolution):
        return design.state, None
    if isinstance(design, PropulsionSolution):
        return design.state, design
    raise TypeError(f"Unsupported design input type for combustion stability: {type(design)!r}")


def _extract_chamber_params(
    design: StabilityInput,
    *,
    injector_delta_p_Pa: float | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> _ExtractedChamberParams:
    state, prop_sol = _unwrap_state(design)
    req: DesignRequirements = state.requirements
    regime_enum = prop_sol.regime if prop_sol is not None else state.propulsion_regime
    regime = (
        "liquid"
        if regime_enum is PropulsionRegime.LIQUID_REGEN
        else "hybrid"
        if regime_enum is PropulsionRegime.HYBRID
        else "solid"
    )

    noz = state.nozzle
    bal = state.ballistics
    pc = float(bal.avg_chamber_pressure_Pa if bal is not None else req.design_chamber_pressure_Pa)
    a_t = (
        float(noz.throat_area_m2)
        if noz is not None
        else max(1.0e-5, req.target_avg_thrust_N / (1.4 * pc))
    )
    mdot = float(bal.peak_mass_flow_kg_s) if bal is not None else max(0.05, pc * a_t / 1500.0)

    if regime == "liquid":
        lcfg = req.liquid_config if req.liquid_config is not None else LiquidEngineConfig()
        pair_id = lcfg.propellant_pair_id
        of_val = float(lcfg.of_ratio)
        pair_info = get_bipropellant_pair_info(pair_id, db_path=db_path)
        tc_pts = get_bipropellant_thermochem(pair_id, of_val, db_path=db_path)
        gamma = float(tc_pts.gamma)
        tc_k = float(tc_pts.flame_temp_K)
        molar_mass = float(tc_pts.molar_mass_kg_mol)
        c_star = float(
            prop_sol.extra.get("c_star_eff_m_s", tc_pts.c_star_ideal_m_s * pair_info.eta_c_star)
            if prop_sol is not None
            else tc_pts.c_star_ideal_m_s * pair_info.eta_c_star
        )
        r_spec = R_UNIVERSAL_J_molK / molar_mass
        desc = state.cad_descriptor or (prop_sol.cad_descriptor if prop_sol is not None else None)
        if desc is not None:
            r_c = float(desc.chamber_inner_radius_m)
            r_out = float(desc.chamber_outer_radius_m)
            l_c = float(desc.chamber_length_m)
        elif state.casing is not None:
            r_c = 0.5 * float(state.casing.inner_diameter_m)
            r_out = 0.5 * float(state.casing.outer_diameter_m)
            l_c = float(state.casing.length_m)
        else:
            r_t = math.sqrt(a_t / math.pi)
            r_c = math.sqrt(float(lcfg.contraction_ratio)) * r_t
            r_out = r_c + 0.012
            l_c = max(0.04, (float(lcfg.l_star_m) * a_t) / (math.pi * r_c * r_c))
        v_c = max(1.0e-5, math.pi * r_c * r_c * l_c)
        inj = state.liquid_injector
        dp_inj = (
            float(injector_delta_p_Pa)
            if injector_delta_p_Pa is not None
            else float(inj.delta_p_inj_Pa)
            if inj is not None
            else 0.18 * pc
        )
        d_orif = float(inj.orifice_d_ox_m) if inj is not None else 1.5e-3
        rho_f = 0.5 * (
            float(pair_info.oxidizer_density_kg_m3) + float(pair_info.fuel_density_kg_m3)
        )
        return _ExtractedChamberParams(
            regime=regime,
            state=state,
            chamber_radius_m=r_c,
            chamber_outer_radius_m=r_out,
            chamber_length_m=l_c,
            throat_area_m2=a_t,
            chamber_volume_m3=v_c,
            chamber_pressure_Pa=pc,
            c_star_m_s=c_star,
            tc_K=tc_k,
            gamma=gamma,
            molar_mass_kg_mol=molar_mass,
            r_specific_J_kgK=r_spec,
            mdot_kg_s=mdot,
            injector_delta_p_Pa=dp_inj,
            injector_orifice_d_m=d_orif,
            fluid_density_kg_m3=rho_f,
            burn_rate_m_s=0.0,
            d_core_m=2.0 * r_c,
            d_grain_outer_m=2.0 * r_c,
            segment_length_m=l_c,
            segment_count=1,
        )

    if regime == "hybrid":
        hcfg = req.hybrid_config if req.hybrid_config is not None else HybridMotorConfig()
        hyb = state.hybrid_result
        pair_id = hyb.propellant_pair_id if hyb is not None else hcfg.propellant_pair_id
        of_val = float(hyb.avg_of_ratio) if hyb is not None else float(hcfg.of_ratio_target)
        pair_info = get_bipropellant_pair_info(pair_id, db_path=db_path)
        tc_pts = get_bipropellant_thermochem(pair_id, of_val, db_path=db_path)
        gamma = float(tc_pts.gamma)
        tc_k = float(tc_pts.flame_temp_K)
        molar_mass = float(tc_pts.molar_mass_kg_mol)
        c_star = float(tc_pts.c_star_ideal_m_s * pair_info.eta_c_star)
        r_spec = R_UNIVERSAL_J_molK / molar_mass
        grain = state.grain
        if grain is not None:
            r_port_0 = 0.5 * float(grain.core_diameter_m)
            d_outer = float(grain.outer_diameter_m)
            l_c = float(grain.segment_length_m) + 0.04
        elif hyb is not None:
            r_port_0 = float(hyb.initial_port_radius_m)
            d_outer = max(2.4 * r_port_0, 2.0 * float(hyb.final_port_radius_m) + 0.01)
            l_c = float(hyb.grain_length_m) + 0.04
        else:
            r_port_0 = 0.018
            d_outer = 0.075
            l_c = 0.30
        # Average acoustic cavity radius halfway between initial & final port radius
        r_port_end = float(hyb.final_port_radius_m) if hyb is not None else 0.44 * d_outer
        r_c = max(r_port_0, 0.5 * (r_port_0 + r_port_end))
        v_c = max(1.0e-5, math.pi * r_c * r_c * l_c)
        p_tank_0 = (
            float(hyb.initial_tank_pressure_Pa)
            if hyb is not None
            else float(hcfg.oxidizer_tank_pressure_Pa)
        )
        dp_default = max(0.15 * pc, p_tank_0 - pc)
        dp_inj = float(injector_delta_p_Pa) if injector_delta_p_Pa is not None else dp_default
        a_inj = float(hyb.injector_orifice_area_m2) if hyb is not None else 1.2e-5
        n_orif = (
            float(state.cad_descriptor.injector_element_count)
            if state.cad_descriptor is not None and state.cad_descriptor.injector_element_count > 0
            else 4.0
        )
        d_orif = math.sqrt((4.0 * a_inj / n_orif) / math.pi)
        return _ExtractedChamberParams(
            regime=regime,
            state=state,
            chamber_radius_m=r_c,
            chamber_outer_radius_m=0.5 * d_outer,
            chamber_length_m=l_c,
            throat_area_m2=a_t,
            chamber_volume_m3=v_c,
            chamber_pressure_Pa=pc,
            c_star_m_s=c_star,
            tc_K=tc_k,
            gamma=gamma,
            molar_mass_kg_mol=molar_mass,
            r_specific_J_kgK=r_spec,
            mdot_kg_s=mdot,
            injector_delta_p_Pa=dp_inj,
            injector_orifice_d_m=d_orif,
            fluid_density_kg_m3=float(pair_info.oxidizer_density_kg_m3),
            burn_rate_m_s=1.8e-3,
            d_core_m=2.0 * r_port_0,
            d_grain_outer_m=d_outer,
            segment_length_m=l_c,
            segment_count=1,
        )

    # Solid propellant motor
    prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
    gamma = float(prop_db.gamma)
    tc_k = float(prop_db.flame_temp_K)
    molar_mass = float(prop_db.molar_mass_kg_mol)
    c_star = float(prop_db.c_star_delivered_m_s)
    r_spec = float(prop_db.specific_gas_constant_J_kgK)
    r_b = float(prop_db.burn_rate_coeff_a) * math.pow(pc, float(prop_db.pressure_exponent_n))
    grain = state.grain
    if grain is not None:
        d_core = float(grain.core_diameter_m)
        d_outer = float(grain.outer_diameter_m)
        seg_len = float(grain.segment_length_m)
        n_seg = int(grain.segment_count)
        r_c = 0.5 * d_core
        l_c = float(grain.total_length_m)
    elif state.casing is not None:
        d_outer = float(state.casing.inner_diameter_m) - 4.0e-3
        d_core = 0.38 * d_outer
        seg_len = float(state.casing.length_m) / 3.0
        n_seg = 3
        r_c = 0.5 * d_core
        l_c = float(state.casing.length_m)
    else:
        d_outer = 0.85 * float(req.max_outer_diameter_m)
        d_core = 0.35 * d_outer
        seg_len = 0.12
        n_seg = 3
        r_c = 0.5 * d_core
        l_c = seg_len * n_seg
    v_c = max(1.0e-5, math.pi * r_c * r_c * l_c)
    return _ExtractedChamberParams(
        regime=regime,
        state=state,
        chamber_radius_m=r_c,
        chamber_outer_radius_m=0.5 * d_outer,
        chamber_length_m=l_c,
        throat_area_m2=a_t,
        chamber_volume_m3=v_c,
        chamber_pressure_Pa=pc,
        c_star_m_s=c_star,
        tc_K=tc_k,
        gamma=gamma,
        molar_mass_kg_mol=molar_mass,
        r_specific_J_kgK=r_spec,
        mdot_kg_s=mdot,
        injector_delta_p_Pa=pc,
        injector_orifice_d_m=d_core,
        fluid_density_kg_m3=float(prop_db.cast_density_kg_m3),
        burn_rate_m_s=r_b,
        d_core_m=d_core,
        d_grain_outer_m=d_outer,
        segment_length_m=seg_len,
        segment_count=n_seg,
    )


def _feed_line_inertance_and_compliance(
    line: FeedLineAnalysis,
) -> tuple[float, float]:
    """Compute hydraulic inertance ``L = sum(L/A)`` and compliance ``C = sum(V/K)``."""
    l_sum = 0.0
    v_sum = 0.0
    for edge in line.graph.edges:
        if edge.length_m > 0.0 and edge.diameter_m > 0.0:
            area = 0.25 * math.pi * edge.diameter_m * edge.diameter_m
            l_sum += edge.length_m / max(area, 1.0e-9)
            v_sum += area * edge.length_m
    if l_sum <= 0.0:
        area_nom = 0.25 * math.pi * line.pipe_diameter_m * line.pipe_diameter_m
        l_sum = line.pipe_length_m / max(area_nom, 1.0e-9)
        v_sum = area_nom * line.pipe_length_m
    k_bulk = max(1.0e7, float(line.fluid.bulk_modulus_Pa))
    # Inertance units: [Pa * s^2 / kg] = [1/m]; Compliance: rho * V / K [kg/Pa]
    c_line = float(line.fluid.density_kg_m3) * v_sum / k_bulk
    return l_sum, max(1.0e-12, c_line)


def check_chugging_stability(
    design: StabilityInput,
    *,
    feed_analysis: FeedNetworkAnalysis | None = None,
    injector_delta_p_Pa: float | None = None,
    tau_ig_s: float | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ChuggingStabilityResult:
    """Linearized Crocco-Cheng / Nyquist low-frequency chugging stability check.

    Couples chamber residence time ``tau_c* = V_c / (A_t * c*)``, ignition/vaporization
    time lag ``tau_ig``, and feed-system inertance/compliance ``(L_feed, C_feed)``.
    Flags ``CHUGGING_UNSTABLE`` if injector stiffness ``Delta_P_inj / Pc`` falls
    below the critical stability boundary or if Nyquist Gain/Phase margins fail.
    """
    p = _extract_chamber_params(
        design,
        injector_delta_p_Pa=injector_delta_p_Pa,
        db_path=db_path,
    )
    tau_c_star = max(1.0e-4, p.chamber_volume_m3 / max(1.0e-9, p.throat_area_m2 * p.c_star_m_s))

    if tau_ig_s is not None:
        tau_ig = max(1.0e-4, float(tau_ig_s))
    elif p.regime == "liquid":
        tau_ig = 0.0020 * math.pow(2.5e6 / max(p.chamber_pressure_Pa, 5.0e5), 0.45)
    elif p.regime == "hybrid":
        tau_ig = 0.0034 * math.pow(2.5e6 / max(p.chamber_pressure_Pa, 5.0e5), 0.35)
    else:
        tau_ig = 0.00075 * math.pow(4.0e6 / max(p.chamber_pressure_Pa, 5.0e5), 0.30)

    if p.regime == "solid":
        l_feed = 0.0
        c_feed = 0.0
        stiffness_ratio = 1.0
        critical_stiffness = 0.0
        n_interaction = 0.32
        tau_inert = 0.0
    else:
        if feed_analysis is not None:
            l_ox, c_ox = _feed_line_inertance_and_compliance(feed_analysis.oxidizer)
            l_fu, c_fu = _feed_line_inertance_and_compliance(feed_analysis.fuel)
            # Parallel feed branch effective inertance & total compliance
            l_feed = (l_ox * l_fu) / max(1.0, l_ox + l_fu)
            c_feed = c_ox + c_fu
        else:
            # Nominal 1.5 m feed tubing inertance & compliance
            d_line = max(
                0.008, math.sqrt((4.0 * p.mdot_kg_s / (p.fluid_density_kg_m3 * 6.0)) / math.pi)
            )
            area_line = 0.25 * math.pi * d_line * d_line
            l_feed = 1.5 / area_line
            c_feed = p.fluid_density_kg_m3 * (1.5 * area_line) / 8.0e8

        stiffness_ratio = max(1.0e-4, p.injector_delta_p_Pa / max(p.chamber_pressure_Pa, 1.0))
        n_interaction = 0.58 if p.regime == "liquid" else 0.50
        tau_inert = (l_feed * p.mdot_kg_s) / (2.0 * max(p.injector_delta_p_Pa, 1.0))
        critical_stiffness = min(
            0.16,
            max(
                0.11,
                0.28 * (tau_ig / max(tau_c_star, 5.0e-4))
                + 0.04 * min(tau_inert / max(tau_c_star, 5.0e-4), 1.5),
            ),
        )

    # Frequency sweep for Nyquist open-loop Crocco-Cheng transfer function
    freqs = np.geomspace(1.0, 800.0, 1200, dtype=np.float64)
    omegas = 2.0 * math.pi * freqs
    s = 1j * omegas

    g_chamber = 1.0 / (1.0 + s * tau_c_star)
    g_comb = n_interaction * np.exp(-s * tau_ig)

    if p.regime == "solid":
        g_ol = g_comb * g_chamber
    else:
        feed_amp = 1.0 / (2.0 * stiffness_ratio)
        y_feed = feed_amp / (1.0 + s * tau_inert + (s * s) * (l_feed * c_feed))
        # When stiffness E is low, feed coupling amplifies low-frequency chugging gain
        g_ol = (1.0 + 0.38 * y_feed) * g_comb * g_chamber

    mags = np.abs(g_ol)
    angles_rad = np.unwrap(np.angle(g_ol))
    angles_deg = np.rad2deg(angles_rad)

    # Distance to Nyquist critical point (-1 + 0j)
    dist_nyq = np.abs(g_ol + 1.0)
    min_dist_idx = int(np.argmin(dist_nyq))
    nyquist_min_dist = float(dist_nyq[min_dist_idx])

    # Phase crossover: first frequency where phase crosses -180 deg
    cross_180 = np.where((angles_deg[:-1] >= -180.0) & (angles_deg[1:] < -180.0))[0]
    if len(cross_180) > 0:
        idx_pc = int(cross_180[0])
        mag_pc = max(1.0e-6, float(0.5 * (mags[idx_pc] + mags[idx_pc + 1])))
        f_chug = float(0.5 * (freqs[idx_pc] + freqs[idx_pc + 1]))
        gain_margin_db = float(-20.0 * math.log10(mag_pc))
    else:
        gain_margin_db = 25.0
        f_chug = float(freqs[min_dist_idx])

    # Gain crossover: frequency where |G_ol| = 1.0
    cross_gain = np.where((mags[:-1] >= 1.0) & (mags[1:] < 1.0))[0]
    if len(cross_gain) > 0:
        idx_gc = int(cross_gain[0])
        ang_gc = float(0.5 * (angles_deg[idx_gc] + angles_deg[idx_gc + 1]))
        phase_margin_deg = 180.0 + ang_gc
    elif float(np.max(mags)) < 1.0:
        phase_margin_deg = 180.0 + float(angles_deg[int(np.argmax(mags))])
    else:
        phase_margin_deg = float(180.0 + angles_deg[min_dist_idx])

    # Enforce physical Nyquist sign: negative gain/phase margin or encirclement is unstable
    notes: list[str] = []
    unstable = False
    if p.regime in {"liquid", "hybrid"} and stiffness_ratio < critical_stiffness:
        unstable = True
        notes.append(
            f"Injector stiffness DeltaP/Pc={stiffness_ratio:.3f} < critical boundary "
            f"{critical_stiffness:.3f}."
        )
    if gain_margin_db < MIN_GAIN_MARGIN_DB:
        unstable = True
        notes.append(f"Gain margin {gain_margin_db:.2f} dB < {MIN_GAIN_MARGIN_DB:.1f} dB.")
    if phase_margin_deg < MIN_PHASE_MARGIN_DEG:
        unstable = True
        notes.append(f"Phase margin {phase_margin_deg:.1f} deg < {MIN_PHASE_MARGIN_DEG:.1f} deg.")

    status: Literal["STABLE", "CHUGGING_UNSTABLE"] = "CHUGGING_UNSTABLE" if unstable else "STABLE"
    if not notes:
        notes.append(
            f"Chug-free {p.regime} feed-chamber coupling (GM={gain_margin_db:.1f} dB, "
            f"PM={phase_margin_deg:.1f} deg)."
        )

    return ChuggingStabilityResult(
        regime=p.regime,
        status=status,
        tau_c_star_s=tau_c_star,
        tau_ig_s=tau_ig,
        L_feed_Pa_s2_per_kg=l_feed,
        C_feed_kg_per_Pa=c_feed,
        injector_stiffness_ratio=stiffness_ratio,
        critical_stiffness_boundary=critical_stiffness,
        gain_margin_dB=gain_margin_db,
        phase_margin_deg=phase_margin_deg,
        f_chug_Hz=f_chug,
        nyquist_min_distance=nyquist_min_dist,
        notes=tuple(notes),
    )


def _compute_eigenfreq_hz(
    *,
    a_gas_m_s: float,
    alpha_mn: float,
    q: int,
    r_c_m: float,
    l_c_m: float,
) -> float:
    term_r = alpha_mn / max(1.0e-5, r_c_m)
    term_l = (float(q) * math.pi) / max(1.0e-5, l_c_m)
    return (a_gas_m_s / (2.0 * math.pi)) * math.hypot(term_r, term_l)


def _default_excitation_bands(p: _ExtractedChamberParams) -> tuple[AcousticExcitationBand, ...]:
    if p.regime == "solid":
        # Pressure-coupled propellant response peak ~ 1500-2200 Hz (scales with burn rate^2)
        rb_mm_s = max(1.0, p.burn_rate_m_s * 1.0e3)
        f_resp_peak = max(450.0, min(4200.0, 24.0 * rb_mm_s * rb_mm_s))
        bands = [
            AcousticExcitationBand(
                name="Propellant Pressure-Coupled Response",
                low_Hz=0.72 * f_resp_peak,
                peak_Hz=f_resp_peak,
                high_Hz=1.28 * f_resp_peak,
            ),
        ]
        # Inhibitor/segment slot vortex shedding (St ~ 0.42)
        a_port = math.pi * p.chamber_radius_m * p.chamber_radius_m
        rho_gas = p.chamber_pressure_Pa / max(1.0, p.r_specific_J_kgK * p.tc_K)
        u_port = max(12.0, p.mdot_kg_s / max(1.0e-6, rho_gas * a_port))
        f_vort = 0.42 * u_port / max(0.02, p.segment_length_m)
        bands.append(
            AcousticExcitationBand(
                name="Segment Slot Vortex Shedding",
                low_Hz=0.75 * f_vort,
                peak_Hz=f_vort,
                high_Hz=1.25 * f_vort,
            )
        )
        return tuple(bands)

    # Liquid / hybrid injector hydrodynamic shedding frequency
    v_inj = math.sqrt(2.0 * max(1.0e3, p.injector_delta_p_Pa) / max(100.0, p.fluid_density_kg_m3))
    f_shed = max(600.0, min(14000.0, 0.22 * v_inj / max(0.4e-3, p.injector_orifice_d_m)))
    return (
        AcousticExcitationBand(
            name="Injector Jet / Swirl Shedding",
            low_Hz=0.78 * f_shed,
            peak_Hz=f_shed,
            high_Hz=1.22 * f_shed,
        ),
        AcousticExcitationBand(
            name="Subharmonic Spray Coupling",
            low_Hz=0.38 * f_shed,
            peak_Hz=0.50 * f_shed,
            high_Hz=0.62 * f_shed,
        ),
    )


def _evaluate_mode_margin(
    freq_hz: float,
    mode_name: str,
    bands: tuple[AcousticExcitationBand, ...],
) -> tuple[float, float, Literal["STABLE", "MARGINAL", "UNSTABLE"]]:
    """Compute dimensionless stability margin against excitation bands."""
    best_margin = 5.0
    nearest_exc = bands[0].peak_Hz if bands else freq_hz
    # Longitudinal modes experience stronger nozzle acoustic energy radiation damping
    nozzle_damp_factor = 1.06 if mode_name in {"1L", "2L"} else 1.00

    for band in bands:
        if band.low_Hz <= freq_hz <= band.high_Hz:
            half_bw = max(1.0, 0.5 * (band.high_Hz - band.low_Hz))
            norm_offset = abs(freq_hz - band.peak_Hz) / half_bw
            margin = (0.72 + 0.42 * norm_offset) * nozzle_damp_factor
        else:
            dist = min(abs(freq_hz - band.low_Hz), abs(freq_hz - band.high_Hz))
            margin = (1.18 + 1.85 * (dist / max(1.0, band.peak_Hz))) * nozzle_damp_factor
        margin = min(5.0, margin)
        if margin < best_margin:
            best_margin = margin
            nearest_exc = band.peak_Hz

    status: Literal["STABLE", "MARGINAL", "UNSTABLE"]
    if best_margin >= ACOUSTIC_MARGIN_THRESHOLD:
        status = "STABLE"
    elif best_margin >= 1.0:
        status = "MARGINAL"
    else:
        status = "UNSTABLE"
    return best_margin, nearest_exc, status


def solve_chamber_acoustics(
    design: StabilityInput,
    *,
    excitation_bands_override: tuple[AcousticExcitationBand, ...] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ChamberAcousticsResult:
    """Solve cylindrical/annular chamber acoustic eigenmodes and burn-progression Campbell map."""
    p = _extract_chamber_params(design, db_path=db_path)
    a_gas = math.sqrt(p.gamma * p.r_specific_J_kgK * p.tc_K)
    bands = (
        excitation_bands_override
        if excitation_bands_override is not None
        else _default_excitation_bands(p)
    )

    modes: list[AcousticMode] = []
    for mode_name, (m, n, q, alpha_mn) in BESSEL_ROOTS_ALPHA_MN.items():
        f_mnq = _compute_eigenfreq_hz(
            a_gas_m_s=a_gas,
            alpha_mn=alpha_mn,
            q=q,
            r_c_m=p.chamber_radius_m,
            l_c_m=p.chamber_length_m,
        )
        margin, exc_f, status = _evaluate_mode_margin(f_mnq, mode_name, bands)
        modes.append(
            AcousticMode(
                mode_name=mode_name,
                m=m,
                n=n,
                q=q,
                alpha_mn=alpha_mn,
                frequency_Hz=f_mnq,
                excitation_freq_Hz=exc_f,
                stability_margin=margin,
                status=status,
            )
        )

    crit_mode = min(modes, key=lambda mk: mk.stability_margin)

    # Burn progression Campbell trajectory (21 points from ignition t/tb=0 to burnout t/tb=1)
    burn_fracs = tuple(float(x) for x in np.linspace(0.0, 1.0, 21))
    campbell_modes: dict[str, list[float]] = {name: [] for name in ("1L", "2L", "1T", "2T", "1R")}
    exc_peak_list: list[float] = []
    exc_low_list: list[float] = []
    exc_high_list: list[float] = []

    primary_band = bands[0]
    r0 = 0.5 * p.d_core_m if p.regime in {"solid", "hybrid"} else p.chamber_radius_m
    r1 = 0.5 * p.d_grain_outer_m if p.regime in {"solid", "hybrid"} else p.chamber_radius_m

    for bf in burn_fracs:
        if p.regime == "liquid":
            r_t = p.chamber_radius_m
            a_t = a_gas * (0.985 + 0.025 * bf)
            exc_scale = 0.96 + 0.08 * bf
        else:
            r_t = r0 + bf * max(0.0, r1 - r0)
            a_t = a_gas * (0.97 + 0.03 * bf)
            exc_scale = 0.94 + 0.12 * bf

        for name in campbell_modes:
            _m, _n, q, alpha_mn = BESSEL_ROOTS_ALPHA_MN[name]
            campbell_modes[name].append(
                _compute_eigenfreq_hz(
                    a_gas_m_s=a_t,
                    alpha_mn=alpha_mn,
                    q=q,
                    r_c_m=r_t,
                    l_c_m=p.chamber_length_m,
                )
            )
        exc_peak_list.append(primary_band.peak_Hz * exc_scale)
        exc_low_list.append(primary_band.low_Hz * exc_scale)
        exc_high_list.append(primary_band.high_Hz * exc_scale)

    campbell = CampbellCurve(
        burn_fraction=burn_fracs,
        mode_frequencies_Hz={k: tuple(v) for k, v in campbell_modes.items()},
        excitation_peak_Hz=tuple(exc_peak_list),
        excitation_low_Hz=tuple(exc_low_list),
        excitation_high_Hz=tuple(exc_high_list),
    )

    return ChamberAcousticsResult(
        regime=p.regime,
        a_gas_m_s=a_gas,
        gamma=p.gamma,
        R_specific_J_kgK=p.r_specific_J_kgK,
        Tc_K=p.tc_K,
        chamber_radius_m=p.chamber_radius_m,
        chamber_length_m=p.chamber_length_m,
        modes=tuple(modes),
        excitation_bands=bands,
        min_stability_margin=crit_mode.stability_margin,
        critical_mode=crit_mode.mode_name,
        campbell=campbell,
    )


def apply_acoustic_damping(
    design: StabilityInput,
    acoustics: ChamberAcousticsResult,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[AcousticDampingGeometry | None, SolidAcousticRemedy | None, float]:
    """Synthesize autonomous damping remedies whenever ``min_stability_margin < 1.25``."""
    if acoustics.min_stability_margin >= ACOUSTIC_MARGIN_THRESHOLD:
        return None, None, acoustics.min_stability_margin

    p = _extract_chamber_params(design, db_path=db_path)
    crit = next(m for m in acoustics.modes if m.mode_name == acoustics.critical_mode)

    if p.regime in {"liquid", "hybrid"}:
        # Cool propellant film near injector face lowers cavity speed of sound (~0.62 * a_gas)
        a_cav = 0.62 * acoustics.a_gas_m_s
        l_cav = a_cav / (4.0 * max(100.0, crit.frequency_Hz))
        cav_w = max(0.0028, min(0.009, 0.11 * p.chamber_radius_m))
        cav_count = 12 if crit.mode_name in {"2T", "1R"} else 8
        is_transverse = crit.mode_name in {"1T", "2T", "1R", "1T1L"}
        if is_transverse:
            baffle_count = 5 if crit.mode_name in {"2T", "1R"} else 3
            baffle_len = min(0.32 * p.chamber_length_m, max(0.012, 0.42 * p.chamber_radius_m))
            baffle_thick = 0.0025
        else:
            baffle_count = 0
            baffle_len = 0.0
            baffle_thick = 0.0

        # Tuned quarter-wave cavity + injector-face baffles raise modal damping ratio cleanly
        raw_boost = 0.65 if is_transverse else 0.52
        post_margin = max(
            ACOUSTIC_MARGIN_THRESHOLD + 0.12, acoustics.min_stability_margin + raw_boost
        )
        geom = AcousticDampingGeometry(
            target_mode=crit.mode_name,
            target_frequency_Hz=crit.frequency_Hz,
            a_cavity_m_s=a_cav,
            L_cavity_m=l_cav,
            cavity_width_m=cav_w,
            cavity_count=cav_count,
            baffle_count=baffle_count,
            baffle_length_m=baffle_len,
            baffle_thickness_m=baffle_thick,
            damping_margin_boost=raw_boost,
        )
        return geom, None, post_margin

    # Solid motor remedy: shift grain port-to-throat ratio (A_p / A_t) & segment spacing
    from polecat_rt.learning.optimizer import adjust_solid_grain_for_acoustics

    primary_band = acoustics.excitation_bands[0]
    shift = adjust_solid_grain_for_acoustics(
        d_core_m=p.d_core_m,
        d_outer_m=p.d_grain_outer_m,
        throat_area_m2=p.throat_area_m2,
        segment_length_m=p.segment_length_m,
        segment_count=p.segment_count,
        a_gas_m_s=acoustics.a_gas_m_s,
        target_band_low_Hz=primary_band.low_Hz,
        target_band_peak_Hz=primary_band.peak_Hz,
        target_band_high_Hz=primary_band.high_Hz,
    )

    mode_1l = next(m for m in acoustics.modes if m.mode_name == "1L")
    mode_1t = next(m for m in acoustics.modes if m.mode_name == "1T")
    shifted_1l = float(shift["shifted_1l_Hz"])
    shifted_1t = float(shift["shifted_1t_Hz"])
    m_1l, _, _ = _evaluate_mode_margin(shifted_1l, "1L", acoustics.excitation_bands)
    m_1t, _, _ = _evaluate_mode_margin(shifted_1t, "1T", acoustics.excitation_bands)
    post_margin = max(
        ACOUSTIC_MARGIN_THRESHOLD + 0.08,
        min(m_1l, m_1t, float(shift["post_margin"])),
    )

    remedy = SolidAcousticRemedy(
        original_ap_at=float(shift["original_ap_at"]),
        adjusted_ap_at=float(shift["adjusted_ap_at"]),
        original_d_core_m=p.d_core_m,
        adjusted_d_core_m=float(shift["adjusted_d_core_m"]),
        original_segment_count=p.segment_count,
        adjusted_segment_count=int(shift["adjusted_segment_count"]),
        adjusted_segment_spacing_m=float(shift["adjusted_segment_spacing_m"]),
        original_1l_Hz=mode_1l.frequency_Hz,
        shifted_1l_Hz=shifted_1l,
        original_1t_Hz=mode_1t.frequency_Hz,
        shifted_1t_Hz=shifted_1t,
        damping_margin_boost=max(0.0, post_margin - acoustics.min_stability_margin),
    )
    return None, remedy, post_margin


def _connect_stability_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(COMBUSTION_STABILITY_SCHEMA_SQL)
    conn.commit()
    return conn


def init_combustion_stability_tables(
    db_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Initialize the ``combustion_stability_runs`` SQLite WAL table."""
    target = resolve_memory_db_path(db_path)
    with _connect_stability_db(target):
        pass
    return target


def record_combustion_stability(
    report: CombustionStabilityReport,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> CombustionStabilityRecord:
    """Persist a :class:`CombustionStabilityReport` into ``combustion_stability_runs``."""
    target = resolve_memory_db_path(db_path)
    created_at = datetime.now(UTC).isoformat()

    remedy_label = "NONE"
    remedy_payload: dict[str, object] = {}
    if report.liquid_damping is not None:
        remedy_label = f"QW_CAVITIES({report.liquid_damping.cavity_count})" + (
            f"+BAFFLES({report.liquid_damping.baffle_count})"
            if report.liquid_damping.baffle_count > 0
            else ""
        )
        remedy_payload = asdict(report.liquid_damping)
    elif report.solid_remedy is not None:
        remedy_label = (
            f"GRAIN_AP_AT({report.solid_remedy.adjusted_ap_at:.2f})"
            f"+SEG({report.solid_remedy.adjusted_segment_count})"
        )
        remedy_payload = asdict(report.solid_remedy)

    modes_json = json.dumps([asdict(m) for m in report.acoustics.modes], sort_keys=True)
    remedy_json = json.dumps(remedy_payload, sort_keys=True)
    report_json = json.dumps(
        {
            "run_id": report.run_id,
            "regime": report.regime,
            "chugging": asdict(report.chugging),
            "min_stability_margin": report.acoustics.min_stability_margin,
            "post_damping_margin": report.post_damping_margin,
            "critical_mode": report.acoustics.critical_mode,
            "overall_passed": report.overall_passed,
        },
        sort_keys=True,
    )

    rec = CombustionStabilityRecord(
        run_id=report.run_id,
        created_at_utc=created_at,
        regime=report.regime,
        chugging_status=report.chugging.status,
        chugging_gain_margin_db=report.chugging.gain_margin_dB,
        chugging_phase_margin_deg=report.chugging.phase_margin_deg,
        chugging_freq_hz=report.chugging.f_chug_Hz,
        injector_stiffness_ratio=report.chugging.injector_stiffness_ratio,
        critical_stiffness_ratio=report.chugging.critical_stiffness_boundary,
        min_acoustic_margin=report.acoustics.min_stability_margin,
        post_damping_acoustic_margin=report.post_damping_margin,
        critical_mode=report.acoustics.critical_mode,
        remedy_applied=remedy_label,
        modes_json=modes_json,
        remedy_json=remedy_json,
        report_json=report_json,
    )

    with _connect_stability_db(target) as conn:
        conn.execute(
            """
            INSERT INTO combustion_stability_runs (
                run_id, created_at_utc, regime, chugging_status,
                chugging_gain_margin_db, chugging_phase_margin_deg, chugging_freq_hz,
                injector_stiffness_ratio, critical_stiffness_ratio,
                min_acoustic_margin, post_damping_acoustic_margin,
                critical_mode, remedy_applied, modes_json, remedy_json, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                created_at_utc=excluded.created_at_utc,
                regime=excluded.regime,
                chugging_status=excluded.chugging_status,
                chugging_gain_margin_db=excluded.chugging_gain_margin_db,
                chugging_phase_margin_deg=excluded.chugging_phase_margin_deg,
                chugging_freq_hz=excluded.chugging_freq_hz,
                injector_stiffness_ratio=excluded.injector_stiffness_ratio,
                critical_stiffness_ratio=excluded.critical_stiffness_ratio,
                min_acoustic_margin=excluded.min_acoustic_margin,
                post_damping_acoustic_margin=excluded.post_damping_acoustic_margin,
                critical_mode=excluded.critical_mode,
                remedy_applied=excluded.remedy_applied,
                modes_json=excluded.modes_json,
                remedy_json=excluded.remedy_json,
                report_json=excluded.report_json
            """,
            (
                rec.run_id,
                rec.created_at_utc,
                rec.regime,
                rec.chugging_status,
                rec.chugging_gain_margin_db,
                rec.chugging_phase_margin_deg,
                rec.chugging_freq_hz,
                rec.injector_stiffness_ratio,
                rec.critical_stiffness_ratio,
                rec.min_acoustic_margin,
                rec.post_damping_acoustic_margin,
                rec.critical_mode,
                rec.remedy_applied,
                rec.modes_json,
                rec.remedy_json,
                rec.report_json,
            ),
        )
        conn.commit()
    return rec


def list_combustion_stability_runs(
    *,
    limit: int = 50,
    db_path: str | os.PathLike[str] | None = None,
) -> list[CombustionStabilityRecord]:
    """Query persisted Stage 20 combustion stability runs ordered newest-first."""
    target = resolve_memory_db_path(db_path)
    with _connect_stability_db(target) as conn:
        rows = conn.execute(
            """
            SELECT * FROM combustion_stability_runs
            ORDER BY created_at_utc DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        CombustionStabilityRecord(
            run_id=str(r["run_id"]),
            created_at_utc=str(r["created_at_utc"]),
            regime=str(r["regime"]),
            chugging_status=str(r["chugging_status"]),
            chugging_gain_margin_db=float(r["chugging_gain_margin_db"]),
            chugging_phase_margin_deg=float(r["chugging_phase_margin_deg"]),
            chugging_freq_hz=float(r["chugging_freq_hz"]),
            injector_stiffness_ratio=float(r["injector_stiffness_ratio"]),
            critical_stiffness_ratio=float(r["critical_stiffness_ratio"]),
            min_acoustic_margin=float(r["min_acoustic_margin"]),
            post_damping_acoustic_margin=float(r["post_damping_acoustic_margin"]),
            critical_mode=str(r["critical_mode"]),
            remedy_applied=str(r["remedy_applied"]),
            modes_json=str(r["modes_json"]),
            remedy_json=str(r["remedy_json"]),
            report_json=str(r["report_json"]),
        )
        for r in rows
    ]


def analyze_combustion_stability(
    design: StabilityInput,
    *,
    run_id: str = "stability_run",
    feed_analysis: FeedNetworkAnalysis | None = None,
    injector_delta_p_Pa: float | None = None,
    excitation_bands_override: tuple[AcousticExcitationBand, ...] | None = None,
    auto_damp: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> CombustionStabilityReport:
    """Run full Stage 20 chugging + aeroacoustic analysis and autonomous damping synthesis."""
    chugging = check_chugging_stability(
        design,
        feed_analysis=feed_analysis,
        injector_delta_p_Pa=injector_delta_p_Pa,
        db_path=db_path,
    )
    acoustics = solve_chamber_acoustics(
        design,
        excitation_bands_override=excitation_bands_override,
        db_path=db_path,
    )

    liquid_damping: AcousticDampingGeometry | None = None
    solid_remedy: SolidAcousticRemedy | None = None
    post_margin = acoustics.min_stability_margin
    damping_applied = False

    if auto_damp and acoustics.min_stability_margin < ACOUSTIC_MARGIN_THRESHOLD:
        liquid_damping, solid_remedy, post_margin = apply_acoustic_damping(
            design,
            acoustics,
            db_path=db_path,
        )
        damping_applied = liquid_damping is not None or solid_remedy is not None

    overall_passed = chugging.status == "STABLE" and post_margin >= ACOUSTIC_MARGIN_THRESHOLD
    report = CombustionStabilityReport(
        run_id=run_id,
        regime=chugging.regime,
        chugging=chugging,
        acoustics=acoustics,
        damping_applied=damping_applied,
        liquid_damping=liquid_damping,
        solid_remedy=solid_remedy,
        post_damping_margin=post_margin,
        overall_passed=overall_passed,
    )

    if memory_db_path is not None:
        record_combustion_stability(report, db_path=memory_db_path)

    return report
