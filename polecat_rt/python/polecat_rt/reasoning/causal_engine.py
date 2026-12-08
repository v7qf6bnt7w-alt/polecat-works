"""Stage 23: First-Principles Causal Physics Reasoning, 5-Whys Diagnostics & Physical Limits.

Models the full propulsion causal chain (``combustion`` -> ``nozzle_expansion``
-> ``boundary_layer_heat`` -> ``wall_thermal_conduction`` -> ``mechanical_loads``
-> ``mass_and_impulse``) as an explicit SymPy + NumPy Directed Acyclic Graph
(DAG), traces failure bottlenecks upstream via exact partial derivatives
(5-Whys physics trace), ranks corrective actions by physical leverage, and
quantifies hard theoretical efficiency and mass ceilings (``0%..100%``
Perfection Index).

All physical quantities are coherent SI (``Pa``, ``K``, ``m``, ``kg``, ``s``, ``N``).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import sympy as sp  # type: ignore[import-untyped]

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
    get_material_info,
    get_material_props,
    get_propellant_props,
)
from polecat_rt.memory.design_store import resolve_memory_db_path
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    STANDARD_GRAVITY_M_S2,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.generator import CADAssemblyResult
    from polecat_rt.external_solvers.su2_nozzle import NozzleCFDResult
    from polecat_rt.external_solvers.thermal_coupling import ThermalCouplingResult
    from polecat_rt.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "CAUSAL_NODE_ORDER",
    "CAUSAL_SCHEMA_SQL",
    "CausalAnalysisBundle",
    "CausalDiagnosisReport",
    "CausalGraph",
    "CausalNode",
    "CausalRecord",
    "CausalWhyStep",
    "CorrectiveAction",
    "FailureBottleneckDiagnosis",
    "ImprovabilityTier",
    "IspLossBreakdown",
    "MassOverheadBreakdown",
    "PhysicalLimitsReport",
    "SensitivityDriver",
    "SubsystemCeilingReport",
    "analyze_causal_physics",
    "build_causal_graph",
    "compute_physical_limits",
    "diagnose_why_and_how",
    "init_causal_tables",
    "list_causal_analyses",
    "record_causal_analysis",
]

CAUSAL_NODE_ORDER: Final[tuple[str, ...]] = (
    "combustion",
    "nozzle_expansion",
    "boundary_layer_heat",
    "wall_thermal_conduction",
    "mechanical_loads",
    "mass_and_impulse",
)

CAUSAL_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS causal_diagnostics_runs (
    run_id                      TEXT PRIMARY KEY,
    created_at_utc              TEXT NOT NULL,
    overall_health              TEXT NOT NULL,
    governing_constraint        TEXT NOT NULL,
    overall_perfection_pct      REAL NOT NULL,
    overall_tier                TEXT NOT NULL,
    isp_ideal_s                 REAL NOT NULL,
    isp_actual_s                REAL NOT NULL,
    ideal_thin_wall_mass_kg     REAL NOT NULL,
    actual_dry_mass_kg          REAL NOT NULL,
    report_json                 TEXT NOT NULL
) STRICT;
"""

_G0: Final[float] = STANDARD_GRAVITY_M_S2
_STEFAN_BOLTZMANN: Final[float] = 5.670374419e-8


class ImprovabilityTier(StrEnum):
    """Engineering improvability tier relative to hard physical limits."""

    HIGHLY_IMPROVABLE = "HIGHLY_IMPROVABLE"
    DIMINISHING_RETURNS = "DIMINISHING_RETURNS"
    NEAR_THEORETICAL_LIMIT = "NEAR_THEORETICAL_LIMIT"


@dataclass(frozen=True, slots=True)
class CausalNode:
    """Single physical domain node in the propulsion causal DAG."""

    node_id: str
    title: str
    upstream_nodes: tuple[str, ...]
    downstream_nodes: tuple[str, ...]
    symbolic_equations: Mapping[str, str]
    latex_equations: Mapping[str, str]
    assumptions: tuple[str, ...]
    inputs: Mapping[str, float]
    outputs: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class CausalGraph:
    """Directed Acyclic Graph encoding governing physics equations and numerical state."""

    nodes: Mapping[str, CausalNode]
    edges: tuple[tuple[str, str], ...]
    raw_params: Mapping[str, float]
    _sympy_registry: dict[tuple[str, str], tuple[sp.Expr, dict[str, sp.Symbol]]] = field(
        default_factory=dict, repr=False
    )

    def topological_order(self) -> tuple[str, ...]:
        """Return verified topological node sequence (raises ValueError if cyclic)."""
        in_deg: dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for src, dst in self.edges:
            if src in self.nodes and dst in self.nodes:
                adj[src].append(dst)
                in_deg[dst] += 1

        q: deque[str] = deque(nid for nid, d in in_deg.items() if d == 0)
        order: list[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in adj[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)
        if len(order) != len(self.nodes):
            raise ValueError("CausalGraph contains a cycle; DAG invariant violated.")
        return tuple(order)

    def upstream_ancestors(self, node_id: str) -> tuple[str, ...]:
        """Return all upstream ancestor node IDs feeding ``node_id``."""
        visited: set[str] = set()
        stack: list[str] = list(self.nodes[node_id].upstream_nodes)
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                stack.extend(self.nodes[cur].upstream_nodes)
        return tuple(n for n in CAUSAL_NODE_ORDER if n in visited)

    def downstream_descendants(self, node_id: str) -> tuple[str, ...]:
        """Return all downstream node IDs affected by ``node_id``."""
        visited: set[str] = set()
        stack: list[str] = list(self.nodes[node_id].downstream_nodes)
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                stack.extend(self.nodes[cur].downstream_nodes)
        return tuple(n for n in CAUSAL_NODE_ORDER if n in visited)

    def symbolic_partial_derivative(
        self,
        node_id: str,
        output_name: str,
        var_name: str,
    ) -> tuple[str, float]:
        """Compute exact ``sympy.diff(expr, var)`` and evaluate numerically at node inputs."""
        key = (node_id, output_name)
        if key not in self._sympy_registry:
            raise KeyError(f"No symbolic equation registered for {key!r}")
        expr, sym_map = self._sympy_registry[key]
        sym = sym_map.get(var_name)
        if sym is None:
            return "0", 0.0
        deriv_expr = sp.diff(expr, sym)
        subs: dict[sp.Symbol, float] = {}
        node_vals = {**self.raw_params, **self.nodes[node_id].inputs, **self.nodes[node_id].outputs}
        for s_name, s_obj in sym_map.items():
            subs[s_obj] = float(node_vals.get(s_name, 0.0))
        eval_val = deriv_expr.evalf(subs=subs)
        num_val = float(complex(eval_val).real)
        return str(deriv_expr), num_val

    def to_dict(self) -> dict[str, Any]:
        """Serialize DAG structure, formulas, assumptions, inputs, and outputs to JSON dict."""
        return {
            "topological_order": list(self.topological_order()),
            "edges": [list(e) for e in self.edges],
            "nodes": {
                nid: {
                    "title": n.title,
                    "upstream_nodes": list(n.upstream_nodes),
                    "downstream_nodes": list(n.downstream_nodes),
                    "symbolic_equations": dict(n.symbolic_equations),
                    "latex_equations": dict(n.latex_equations),
                    "assumptions": list(n.assumptions),
                    "inputs": dict(n.inputs),
                    "outputs": dict(n.outputs),
                }
                for nid, n in self.nodes.items()
            },
        }


@dataclass(frozen=True, slots=True)
class CausalWhyStep:
    """Single step in an upstream '5-Whys' physical root-cause explanation trace."""

    level: int
    node_id: str
    statement: str
    governing_equation: str
    quantified_value: str


@dataclass(frozen=True, slots=True)
class SensitivityDriver:
    """Exact local partial derivative dMargin/dx_i and dimensionless leverage score."""

    variable_name: str
    node_id: str
    current_value: float
    units: str
    partial_derivative: float
    normalized_elasticity: float
    symbolic_derivative: str


@dataclass(frozen=True, slots=True)
class CorrectiveAction:
    """Physics-ranked design modification with predicted margin improvement."""

    rank: int
    parameter_name: str
    current_value: float
    recommended_value: float
    units: str
    expected_margin_delta: float
    physical_leverage_score: float
    rationale: str


@dataclass(frozen=True, slots=True)
class FailureBottleneckDiagnosis:
    """Root-cause physical explanation & 5-Whys trace for a governing constraint."""

    constraint_name: str
    status: Literal["FAILED", "BOTTLENECK", "HEALTHY"]
    observed_margin: float
    primary_driver_node: str
    primary_driver_variable: str
    root_cause_summary: str
    five_whys_trace: tuple[CausalWhyStep, ...]
    sensitivities: tuple[SensitivityDriver, ...]
    corrective_actions: tuple[CorrectiveAction, ...]


@dataclass(frozen=True, slots=True)
class CausalDiagnosisReport:
    """Complete root-cause bottleneck report across structural, thermal, CFD & mass constraints."""

    overall_health: Literal["HEALTHY", "BOTTLENECK_LIMITED", "CONSTRAINT_FAILED"]
    governing_constraint: str
    diagnoses: tuple[FailureBottleneckDiagnosis, ...]
    top_ranked_actions: tuple[CorrectiveAction, ...]


@dataclass(frozen=True, slots=True)
class IspLossBreakdown:
    """Ideal 1D isentropic Isp ceiling vs. delivered Isp and physics loss breakdown."""

    isp_ideal_s: float
    isp_actual_s: float
    chemical_kinetics_loss_s: float
    divergence_loss_s: float
    boundary_layer_friction_loss_s: float
    two_phase_flow_loss_s: float
    total_loss_s: float


@dataclass(frozen=True, slots=True)
class MassOverheadBreakdown:
    """Minimum theoretical pressure-vessel mass ceiling vs. actual CAD dry mass breakdown."""

    ideal_thin_wall_mass_kg: float
    actual_dry_mass_kg: float
    safety_factor_wall_overhead_kg: float
    flanges_and_closures_overhead_kg: float
    seals_and_grooves_overhead_kg: float
    thermal_liner_overhead_kg: float
    nozzle_and_dfm_min_overhead_kg: float
    total_overhead_kg: float


@dataclass(frozen=True, slots=True)
class SubsystemCeilingReport:
    """Theoretical ceiling & Perfection Index (0..100%) for a single engine subsystem."""

    subsystem: str
    theoretical_limit_value: float
    achieved_value: float
    units: str
    perfection_index_pct: float
    remaining_headroom_pct: float
    tier: ImprovabilityTier
    explanation: str


@dataclass(frozen=True, slots=True)
class PhysicalLimitsReport:
    """Hard chemistry/physics theoretical ceilings & engineering improvability report."""

    isp_ceiling: IspLossBreakdown
    mass_ceiling: MassOverheadBreakdown
    subsystems: tuple[SubsystemCeilingReport, ...]
    overall_perfection_index_pct: float
    overall_tier: ImprovabilityTier


@dataclass(frozen=True, slots=True)
class CausalAnalysisBundle:
    """Full Stage 23 causal DAG, root-cause diagnosis, and physical-limits analysis."""

    run_id: str
    graph: CausalGraph
    diagnosis: CausalDiagnosisReport
    limits: PhysicalLimitsReport


@dataclass(frozen=True, slots=True)
class CausalRecord:
    """SQLite WAL readback record from ``causal_diagnostics_runs``."""

    run_id: str
    created_at_utc: str
    overall_health: str
    governing_constraint: str
    overall_perfection_pct: float
    overall_tier: str
    isp_ideal_s: float
    isp_actual_s: float
    ideal_thin_wall_mass_kg: float
    actual_dry_mass_kg: float
    report_json: str


def _solve_mach_exit(eps: float, gamma: float) -> float:
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    m = 1.6 + 0.45 * max(0.0, eps - 2.0)
    for _ in range(16):
        term = 1.0 + 0.5 * gm1 * m * m
        f = (1.0 / m) * math.pow((2.0 / gp1) * term, gp1 / (2.0 * gm1)) - eps
        if abs(f) < 1.0e-7:
            break
        m2 = m + 1.0e-5
        term2 = 1.0 + 0.5 * gm1 * m2 * m2
        f2 = (1.0 / m2) * math.pow((2.0 / gp1) * term2, gp1 / (2.0 * gm1)) - eps
        df = (f2 - f) / 1.0e-5
        m = max(1.02, m - f / (df if abs(df) > 1.0e-9 else 1.0))
    return m


def _extract_design_params(
    design: EngineState | Ballistics1DSolution | PropulsionSolution | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    thermal_result: ThermalCouplingResult | None = None,
    cfd_result: NozzleCFDResult | None = None,
    overrides: Mapping[str, float] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, float]:
    """Extract unified coherent-SI parameter dictionary across all propulsion regimes."""
    if isinstance(design, DesignRequirements):
        state = solve_ballistics_1d(design, db_path=db_path).state
    elif isinstance(design, Ballistics1DSolution):
        state = design.state
    elif isinstance(design, EngineState):
        if design.ballistics is None or design.casing is None or design.nozzle is None:
            state = solve_ballistics_1d(design, db_path=db_path).state
        else:
            state = design
    else:
        state = design.state

    req = state.requirements
    pc = float(
        state.ballistics.avg_chamber_pressure_Pa
        if state.ballistics is not None
        else req.design_chamber_pressure_Pa
    )
    a_t = float(state.nozzle.throat_area_m2) if state.nozzle is not None else 2.5e-4
    r_t = math.sqrt(a_t / math.pi)
    eps = float(state.nozzle.expansion_ratio) if state.nozzle is not None else 6.0
    alpha_div = (
        float(state.nozzle.divergence_half_angle_rad)
        if state.nozzle is not None
        else math.radians(15.0)
    )
    r_fillet_factor = float(state.r_fillet)

    if state.casing is not None:
        r_i = 0.5 * float(state.casing.inner_diameter_m)
        t_wall = float(state.casing.wall_thickness_m)
        l_c = float(state.casing.length_m)
    else:
        r_i = 0.42 * float(req.max_outer_diameter_m)
        t_wall = 0.004
        l_c = 0.25

    t_burn = float(req.burn_time_s)
    sf = float(req.safety_factor)
    cas_mat = get_material_props(
        req.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=db_path
    )
    cas_info = get_material_info(req.casing_material_id, db_path=db_path)
    cas_hot = get_material_props(
        req.casing_material_id, min(float(cas_info.T_max_K), 480.0), db_path=db_path
    )
    noz_mat = get_material_props(req.nozzle_material_id, 900.0, db_path=db_path)
    noz_info = get_material_info(req.nozzle_material_id, db_path=db_path)
    noz_hot = get_material_props(
        req.nozzle_material_id, min(float(noz_info.T_max_K), 1450.0), db_path=db_path
    )

    # Propellant thermochemistry
    if req.propulsion_regime is PropulsionRegime.SOLID:
        prop = get_propellant_props(req.propellant_id, db_path=db_path)
        tc_k = float(prop.flame_temp_K)
        gamma = float(prop.gamma)
        r_spec = float(prop.specific_gas_constant_J_kgK)
        eta_c_star = float(prop.eta_c_star)
        eta_noz = float(prop.eta_nozzle)
        a_r = float(prop.burn_rate_coeff_a)
        n_r = float(prop.pressure_exponent_n)
    elif req.propulsion_regime is PropulsionRegime.LIQUID_REGEN:
        lcfg = req.liquid_config if req.liquid_config is not None else LiquidEngineConfig()
        pair_info = get_bipropellant_pair_info(lcfg.propellant_pair_id, db_path=db_path)
        tc_pts = get_bipropellant_thermochem(
            lcfg.propellant_pair_id, lcfg.of_ratio, db_path=db_path
        )
        tc_k = float(tc_pts.flame_temp_K)
        gamma = float(tc_pts.gamma)
        r_spec = R_UNIVERSAL_J_molK / float(tc_pts.molar_mass_kg_mol)
        eta_c_star = float(pair_info.eta_c_star)
        eta_noz = float(pair_info.eta_nozzle)
        a_r = 1.0e-5
        n_r = 0.0
    else:
        hcfg = req.hybrid_config if req.hybrid_config is not None else HybridMotorConfig()
        pair_info = get_bipropellant_pair_info(hcfg.propellant_pair_id, db_path=db_path)
        tc_pts = get_bipropellant_thermochem(
            hcfg.propellant_pair_id, hcfg.of_ratio_target, db_path=db_path
        )
        tc_k = float(tc_pts.flame_temp_K)
        gamma = float(tc_pts.gamma)
        r_spec = R_UNIVERSAL_J_molK / float(tc_pts.molar_mass_kg_mol)
        eta_c_star = float(pair_info.eta_c_star)
        eta_noz = float(pair_info.eta_nozzle)
        a_r = 1.0e-5
        n_r = 0.0

    if cfd_result is not None:
        eta_noz = float(cfd_result.eta_nozzle_cfd)

    if state.mass is not None:
        m_prop = float(state.mass.propellant_mass_kg)
        m_dry = float(state.mass.total_mass_kg - state.mass.propellant_mass_kg)
    else:
        cas_vol = math.pi * ((r_i + t_wall) ** 2 - r_i**2) * l_c
        m_prop = (
            float(state.ballistics.total_impulse_Ns)
            / max(100.0, float(state.ballistics.specific_impulse_s) * _G0)
            if state.ballistics is not None
            else 0.8
        )
        m_dry = max(0.20, cas_vol * float(cas_mat.density_kg_m3) + 0.32 + 0.08 * m_prop)

    if cad_result is not None:
        m_dry = float(cad_result.total_dry_mass_kg)

    # Calibrated thermal slope parameters
    t_cas_lo = float(cas_mat.T_K)
    t_cas_hi = float(cas_hot.T_K)
    drop_cas = max(
        0.02,
        min(
            0.80,
            (float(cas_mat.yield_strength_Pa) - float(cas_hot.yield_strength_Pa))
            / max(1.0, float(cas_mat.yield_strength_Pa)),
        ),
    )
    beta_cas = (
        drop_cas
        * max(50.0, float(cas_info.max_service_temp_K) - t_cas_lo)
        / max(1.0, t_cas_hi - t_cas_lo)
    )

    t_noz_lo = float(noz_mat.T_K)
    t_noz_hi = float(noz_hot.T_K)
    drop_noz = max(
        0.02,
        min(
            0.85,
            (float(noz_mat.yield_strength_Pa) - float(noz_hot.yield_strength_Pa))
            / max(1.0, float(noz_mat.yield_strength_Pa)),
        ),
    )
    beta_noz = (
        drop_noz
        * max(100.0, float(noz_info.max_service_temp_K) - t_noz_lo)
        / max(1.0, t_noz_hi - t_noz_lo)
    )

    params: dict[str, float] = {
        "a_r": a_r,
        "P_c": pc,
        "n_r": n_r,
        "gamma": gamma,
        "R_spec": r_spec,
        "T_c": tc_k,
        "eta_c_star": eta_c_star,
        "A_t": a_t,
        "r_t": r_t,
        "eps": eps,
        "P_amb": AMBIENT_PRESSURE_PA,
        "alpha_div": alpha_div,
        "eta_noz": eta_noz,
        "r_fillet_factor": r_fillet_factor,
        "Pr": 0.72,
        "mu_gas": 6.8e-5,
        "cp_gas": (gamma / max(0.05, gamma - 1.0)) * r_spec,
        "eps_rad": 0.28,
        "T_init": 295.0,
        "T_wall_est": 820.0,
        "t_burn": t_burn,
        "k_noz": max(12.0, float(noz_mat.thermal_conductivity_W_mK)),
        "rho_noz": float(noz_mat.density_kg_m3),
        "cp_noz": max(450.0, float(noz_mat.specific_heat_J_kgK)),
        "sigma_y0_noz": float(noz_mat.yield_strength_Pa),
        "beta_T_noz": max(0.15, beta_noz),
        "T_ref_noz": t_noz_lo,
        "T_max_serv_noz": max(float(noz_info.max_service_temp_K), 1400.0),
        "E_noz": float(noz_mat.youngs_modulus_Pa),
        "alpha_noz": max(3.0e-6, float(noz_mat.thermal_expansion_per_K)),
        "nu_noz": max(0.05, min(0.45, float(noz_mat.poisson_ratio))),
        "liner_thickness_m": 0.0020,
        "t_wall": t_wall,
        "r_i": r_i,
        "L_c": l_c,
        "rho_cas": float(cas_mat.density_kg_m3),
        "cp_cas": max(450.0, float(cas_mat.specific_heat_J_kgK)),
        "sigma_y0_cas": float(cas_mat.yield_strength_Pa),
        "beta_T_cas": max(0.10, beta_cas),
        "T_ref_cas": t_cas_lo,
        "T_max_serv_cas": float(cas_info.max_service_temp_K),
        "groove_depth_m": 1.35e-3,
        "groove_fillet_m": 0.50e-3,
        "SF": sf,
        "g0": _G0,
        "m_prop": m_prop,
        "m_dry": m_dry,
        "t_wall_noz_eff": max(0.003, 0.4 * r_t),
        "closure_fos": (
            float(state.closure.governing_safety_factor) if state.closure is not None else 1.5
        ),
        "galling_risk": (
            1.0 if (state.closure is not None and state.closure.galling_risk) else 0.0
        ),
        "isp_system_s": (
            float(state.engine_cycle.isp_system_s)
            if state.engine_cycle is not None
            else (
                float(state.ballistics.specific_impulse_s)
                if state.ballistics is not None
                else 120.0
            )
        ),
        "engine_thrust_to_weight": (
            float(state.engine_cycle.engine_thrust_to_weight)
            if state.engine_cycle is not None
            else (
                float(state.ballistics.avg_thrust_N) / max(1.0, m_dry * _G0)
                if state.ballistics is not None
                else 25.0
            )
        ),
        "total_shaft_power_W": (
            float(state.engine_cycle.total_shaft_power_W) if state.engine_cycle is not None else 0.0
        ),
        "bleed_mass_fraction": (
            float(state.engine_cycle.bleed_mass_fraction) if state.engine_cycle is not None else 0.0
        ),
    }
    if thermal_result is not None:
        params["T_wall_est"] = min(2200.0, float(thermal_result.thermal.peak_nozzle_temp_K))

    if overrides:
        for k, v in overrides.items():
            params[k] = float(v)

    # Recompute derived M_e when eps or gamma was overridden
    params["A_t"] = math.pi * (params["r_t"] ** 2)
    params["M_e"] = _solve_mach_exit(params["eps"], params["gamma"])
    return params


def _eval_sympy_node(
    specs: list[tuple[str, sp.Expr, dict[str, sp.Symbol]]],
    env_vals: dict[str, float],
    registry: dict[tuple[str, str], tuple[sp.Expr, dict[str, sp.Symbol]]],
    node_id: str,
) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    sym_eqs: dict[str, str] = {}
    latex_eqs: dict[str, str] = {}
    outputs: dict[str, float] = {}
    for out_name, expr, sym_map in specs:
        sym_eqs[out_name] = str(expr)
        latex_eqs[out_name] = str(sp.latex(expr))
        subs = {sym: float(env_vals[sname]) for sname, sym in sym_map.items()}
        val = float(complex(expr.evalf(subs=subs)).real)
        outputs[out_name] = val
        env_vals[out_name] = val
        registry[(node_id, out_name)] = (expr, sym_map)
    return sym_eqs, latex_eqs, outputs


def build_causal_graph(
    design: EngineState | Ballistics1DSolution | PropulsionSolution | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    thermal_result: ThermalCouplingResult | None = None,
    cfd_result: NozzleCFDResult | None = None,
    overrides: Mapping[str, float] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> CausalGraph:
    """Construct an explicit SymPy + NumPy causal physics DAG for an engine design."""
    p = _extract_design_params(
        design,
        cad_result=cad_result,
        thermal_result=thermal_result,
        cfd_result=cfd_result,
        overrides=overrides,
        db_path=db_path,
    )
    env = dict(p)
    reg: dict[tuple[str, str], tuple[sp.Expr, dict[str, sp.Symbol]]] = {}

    # Shared SymPy symbols (strictly positive/real domains for clean differentiation)
    a_r, P_c, n_r, gamma, R_spec, T_c, eta_c_star, A_t = sp.symbols(
        "a_r P_c n_r gamma R_spec T_c eta_c_star A_t", positive=True
    )
    M_e, eps, P_amb, alpha_div, eta_noz = sp.symbols(
        "M_e eps P_amb alpha_div eta_noz", positive=True
    )
    r_t, r_fillet_factor, Pr, mu_gas, cp_gas, c_star_actual = sp.symbols(
        "r_t r_fillet_factor Pr mu_gas cp_gas c_star_actual", positive=True
    )
    T_aw_throat, T_wall_est, eps_rad, h_g_throat = sp.symbols(
        "T_aw_throat T_wall_est eps_rad h_g_throat", positive=True
    )
    T_init, q_total_throat, q_conv_throat, t_burn = sp.symbols(
        "T_init q_total_throat q_conv_throat t_burn", positive=True
    )
    k_noz, rho_noz, cp_noz, sigma_y0_noz, beta_T_noz, T_ref_noz, T_max_serv_noz = sp.symbols(
        "k_noz rho_noz cp_noz sigma_y0_noz beta_T_noz T_ref_noz T_max_serv_noz", positive=True
    )
    (
        rho_cas,
        cp_cas,
        t_wall,
        liner_thickness_m,
        sigma_y0_cas,
        beta_T_cas,
        T_ref_cas,
        T_max_serv_cas,
    ) = sp.symbols(
        "rho_cas cp_cas t_wall liner_thickness_m sigma_y0_cas beta_T_cas T_ref_cas T_max_serv_cas",
        positive=True,
    )
    r_i, groove_depth_m, groove_fillet_m, SF = sp.symbols(
        "r_i groove_depth_m groove_fillet_m SF", positive=True
    )
    E_noz, alpha_noz, nu_noz, T_wall_throat_K, T_wall_casing_K = sp.symbols(
        "E_noz alpha_noz nu_noz T_wall_throat_K T_wall_casing_K", positive=True
    )
    sigma_y_throat_Pa, sigma_y_casing_Pa = sp.symbols(
        "sigma_y_throat_Pa sigma_y_casing_Pa", positive=True
    )
    Cf_actual, g0, mdot, m_prop, m_dry = sp.symbols("Cf_actual g0 mdot m_prop m_dry", positive=True)

    # 1. Combustion Node
    vdk_expr = sp.sqrt(gamma) * (sp.Integer(2) / (gamma + 1)) ** (
        (gamma + 1) / (sp.Integer(2) * (gamma - 1))
    )
    c_star_id_expr = sp.sqrt(R_spec * T_c) / vdk_expr
    c_star_act_expr = eta_c_star * c_star_id_expr
    mdot_expr = (P_c * A_t) / c_star_act_expr
    r_dot_expr = a_r * (P_c**n_r)
    n1_sym, n1_lat, n1_out = _eval_sympy_node(
        [
            ("r_dot", r_dot_expr, {"a_r": a_r, "P_c": P_c, "n_r": n_r}),
            ("c_star_ideal", c_star_id_expr, {"gamma": gamma, "R_spec": R_spec, "T_c": T_c}),
            (
                "c_star_actual",
                c_star_act_expr,
                {"eta_c_star": eta_c_star, "gamma": gamma, "R_spec": R_spec, "T_c": T_c},
            ),
            (
                "mdot",
                mdot_expr,
                {
                    "P_c": P_c,
                    "A_t": A_t,
                    "eta_c_star": eta_c_star,
                    "gamma": gamma,
                    "R_spec": R_spec,
                    "T_c": T_c,
                },
            ),
        ],
        env,
        reg,
        "combustion",
    )

    # 2. Nozzle Gas Acceleration & Expansion Node
    p_e_expr = P_c * (1 + ((gamma - 1) / 2) * (M_e**2)) ** (-gamma / (gamma - 1))
    t_e_expr = T_c / (1 + ((gamma - 1) / 2) * (M_e**2))
    cf_id_expr = (
        sp.sqrt(
            (2 * (gamma**2) / (gamma - 1))
            * (sp.Integer(2) / (gamma + 1)) ** ((gamma + 1) / (gamma - 1))
            * (1 - (p_e_expr / P_c) ** ((gamma - 1) / gamma))
        )
        + ((p_e_expr - P_amb) / P_c) * eps
    )
    cf_act_expr = eta_noz * ((1 + sp.cos(alpha_div)) / 2) * cf_id_expr
    sep_ratio_expr = p_e_expr / P_amb
    n2_sym, n2_lat, n2_out = _eval_sympy_node(
        [
            ("P_e", p_e_expr, {"P_c": P_c, "gamma": gamma, "M_e": M_e}),
            ("T_e", t_e_expr, {"T_c": T_c, "gamma": gamma, "M_e": M_e}),
            (
                "Cf_ideal",
                cf_id_expr,
                {"P_c": P_c, "gamma": gamma, "M_e": M_e, "P_amb": P_amb, "eps": eps},
            ),
            (
                "Cf_actual",
                cf_act_expr,
                {
                    "eta_noz": eta_noz,
                    "alpha_div": alpha_div,
                    "P_c": P_c,
                    "gamma": gamma,
                    "M_e": M_e,
                    "P_amb": P_amb,
                    "eps": eps,
                },
            ),
            (
                "sep_ratio_Pe_Pamb",
                sep_ratio_expr,
                {"P_c": P_c, "gamma": gamma, "M_e": M_e, "P_amb": P_amb},
            ),
        ],
        env,
        reg,
        "nozzle_expansion",
    )

    # 3. Boundary-Layer Friction & Convective + Radiative Heat Transfer Node
    re_t_expr = (2 * r_t * P_c) / (mu_gas * c_star_actual)
    hg_expr = (
        (sp.Float(0.026) / ((2 * r_t) ** sp.Float(0.2)))
        * ((mu_gas ** sp.Float(0.2)) * cp_gas / (Pr ** sp.Float(0.6)))
        * ((P_c / c_star_actual) ** sp.Float(0.8))
        * ((sp.Integer(1) / r_fillet_factor) ** sp.Float(0.1))
    )
    t_aw_expr = T_c * (1 + (Pr ** (sp.Integer(1) / 3)) * ((gamma - 1) / 2)) / (1 + (gamma - 1) / 2)
    q_conv_expr = h_g_throat * (T_aw_throat - T_wall_est)
    q_rad_expr = eps_rad * sp.Float(_STEFAN_BOLTZMANN) * ((T_c**4) - (T_wall_est**4))
    q_tot_expr = q_conv_expr + q_rad_expr
    n3_sym, n3_lat, n3_out = _eval_sympy_node(
        [
            (
                "Re_t",
                re_t_expr,
                {"r_t": r_t, "P_c": P_c, "mu_gas": mu_gas, "c_star_actual": c_star_actual},
            ),
            (
                "h_g_throat",
                hg_expr,
                {
                    "r_t": r_t,
                    "mu_gas": mu_gas,
                    "cp_gas": cp_gas,
                    "Pr": Pr,
                    "P_c": P_c,
                    "c_star_actual": c_star_actual,
                    "r_fillet_factor": r_fillet_factor,
                },
            ),
            ("T_aw_throat", t_aw_expr, {"T_c": T_c, "Pr": Pr, "gamma": gamma}),
            (
                "q_conv_throat",
                q_conv_expr,
                {"h_g_throat": h_g_throat, "T_aw_throat": T_aw_throat, "T_wall_est": T_wall_est},
            ),
            (
                "q_rad_throat",
                q_rad_expr,
                {"eps_rad": eps_rad, "T_c": T_c, "T_wall_est": T_wall_est},
            ),
            (
                "q_total_throat",
                q_tot_expr,
                {
                    "h_g_throat": h_g_throat,
                    "T_aw_throat": T_aw_throat,
                    "T_wall_est": T_wall_est,
                    "eps_rad": eps_rad,
                    "T_c": T_c,
                },
            ),
        ],
        env,
        reg,
        "boundary_layer_heat",
    )

    # 4. Transient Wall Thermal Conduction & Yield Knockdown Node
    t_throat_expr = T_init + (q_total_throat * sp.sqrt(t_burn)) / sp.sqrt(
        sp.pi * k_noz * rho_noz * cp_noz
    )
    sy_throat_expr = sigma_y0_noz * (
        1 - beta_T_noz * ((T_wall_throat_K - T_ref_noz) / (T_max_serv_noz - T_ref_noz))
    )
    t_casing_expr = T_init + (sp.Float(0.085) * q_conv_throat * t_burn) / (
        rho_cas * cp_cas * t_wall * (1 + liner_thickness_m / sp.Float(0.0015))
    )
    sy_casing_expr = sigma_y0_cas * (
        1 - beta_T_cas * ((T_wall_casing_K - T_ref_cas) / (T_max_serv_cas - T_ref_cas))
    )
    soak_margin_expr = (T_max_serv_cas / T_wall_casing_K) - 1
    n4_sym, n4_lat, n4_out = _eval_sympy_node(
        [
            (
                "T_wall_throat_K",
                t_throat_expr,
                {
                    "T_init": T_init,
                    "q_total_throat": q_total_throat,
                    "t_burn": t_burn,
                    "k_noz": k_noz,
                    "rho_noz": rho_noz,
                    "cp_noz": cp_noz,
                },
            ),
            (
                "sigma_y_throat_Pa",
                sy_throat_expr,
                {
                    "sigma_y0_noz": sigma_y0_noz,
                    "beta_T_noz": beta_T_noz,
                    "T_wall_throat_K": T_wall_throat_K,
                    "T_ref_noz": T_ref_noz,
                    "T_max_serv_noz": T_max_serv_noz,
                },
            ),
            (
                "T_wall_casing_K",
                t_casing_expr,
                {
                    "T_init": T_init,
                    "q_conv_throat": q_conv_throat,
                    "t_burn": t_burn,
                    "rho_cas": rho_cas,
                    "cp_cas": cp_cas,
                    "t_wall": t_wall,
                    "liner_thickness_m": liner_thickness_m,
                },
            ),
            (
                "sigma_y_casing_Pa",
                sy_casing_expr,
                {
                    "sigma_y0_cas": sigma_y0_cas,
                    "beta_T_cas": beta_T_cas,
                    "T_wall_casing_K": T_wall_casing_K,
                    "T_ref_cas": T_ref_cas,
                    "T_max_serv_cas": T_max_serv_cas,
                },
            ),
            (
                "thermal_soak_margin",
                soak_margin_expr,
                {"T_max_serv_cas": T_max_serv_cas, "T_wall_casing_K": T_wall_casing_K},
            ),
        ],
        env,
        reg,
        "wall_thermal_conduction",
    )
    # Clamp degraded yield positively in extreme thermal fault tests
    env["sigma_y_throat_Pa"] = max(0.08 * p["sigma_y0_noz"], n4_out["sigma_y_throat_Pa"])
    env["sigma_y_casing_Pa"] = max(0.10 * p["sigma_y0_cas"], n4_out["sigma_y_casing_Pa"])
    n4_out["sigma_y_throat_Pa"] = env["sigma_y_throat_Pa"]
    n4_out["sigma_y_casing_Pa"] = env["sigma_y_casing_Pa"]
    n4_out["throat_yield_drop_pct"] = max(
        0.0,
        100.0 * (p["sigma_y0_noz"] - n4_out["sigma_y_throat_Pa"]) / max(1.0, p["sigma_y0_noz"]),
    )

    # 5. Mechanical & Pressure Loads Node
    kt_groove_expr = 1 + sp.Float(0.42) * sp.sqrt(groove_depth_m / groove_fillet_m)
    kt_throat_expr = 1 + sp.Float(1.05) / r_fillet_factor
    hoop_expr = (P_c * r_i) / t_wall
    axial_expr = hoop_expr / 2
    vm_cas_expr = kt_groove_expr * sp.sqrt(hoop_expr**2 - hoop_expr * axial_expr + axial_expr**2)
    cas_margin_expr = (sigma_y_casing_Pa / (SF * vm_cas_expr)) - 1
    therm_stress_expr = (E_noz * alpha_noz * (T_wall_throat_K - T_init)) / (1 - nu_noz)
    vm_throat_expr = kt_throat_expr * (P_c + sp.Float(0.35) * therm_stress_expr)
    thr_margin_expr = (sigma_y_throat_Pa / (SF * vm_throat_expr)) - 1
    n5_sym, n5_lat, n5_out = _eval_sympy_node(
        [
            (
                "K_t_groove",
                kt_groove_expr,
                {"groove_depth_m": groove_depth_m, "groove_fillet_m": groove_fillet_m},
            ),
            ("K_t_throat", kt_throat_expr, {"r_fillet_factor": r_fillet_factor}),
            ("sigma_hoop_Pa", hoop_expr, {"P_c": P_c, "r_i": r_i, "t_wall": t_wall}),
            ("sigma_axial_Pa", axial_expr, {"P_c": P_c, "r_i": r_i, "t_wall": t_wall}),
            (
                "sigma_vm_casing_Pa",
                vm_cas_expr,
                {
                    "groove_depth_m": groove_depth_m,
                    "groove_fillet_m": groove_fillet_m,
                    "P_c": P_c,
                    "r_i": r_i,
                    "t_wall": t_wall,
                },
            ),
            (
                "casing_margin",
                cas_margin_expr,
                {
                    "sigma_y_casing_Pa": sigma_y_casing_Pa,
                    "SF": SF,
                    "groove_depth_m": groove_depth_m,
                    "groove_fillet_m": groove_fillet_m,
                    "P_c": P_c,
                    "r_i": r_i,
                    "t_wall": t_wall,
                },
            ),
            (
                "sigma_thermal_throat_Pa",
                therm_stress_expr,
                {
                    "E_noz": E_noz,
                    "alpha_noz": alpha_noz,
                    "T_wall_throat_K": T_wall_throat_K,
                    "T_init": T_init,
                    "nu_noz": nu_noz,
                },
            ),
            (
                "sigma_vm_throat_Pa",
                vm_throat_expr,
                {
                    "r_fillet_factor": r_fillet_factor,
                    "P_c": P_c,
                    "E_noz": E_noz,
                    "alpha_noz": alpha_noz,
                    "T_wall_throat_K": T_wall_throat_K,
                    "T_init": T_init,
                    "nu_noz": nu_noz,
                },
            ),
            (
                "throat_margin",
                thr_margin_expr,
                {
                    "sigma_y_throat_Pa": sigma_y_throat_Pa,
                    "SF": SF,
                    "r_fillet_factor": r_fillet_factor,
                    "P_c": P_c,
                    "E_noz": E_noz,
                    "alpha_noz": alpha_noz,
                    "T_wall_throat_K": T_wall_throat_K,
                    "T_init": T_init,
                    "nu_noz": nu_noz,
                },
            ),
        ],
        env,
        reg,
        "mechanical_loads",
    )

    # 6. Dry Mass & Flight Impulse Node
    isp_expr = (c_star_actual * Cf_actual) / g0
    i_tot_expr = mdot * isp_expr * g0 * t_burn
    pmf_expr = m_prop / (m_prop + m_dry)
    n6_sym, n6_lat, n6_out = _eval_sympy_node(
        [
            (
                "Isp_actual_s",
                isp_expr,
                {"c_star_actual": c_star_actual, "Cf_actual": Cf_actual, "g0": g0},
            ),
            (
                "I_total_Ns",
                i_tot_expr,
                {
                    "mdot": mdot,
                    "c_star_actual": c_star_actual,
                    "Cf_actual": Cf_actual,
                    "t_burn": t_burn,
                },
            ),
            ("pmf", pmf_expr, {"m_prop": m_prop, "m_dry": m_dry}),
        ],
        env,
        reg,
        "mass_and_impulse",
    )

    nodes = {
        "combustion": CausalNode(
            node_id="combustion",
            title="Propellant Ignition & Combustion",
            upstream_nodes=(),
            downstream_nodes=("nozzle_expansion", "boundary_layer_heat", "mass_and_impulse"),
            symbolic_equations=n1_sym,
            latex_equations=n1_lat,
            assumptions=(
                "1D steady adiabatic chamber core at (Pc, Tc, gamma)",
                "Saint-Robert burn law r = a*Pc^n",
                "Delivered c* = eta_c_star * c*_ideal",
            ),
            inputs={
                k: p[k]
                for k in ("a_r", "P_c", "n_r", "gamma", "R_spec", "T_c", "eta_c_star", "A_t")
            },
            outputs=n1_out,
        ),
        "nozzle_expansion": CausalNode(
            node_id="nozzle_expansion",
            title="Nozzle Gas Acceleration & Expansion",
            upstream_nodes=("combustion",),
            downstream_nodes=("boundary_layer_heat", "mass_and_impulse"),
            symbolic_equations=n2_sym,
            latex_equations=n2_lat,
            assumptions=(
                "1D isentropic expansion to area ratio eps = A_e / A_t",
                "Conical/Rao divergence factor (1 + cos(alpha_div)) / 2",
                "Summerfield shock separation criterion Pe >= 0.35 * Pamb",
            ),
            inputs={
                k: env[k]
                for k in ("P_c", "T_c", "gamma", "M_e", "eps", "P_amb", "alpha_div", "eta_noz")
            },
            outputs=n2_out,
        ),
        "boundary_layer_heat": CausalNode(
            node_id="boundary_layer_heat",
            title="Boundary-Layer Friction & Convective Heat Transfer",
            upstream_nodes=("combustion", "nozzle_expansion"),
            downstream_nodes=("wall_thermal_conduction",),
            symbolic_equations=n3_sym,
            latex_equations=n3_lat,
            assumptions=(
                "Bartz turbulent throat correlation hg ~ Pc^0.8 * r_fillet^-0.1",
                "Optically thin combustion product gas radiation eps_rad * sigma * T^4",
            ),
            inputs={
                k: env[k]
                for k in (
                    "r_t",
                    "P_c",
                    "gamma",
                    "T_c",
                    "c_star_actual",
                    "r_fillet_factor",
                    "Pr",
                    "mu_gas",
                    "cp_gas",
                    "T_wall_est",
                    "eps_rad",
                )
            },
            outputs=n3_out,
        ),
        "wall_thermal_conduction": CausalNode(
            node_id="wall_thermal_conduction",
            title="Transient Wall Thermal Conduction & Material Softening",
            upstream_nodes=("boundary_layer_heat",),
            downstream_nodes=("mechanical_loads",),
            symbolic_equations=n4_sym,
            latex_equations=n4_lat,
            assumptions=(
                "Semi-infinite transient heating scaling ~ q_total * sqrt(t_burn / (k*rho*cp))",
                "Liner thermal resistance attenuation across casing soak",
                "Temperature-dependent yield knockdown sigma_y(T) from SQLite material tables",
            ),
            inputs={
                k: env[k]
                for k in (
                    "T_init",
                    "q_total_throat",
                    "q_conv_throat",
                    "t_burn",
                    "k_noz",
                    "rho_noz",
                    "cp_noz",
                    "sigma_y0_noz",
                    "liner_thickness_m",
                    "t_wall",
                    "sigma_y0_cas",
                )
            },
            outputs=n4_out,
        ),
        "mechanical_loads": CausalNode(
            node_id="mechanical_loads",
            title="Mechanical, Pressure & Thermal Stress Loads",
            upstream_nodes=("combustion", "wall_thermal_conduction"),
            downstream_nodes=("mass_and_impulse",),
            symbolic_equations=n5_sym,
            latex_equations=n5_lat,
            assumptions=(
                "Thick/thin cylinder Lame hoop + axial Von Mises pressure stress",
                "Peterson notch concentration Kt_groove = 1 + 0.42 * sqrt(d_groove / r_fillet)",
                "Constrained thermo-elastic throat stress E*alpha*DeltaT/(1-nu)",
            ),
            inputs={
                k: env[k]
                for k in (
                    "P_c",
                    "r_i",
                    "t_wall",
                    "groove_depth_m",
                    "groove_fillet_m",
                    "r_fillet_factor",
                    "SF",
                    "sigma_y_casing_Pa",
                    "sigma_y_throat_Pa",
                    "T_wall_throat_K",
                )
            },
            outputs={
                **n5_out,
                "closure_fos": float(env["closure_fos"]),
                "galling_risk": float(env["galling_risk"]),
            },
        ),
        "mass_and_impulse": CausalNode(
            node_id="mass_and_impulse",
            title="Dry Mass & Flight Impulse",
            upstream_nodes=("combustion", "nozzle_expansion", "mechanical_loads"),
            downstream_nodes=(),
            symbolic_equations=n6_sym,
            latex_equations=n6_lat,
            assumptions=(
                "Delivered impulse I_tot = mdot * Isp_actual * g0 * t_burn",
                "Propellant mass fraction PMF = m_prop / (m_prop + m_dry)",
                "Turbomachinery bleed & closed-cycle Isp_system balance integrated",
            ),
            inputs={
                k: env[k]
                for k in ("mdot", "c_star_actual", "Cf_actual", "g0", "t_burn", "m_prop", "m_dry")
            },
            outputs={
                **n6_out,
                "isp_system_s": float(env["isp_system_s"]),
                "engine_thrust_to_weight": float(env["engine_thrust_to_weight"]),
                "total_shaft_power_W": float(env["total_shaft_power_W"]),
                "bleed_mass_fraction": float(env["bleed_mass_fraction"]),
            },
        ),
    }

    edges: tuple[tuple[str, str], ...] = (
        ("combustion", "nozzle_expansion"),
        ("combustion", "boundary_layer_heat"),
        ("combustion", "mechanical_loads"),
        ("combustion", "mass_and_impulse"),
        ("nozzle_expansion", "boundary_layer_heat"),
        ("nozzle_expansion", "mass_and_impulse"),
        ("boundary_layer_heat", "wall_thermal_conduction"),
        ("wall_thermal_conduction", "mechanical_loads"),
        ("mechanical_loads", "mass_and_impulse"),
    )
    graph = CausalGraph(nodes=nodes, edges=edges, raw_params=env, _sympy_registry=reg)
    graph.topological_order()
    return graph


def _finite_diff_end_to_end_margin(
    base_params: Mapping[str, float],
    var_name: str,
    margin_fn: Callable[[dict[str, float]], float],
) -> tuple[float, float]:
    """Compute central finite-difference dMargin/dx_i and normalized leverage."""
    x0 = float(base_params[var_name])
    h = max(1.0e-7, 1.0e-3 * abs(x0))
    p_hi = dict(base_params)
    p_lo = dict(base_params)
    p_hi[var_name] = x0 + h
    p_lo[var_name] = max(1.0e-9, x0 - h)
    m0 = margin_fn(dict(base_params))
    m_hi = margin_fn(p_hi)
    m_lo = margin_fn(p_lo)
    dm_dx = (m_hi - m_lo) / max(1.0e-12, p_hi[var_name] - p_lo[var_name])
    elasticity = (x0 / max(0.20, abs(m0))) * dm_dx
    return dm_dx, elasticity


def _eval_chain_metrics(p: dict[str, float]) -> dict[str, float]:
    """Fast analytical re-evaluation mirroring the SymPy CausalGraph for sensitivities."""
    gamma = p["gamma"]
    pc = p["P_c"]
    tc = p["T_c"]
    r_spec = p["R_spec"]
    vdk = math.sqrt(gamma) * math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0)))
    c_star = p["eta_c_star"] * math.sqrt(r_spec * tc) / vdk
    eps = p["eps"]
    m_e = _solve_mach_exit(eps, gamma)
    p_e = pc * math.pow(1.0 + 0.5 * (gamma - 1.0) * m_e * m_e, -gamma / (gamma - 1.0))

    r_t = p["r_t"]
    r_fil = p["r_fillet_factor"]
    pr = p["Pr"]
    hg = (
        (0.026 / math.pow(2.0 * r_t, 0.2))
        * (math.pow(p["mu_gas"], 0.2) * p["cp_gas"] / math.pow(pr, 0.6))
        * math.pow(pc / c_star, 0.8)
        * math.pow(1.0 / r_fil, 0.1)
    )
    t_aw = tc * (1.0 + math.pow(pr, 1.0 / 3.0) * 0.5 * (gamma - 1.0)) / (1.0 + 0.5 * (gamma - 1.0))
    q_conv = hg * (t_aw - p["T_wall_est"])
    q_rad = p["eps_rad"] * _STEFAN_BOLTZMANN * (tc**4 - p["T_wall_est"] ** 4)
    q_tot = q_conv + q_rad

    t_wall_thr = p["T_init"] + (q_tot * math.sqrt(p["t_burn"])) / math.sqrt(
        math.pi * p["k_noz"] * p["rho_noz"] * p["cp_noz"]
    )
    sy_thr = max(
        0.08 * p["sigma_y0_noz"],
        p["sigma_y0_noz"]
        * (
            1.0
            - p["beta_T_noz"]
            * ((t_wall_thr - p["T_ref_noz"]) / max(1.0, p["T_max_serv_noz"] - p["T_ref_noz"]))
        ),
    )

    t_wall_cas = p["T_init"] + (0.085 * q_conv * p["t_burn"]) / (
        p["rho_cas"] * p["cp_cas"] * p["t_wall"] * (1.0 + p["liner_thickness_m"] / 0.0015)
    )
    sy_cas = max(
        0.10 * p["sigma_y0_cas"],
        p["sigma_y0_cas"]
        * (
            1.0
            - p["beta_T_cas"]
            * ((t_wall_cas - p["T_ref_cas"]) / max(1.0, p["T_max_serv_cas"] - p["T_ref_cas"]))
        ),
    )

    kt_g = 1.0 + 0.42 * math.sqrt(p["groove_depth_m"] / p["groove_fillet_m"])
    kt_t = 1.0 + 1.05 / r_fil
    hoop = (pc * p["r_i"]) / p["t_wall"]
    axial = 0.5 * hoop
    vm_cas = kt_g * math.sqrt(hoop**2 - hoop * axial + axial**2)
    cas_m = (sy_cas / (p["SF"] * vm_cas)) - 1.0

    therm_st = (p["E_noz"] * p["alpha_noz"] * (t_wall_thr - p["T_init"])) / (1.0 - p["nu_noz"])
    vm_thr = kt_t * (pc + 0.35 * therm_st)
    thr_m = (sy_thr / (p["SF"] * vm_thr)) - 1.0

    sep_m = (p_e / (0.35 * p["P_amb"])) - 1.0
    soak_m = (p["T_max_serv_cas"] / t_wall_cas) - 1.0
    pmf = p["m_prop"] / (p["m_prop"] + p["m_dry"])

    return {
        "throat_margin": thr_m,
        "casing_margin": cas_m,
        "sep_margin": sep_m,
        "soak_margin": soak_m,
        "pmf": pmf,
    }


def diagnose_why_and_how(
    graph: CausalGraph,
    *,
    pmf_target: float = 0.55,
) -> CausalDiagnosisReport:
    """Perform 5-Whys upstream causal root-cause analysis and rank corrective actions."""
    p = dict(graph.raw_params)
    comb = graph.nodes["combustion"].outputs
    noz = graph.nodes["nozzle_expansion"].outputs
    bl = graph.nodes["boundary_layer_heat"].outputs
    wt = graph.nodes["wall_thermal_conduction"].outputs
    mech = graph.nodes["mechanical_loads"].outputs
    mass_out = graph.nodes["mass_and_impulse"].outputs

    def _sens(
        margin_key: str,
        specs: tuple[tuple[str, str, str], ...],
    ) -> tuple[SensitivityDriver, ...]:
        def fn(pp: dict[str, float]) -> float:
            return _eval_chain_metrics(pp)[margin_key]

        out: list[SensitivityDriver] = []
        for v_name, n_id, unit in specs:
            dm_dx, elas = _finite_diff_end_to_end_margin(p, v_name, fn)
            sym_d, _ = (
                graph.symbolic_partial_derivative(n_id, margin_key, v_name)
                if (n_id, margin_key) in graph._sympy_registry
                else ("chain_rule", dm_dx)
            )
            out.append(
                SensitivityDriver(
                    variable_name=v_name,
                    node_id=n_id,
                    current_value=float(p[v_name]),
                    units=unit,
                    partial_derivative=dm_dx,
                    normalized_elasticity=elas,
                    symbolic_derivative=sym_d,
                )
            )
        out.sort(key=lambda s: abs(s.normalized_elasticity), reverse=True)
        return tuple(out)

    diagnoses: list[FailureBottleneckDiagnosis] = []

    # 1. Throat Thermal-Structural Diagnosis
    m_thr = float(mech["throat_margin"])
    t_thr = float(wt["T_wall_throat_K"])
    drop_pct = float(wt["throat_yield_drop_pct"])
    st_thr: Literal["FAILED", "BOTTLENECK", "HEALTHY"] = (
        "FAILED" if m_thr < 0.0 else ("BOTTLENECK" if m_thr < 0.15 else "HEALTHY")
    )
    sens_thr = _sens(
        "throat_margin",
        (
            ("r_fillet_factor", "mechanical_loads", "-"),
            ("t_burn", "wall_thermal_conduction", "s"),
            ("P_c", "mechanical_loads", "Pa"),
            ("k_noz", "wall_thermal_conduction", "W/(m*K)"),
        ),
    )
    primary_thr = sens_thr[0]
    if drop_pct >= 12.0 or t_thr > 850.0:
        thr_summary = (
            f"Nozzle throat margin ({m_thr * 100.0:+.1f}%) is thermally governed rather than "
            f"purely pressure-driven: Bartz convective ({bl['q_conv_throat'] * 1e-6:.2f} MW/m^2) "
            f"+ radiative ({bl['q_rad_throat'] * 1e-6:.2f} MW/m^2) flux over "
            f"t_burn={p['t_burn']:.2f} s raised wall temp to {t_thr:.0f} K, dropping yield "
            f"sigma_y(T) by {drop_pct:.1f}% with "
            f"{mech['sigma_thermal_throat_Pa'] * 1e-6:.1f} MPa thermo-elastic stress."
        )
        thr_driver_node = "boundary_layer_heat"
        thr_driver_var = "q_total_throat"
    else:
        thr_summary = (
            f"Nozzle throat margin is {m_thr * 100.0:+.1f}% at T_wall={t_thr:.0f} K "
            f"(yield drop {drop_pct:.1f}%), dominated by K_t={mech['K_t_throat']:.2f}."
        )
        thr_driver_node = primary_thr.node_id
        thr_driver_var = primary_thr.variable_name

    # Compute exact counterfactual gains for ranked throat corrective actions
    p_fil = dict(p)
    rec_fil = max(p["r_fillet_factor"] * 1.45, 2.2)
    p_fil["r_fillet_factor"] = rec_fil
    d_fil = _eval_chain_metrics(p_fil)["throat_margin"] - m_thr

    p_tb = dict(p)
    rec_tb = max(0.8, 0.72 * p["t_burn"])
    p_tb["t_burn"] = rec_tb
    d_tb = _eval_chain_metrics(p_tb)["throat_margin"] - m_thr

    thr_actions = tuple(
        sorted(
            (
                CorrectiveAction(
                    rank=1,
                    parameter_name="r_fillet_factor",
                    current_value=p["r_fillet_factor"],
                    recommended_value=rec_fil,
                    units="-",
                    expected_margin_delta=d_fil,
                    physical_leverage_score=abs(d_fil),
                    rationale=(
                        f"Increasing throat fillet factor from {p['r_fillet_factor']:.2f} r_t to "
                        f"{rec_fil:.2f} r_t lowers Bartz heat flux and cuts throat K_t from "
                        f"{mech['K_t_throat']:.2f} to {1.0 + 1.05 / rec_fil:.2f} "
                        f"(+{d_fil * 100:.1f}% margin)."
                    ),
                ),
                CorrectiveAction(
                    rank=2,
                    parameter_name="t_burn",
                    current_value=p["t_burn"],
                    recommended_value=rec_tb,
                    units="s",
                    expected_margin_delta=d_tb,
                    physical_leverage_score=abs(d_tb),
                    rationale=(
                        f"Shortening burn time from {p['t_burn']:.2f} s to {rec_tb:.2f} s reduces "
                        f"integrated throat thermal soak (+{d_tb * 100:.1f}% margin)."
                    ),
                ),
            ),
            key=lambda a: a.physical_leverage_score,
            reverse=True,
        )
    )
    thr_actions = tuple(replace(a, rank=idx) for idx, a in enumerate(thr_actions, start=1))

    thr_whys = (
        CausalWhyStep(
            1,
            "mechanical_loads",
            f"Throat thermo-structural margin is {m_thr * 100:+.1f}% (limit >= 0%).",
            graph.nodes["mechanical_loads"].symbolic_equations["throat_margin"],
            f"sigma_vm_throat={mech['sigma_vm_throat_Pa'] * 1e-6:.1f} MPa",
        ),
        CausalWhyStep(
            2,
            "wall_thermal_conduction",
            f"Allowable throat strength degraded by {drop_pct:.1f}% at T_wall={t_thr:.0f} K.",
            graph.nodes["wall_thermal_conduction"].symbolic_equations["sigma_y_throat_Pa"],
            f"sigma_y(T)={wt['sigma_y_throat_Pa'] * 1e-6:.1f} MPa",
        ),
        CausalWhyStep(
            3,
            "wall_thermal_conduction",
            f"Transient conduction over t_burn={p['t_burn']:.2f} s integrates wall heat flux.",
            graph.nodes["wall_thermal_conduction"].symbolic_equations["T_wall_throat_K"],
            f"T_wall_throat={t_thr:.0f} K",
        ),
        CausalWhyStep(
            4,
            "boundary_layer_heat",
            f"Bartz convection + radiation drives q_tot={bl['q_total_throat'] * 1e-6:.2f} MW/m^2.",
            graph.nodes["boundary_layer_heat"].symbolic_equations["q_total_throat"],
            f"h_g={bl['h_g_throat']:.0f} W/(m^2*K)",
        ),
        CausalWhyStep(
            5,
            "combustion",
            f"Chamber state Pc={p['P_c'] * 1e-5:.1f} bar, Tc={p['T_c']:.0f} K sets mass flux.",
            graph.nodes["combustion"].symbolic_equations["c_star_actual"],
            f"c*={comb['c_star_actual']:.0f} m/s",
        ),
    )
    diagnoses.append(
        FailureBottleneckDiagnosis(
            constraint_name="throat_thermal_structural",
            status=st_thr,
            observed_margin=m_thr,
            primary_driver_node=thr_driver_node,
            primary_driver_variable=thr_driver_var,
            root_cause_summary=thr_summary,
            five_whys_trace=thr_whys,
            sensitivities=sens_thr,
            corrective_actions=thr_actions,
        )
    )

    # 2. Casing & O-Ring Groove Stress Diagnosis
    m_cas = float(mech["casing_margin"])
    kt_g = float(mech["K_t_groove"])
    st_cas: Literal["FAILED", "BOTTLENECK", "HEALTHY"] = (
        "FAILED" if m_cas < 0.0 else ("BOTTLENECK" if m_cas < 0.12 else "HEALTHY")
    )
    sens_cas = _sens(
        "casing_margin",
        (
            ("t_wall", "mechanical_loads", "m"),
            ("groove_fillet_m", "mechanical_loads", "m"),
            ("groove_depth_m", "mechanical_loads", "m"),
            ("P_c", "mechanical_loads", "Pa"),
        ),
    )
    p_gf = dict(p)
    rec_gf = max(p["groove_fillet_m"] * 2.2, 0.75e-3)
    p_gf["groove_fillet_m"] = rec_gf
    d_gf = _eval_chain_metrics(p_gf)["casing_margin"] - m_cas

    p_tw = dict(p)
    rec_tw = p["t_wall"] + 1.0e-3
    p_tw["t_wall"] = rec_tw
    d_tw = _eval_chain_metrics(p_tw)["casing_margin"] - m_cas

    cas_summary = (
        f"Casing margin is {m_cas * 100.0:+.1f}%: nominal hoop stress is "
        f"{mech['sigma_hoop_Pa'] * 1e-6:.1f} MPa, amplified by groove K_t={kt_g:.2f} "
        f"(depth={p['groove_depth_m'] * 1e3:.2f} mm, "
        f"fillet={p['groove_fillet_m'] * 1e3:.2f} mm) "
        f"to peak sigma_vm={mech['sigma_vm_casing_Pa'] * 1e-6:.1f} MPa."
    )
    cas_actions_raw = (
        CorrectiveAction(
            1,
            "t_wall",
            p["t_wall"],
            rec_tw,
            "m",
            d_tw,
            abs(d_tw),
            f"Increase wall thickness to {rec_tw * 1e3:.2f} mm (+{d_tw * 100:.1f}% margin).",
        ),
        CorrectiveAction(
            2,
            "groove_fillet_m",
            p["groove_fillet_m"],
            rec_gf,
            "m",
            d_gf,
            abs(d_gf),
            f"Enlarge groove fillet to {rec_gf * 1e3:.2f} mm (+{d_gf * 100:.1f}% margin).",
        ),
    )
    cas_actions = tuple(
        replace(a, rank=i)
        for i, a in enumerate(
            sorted(cas_actions_raw, key=lambda x: x.physical_leverage_score, reverse=True),
            start=1,
        )
    )
    cas_whys = (
        CausalWhyStep(
            1,
            "mechanical_loads",
            f"Casing Von Mises safety margin is {m_cas * 100:+.1f}%.",
            graph.nodes["mechanical_loads"].symbolic_equations["casing_margin"],
            f"sigma_vm={mech['sigma_vm_casing_Pa'] * 1e-6:.1f} MPa",
        ),
        CausalWhyStep(
            2,
            "mechanical_loads",
            f"O-ring groove concentration K_t={kt_g:.2f} multiplies biaxial hoop/axial stress.",
            graph.nodes["mechanical_loads"].symbolic_equations["K_t_groove"],
            f"K_t={kt_g:.2f}",
        ),
        CausalWhyStep(
            3,
            "mechanical_loads",
            f"Pressure Pc={p['P_c'] * 1e-5:.1f} bar across r_i/t_wall drives hoop stress.",
            graph.nodes["mechanical_loads"].symbolic_equations["sigma_hoop_Pa"],
            f"hoop={mech['sigma_hoop_Pa'] * 1e-6:.1f} MPa",
        ),
        CausalWhyStep(
            4,
            "wall_thermal_conduction",
            f"Post-burn thermal soak raises casing to {wt['T_wall_casing_K']:.1f} K.",
            graph.nodes["wall_thermal_conduction"].symbolic_equations["T_wall_casing_K"],
            f"sigma_y={wt['sigma_y_casing_Pa'] * 1e-6:.1f} MPa",
        ),
        CausalWhyStep(
            5,
            "combustion",
            "Peak equilibrium chamber pressure governs pressure vessel load.",
            graph.nodes["combustion"].symbolic_equations["mdot"],
            f"Pc={p['P_c'] * 1e-5:.1f} bar",
        ),
    )
    diagnoses.append(
        FailureBottleneckDiagnosis(
            constraint_name="casing_groove_stress",
            status=st_cas,
            observed_margin=m_cas,
            primary_driver_node="mechanical_loads",
            primary_driver_variable="K_t_groove" if kt_g > 1.85 else sens_cas[0].variable_name,
            root_cause_summary=cas_summary,
            five_whys_trace=cas_whys,
            sensitivities=sens_cas,
            corrective_actions=cas_actions,
        )
    )

    # 3. Nozzle Flow Separation Diagnosis
    m_sep = (float(noz["P_e"]) / (0.35 * p["P_amb"])) - 1.0
    st_sep: Literal["FAILED", "BOTTLENECK", "HEALTHY"] = (
        "FAILED" if m_sep < 0.0 else ("BOTTLENECK" if m_sep < 0.15 else "HEALTHY")
    )
    sens_sep = _sens(
        "sep_margin",
        (
            ("eps", "nozzle_expansion", "-"),
            ("P_c", "nozzle_expansion", "Pa"),
            ("P_amb", "nozzle_expansion", "Pa"),
        ),
    )
    p_eps = dict(p)
    rec_eps = max(3.0, 0.70 * p["eps"])
    p_eps["eps"] = rec_eps
    d_eps = _eval_chain_metrics(p_eps)["sep_margin"] - m_sep
    sep_summary = (
        f"Summerfield nozzle separation margin is {m_sep * 100.0:+.1f}% "
        f"(P_e={noz['P_e'] * 1e-3:.1f} kPa vs. "
        f"0.35*P_amb={0.35 * p['P_amb'] * 1e-3:.1f} kPa) at eps={p['eps']:.2f}."
    )
    sep_actions = (
        CorrectiveAction(
            1,
            "eps",
            p["eps"],
            rec_eps,
            "-",
            d_eps,
            abs(d_eps),
            (
                f"Cut expansion ratio from {p['eps']:.1f} to {rec_eps:.1f} "
                f"(+{d_eps * 100:.1f}% margin)."
            ),
        ),
    )
    sep_whys = (
        CausalWhyStep(
            1,
            "nozzle_expansion",
            f"Exit-to-separation pressure margin is {m_sep * 100:+.1f}%.",
            graph.nodes["nozzle_expansion"].symbolic_equations["sep_ratio_Pe_Pamb"],
            f"Pe/Pamb={noz['sep_ratio_Pe_Pamb']:.3f}",
        ),
        CausalWhyStep(
            2,
            "nozzle_expansion",
            f"Isentropic area expansion to M_e={p['M_e']:.2f} lowers static exit pressure.",
            graph.nodes["nozzle_expansion"].symbolic_equations["P_e"],
            f"Pe={noz['P_e'] * 1e-3:.2f} kPa",
        ),
        CausalWhyStep(
            3,
            "nozzle_expansion",
            f"Expansion ratio eps={p['eps']:.2f} sets exit Mach via isentropic area law.",
            "A_e/A_t = (1/M)*((2/(g+1))*(1+(g-1)/2*M^2))^((g+1)/(2*(g-1)))",
            f"eps={p['eps']:.2f}",
        ),
        CausalWhyStep(
            4,
            "combustion",
            f"Specific heat ratio gamma={p['gamma']:.3f} controls pressure decay slope.",
            graph.nodes["combustion"].symbolic_equations["c_star_ideal"],
            f"gamma={p['gamma']:.3f}",
        ),
        CausalWhyStep(
            5,
            "combustion",
            f"Chamber pressure Pc={p['P_c'] * 1e-5:.1f} bar anchors expansion ratio.",
            graph.nodes["combustion"].symbolic_equations["mdot"],
            f"Pc={p['P_c'] * 1e-5:.1f} bar",
        ),
    )
    diagnoses.append(
        FailureBottleneckDiagnosis(
            constraint_name="nozzle_flow_separation",
            status=st_sep,
            observed_margin=m_sep,
            primary_driver_node="nozzle_expansion",
            primary_driver_variable="eps",
            root_cause_summary=sep_summary,
            five_whys_trace=sep_whys,
            sensitivities=sens_sep,
            corrective_actions=sep_actions,
        )
    )

    # 4. Mass Fraction & Overhead Diagnosis
    pmf = float(mass_out["pmf"])
    m_pmf = (pmf / max(0.1, pmf_target)) - 1.0
    st_pmf: Literal["FAILED", "BOTTLENECK", "HEALTHY"] = (
        "FAILED" if m_pmf < -0.05 else ("BOTTLENECK" if m_pmf < 0.08 else "HEALTHY")
    )
    sens_pmf = _sens(
        "pmf",
        (("m_dry", "mass_and_impulse", "kg"), ("m_prop", "mass_and_impulse", "kg")),
    )
    p_md = dict(p)
    rec_md = max(0.15, 0.80 * p["m_dry"])
    p_md["m_dry"] = rec_md
    d_md = (_eval_chain_metrics(p_md)["pmf"] - pmf) / pmf_target
    pmf_actions = (
        CorrectiveAction(
            1,
            "m_dry",
            p["m_dry"],
            rec_md,
            "kg",
            d_md,
            abs(d_md),
            f"Cut dry mass from {p['m_dry']:.2f} to {rec_md:.2f} kg (+{d_md * 100:.1f}% PMF).",
        ),
    )
    pmf_whys = (
        CausalWhyStep(
            1,
            "mass_and_impulse",
            f"Propellant mass fraction is {pmf:.3f} vs target {pmf_target:.2f}.",
            graph.nodes["mass_and_impulse"].symbolic_equations["pmf"],
            f"PMF={pmf:.3f}",
        ),
        CausalWhyStep(
            2,
            "mass_and_impulse",
            f"Dry hardware mass m_dry={p['m_dry']:.3f} kg dilutes propellant fraction.",
            graph.nodes["mass_and_impulse"].symbolic_equations["I_total_Ns"],
            f"m_dry={p['m_dry']:.3f} kg",
        ),
        CausalWhyStep(
            3,
            "mechanical_loads",
            "Structural casing thickness t_wall & closure flanges dominate dry mass.",
            graph.nodes["mechanical_loads"].symbolic_equations["sigma_hoop_Pa"],
            f"t_wall={p['t_wall'] * 1e3:.2f} mm",
        ),
        CausalWhyStep(
            4,
            "wall_thermal_conduction",
            "Liner thickness & thermal derating drive conservative safety factor sizing.",
            graph.nodes["wall_thermal_conduction"].symbolic_equations["sigma_y_casing_Pa"],
            f"SF={p['SF']:.2f}",
        ),
        CausalWhyStep(
            5,
            "combustion",
            "Chamber pressure & propellant energy density set propellant loading requirement.",
            graph.nodes["combustion"].symbolic_equations["c_star_actual"],
            f"m_prop={p['m_prop']:.3f} kg",
        ),
    )
    diagnoses.append(
        FailureBottleneckDiagnosis(
            constraint_name="mass_fraction_overhead",
            status=st_pmf,
            observed_margin=m_pmf,
            primary_driver_node="mass_and_impulse",
            primary_driver_variable="m_dry",
            root_cause_summary=(
                f"Propellant mass fraction {pmf:.3f} vs target {pmf_target:.2f} "
                f"(dry mass {p['m_dry']:.3f} kg)."
            ),
            five_whys_trace=pmf_whys,
            sensitivities=sens_pmf,
            corrective_actions=pmf_actions,
        )
    )

    diagnoses.sort(key=lambda d: d.observed_margin)
    worst = diagnoses[0]
    if worst.status == "FAILED":
        overall_health: Literal["HEALTHY", "BOTTLENECK_LIMITED", "CONSTRAINT_FAILED"] = (
            "CONSTRAINT_FAILED"
        )
    elif worst.status == "BOTTLENECK":
        overall_health = "BOTTLENECK_LIMITED"
    else:
        overall_health = "HEALTHY"

    all_actions: list[CorrectiveAction] = []
    for d in diagnoses:
        all_actions.extend(d.corrective_actions)
    all_actions.sort(key=lambda a: a.physical_leverage_score, reverse=True)
    ranked_top = tuple(replace(a, rank=idx) for idx, a in enumerate(all_actions[:5], start=1))

    return CausalDiagnosisReport(
        overall_health=overall_health,
        governing_constraint=worst.constraint_name,
        diagnoses=tuple(diagnoses),
        top_ranked_actions=ranked_top,
    )


def compute_physical_limits(
    graph: CausalGraph,
) -> PhysicalLimitsReport:
    """Compute hard isentropic Isp & zero-margin structural mass ceilings + Perfection Index."""
    p = graph.raw_params
    comb = graph.nodes["combustion"].outputs
    noz = graph.nodes["nozzle_expansion"].outputs
    mass_out = graph.nodes["mass_and_impulse"].outputs

    # 1. Specific Impulse Theoretical Ceiling & Exact Loss Decomposition
    c_star_ideal = float(comb["c_star_ideal"])
    c_star_actual = float(comb["c_star_actual"])
    cf_ideal = float(noz["Cf_ideal"])
    g0 = float(p["g0"])

    isp_ideal = (c_star_ideal * cf_ideal) / g0
    isp_actual = float(mass_out["Isp_actual_s"])
    total_loss = max(0.0, isp_ideal - isp_actual)

    # Decompose losses physically and reconcile exactly so sum == total_loss
    eta_c = min(1.0, c_star_actual / max(1.0, c_star_ideal))
    lam_div = 0.5 * (1.0 + math.cos(float(p["alpha_div"])))

    c_loss_raw = (1.0 - eta_c) * isp_ideal
    isp_after_c = isp_ideal - c_loss_raw
    div_loss_raw = (1.0 - lam_div) * isp_after_c
    isp_after_div = isp_after_c - div_loss_raw
    noz_loss_raw = max(0.0, isp_after_div - isp_actual)
    bl_loss_raw = 0.62 * noz_loss_raw
    two_phase_raw = max(0.0, noz_loss_raw - bl_loss_raw)

    raw_sum = c_loss_raw + div_loss_raw + bl_loss_raw + two_phase_raw
    scale_loss = (total_loss / raw_sum) if raw_sum > 1.0e-12 else 0.0
    chem_loss = c_loss_raw * scale_loss
    div_loss = div_loss_raw * scale_loss
    bl_loss = bl_loss_raw * scale_loss
    two_phase_loss = max(0.0, total_loss - (chem_loss + div_loss + bl_loss))

    isp_breakdown = IspLossBreakdown(
        isp_ideal_s=isp_ideal,
        isp_actual_s=isp_actual,
        chemical_kinetics_loss_s=chem_loss,
        divergence_loss_s=div_loss,
        boundary_layer_friction_loss_s=bl_loss,
        two_phase_flow_loss_s=two_phase_raw * scale_loss if raw_sum > 1.0e-12 else two_phase_loss,
        total_loss_s=total_loss,
    )

    # 2. Structural Dry Mass Ceiling (zero-margin membrane hoop vessel at sigma_y(T_ref))
    pc = float(p["P_c"])
    r_i = float(p["r_i"])
    l_c = float(p["L_c"])
    rho_c = float(p["rho_cas"])
    sy0 = float(p["sigma_y0_cas"])
    t_ideal_mem = (pc * r_i) / max(1.0e6, sy0)
    ideal_vessel_mass = max(0.02, 2.0 * math.pi * r_i * t_ideal_mem * l_c * rho_c)
    actual_dry = max(ideal_vessel_mass, float(p["m_dry"]))
    total_overhead = max(0.0, actual_dry - ideal_vessel_mass)

    # Physical allocation of dry-mass overhead components reconciled to total_overhead
    sf_wall_kg = ideal_vessel_mass * max(0.0, float(p["SF"]) - 1.0)
    groove_allow_kg = (
        2.0 * math.pi * r_i * max(0.5e-3, float(p["groove_depth_m"])) * l_c * rho_c * 0.45
    )
    liner_kg = 2.0 * math.pi * r_i * float(p["liner_thickness_m"]) * l_c * 1400.0
    flange_kg = 0.24 * actual_dry
    noz_dfm_kg = max(0.02, 0.22 * actual_dry)
    ov_raw = sf_wall_kg + groove_allow_kg + liner_kg + flange_kg + noz_dfm_kg
    ov_scale = (total_overhead / ov_raw) if ov_raw > 1.0e-12 else 0.0

    sf_ov = sf_wall_kg * ov_scale
    grv_ov = groove_allow_kg * ov_scale
    lin_ov = liner_kg * ov_scale
    flg_ov = flange_kg * ov_scale
    noz_ov = max(0.0, total_overhead - (sf_ov + grv_ov + lin_ov + flg_ov))

    mass_breakdown = MassOverheadBreakdown(
        ideal_thin_wall_mass_kg=ideal_vessel_mass,
        actual_dry_mass_kg=actual_dry,
        safety_factor_wall_overhead_kg=sf_ov,
        flanges_and_closures_overhead_kg=flg_ov,
        seals_and_grooves_overhead_kg=grv_ov,
        thermal_liner_overhead_kg=lin_ov,
        nozzle_and_dfm_min_overhead_kg=noz_ov,
        total_overhead_kg=total_overhead,
    )

    def _tier(pct: float) -> ImprovabilityTier:
        if pct >= 88.0:
            return ImprovabilityTier.NEAR_THEORETICAL_LIMIT
        if pct >= 72.0:
            return ImprovabilityTier.DIMINISHING_RETURNS
        return ImprovabilityTier.HIGHLY_IMPROVABLE

    # 3. Subsystem Perfection Indices (0..100%)
    perf_prop = max(0.0, min(100.0, 100.0 * (isp_actual / max(1.0, isp_ideal))))
    perf_struct = max(
        0.0,
        min(
            100.0,
            100.0 * (ideal_vessel_mass / max(1.0e-4, actual_dry)) * 2.4,
        ),
    )
    soak_m = max(0.0, float(graph.nodes["wall_thermal_conduction"].outputs["thermal_soak_margin"]))
    perf_therm = max(0.0, min(100.0, 100.0 * (1.0 - max(0.0, 0.45 - soak_m))))
    perf_overall = 0.50 * perf_prop + 0.30 * perf_struct + 0.20 * perf_therm

    subsystems = (
        SubsystemCeilingReport(
            subsystem="propulsion_nozzle",
            theoretical_limit_value=isp_ideal,
            achieved_value=isp_actual,
            units="s",
            perfection_index_pct=perf_prop,
            remaining_headroom_pct=100.0 - perf_prop,
            tier=_tier(perf_prop),
            explanation=(
                f"Achieved {isp_actual:.1f} s of {isp_ideal:.1f} s isentropic ideal ceiling "
                f"(-{chem_loss:.1f} s chem, -{div_loss:.1f} s div, "
                f"-{bl_loss:.1f} s BL, -{two_phase_loss:.1f} s 2-ph)."
            ),
        ),
        SubsystemCeilingReport(
            subsystem="casing_structure",
            theoretical_limit_value=ideal_vessel_mass,
            achieved_value=actual_dry,
            units="kg",
            perfection_index_pct=perf_struct,
            remaining_headroom_pct=100.0 - perf_struct,
            tier=_tier(perf_struct),
            explanation=(
                f"Zero-margin vessel limit is {ideal_vessel_mass:.3f} kg vs. "
                f"{actual_dry:.3f} kg CAD dry mass (+{total_overhead:.3f} kg overhead)."
            ),
        ),
        SubsystemCeilingReport(
            subsystem="thermal_protection",
            theoretical_limit_value=float(p["T_max_serv_cas"]),
            achieved_value=float(graph.nodes["wall_thermal_conduction"].outputs["T_wall_casing_K"]),
            units="K",
            perfection_index_pct=perf_therm,
            remaining_headroom_pct=100.0 - perf_therm,
            tier=_tier(perf_therm),
            explanation=(
                f"Casing soak temperature vs. service limit margin={soak_m * 100.0:+.1f}%."
            ),
        ),
    )
    return PhysicalLimitsReport(
        isp_ceiling=isp_breakdown,
        mass_ceiling=mass_breakdown,
        subsystems=subsystems,
        overall_perfection_index_pct=perf_overall,
        overall_tier=_tier(perf_overall),
    )


def _connect_causal_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(CAUSAL_SCHEMA_SQL)
    conn.commit()
    return conn


def init_causal_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Initialize Stage 23 ``causal_diagnostics_runs`` SQLite WAL table."""
    target = resolve_memory_db_path(db_path)
    with _connect_causal_db(target):
        pass
    return target


def record_causal_analysis(
    bundle: CausalAnalysisBundle,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> CausalRecord:
    """Persist a Stage 23 causal analysis bundle into ``causal_diagnostics_runs``."""
    target = resolve_memory_db_path(db_path)
    created_at = datetime.datetime.now(datetime.UTC).isoformat()
    payload = {
        "run_id": bundle.run_id,
        "graph": bundle.graph.to_dict(),
        "overall_health": bundle.diagnosis.overall_health,
        "governing_constraint": bundle.diagnosis.governing_constraint,
        "overall_perfection_index_pct": bundle.limits.overall_perfection_index_pct,
        "overall_tier": bundle.limits.overall_tier.value,
    }
    rec = CausalRecord(
        run_id=bundle.run_id,
        created_at_utc=created_at,
        overall_health=bundle.diagnosis.overall_health,
        governing_constraint=bundle.diagnosis.governing_constraint,
        overall_perfection_pct=bundle.limits.overall_perfection_index_pct,
        overall_tier=bundle.limits.overall_tier.value,
        isp_ideal_s=bundle.limits.isp_ceiling.isp_ideal_s,
        isp_actual_s=bundle.limits.isp_ceiling.isp_actual_s,
        ideal_thin_wall_mass_kg=bundle.limits.mass_ceiling.ideal_thin_wall_mass_kg,
        actual_dry_mass_kg=bundle.limits.mass_ceiling.actual_dry_mass_kg,
        report_json=json.dumps(payload),
    )
    with _connect_causal_db(target) as conn:
        conn.execute(
            """
            INSERT INTO causal_diagnostics_runs (
                run_id, created_at_utc, overall_health, governing_constraint,
                overall_perfection_pct, overall_tier, isp_ideal_s, isp_actual_s,
                ideal_thin_wall_mass_kg, actual_dry_mass_kg, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                created_at_utc=excluded.created_at_utc,
                overall_health=excluded.overall_health,
                governing_constraint=excluded.governing_constraint,
                overall_perfection_pct=excluded.overall_perfection_pct,
                overall_tier=excluded.overall_tier,
                isp_ideal_s=excluded.isp_ideal_s,
                isp_actual_s=excluded.isp_actual_s,
                ideal_thin_wall_mass_kg=excluded.ideal_thin_wall_mass_kg,
                actual_dry_mass_kg=excluded.actual_dry_mass_kg,
                report_json=excluded.report_json
            """,
            (
                rec.run_id,
                rec.created_at_utc,
                rec.overall_health,
                rec.governing_constraint,
                rec.overall_perfection_pct,
                rec.overall_tier,
                rec.isp_ideal_s,
                rec.isp_actual_s,
                rec.ideal_thin_wall_mass_kg,
                rec.actual_dry_mass_kg,
                rec.report_json,
            ),
        )
        conn.commit()
    return rec


def list_causal_analyses(
    *,
    limit: int = 25,
    db_path: str | os.PathLike[str] | None = None,
) -> list[CausalRecord]:
    """Query persisted Stage 23 causal diagnostic records newest-first."""
    target = resolve_memory_db_path(db_path)
    with _connect_causal_db(target) as conn:
        rows = conn.execute(
            "SELECT * FROM causal_diagnostics_runs ORDER BY created_at_utc DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [
        CausalRecord(
            run_id=str(r["run_id"]),
            created_at_utc=str(r["created_at_utc"]),
            overall_health=str(r["overall_health"]),
            governing_constraint=str(r["governing_constraint"]),
            overall_perfection_pct=float(r["overall_perfection_pct"]),
            overall_tier=str(r["overall_tier"]),
            isp_ideal_s=float(r["isp_ideal_s"]),
            isp_actual_s=float(r["isp_actual_s"]),
            ideal_thin_wall_mass_kg=float(r["ideal_thin_wall_mass_kg"]),
            actual_dry_mass_kg=float(r["actual_dry_mass_kg"]),
            report_json=str(r["report_json"]),
        )
        for r in rows
    ]


def analyze_causal_physics(
    design: EngineState | Ballistics1DSolution | PropulsionSolution | DesignRequirements,
    *,
    run_id: str = "causal_01",
    cad_result: CADAssemblyResult | None = None,
    thermal_result: ThermalCouplingResult | None = None,
    cfd_result: NozzleCFDResult | None = None,
    overrides: Mapping[str, float] | None = None,
    pmf_target: float = 0.55,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> CausalAnalysisBundle:
    """Build SymPy causal DAG, run 5-Whys diagnostics, compute physical limits & persist."""
    graph = build_causal_graph(
        design,
        cad_result=cad_result,
        thermal_result=thermal_result,
        cfd_result=cfd_result,
        overrides=overrides,
        db_path=db_path,
    )
    diag = diagnose_why_and_how(graph, pmf_target=pmf_target)
    limits = compute_physical_limits(graph)
    bundle = CausalAnalysisBundle(
        run_id=run_id,
        graph=graph,
        diagnosis=diag,
        limits=limits,
    )
    if memory_db_path is not None:
        record_causal_analysis(bundle, db_path=memory_db_path)
    return bundle
