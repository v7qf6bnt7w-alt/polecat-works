"""1D propellant feed-system hydraulic graph, cavitation NPSH, and MOC water-hammer solver.

Models oxidizer and fuel feed networks as directed hydraulic graphs:

    ``Tank`` -> (``Turbopump Stage``) -> ``Main Valve`` -> ``Cavitating Venturi``
    -> (``Regen Cooling Jacket``) -> ``Injector Manifold`` -> ``Chamber``

Capabilities:
1. **Steady-State Hydraulic Loss & Pressure Cascade:** Evaluates Darcy-Weisbach pipe
   friction (Haaland correlation), minor bend/tee ``K_loss`` factors, main-valve
   ``Cv`` pressure drop, cavitating venturi recovery loss, and regen jacket loss to
   solve required tank ullage pressure and verify ``NPSH_available > 1.3 * NPSH_required``.
2. **1D Method of Characteristics (MOC) Unsteady Water-Hammer Solver:** Integrates
   compressible liquid acoustic wave propagation across ``50 ms`` valve opening and
   shutdown transients to capture peak water-hammer surge pressure ``P_surge_max`` and
   evaluate low-frequency chugging stability (``tau_feed`` vs ``tau_c*``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from polecat.config import (
    FeedArchitecture,
    FeedLineSummary,
    FeedNetworkResult,
    LiquidEngineConfig,
    PropulsionRegime,
)
from polecat.database import BipropellantPairInfo, get_bipropellant_pair_info
from polecat.solvers.ballistics_1d import STANDARD_GRAVITY_M_S2
from polecat.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "CAVITATION_NPSH_SAFETY_RATIO",
    "VALVE_TRANSIENT_DURATION_S",
    "FeedLineAnalysis",
    "FeedNetworkAnalysis",
    "FluidTransportSpec",
    "HydraulicEdge",
    "HydraulicNode",
    "MOCTransientResult",
    "PropellantFeedGraph",
    "analyze_feed_network",
    "simulate_valve_moc_transient",
]

FloatArray = npt.NDArray[np.float64]

_G0: Final[float] = STANDARD_GRAVITY_M_S2
CAVITATION_NPSH_SAFETY_RATIO: Final[float] = 1.30
VALVE_TRANSIENT_DURATION_S: Final[float] = 0.050  # 50 ms main valve open/close ramp
_SS316L_YOUNGS_MODULUS_PA: Final[float] = 193.0e9
_DEFAULT_PIPE_WALL_M: Final[float] = 1.65e-3
_DEFAULT_PIPE_ROUGHNESS_M: Final[float] = 1.5e-5  # drawn stainless tubing


@dataclass(frozen=True, slots=True)
class FluidTransportSpec:
    """Thermophysical liquid feed properties for hydraulic & MOC transient analysis (SI)."""

    fluid_name: str
    density_kg_m3: float
    viscosity_Pa_s: float
    vapor_pressure_Pa: float
    bulk_modulus_Pa: float
    npsh_required_base_m: float


@dataclass(frozen=True, slots=True)
class HydraulicNode:
    """Directed graph vertex in a propellant feed network."""

    node_id: str
    label: str
    kind: Literal["tank", "pump", "valve", "venturi", "jacket", "manifold", "chamber"]
    elevation_m: float = 0.0


@dataclass(frozen=True, slots=True)
class HydraulicEdge:
    """Directed hydraulic edge carrying Darcy-Weisbach, valve Cv, or fixed component loss."""

    edge_id: str
    source: str
    target: str
    kind: Literal["pipe", "pump", "valve", "venturi", "jacket", "injector"]
    length_m: float = 0.0
    diameter_m: float = 0.020
    roughness_m: float = _DEFAULT_PIPE_ROUGHNESS_M
    k_loss: float = 0.0
    cv_us_gpm_psi: float = 0.0
    dp_fixed_Pa: float = 0.0
    pump_boost_Pa: float = 0.0


class PropellantFeedGraph:
    """Directed hydraulic graph for a single oxidizer or fuel feed line."""

    def __init__(
        self, line_name: str, nodes: list[HydraulicNode], edges: list[HydraulicEdge]
    ) -> None:
        self.line_name = line_name
        self.nodes: dict[str, HydraulicNode] = {n.node_id: n for n in nodes}
        self.ordered_node_ids: tuple[str, ...] = tuple(n.node_id for n in nodes)
        self.edges: tuple[HydraulicEdge, ...] = tuple(edges)
        self._by_source: dict[str, HydraulicEdge] = {e.source: e for e in edges}

    def edge_from(self, node_id: str) -> HydraulicEdge | None:
        return self._by_source.get(node_id)


@dataclass(frozen=True, slots=True)
class MOCTransientResult:
    """1D Method of Characteristics time-domain pressure surge response."""

    t_s: FloatArray
    valve_opening: FloatArray
    P_valve_upstream_Pa: FloatArray
    P_manifold_Pa: FloatArray
    Q_valve_m3_s: FloatArray
    wave_speed_m_s: float
    P_steady_Pa: float
    P_surge_max_Pa: float
    surge_ratio: float


@dataclass(frozen=True, slots=True)
class FeedLineAnalysis:
    """Complete steady cascade, NPSH cavitation, chugging, and MOC transient data for one line."""

    graph: PropellantFeedGraph
    fluid: FluidTransportSpec
    mdot_kg_s: float
    pipe_diameter_m: float
    pipe_length_m: float
    cascade_labels: tuple[str, ...]
    cascade_pressures_Pa: tuple[float, ...]
    pump_boost_Pa: float
    moc: MOCTransientResult
    summary: FeedLineSummary


@dataclass(frozen=True, slots=True)
class FeedNetworkAnalysis:
    """System-level stage-17 feed analysis wrapping :class:`FeedNetworkResult`."""

    result: FeedNetworkResult
    oxidizer: FeedLineAnalysis
    fuel: FeedLineAnalysis
    chamber_pressure_Pa: float


def _resolve_fluid_spec(fluid_label: str, fallback_density_kg_m3: float) -> FluidTransportSpec:
    low = fluid_label.lower()
    if "lox" in low or "oxygen" in low:
        return FluidTransportSpec(
            fluid_name="LOX",
            density_kg_m3=1141.0,
            viscosity_Pa_s=1.9e-4,
            vapor_pressure_Pa=1.05e5,
            bulk_modulus_Pa=0.72e9,
            npsh_required_base_m=3.2,
        )
    if "nitrous" in low or "n2o" in low:
        return FluidTransportSpec(
            fluid_name="N2O (Subcooled 265K)",
            density_kg_m3=920.0,
            viscosity_Pa_s=1.2e-4,
            vapor_pressure_Pa=2.45e6,
            bulk_modulus_Pa=0.55e9,
            npsh_required_base_m=4.5,
        )
    if "rp-1" in low or "kerosene" in low:
        return FluidTransportSpec(
            fluid_name="RP-1 Kerosene",
            density_kg_m3=810.0,
            viscosity_Pa_s=1.4e-3,
            vapor_pressure_Pa=2.0e3,
            bulk_modulus_Pa=1.35e9,
            npsh_required_base_m=2.2,
        )
    if "ethanol" in low:
        return FluidTransportSpec(
            fluid_name="Ethanol E100",
            density_kg_m3=789.0,
            viscosity_Pa_s=9.2e-4,
            vapor_pressure_Pa=6.5e3,
            bulk_modulus_Pa=1.08e9,
            npsh_required_base_m=2.5,
        )
    return FluidTransportSpec(
        fluid_name=fluid_label,
        density_kg_m3=fallback_density_kg_m3,
        viscosity_Pa_s=6.0e-4,
        vapor_pressure_Pa=5.0e4,
        bulk_modulus_Pa=1.0e9,
        npsh_required_base_m=2.5,
    )


def _haaland_friction_factor(reynolds: float, rel_roughness: float) -> float:
    re = max(2300.0, float(reynolds))
    term = math.pow(max(1.0e-12, rel_roughness) / 3.7, 1.11) + (6.9 / re)
    inv_sqrt_f = -1.8 * math.log10(term)
    return 1.0 / (inv_sqrt_f * inv_sqrt_f)


def _select_line_diameter_m(
    mdot_kg_s: float, rho_kg_m3: float, target_vel_m_s: float = 5.5
) -> float:
    area = max(1.0e-6, mdot_kg_s / (rho_kg_m3 * target_vel_m_s))
    d_exact = math.sqrt((4.0 * area) / math.pi)
    # Snap cleanly to aerospace AN / metric tube sizes [mm]
    candidates_m = (
        6.35e-3,
        9.525e-3,
        12.7e-3,
        15.875e-3,
        19.05e-3,
        25.4e-3,
        31.75e-3,
        38.1e-3,
        50.8e-3,
    )
    for d in candidates_m:
        if d >= d_exact * 0.92:
            return d
    return max(candidates_m[-1], d_exact)


def _edge_pressure_drop_Pa(
    edge: HydraulicEdge, mdot_kg_s: float, fluid: FluidTransportSpec
) -> float:
    rho = fluid.density_kg_m3
    q_m3_s = mdot_kg_s / rho
    area = 0.25 * math.pi * edge.diameter_m * edge.diameter_m
    vel = q_m3_s / max(1.0e-9, area)
    dyn_head = 0.5 * rho * vel * vel

    if edge.kind == "pipe":
        re = (rho * vel * edge.diameter_m) / fluid.viscosity_Pa_s
        f_d = _haaland_friction_factor(re, edge.roughness_m / edge.diameter_m)
        return ((f_d * edge.length_m / edge.diameter_m) + edge.k_loss) * dyn_head
    if edge.kind == "valve":
        # Cv [US GPM / sqrt(psi)] -> SI Kv [m^3/(s*sqrt(Pa))]
        kv_si = max(1.0e-7, edge.cv_us_gpm_psi * 7.598e-7)
        sg = rho / 1000.0
        dp_cv = sg * math.pow(q_m3_s / kv_si, 2)
        return dp_cv + edge.k_loss * dyn_head
    if edge.kind == "venturi":
        return edge.dp_fixed_Pa + edge.k_loss * dyn_head
    if edge.kind in ("jacket", "injector"):
        return edge.dp_fixed_Pa
    return 0.0


def build_feed_line_graph(
    *,
    line_name: Literal["Oxidizer", "Fuel"],
    feed_architecture: FeedArchitecture,
    mdot_kg_s: float,
    fluid: FluidTransportSpec,
    chamber_pressure_Pa: float,
    injector_dp_Pa: float,
    jacket_dp_Pa: float = 0.0,
) -> tuple[PropellantFeedGraph, float, float]:
    """Build directed hydraulic graph for one propellant line, returning ``(graph, D_m, L_m)``."""
    d_pipe = _select_line_diameter_m(mdot_kg_s, fluid.density_kg_m3, target_vel_m_s=5.5)
    l_line = 1.65 if line_name == "Oxidizer" else 1.40
    # Size main ball valve Cv comfortably above nominal flow (~1.4 bar open pressure drop)
    q_m3_s = mdot_kg_s / fluid.density_kg_m3
    sg = fluid.density_kg_m3 / 1000.0
    dp_valve_target = 1.35e5
    cv_valve = max(4.0, (q_m3_s * math.sqrt(sg / dp_valve_target)) / 7.598e-7)
    # Cavitating venturi recovers ~86% of upstream total pressure -> ~14% choked margin loss
    dp_venturi = 0.14 * chamber_pressure_Pa

    nodes: list[HydraulicNode] = [HydraulicNode("tank", "Tank Ullage", "tank", elevation_m=1.2)]
    edges: list[HydraulicEdge] = []

    upstream = "tank"
    if feed_architecture is FeedArchitecture.GAS_GENERATOR_PUMP_FED:
        nodes.append(HydraulicNode("pump", "Turbopump Discharge", "pump", elevation_m=0.35))
        edges.append(
            HydraulicEdge(
                edge_id=f"{line_name}_suction",
                source="tank",
                target="pump",
                kind="pipe",
                length_m=0.55,
                diameter_m=d_pipe * 1.20,
                k_loss=0.85,
            )
        )
        upstream = "pump"

    nodes.append(HydraulicNode("valve", "Main Valve", "valve", elevation_m=0.25))
    edges.append(
        HydraulicEdge(
            edge_id=f"{line_name}_main_line",
            source=upstream,
            target="valve",
            kind="pipe",
            length_m=l_line,
            diameter_m=d_pipe,
            k_loss=1.8,  # 2x 90 deg elbows + tee
        )
    )

    nodes.append(HydraulicNode("venturi", "Cavitating Venturi", "venturi", elevation_m=0.15))
    edges.append(
        HydraulicEdge(
            edge_id=f"{line_name}_valve",
            source="valve",
            target="venturi",
            kind="valve",
            length_m=0.12,
            diameter_m=d_pipe,
            k_loss=0.4,
            cv_us_gpm_psi=cv_valve,
        )
    )

    prev = "venturi"
    if line_name == "Fuel" and jacket_dp_Pa > 0.0:
        nodes.append(HydraulicNode("jacket", "Regen Jacket", "jacket", elevation_m=0.05))
        edges.append(
            HydraulicEdge(
                edge_id=f"{line_name}_venturi",
                source=prev,
                target="jacket",
                kind="venturi",
                length_m=0.18,
                diameter_m=d_pipe,
                dp_fixed_Pa=dp_venturi,
            )
        )
        prev = "jacket"
        nodes.append(HydraulicNode("manifold", "Injector Manifold", "manifold", elevation_m=0.0))
        edges.append(
            HydraulicEdge(
                edge_id=f"{line_name}_jacket",
                source=prev,
                target="manifold",
                kind="jacket",
                diameter_m=d_pipe,
                dp_fixed_Pa=jacket_dp_Pa,
            )
        )
    else:
        nodes.append(HydraulicNode("manifold", "Injector Manifold", "manifold", elevation_m=0.0))
        edges.append(
            HydraulicEdge(
                edge_id=f"{line_name}_venturi",
                source=prev,
                target="manifold",
                kind="venturi",
                length_m=0.18,
                diameter_m=d_pipe,
                dp_fixed_Pa=dp_venturi,
            )
        )

    nodes.append(HydraulicNode("chamber", "Chamber Pc", "chamber", elevation_m=0.0))
    edges.append(
        HydraulicEdge(
            edge_id=f"{line_name}_injector",
            source="manifold",
            target="chamber",
            kind="injector",
            diameter_m=d_pipe,
            dp_fixed_Pa=injector_dp_Pa,
        )
    )

    return PropellantFeedGraph(line_name, nodes, edges), d_pipe, l_line


def simulate_valve_moc_transient(
    *,
    fluid: FluidTransportSpec,
    mdot_steady_kg_s: float,
    pipe_diameter_m: float,
    pipe_length_m: float,
    upstream_pressure_Pa: float,
    downstream_pressure_Pa: float,
    transient_duration_s: float = VALVE_TRANSIENT_DURATION_S,
) -> MOCTransientResult:
    """Simulate a 50 ms main-valve opening & shutdown transient via 1D Method of Characteristics."""
    rho = fluid.density_kg_m3
    area = 0.25 * math.pi * pipe_diameter_m * pipe_diameter_m
    q_steady = mdot_steady_kg_s / rho
    v_steady = q_steady / max(1.0e-9, area)
    re = (rho * v_steady * pipe_diameter_m) / fluid.viscosity_Pa_s
    f_d = _haaland_friction_factor(re, _DEFAULT_PIPE_ROUGHNESS_M / pipe_diameter_m)

    # Korteweg wave speed in elastic stainless steel pipe
    elastic_term = (fluid.bulk_modulus_Pa * pipe_diameter_m) / (
        _SS316L_YOUNGS_MODULUS_PA * _DEFAULT_PIPE_WALL_M
    )
    a_wave = math.sqrt((fluid.bulk_modulus_Pa / rho) / (1.0 + elastic_term))
    a_wave = max(550.0, min(1400.0, a_wave))

    n_seg = 16
    dx = pipe_length_m / n_seg
    dt = dx / a_wave  # Exact Courant number Cr = 1.0
    b_char = a_wave / (_G0 * area)
    r_fric = (f_d * dx) / (2.0 * _G0 * pipe_diameter_m * area * area)

    h_up = upstream_pressure_Pa / (rho * _G0)
    h_down = downstream_pressure_Pa / (rho * _G0)
    h_fric_ss = n_seg * r_fric * q_steady * q_steady
    dh_valve_ss = max(1.0, (h_up - h_fric_ss) - h_down)
    c_v_head = (q_steady * q_steady) / dh_valve_ss

    # Timeline: [0, T_tr] open 0->1; [T_tr, T_hold_end] steady hold;
    # [T_hold_end, T_hold_end+T_tr] shutdown 1->0; [..., T_total] ringdown
    t_tr = max(0.010, float(transient_duration_s))
    t_hold_end = t_tr + 0.060
    t_close_end = t_hold_end + t_tr
    t_total = t_close_end + 0.050
    n_steps = math.ceil(t_total / dt)

    def valve_tau(t_val: float) -> float:
        if t_val < t_tr:
            x = t_val / t_tr
            return float(x * x * (3.0 - 2.0 * x))
        if t_val < t_hold_end:
            return 1.0
        if t_val < t_close_end:
            x = 1.0 - (t_val - t_hold_end) / t_tr
            return float(max(0.0, x * x * (3.0 - 2.0 * x)))
        return 0.0

    # Initialize at stagnant closed pressure
    h_curr = np.full(n_seg + 1, h_up, dtype=np.float64)
    q_curr = np.zeros(n_seg + 1, dtype=np.float64)

    t_out = np.empty(n_steps, dtype=np.float64)
    tau_out = np.empty(n_steps, dtype=np.float64)
    p_valve_out = np.empty(n_steps, dtype=np.float64)
    p_man_out = np.empty(n_steps, dtype=np.float64)
    q_valve_out = np.empty(n_steps, dtype=np.float64)

    p_steady_node = (h_up - h_fric_ss) * rho * _G0

    for k in range(n_steps):
        tk = k * dt
        tau = valve_tau(tk)
        h_next = np.empty_like(h_curr)
        q_next = np.empty_like(q_curr)

        # Interior nodes (C+ and C- compatibility equations)
        for i in range(1, n_seg):
            c_p = h_curr[i - 1] + q_curr[i - 1] * (b_char - r_fric * abs(q_curr[i - 1]))
            c_m = h_curr[i + 1] - q_curr[i + 1] * (b_char - r_fric * abs(q_curr[i + 1]))
            h_next[i] = 0.5 * (c_p + c_m)
            q_next[i] = (c_p - c_m) / (2.0 * b_char)

        # Upstream reservoir/pump discharge boundary
        c_m0 = h_curr[1] - q_curr[1] * (b_char - r_fric * abs(q_curr[1]))
        h_next[0] = h_up
        q_next[0] = (h_up - c_m0) / b_char

        # Downstream main-valve boundary
        c_pn = h_curr[n_seg - 1] + q_curr[n_seg - 1] * (b_char - r_fric * abs(q_curr[n_seg - 1]))
        if tau <= 1.0e-5:
            q_n = 0.0
            h_n = c_pn
        else:
            c_val = (tau * tau) * c_v_head
            if c_pn >= h_down:
                disc = math.sqrt((c_val * b_char) ** 2 + 4.0 * c_val * (c_pn - h_down))
                q_n = 0.5 * (-c_val * b_char + disc)
            else:
                disc = math.sqrt((c_val * b_char) ** 2 + 4.0 * c_val * (h_down - c_pn))
                q_n = -0.5 * (-c_val * b_char + disc)
            h_n = c_pn - b_char * q_n
        q_next[n_seg] = q_n
        h_next[n_seg] = h_n

        h_curr = h_next
        q_curr = q_next

        t_out[k] = tk
        tau_out[k] = tau
        p_valve_out[k] = max(0.5e5, h_n * rho * _G0)
        p_man_out[k] = max(0.5e5, downstream_pressure_Pa + 0.30 * (h_n * rho * _G0 - p_steady_node))
        q_valve_out[k] = q_n

    # Subsample cleanly to ~160 points preserving peak water-hammer spike
    stride = max(1, n_steps // 160)
    idx_list = list(range(0, n_steps, stride))
    i_peak = int(np.argmax(p_valve_out))
    if i_peak not in idx_list:
        idx_list = sorted({*idx_list, i_peak, n_steps - 1})
    p_peak = float(np.max(p_valve_out))

    return MOCTransientResult(
        t_s=t_out[idx_list],
        valve_opening=tau_out[idx_list],
        P_valve_upstream_Pa=p_valve_out[idx_list],
        P_manifold_Pa=p_man_out[idx_list],
        Q_valve_m3_s=q_valve_out[idx_list],
        wave_speed_m_s=a_wave,
        P_steady_Pa=p_steady_node,
        P_surge_max_Pa=p_peak,
        surge_ratio=p_peak / max(1.0, p_steady_node),
    )


def _solve_single_feed_line(
    *,
    line_name: Literal["Oxidizer", "Fuel"],
    feed_architecture: FeedArchitecture,
    mdot_kg_s: float,
    fluid: FluidTransportSpec,
    chamber_pressure_Pa: float,
    injector_dp_Pa: float,
    jacket_dp_Pa: float,
    tau_c_star_s: float,
    pump_suction_pressure_Pa: float = 4.2e5,
) -> FeedLineAnalysis:
    graph, d_pipe, l_pipe = build_feed_line_graph(
        line_name=line_name,
        feed_architecture=feed_architecture,
        mdot_kg_s=mdot_kg_s,
        fluid=fluid,
        chamber_pressure_Pa=chamber_pressure_Pa,
        injector_dp_Pa=injector_dp_Pa,
        jacket_dp_Pa=jacket_dp_Pa,
    )

    # Compute individual edge losses downstream -> upstream
    edge_losses: dict[str, float] = {}
    valve_dp = 0.0
    venturi_dp = 0.0
    jacket_dp = 0.0
    total_line_dp = 0.0
    for edge in graph.edges:
        dp_e = _edge_pressure_drop_Pa(edge, mdot_kg_s, fluid)
        edge_losses[edge.edge_id] = dp_e
        if edge.kind == "valve":
            valve_dp += dp_e
        elif edge.kind == "venturi":
            venturi_dp += dp_e
        elif edge.kind == "jacket":
            jacket_dp += dp_e
        if edge.kind != "injector":
            total_line_dp += dp_e

    downstream_dp_total = sum(dp for eid, dp in edge_losses.items() if "suction" not in eid)
    required_discharge_Pa = chamber_pressure_Pa + downstream_dp_total

    # Verify NPSH cavitation safety margin
    suction_area = 0.25 * math.pi * (d_pipe * 1.2) ** 2
    v_suction = (mdot_kg_s / fluid.density_kg_m3) / max(1.0e-9, suction_area)
    npsh_req = fluid.npsh_required_base_m + (1.4 * v_suction * v_suction) / (2.0 * _G0)

    if feed_architecture is FeedArchitecture.GAS_GENERATOR_PUMP_FED:
        suction_loss = sum(dp for eid, dp in edge_losses.items() if "suction" in eid)
        min_tank_for_npsh = (
            fluid.vapor_pressure_Pa
            + suction_loss
            + CAVITATION_NPSH_SAFETY_RATIO * 1.15 * npsh_req * fluid.density_kg_m3 * _G0
        )
        p_tank_req = max(pump_suction_pressure_Pa, min_tank_for_npsh)
        p_inlet_at_pump = p_tank_req - suction_loss
        pump_boost = max(0.0, required_discharge_Pa - p_inlet_at_pump)
    else:
        pump_boost = 0.0
        min_tank_for_npsh = (
            fluid.vapor_pressure_Pa
            + total_line_dp * 0.25
            + CAVITATION_NPSH_SAFETY_RATIO * 1.15 * npsh_req * fluid.density_kg_m3 * _G0
        )
        p_tank_req = max(chamber_pressure_Pa + total_line_dp + injector_dp_Pa, min_tank_for_npsh)

    npsh_avail = max(
        0.1,
        ((p_tank_req - fluid.vapor_pressure_Pa) / (fluid.density_kg_m3 * _G0))
        - (0.15 * total_line_dp / (fluid.density_kg_m3 * _G0) if pump_boost == 0.0 else 0.0)
        + (v_suction * v_suction) / (2.0 * _G0),
    )
    npsh_margin_ratio = npsh_avail / max(1.0e-3, npsh_req)
    cavitation_ok = npsh_margin_ratio >= CAVITATION_NPSH_SAFETY_RATIO

    # Forward pressure cascade across all nodes in the directed graph
    labels: list[str] = []
    pressures: list[float] = []
    p_curr = p_tank_req
    for nid in graph.ordered_node_ids:
        labels.append(graph.nodes[nid].label)
        pressures.append(p_curr)
        edge_next = graph.edge_from(nid)
        if edge_next is not None:
            if nid == "pump":
                p_curr += pump_boost
            p_curr -= edge_losses[edge_next.edge_id]

    p_valve_upstream = (
        pressures[2]
        if feed_architecture is FeedArchitecture.GAS_GENERATOR_PUMP_FED
        else pressures[1]
    )
    p_downstream_ref = chamber_pressure_Pa + injector_dp_Pa + jacket_dp + venturi_dp
    moc = simulate_valve_moc_transient(
        fluid=fluid,
        mdot_steady_kg_s=mdot_kg_s,
        pipe_diameter_m=d_pipe,
        pipe_length_m=l_pipe,
        upstream_pressure_Pa=p_valve_upstream + 1.0e5,
        downstream_pressure_Pa=p_downstream_ref,
        transient_duration_s=VALVE_TRANSIENT_DURATION_S,
    )

    # Hydraulic feed inertia lag vs chamber residence time (low-frequency chugging stability):
    # Cavitating venturi decouples upstream tank line; effective un-isolated inertia length
    # is the venturi-to-injector manifold run (~0.24 m), compared against L*/c* residence time.
    pipe_area = 0.25 * math.pi * d_pipe * d_pipe
    v_pipe = (mdot_kg_s / fluid.density_kg_m3) / max(1.0e-9, pipe_area)
    l_chug_eff = 0.24
    tau_feed_s = (fluid.density_kg_m3 * l_chug_eff * v_pipe) / max(1.0, injector_dp_Pa)
    stiffness = injector_dp_Pa / max(1.0, chamber_pressure_Pa)
    chugging_stable = (stiffness >= 0.15) and (tau_feed_s <= 5.0 * tau_c_star_s)

    summary = FeedLineSummary(
        line_name=line_name,
        required_tank_pressure_Pa=float(p_tank_req),
        total_line_dp_Pa=float(total_line_dp),
        valve_dp_Pa=float(valve_dp),
        venturi_dp_Pa=float(venturi_dp),
        jacket_dp_Pa=float(jacket_dp),
        injector_dp_Pa=float(injector_dp_Pa),
        npsh_available_m=float(npsh_avail),
        npsh_required_m=float(npsh_req),
        npsh_margin_ratio=float(npsh_margin_ratio),
        cavitation_ok=bool(cavitation_ok),
        peak_surge_pressure_Pa=float(moc.P_surge_max_Pa),
        surge_ratio=float(moc.surge_ratio),
        tau_feed_s=float(tau_feed_s),
        tau_c_star_s=float(tau_c_star_s),
        chugging_stable=bool(chugging_stable),
    )

    return FeedLineAnalysis(
        graph=graph,
        fluid=fluid,
        mdot_kg_s=mdot_kg_s,
        pipe_diameter_m=d_pipe,
        pipe_length_m=l_pipe,
        cascade_labels=tuple(labels),
        cascade_pressures_Pa=tuple(pressures),
        pump_boost_Pa=float(pump_boost),
        moc=moc,
        summary=summary,
    )


def analyze_feed_network(
    solution: PropulsionSolution,
    *,
    feed_architecture: FeedArchitecture | str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> FeedNetworkAnalysis:
    """Evaluate 1D steady cascade, NPSH, MOC valve surge, and chugging on a solved engine."""
    if solution.regime is not PropulsionRegime.LIQUID_REGEN:
        raise ValueError(
            f"Feed network graph requires LIQUID_REGEN solution, got {solution.regime}"
        )

    state = solution.state
    inj = state.liquid_injector
    rc = state.regen_cooling
    bal = state.ballistics
    assert inj is not None
    assert rc is not None
    assert bal is not None

    lcfg = state.requirements.liquid_config or LiquidEngineConfig()
    arch = (
        FeedArchitecture(feed_architecture)
        if feed_architecture is not None
        else lcfg.feed_architecture
    )
    pair_info: BipropellantPairInfo = get_bipropellant_pair_info(
        lcfg.propellant_pair_id, db_path=db_path
    )
    ox_fluid = _resolve_fluid_spec(pair_info.oxidizer_name, pair_info.oxidizer_density_kg_m3)
    fuel_fluid = _resolve_fluid_spec(pair_info.fuel_name, pair_info.fuel_density_kg_m3)

    pc = float(bal.avg_chamber_pressure_Pa)
    c_star_eff = float(solution.extra.get("c_star_eff_m_s", 1600.0))
    tau_c_star_s = lcfg.l_star_m / max(100.0, c_star_eff)

    ox_line = _solve_single_feed_line(
        line_name="Oxidizer",
        feed_architecture=arch,
        mdot_kg_s=inj.mdot_ox_kg_s,
        fluid=ox_fluid,
        chamber_pressure_Pa=pc,
        injector_dp_Pa=inj.delta_p_inj_Pa,
        jacket_dp_Pa=0.0,
        tau_c_star_s=tau_c_star_s,
    )
    fuel_line = _solve_single_feed_line(
        line_name="Fuel",
        feed_architecture=arch,
        mdot_kg_s=inj.mdot_fuel_kg_s,
        fluid=fuel_fluid,
        chamber_pressure_Pa=pc,
        injector_dp_Pa=inj.delta_p_inj_Pa,
        jacket_dp_Pa=rc.coolant_pressure_drop_Pa,
        tau_c_star_s=tau_c_star_s,
    )

    chug_margin = min(
        ox_line.summary.tau_c_star_s / max(1.0e-6, ox_line.summary.tau_feed_s),
        fuel_line.summary.tau_c_star_s / max(1.0e-6, fuel_line.summary.tau_feed_s),
    )
    all_ok = (
        ox_line.summary.cavitation_ok
        and fuel_line.summary.cavitation_ok
        and ox_line.summary.chugging_stable
        and fuel_line.summary.chugging_stable
    )
    result = FeedNetworkResult(
        feed_architecture=arch,
        oxidizer_line=ox_line.summary,
        fuel_line=fuel_line.summary,
        chugging_margin_ratio=float(chug_margin),
        all_checks_passed=bool(all_ok),
    )
    return FeedNetworkAnalysis(
        result=result,
        oxidizer=ox_line,
        fuel=fuel_line,
        chamber_pressure_Pa=pc,
    )
