"""End-to-end validation suite for Stage 23 First-Principles Causal Reasoning Engine."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from polecat_rt.config import (
    DesignRequirements,
    InjectorType,
    LiquidEngineConfig,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.reasoning import CAUSAL_NODE_ORDER
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d
from polecat_rt.solvers.liquid_bipropellant import solve_liquid_bipropellant

from polecat_rt import (
    CausalAnalysisBundle,
    CausalDiagnosisReport,
    CausalGraph,
    ImprovabilityTier,
    PhysicalLimitsReport,
    analyze_causal_physics,
    build_causal_graph,
    compute_physical_limits,
    diagnose_why_and_how,
    list_causal_analyses,
)


def _solid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=650.0,
        burn_time_s=2.2,
        max_outer_diameter_m=0.068,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def _liquid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=1500.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.095,
        design_chamber_pressure_Pa=3.2e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.6,
            injector_type=InjectorType.IMPINGING_DOUBLET,
            coolant_channel_count=12,
        ),
    )


def test_causal_graph_dag_topology_and_symbolic_derivatives() -> None:
    """Verify full 6-node causal DAG structure, SymPy/LaTeX equations, and exact partials."""
    solid_sol = solve_ballistics_1d(_solid_req())
    graph = build_causal_graph(solid_sol)

    assert isinstance(graph, CausalGraph)
    assert graph.topological_order() == CAUSAL_NODE_ORDER
    assert len(graph.nodes) == 6
    assert graph.upstream_ancestors("mechanical_loads") == (
        "combustion",
        "nozzle_expansion",
        "boundary_layer_heat",
        "wall_thermal_conduction",
    )
    assert graph.downstream_descendants("combustion") == CAUSAL_NODE_ORDER[1:]

    for nid in CAUSAL_NODE_ORDER:
        node = graph.nodes[nid]
        assert len(node.symbolic_equations) >= 1
        assert len(node.latex_equations) >= 1
        assert len(node.assumptions) >= 1
        assert all(math.isfinite(val) for val in node.outputs.values())

    # Exact SymPy partial derivative: d(sigma_hoop)/d(P_c) == r_i / t_wall
    expr_hoop, dsigma_dpc = graph.symbolic_partial_derivative(
        "mechanical_loads", "sigma_hoop_Pa", "P_c"
    )
    r_i = graph.nodes["mechanical_loads"].inputs["r_i"]
    t_wall = graph.nodes["mechanical_loads"].inputs["t_wall"]
    assert "r_i" in expr_hoop
    assert math.isclose(dsigma_dpc, r_i / t_wall, rel_tol=1.0e-6)

    # Exact SymPy Bartz partial derivative: d(h_g)/d(P_c) == 0.8 * h_g / P_c
    expr_hg, dhg_dpc = graph.symbolic_partial_derivative("boundary_layer_heat", "h_g_throat", "P_c")
    h_g = graph.nodes["boundary_layer_heat"].outputs["h_g_throat"]
    p_c = graph.nodes["boundary_layer_heat"].inputs["P_c"]
    assert "P_c" in expr_hg
    assert math.isclose(dhg_dpc, 0.8 * h_g / p_c, rel_tol=1.0e-4)

    # Cross-regime support: Liquid bipropellant design must also build cleanly.
    liquid_sol = solve_liquid_bipropellant(_liquid_req())
    liq_graph = build_causal_graph(liquid_sol)
    assert liq_graph.topological_order() == CAUSAL_NODE_ORDER
    assert liq_graph.nodes["mass_and_impulse"].outputs["Isp_actual_s"] > 180.0


def test_fault_a_throat_thermal_structural_root_cause() -> None:
    """Fault A: Long burn + sharp throat fillet triggers thermal yield failure diagnosis."""
    solid_sol = solve_ballistics_1d(_solid_req())
    graph = build_causal_graph(
        solid_sol,
        overrides={"t_burn": 18.0, "r_fillet_factor": 0.75},
    )
    report = diagnose_why_and_how(graph)
    assert isinstance(report, CausalDiagnosisReport)

    diag = next(d for d in report.diagnoses if d.constraint_name == "throat_thermal_structural")
    assert diag.status == "FAILED"
    assert diag.observed_margin < 0.0
    assert diag.primary_driver_node in {
        "boundary_layer_heat",
        "wall_thermal_conduction",
        "mechanical_loads",
    }
    assert "wall" in diag.root_cause_summary.lower() or "heat" in diag.root_cause_summary.lower()
    assert len(diag.five_whys_trace) == 5
    assert [step.level for step in diag.five_whys_trace] == [1, 2, 3, 4, 5]
    assert len(diag.sensitivities) >= 3
    assert len(diag.corrective_actions) >= 1

    top_action = diag.corrective_actions[0]
    assert top_action.parameter_name in {"r_fillet_factor", "t_burn", "P_c"}
    assert top_action.expected_margin_delta > 0.0


def test_fault_b_casing_groove_stress_concentration_diagnosis() -> None:
    """Fault B: Deep/sharp O-ring groove identifies K_t_groove concentration driver."""
    solid_sol = solve_ballistics_1d(_solid_req())
    graph = build_causal_graph(
        solid_sol,
        overrides={"groove_depth_m": 3.8e-3, "groove_fillet_m": 0.08e-3},
    )
    report = diagnose_why_and_how(graph)
    diag = next(d for d in report.diagnoses if d.constraint_name == "casing_groove_stress")

    assert diag.status == "FAILED"
    assert diag.observed_margin < 0.0
    assert graph.nodes["mechanical_loads"].outputs["K_t_groove"] > 3.5
    assert "groove" in diag.root_cause_summary.lower() or "k_t" in diag.root_cause_summary.lower()
    assert len(diag.five_whys_trace) == 5
    action_params = {act.parameter_name for act in diag.corrective_actions}
    assert "groove_fillet_m" in action_params or "t_wall" in action_params
    assert all(act.expected_margin_delta > 0.0 for act in diag.corrective_actions)


def test_fault_c_nozzle_flow_separation_diagnosis() -> None:
    """Fault C: Over-expanded sea-level nozzle flags flow separation and recommends eps trim."""
    solid_sol = solve_ballistics_1d(_solid_req())
    graph = build_causal_graph(
        solid_sol,
        overrides={"eps": 28.0, "P_amb": 101325.0},
    )
    report = diagnose_why_and_how(graph)
    diag = next(d for d in report.diagnoses if d.constraint_name == "nozzle_flow_separation")

    assert diag.status == "FAILED"
    assert diag.observed_margin < 0.0
    assert diag.primary_driver_node == "nozzle_expansion"
    assert diag.primary_driver_variable == "eps"
    assert any(act.parameter_name == "eps" for act in diag.corrective_actions)
    eps_act = next(act for act in diag.corrective_actions if act.parameter_name == "eps")
    assert eps_act.recommended_value < eps_act.current_value
    assert eps_act.expected_margin_delta > 0.0


def test_physical_limits_improvability_tiers_and_sqlite_persistence(tmp_path: Path) -> None:
    """Verify Isp/mass theoretical ceilings, exact loss/overhead sums, tiers, and WAL DB."""
    solid_sol = solve_ballistics_1d(_solid_req())

    near_limit_graph = build_causal_graph(
        solid_sol,
        overrides={
            "eta_c_star": 0.98,
            "eta_noz": 0.99,
            "alpha_div": math.radians(6.0),
            "m_dry": 0.25,
            "liner_thickness_m": 0.001,
        },
    )
    near_limits = compute_physical_limits(near_limit_graph)
    assert isinstance(near_limits, PhysicalLimitsReport)

    isp_b = near_limits.isp_ceiling
    assert isp_b.isp_ideal_s > isp_b.isp_actual_s > 0.0
    isp_loss_sum = (
        isp_b.chemical_kinetics_loss_s
        + isp_b.divergence_loss_s
        + isp_b.boundary_layer_friction_loss_s
        + isp_b.two_phase_flow_loss_s
    )
    assert math.isclose(isp_loss_sum, isp_b.total_loss_s, rel_tol=1.0e-5)

    mass_b = near_limits.mass_ceiling
    assert mass_b.actual_dry_mass_kg >= mass_b.ideal_thin_wall_mass_kg > 0.0
    overhead_sum = (
        mass_b.safety_factor_wall_overhead_kg
        + mass_b.flanges_and_closures_overhead_kg
        + mass_b.seals_and_grooves_overhead_kg
        + mass_b.thermal_liner_overhead_kg
        + mass_b.nozzle_and_dfm_min_overhead_kg
    )
    assert math.isclose(overhead_sum, mass_b.total_overhead_kg, rel_tol=1.0e-5)

    degraded_graph = build_causal_graph(
        solid_sol,
        overrides={
            "eta_c_star": 0.72,
            "eta_noz": 0.80,
            "alpha_div": math.radians(22.0),
            "m_dry": 2.8,
            "liner_thickness_m": 0.005,
        },
    )
    degraded_limits = compute_physical_limits(degraded_graph)

    assert near_limits.overall_perfection_index_pct > degraded_limits.overall_perfection_index_pct
    assert near_limits.overall_tier in {
        ImprovabilityTier.NEAR_THEORETICAL_LIMIT,
        ImprovabilityTier.DIMINISHING_RETURNS,
    }
    assert degraded_limits.overall_tier == ImprovabilityTier.HIGHLY_IMPROVABLE

    db_file = tmp_path / "causal_memory.sqlite3"
    bundle = analyze_causal_physics(
        solid_sol,
        run_id="stage23_fault_run",
        overrides={"t_burn": 18.0, "r_fillet_factor": 0.75},
        memory_db_path=db_file,
    )
    assert isinstance(bundle, CausalAnalysisBundle)
    assert bundle.diagnosis.overall_health == "CONSTRAINT_FAILED"

    records = list_causal_analyses(limit=10, db_path=db_file)
    assert len(records) == 1
    assert records[0].run_id == "stage23_fault_run"
    assert records[0].overall_health == "CONSTRAINT_FAILED"
    payload = json.loads(records[0].report_json)
    assert "graph" in payload
    assert payload["overall_health"] == "CONSTRAINT_FAILED"
    assert payload["governing_constraint"] == bundle.diagnosis.governing_constraint
    assert "overall_tier" in payload
    assert len(payload["graph"]["nodes"]) == 6


@pytest.mark.parametrize("node_id", CAUSAL_NODE_ORDER)
def test_every_causal_node_has_finite_state_and_nonempty_assumptions(node_id: str) -> None:
    """Sanity-check individual causal graph nodes for serialization completeness."""
    solid_sol = solve_ballistics_1d(_solid_req())
    graph = build_causal_graph(solid_sol)
    payload = graph.to_dict()
    node_dict = payload["nodes"][node_id]
    assert len(node_dict["assumptions"]) >= 1
    assert len(node_dict["symbolic_equations"]) >= 1
