"""CLI orchestrator for the Polecat Works autonomous propulsion engineering platform.

Ties the complete multi-stage pipeline together into a single command:

.. code-block:: bash

    polecat design --thrust 1200 --burn-time 3.5 --max-od 0.100 --propellant KNSO --self-learn

Execution stages:
    1. **Warm-Start Retrieval:** Queries historical nearest neighbors from
       :mod:`polecat_rt.memory.design_store` and evaluates learned engineering
       priors (:func:`~polecat_rt.learning.retroactive_engine.groove_stress_multiplier`
       and :func:`~polecat_rt.learning.retroactive_engine.thermal_soak_knockdown`).
    2. **Multi-Objective Architecture Optimization:** Screens 2,200+ candidates
       with :class:`~polecat_rt.learning.surrogate_model.PolecatPhysicsSurrogate`
       via NSGA-II.
    3. **CAD Generation, 3D FEA, Transient Thermal-Structural Soak & DFM Gates:**
       Exports watertight STEP assemblies via :mod:`polecat_rt.cad_bridge.generator`,
       verifies structural integrity via :mod:`polecat_rt.external_solvers.structural_check`,
       evaluates Bartz + CalculiX transient thermal soak and coupled
       thermo-structural margins via :mod:`polecat_rt.external_solvers.thermal_coupling`, and
       runs pre-release B-Rep DFM + 200-sample Monte Carlo tolerance checks via
       :mod:`polecat_rt.cad_bridge.dfm_validator`, logging thermal-soak margins and DFM
       pass/fail flags into :mod:`polecat_rt.memory.design_store`.
    4. **Surrogate Auto-Retraining:** Invokes
       :func:`~polecat_rt.learning.surrogate_model.retrain_if_ready` to checkpoint
       new surrogate weights when the run threshold is reached.
    5. **Retroactive Database Update & Champion Promotion:** Executes
       :func:`~polecat_rt.learning.retroactive_engine.retroactive_audit`,
       :func:`~polecat_rt.learning.retroactive_engine.mine_engineering_rules`, and
       :func:`~polecat_rt.learning.retroactive_engine.promote_pareto_archive`.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from polecat_rt.cad_bridge.dfm_validator import DFMValidationReport, validate_dfm
from polecat_rt.cad_bridge.drawing_pack import DrawingPackResult, generate_drawing_pack
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
)
from polecat_rt.external_solvers.structural_check import FEASolverResult, verify_structure_fea
from polecat_rt.external_solvers.thermal_coupling import (
    DEFAULT_POST_BURN_SOAK_S,
    ThermalCouplingResult,
    run_coupled_thermo_structural_fea,
)
from polecat_rt.learning.optimizer import (
    OptimizationCycleResult,
    optimize_engine_architecture,
)
from polecat_rt.learning.retroactive_engine import (
    ChampionRecord,
    EngineeringRulesSnapshot,
    RetroactiveAuditSummary,
    classify_impulse_class,
    groove_stress_multiplier,
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
    thermal_soak_knockdown,
)
from polecat_rt.learning.surrogate_model import (
    DEFAULT_MODELS_DIR,
    RetrainStatus,
    retrain_if_ready,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    WarmStartMatch,
    query_nearest_designs,
    record_design_run,
    resolve_memory_db_path,
)
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    solve_ballistics_1d,
)

__all__ = [
    "AutonomousPipelineResult",
    "build_parser",
    "main",
    "run_autonomous_design_pipeline",
]


@dataclass(frozen=True, slots=True)
class AutonomousPipelineResult:
    """End-to-end summary of an autonomous Polecat Works design & learning run."""

    requirements: DesignRequirements
    state: EngineState
    impulse_class: str
    warm_start_matches: tuple[WarmStartMatch, ...]
    optimization: OptimizationCycleResult | None
    thermal_coupling: ThermalCouplingResult
    dfm_report: DFMValidationReport
    retrain_status: RetrainStatus
    audit_summary: RetroactiveAuditSummary
    mined_rules: EngineeringRulesSnapshot
    promoted_champions: tuple[ChampionRecord, ...]
    learned_groove_kt: float
    learned_thermal_knockdown: float
    drawing_pack: DrawingPackResult | None = None


def run_autonomous_design_pipeline(
    requirements: DesignRequirements,
    *,
    self_learn: bool = True,
    manufacturing_profile: ManufacturingProfile | str = ManufacturingProfile.CNC_LATHE_MILL,
    post_burn_soak_s: float = DEFAULT_POST_BURN_SOAK_S,
    output_dir: str | os.PathLike[str] = "outputs/polecat_cli",
    models_dir: str | os.PathLike[str] = DEFAULT_MODELS_DIR,
    pop_size: int = 110,
    n_generations: int = 20,
    seed: int = 42,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> AutonomousPipelineResult:
    """Execute the full Polecat warm-start -> optimize -> CAD -> FEA -> Thermal -> DFM loop."""
    mem_path = resolve_memory_db_path(db_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mfg_prof = ManufacturingProfile(manufacturing_profile)

    # Stage 1: Warm-start retrieval & learned engineering rule priors
    warm_matches = query_nearest_designs(
        requirements,
        k=3,
        metric="euclidean",
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )
    soak_eval = thermal_soak_knockdown(
        requirements.burn_time_s,
        DEFAULT_THERMAL_LINER_THICKNESS_M,
        casing_material_id=requirements.casing_material_id.value,
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )
    learned_kt = groove_stress_multiplier(
        2.0e-3,
        0.5e-3,
        db_path=mem_path,
    )

    # Stage 2 & 3a: Optimization + CAD + 3D FEA verification gate
    opt_result: OptimizationCycleResult | None = None
    single_pass_fea: FEASolverResult | None = None
    parent_run_id: str | None = None

    if self_learn:
        opt_result = optimize_engine_architecture(
            requirements,
            output_dir=out_dir / "optimization",
            pop_size=pop_size,
            n_generations=n_generations,
            wall_temperature_K=soak_eval.predicted_wall_temp_K,
            seed=seed,
            db_path=mem_path,
            propellant_db_path=propellant_db_path,
        )
        candidate_state = opt_result.state
        parent_run_id = opt_result.best_verified.record.run_id
    else:
        sol_1d = solve_ballistics_1d(requirements, db_path=propellant_db_path)
        cad_res, _mesh_res, single_pass_fea = verify_structure_fea(
            sol_1d.state,
            output_dir=out_dir / "single_pass_fea",
            wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
            mesh_size_from_curvature=12,
            mesh_size_min_mm=3.0,
            mesh_size_max_mm=15.0,
            db_path=propellant_db_path,
        )
        candidate_state = cad_res.state

    # Stage 3b: Coupled Bartz + CalculiX Transient Heat-Transfer (+5s soak) & Static Gate
    thermal_gate = run_coupled_thermo_structural_fea(
        candidate_state,
        output_dir=out_dir / "thermal_gate",
        post_burn_soak_s=post_burn_soak_s,
        mesh_size_from_curvature=12,
        mesh_size_min_mm=3.0,
        mesh_size_max_mm=14.0,
        db_path=propellant_db_path,
    )

    # Stage 3c: Pre-release CAD DFM & 200-sample +/-0.05 mm Surrogate Monte Carlo Gate
    dfm_gate = validate_dfm(
        thermal_gate.cad,
        profile=mfg_prof,
        surrogate=opt_result.surrogate if opt_result is not None else None,
        wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
        seed=seed + 300,
        memory_db_path=mem_path,
        db_path=propellant_db_path,
    )
    final_state = dfm_gate.state.evolve(thermal=thermal_gate.state.thermal)

    # Persist gated release candidate (with thermal-soak margin & DFM pass/fail) in design_store
    rec = record_design_run(
        final_state,
        fea_result=single_pass_fea,
        thermal_result=thermal_gate,
        dfm_report=dfm_gate,
        parent_run_id=parent_run_id,
        fea_iterations=1,
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )

    drawing_pack: DrawingPackResult | None = None
    if rec.status == DesignRunStatus.CONVERGED:
        drawing_pack = generate_drawing_pack(
            thermal_gate.cad,
            run_id=rec.run_id,
            output_dir=out_dir / "drawing_pack",
            dfm_report=dfm_gate,
            required_safety_factor=requirements.safety_factor,
            thermal_soak_margin=rec.thermal_soak_margin,
            peak_casing_temp_K=thermal_gate.thermal.peak_casing_temp_K,
            peak_nozzle_temp_K=thermal_gate.thermal.peak_nozzle_temp_K,
            calibration_version=rec.calibration_version,
            db_path=propellant_db_path,
        )

    # Stage 4: Surrogate incremental auto-retraining check
    retrain_status = retrain_if_ready(
        models_dir=models_dir,
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )

    # Stage 5: Retroactive audit, empirical rule mining, and Pareto champion promotion
    audit_summary = retroactive_audit(
        "autonomous-self-learn-cycle",
        propellant_id=requirements.propellant_id,
        wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )
    mined_rules = mine_engineering_rules(db_path=mem_path)
    promoted = promote_pareto_archive(
        champions_dir=out_dir / "champions",
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )

    total_impulse = (
        final_state.ballistics.total_impulse_Ns
        if final_state.ballistics is not None
        else requirements.target_total_impulse_Ns
    )
    iclass = classify_impulse_class(total_impulse)

    return AutonomousPipelineResult(
        requirements=requirements,
        state=final_state,
        impulse_class=iclass,
        warm_start_matches=warm_matches,
        optimization=opt_result,
        thermal_coupling=thermal_gate,
        dfm_report=dfm_gate,
        retrain_status=retrain_status,
        audit_summary=audit_summary,
        mined_rules=mined_rules,
        promoted_champions=promoted,
        learned_groove_kt=learned_kt,
        learned_thermal_knockdown=soak_eval.strength_knockdown_factor,
        drawing_pack=drawing_pack,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the ``polecat`` command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="polecat",
        description="Polecat Works autonomous solid rocket motor design & self-learning CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    design_p = subparsers.add_parser(
        "design",
        help="Run the end-to-end motor design, CAD, FEA, thermal, DFM, and learning pipeline.",
    )
    design_p.add_argument(
        "--thrust",
        type=float,
        required=True,
        help="Target average thrust [N].",
    )
    design_p.add_argument(
        "--burn-time",
        type=float,
        required=True,
        help="Target action/burn time [s].",
    )
    design_p.add_argument(
        "--max-od",
        type=float,
        required=True,
        help="Maximum motor outer diameter envelope [m].",
    )
    design_p.add_argument(
        "--propellant",
        type=str,
        default="KNSO",
        choices=[p.value for p in PropellantId],
        help="Solid propellant identifier (default: KNSO).",
    )
    design_p.add_argument(
        "--casing-material",
        type=str,
        default="Al_6061_T6",
        choices=["Al_6061_T6", "SS_304L", "Inconel_625"],
        help="Casing structural material (default: Al_6061_T6).",
    )
    design_p.add_argument(
        "--nozzle-material",
        type=str,
        default="Isomolded_Graphite",
        choices=[m.value for m in MaterialId],
        help="Nozzle material (default: Isomolded_Graphite).",
    )
    design_p.add_argument(
        "--chamber-pressure",
        type=float,
        default=5.0e6,
        help="Design chamber pressure [Pa] (default: 5.0e6).",
    )
    design_p.add_argument(
        "--safety-factor",
        type=float,
        default=1.5,
        help="Structural factor of safety on yield (default: 1.5).",
    )
    design_p.add_argument(
        "--manufacturing-profile",
        type=str,
        default="CNC_LATHE_MILL",
        choices=[p.value for p in ManufacturingProfile],
        help="Manufacturing DFM validation profile (default: CNC_LATHE_MILL).",
    )
    design_p.add_argument(
        "--post-burn-soak",
        type=float,
        default=DEFAULT_POST_BURN_SOAK_S,
        help="Post-burn transient heat-soak window [s] (default: 5.0).",
    )
    design_p.add_argument(
        "--self-learn",
        action="store_true",
        help="Enable multi-objective surrogate optimization and retroactive learning.",
    )
    design_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/polecat_cli"),
        help="Output directory for CAD, FEA, thermal, DFM, and champion artifacts.",
    )
    design_p.add_argument(
        "--memory-db",
        type=Path,
        default=None,
        help="Optional override path for polecat_memory.db.",
    )
    design_p.add_argument(
        "--propellant-db",
        type=Path,
        default=None,
        help="Optional override path for materials_propellants.db.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``polecat`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "design":
        req = DesignRequirements(
            target_avg_thrust_N=float(args.thrust),
            burn_time_s=float(args.burn_time),
            max_outer_diameter_m=float(args.max_od),
            design_chamber_pressure_Pa=float(args.chamber_pressure),
            safety_factor=float(args.safety_factor),
            propellant_id=PropellantId(args.propellant),
            casing_material_id=MaterialId(args.casing_material),
            nozzle_material_id=MaterialId(args.nozzle_material),
        )
        result = run_autonomous_design_pipeline(
            req,
            self_learn=bool(args.self_learn),
            manufacturing_profile=ManufacturingProfile(args.manufacturing_profile),
            post_burn_soak_s=float(args.post_burn_soak),
            output_dir=args.output_dir,
            db_path=args.memory_db,
            propellant_db_path=args.propellant_db,
        )
        pmf = result.state.mass.propellant_mass_fraction if result.state.mass is not None else 0.0
        s_vm = (
            result.state.structural.von_mises_stress_Pa * 1.0e-6
            if result.state.structural is not None
            else 0.0
        )
        dfm_flag = "PASS" if result.dfm_report.passed else "FAIL"
        print(
            f"[Polecat Works] Class {result.impulse_class} motor converged "
            f"(PMF={pmf:.4f}, S_vm={s_vm:.2f} MPa, "
            f"soak_margin={result.thermal_coupling.thermal_soak_margin:.3f}, "
            f"dfm={result.dfm_report.profile.value}:{dfm_flag}, "
            f"audited={result.audit_summary.total_audited}, "
            f"champions_promoted={len(result.promoted_champions)})"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
