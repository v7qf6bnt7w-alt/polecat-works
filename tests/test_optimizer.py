"""Validation suite for the multi-objective architecture optimizer and truth verification gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.learning.optimizer import (
    OptimizationCycleResult,
    optimize_engine_architecture,
)
from polecat_rt.memory.design_store import list_design_runs


def _mission_requirements() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.085,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


@pytest.fixture(scope="module")
def two_cycle_optimization(
    tmp_path_factory: pytest.TempPathFactory, db_path: Path
) -> tuple[OptimizationCycleResult, OptimizationCycleResult, Path]:
    """Run two consecutive optimization cycles on identical mission requirements."""
    work_dir = tmp_path_factory.mktemp("polecat_optimizer")
    mem_db = work_dir / "polecat_memory.db"
    req = _mission_requirements()

    run1 = optimize_engine_architecture(
        req,
        output_dir=work_dir / "run_1",
        pop_size=110,
        n_generations=20,
        seed=42,
        db_path=mem_db,
        propellant_db_path=db_path,
    )
    run2 = optimize_engine_architecture(
        req,
        output_dir=work_dir / "run_2",
        pop_size=110,
        n_generations=20,
        surrogate=run1.surrogate,
        seed=43,
        db_path=mem_db,
        propellant_db_path=db_path,
    )
    return run1, run2, mem_db


class TestMultiObjectiveFormulationAndTruthGate:
    def test_evaluates_2000_plus_candidates_and_verifies_3_pareto_plus_1_explorer(
        self,
        two_cycle_optimization: tuple[OptimizationCycleResult, OptimizationCycleResult, Path],
    ) -> None:
        run1, run2, mem_db = two_cycle_optimization

        for run in (run1, run2):
            assert run.total_candidates_evaluated >= 2_000
            assert len(run.pareto_finalists) == 3
            assert run.exploration_finalist.candidate.role == "exploration"
            assert all(f.candidate.role == "pareto" for f in run.pareto_finalists)

            # Verify all 3 constraints on the selected winner
            winner = run.best_verified
            req = winner.state.requirements
            assert winner.fea_passed
            assert (
                winner.candidate.robust_stress_upper_bound_Pa
                <= winner.candidate.allowable_stress_Pa * (1.0 + 1.0e-6)
            )
            assert winner.S_vm_actual_Pa <= winner.candidate.allowable_stress_Pa
            assert winner.candidate.max_Pc_Pa <= req.design_chamber_pressure_Pa
            assert winner.candidate.outer_diameter_m <= req.max_outer_diameter_m
            assert winner.state.is_feasible

        # Verify all 8 truth-gate CAD+FEA evaluations (4 from Run 1 + 4 from Run 2) are in SQLite
        all_recorded = list_design_runs(db_path=mem_db)
        assert len(all_recorded) >= 18  # 10 cold-start bootstrap + 4 Run 1 + 4 Run 2

    def test_run_2_produces_lighter_higher_mass_fraction_motor_than_run_1(
        self,
        two_cycle_optimization: tuple[OptimizationCycleResult, OptimizationCycleResult, Path],
    ) -> None:
        run1, run2, _mem_db = two_cycle_optimization

        # Run 1 starts cold; Run 2 warm-starts from Run 1's verified truth runs in design_store
        assert not run1.warm_started
        assert run2.warm_started
        assert run2.warm_start_priors is not None
        assert run2.learned_K_stress < run1.learned_K_stress

        # Under identical thrust & total impulse requirements, Run 2 produces:
        # 1. A thinner FEA-verified safe casing wall
        assert run2.best_verified.candidate.t_wall_m < run1.best_verified.candidate.t_wall_m
        # 2. A strictly lighter dry structural hardware mass
        assert run2.dry_mass_kg < run1.dry_mass_kg
        # 3. A strictly lighter total motor wet mass
        assert run2.total_mass_kg < run1.total_mass_kg
        # 4. A strictly higher propellant mass fraction m_prop / (m_prop + m_dry)
        assert run2.propellant_mass_fraction > run1.propellant_mass_fraction
        assert run1.best_verified.candidate.total_impulse_Ns == pytest.approx(
            run2.best_verified.candidate.total_impulse_Ns, rel=1.0e-9
        )
