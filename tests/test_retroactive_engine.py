"""Validation suite for retroactive learning, empirical rule mining, champions, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from polecat_rt.cad_bridge.generator import validate_step_file
from polecat_rt.cli import main as polecat_cli_main
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    MassBudget,
    MaterialId,
    PropellantId,
    StructuralResult,
)
from polecat_rt.database import build_database
from polecat_rt.external_solvers.static_fire_tuner import (
    calibrate_from_static_fire,
    generate_synthetic_static_fire_csv,
)
from polecat_rt.learning.retroactive_engine import (
    classify_impulse_class,
    get_pareto_champions,
    groove_stress_multiplier,
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
    thermal_soak_knockdown,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    get_design_run,
    record_design_run,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


def _make_req(
    *,
    thrust_N: float = 800.0,
    burn_time_s: float = 2.0,
    max_od_m: float = 0.085,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=thrust_N,
        burn_time_s=burn_time_s,
        max_outer_diameter_m=max_od_m,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


class TestRetroactiveAuditAndRuleMining:
    def test_retroactive_audit_invalidates_marginal_designs_on_new_calibration(
        self, tmp_path: Path
    ) -> None:
        prop_db = build_database(tmp_path / "materials_propellants.db")
        mem_db = tmp_path / "polecat_memory.db"

        req = _make_req()
        sol = solve_ballistics_1d(req, db_path=prop_db)
        base_state = sol.state
        assert base_state.casing is not None
        assert base_state.structural is not None

        allowable_Pa = base_state.structural.allowable_stress_Pa / req.safety_factor
        r_in = 0.5 * base_state.casing.inner_diameter_m
        p_max = base_state.structural.governing_pressure_Pa

        # 1. Record a robust converged design (S_vm = 0.72 * allowable)
        t_robust = 2.4e-3
        barlow_robust = (p_max * r_in) / t_robust
        robust_state = base_state.evolve(
            casing=CasingGeometry(
                inner_diameter_m=2.0 * r_in,
                wall_thickness_m=t_robust,
                length_m=base_state.casing.length_m,
            ),
            structural=StructuralResult(
                governing_pressure_Pa=p_max,
                wall_temperature_K=base_state.structural.wall_temperature_K,
                hoop_stress_Pa=barlow_robust,
                axial_stress_Pa=0.5 * barlow_robust,
                von_mises_stress_Pa=0.72 * allowable_Pa,
                allowable_stress_Pa=base_state.structural.allowable_stress_Pa,
                burst_pressure_Pa=base_state.structural.burst_pressure_Pa,
                margin_of_safety=(allowable_Pa / (0.72 * allowable_Pa)) - 1.0,
            ),
            mass=MassBudget(
                propellant_mass_kg=0.95,
                casing_mass_kg=0.48,
                nozzle_mass_kg=0.20,
                closures_mass_kg=0.28,
            ),
        )
        record_design_run(
            robust_state,
            status=DesignRunStatus.CONVERGED,
            run_id="run-robust",
            db_path=mem_db,
            propellant_db_path=prop_db,
        )

        # 2. Record a marginal converged design (S_vm = 0.985 * allowable, MS = +1.5%)
        t_marginal = 1.35e-3
        barlow_marginal = (p_max * r_in) / t_marginal
        marginal_state = base_state.evolve(
            casing=CasingGeometry(
                inner_diameter_m=2.0 * r_in,
                wall_thickness_m=t_marginal,
                length_m=base_state.casing.length_m,
            ),
            structural=StructuralResult(
                governing_pressure_Pa=p_max,
                wall_temperature_K=base_state.structural.wall_temperature_K,
                hoop_stress_Pa=barlow_marginal,
                axial_stress_Pa=0.5 * barlow_marginal,
                von_mises_stress_Pa=0.985 * allowable_Pa,
                allowable_stress_Pa=base_state.structural.allowable_stress_Pa,
                burst_pressure_Pa=base_state.structural.burst_pressure_Pa,
                margin_of_safety=(allowable_Pa / (0.985 * allowable_Pa)) - 1.0,
            ),
            mass=MassBudget(
                propellant_mass_kg=0.95,
                casing_mass_kg=0.35,
                nozzle_mass_kg=0.20,
                closures_mass_kg=0.25,
            ),
        )
        record_design_run(
            marginal_state,
            status=DesignRunStatus.CONVERGED,
            run_id="run-marginal",
            db_path=mem_db,
            propellant_db_path=prop_db,
        )

        # 3. Commit a new static-fire calibration with +8% faster burn rate (higher Pc)
        csv_path = generate_synthetic_static_fire_csv(
            sol,
            tmp_path / "hot_static_fire.csv",
            true_a_scale=1.08,
            true_n_offset=0.01,
            true_eta_c_star=0.96,
            db_path=prop_db,
        )
        cal = calibrate_from_static_fire(
            csv_path,
            sol,
            calibration_version="KNSO-cal-hot-v2",
            db_path=prop_db,
        )

        # 4. Run retroactive_audit with the new calibration
        summary = retroactive_audit(
            cal,
            db_path=mem_db,
            propellant_db_path=prop_db,
        )
        assert summary.total_audited == 2
        assert summary.invalidated_count == 1
        assert "run-marginal" in summary.invalidated_run_ids
        assert "run-robust" not in summary.invalidated_run_ids

        marginal_after = get_design_run("run-marginal", db_path=mem_db)
        robust_after = get_design_run("run-robust", db_path=mem_db)
        assert marginal_after.status is DesignRunStatus.RETROACTIVELY_INVALIDATED
        assert robust_after.status is DesignRunStatus.CONVERGED

        entry_map = {e.run_id: e for e in summary.entries}
        m_entry = entry_map["run-marginal"]
        assert m_entry.delta_max_Pc_Pa > 0.0
        assert m_entry.delta_S_vm_Pa > 0.0
        assert m_entry.new_safety_margin < 0.0

    def test_mine_engineering_rules_groove_and_thermal_priors(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        mem_db = tmp_path / "rules_memory.db"
        req = _make_req()
        sol = solve_ballistics_1d(req, db_path=db_path)

        for idx, t_mm in enumerate((1.5, 2.0, 2.5, 3.0)):
            assert sol.state.casing is not None
            st = sol.state.evolve(
                casing=sol.state.casing.model_copy(update={"wall_thickness_m": t_mm * 1e-3})
            )
            record_design_run(
                st,
                status=DesignRunStatus.CONVERGED,
                run_id=f"rule-run-{idx}",
                stress_concentration_ratio=1.18 + 0.45 * (0.6 / t_mm),
                db_path=mem_db,
                propellant_db_path=db_path,
            )

        snap = mine_engineering_rules(db_path=mem_db)
        assert snap.groove_sample_count == 4
        assert snap.thermal_sample_count == 4

        # Deeper groove -> higher groove stress multiplier K_t
        kt_shallow = groove_stress_multiplier(2.5e-3, 0.3e-3, db_path=mem_db)
        kt_deep = groove_stress_multiplier(2.5e-3, 0.9e-3, db_path=mem_db)
        assert kt_deep > kt_shallow > 1.0

        # Longer burn time or thinner liner -> higher wall temp & stronger yield knockdown
        soak_short = thermal_soak_knockdown(1.5, 2.0e-3, db_path=mem_db, propellant_db_path=db_path)
        soak_long = thermal_soak_knockdown(4.5, 1.2e-3, db_path=mem_db, propellant_db_path=db_path)
        assert soak_long.delta_temp_K > soak_short.delta_temp_K > 0.0
        assert soak_long.strength_knockdown_factor < soak_short.strength_knockdown_factor <= 1.0


class TestParetoChampionsAndCLI:
    def test_impulse_class_segmentation_and_champion_promotion(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        assert classify_impulse_class(220.0) == "H"
        assert classify_impulse_class(500.0) == "I"
        assert classify_impulse_class(900.0) == "J"
        assert classify_impulse_class(1800.0) == "K"
        assert classify_impulse_class(4200.0) == "L"
        assert classify_impulse_class(7500.0) == "M"

        mem_db = tmp_path / "champ_memory.db"
        champs_dir = tmp_path / "champions"

        req = _make_req(thrust_N=800.0, burn_time_s=2.0)  # 1600 N*s -> Class K
        sol = solve_ballistics_1d(req, db_path=db_path)

        # Record initial K-class design with PMF = 0.50
        st_v1 = sol.state.evolve(
            mass=MassBudget(
                propellant_mass_kg=1.00,
                casing_mass_kg=0.55,
                nozzle_mass_kg=0.20,
                closures_mass_kg=0.25,
            )
        )
        record_design_run(
            st_v1,
            status=DesignRunStatus.CONVERGED,
            run_id="k-champ-v1",
            db_path=mem_db,
            propellant_db_path=db_path,
        )

        promoted_1 = promote_pareto_archive(
            champions_dir=champs_dir, db_path=mem_db, propellant_db_path=db_path
        )
        assert len(promoted_1) == 1
        assert promoted_1[0].impulse_class == "K"
        assert promoted_1[0].run_id == "k-champ-v1"
        assert promoted_1[0].step_path.is_file()
        assert validate_step_file(promoted_1[0].step_path).is_valid_solid
        assert promoted_1[0].report_path.is_file()

        # Record improved K-class design with higher PMF = 0.57 -> must replace k-champ-v1
        st_v2 = sol.state.evolve(
            mass=MassBudget(
                propellant_mass_kg=1.00,
                casing_mass_kg=0.40,
                nozzle_mass_kg=0.15,
                closures_mass_kg=0.20,
            )
        )
        record_design_run(
            st_v2,
            status=DesignRunStatus.CONVERGED,
            run_id="k-champ-v2",
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        promoted_2 = promote_pareto_archive(
            champions_dir=champs_dir, db_path=mem_db, propellant_db_path=db_path
        )
        assert len(promoted_2) == 1
        assert promoted_2[0].run_id == "k-champ-v2"
        standing = get_pareto_champions(db_path=mem_db)
        assert standing["K"].run_id == "k-champ-v2"
        assert standing["K"].propellant_mass_fraction > 0.56

    def test_cli_autonomous_self_learn_command(
        self, tmp_path: Path, db_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mem_db = tmp_path / "cli_memory.db"
        out_dir = tmp_path / "cli_out"
        rc = polecat_cli_main(
            [
                "design",
                "--thrust",
                "1200",
                "--burn-time",
                "3.5",
                "--max-od",
                "0.100",
                "--propellant",
                "KNSO",
                "--self-learn",
                "--output-dir",
                str(out_dir),
                "--memory-db",
                str(mem_db),
                "--propellant-db",
                str(db_path),
            ]
        )
        assert rc == 0
        stdout = capsys.readouterr().out
        assert "Class L motor converged" in stdout
        champions = get_pareto_champions(db_path=mem_db)
        assert "L" in champions
        assert champions["L"].step_path.is_file()
        assert champions["L"].report_path.is_file()
