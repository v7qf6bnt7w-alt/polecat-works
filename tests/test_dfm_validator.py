"""Validation suite for B-Rep DFM validator, surrogate tolerance MC, and CLI gating."""

from __future__ import annotations

from pathlib import Path

import pytest
from polecat_rt.cad_bridge.dfm_validator import (
    DEFAULT_MC_SAMPLES,
    DEFAULT_TOLERANCE_M,
    run_tolerance_monte_carlo,
    validate_dfm,
)
from polecat_rt.cli import main as polecat_cli_main
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
    StructuralResult,
)
from polecat_rt.database import get_material_props
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    get_design_run,
    list_design_runs,
    record_design_run,
)
from polecat_rt.solvers.ballistics_1d import DEFAULT_CASING_WALL_TEMP_K, solve_ballistics_1d


def _base_req(
    *,
    theta_conv: float = 45.0,
    r_fillet: float = 1.5,
    casing_material_id: MaterialId = MaterialId.AL_6061_T6,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=casing_material_id,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        theta_conv=theta_conv,
        r_fillet=r_fillet,
    )


class TestDFMProfilesAndBRepRules:
    def test_nominal_45deg_design_passes_both_cnc_and_metal_lpbf(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _base_req(theta_conv=45.0, r_fillet=1.5)
        cnc_rep = validate_dfm(
            req,
            profile=ManufacturingProfile.CNC_LATHE_MILL,
            output_dir=tmp_path / "nom_cad",
            db_path=db_path,
        )
        lpbf_rep = validate_dfm(
            cnc_rep.cad,
            profile=ManufacturingProfile.METAL_LPBF,
            db_path=db_path,
        )

        assert cnc_rep.passed
        assert cnc_rep.violations == ()
        assert cnc_rep.matched_oring_cord_m == pytest.approx(1.6e-3)
        assert cnc_rep.monte_carlo.n_samples == DEFAULT_MC_SAMPLES
        assert cnc_rep.monte_carlo.tolerance_m == pytest.approx(DEFAULT_TOLERANCE_M)
        assert cnc_rep.monte_carlo.worst_case_safety_factor >= req.safety_factor

        assert lpbf_rep.passed
        assert lpbf_rep.violations == ()
        assert lpbf_rep.min_observed_overhang_deg == pytest.approx(45.0, abs=0.2)

    def test_shallow_overhang_passes_cnc_but_fails_lpbf_45deg_rule(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        # theta_conv = 58 deg half-angle from Z -> 32 deg overhang from build plate (< 45 deg)
        req_shallow = _base_req(theta_conv=58.0)
        cnc_rep = validate_dfm(
            req_shallow,
            profile=ManufacturingProfile.CNC_LATHE_MILL,
            output_dir=tmp_path / "shallow_cad",
            db_path=db_path,
        )
        lpbf_rep = validate_dfm(
            cnc_rep.cad,
            profile=ManufacturingProfile.METAL_LPBF,
            db_path=db_path,
        )

        assert cnc_rep.passed
        assert not lpbf_rep.passed
        assert lpbf_rep.min_observed_overhang_deg == pytest.approx(32.0, abs=0.3)
        assert any("overhang angle" in v for v in lpbf_rep.violations)

    def test_thin_wall_and_small_tool_fillet_detected_by_cnc_profile(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        # Inconel 625 at 0.95 mm wall is structurally strong enough for LPBF (>= 0.80 mm),
        # but violates CNC_LATHE_MILL minimum wall (1.20 mm); r_fillet=0.20 violates tool fillet.
        req = _base_req(casing_material_id=MaterialId.INCONEL_625, r_fillet=0.20)
        sol = solve_ballistics_1d(req, db_path=db_path)
        assert sol.state.casing is not None
        thin_state = sol.state.evolve(
            casing=CasingGeometry(
                inner_diameter_m=sol.state.casing.inner_diameter_m,
                wall_thickness_m=0.95e-3,
                length_m=sol.state.casing.length_m,
            )
        )

        cnc_rep = validate_dfm(
            thin_state,
            profile=ManufacturingProfile.CNC_LATHE_MILL,
            output_dir=tmp_path / "thin_cnc",
            db_path=db_path,
        )
        assert not cnc_rep.passed
        assert any("Wall thickness violation" in v for v in cnc_rep.violations)
        assert any("Tool fillet violation" in v for v in cnc_rep.violations)


class TestMonteCarloToleranceAndPersistence:
    def test_200_sample_tolerance_perturbation_catches_knife_edge_safety_factor(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _base_req()
        sol = solve_ballistics_1d(req, db_path=db_path)
        mat = get_material_props(
            req.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=db_path
        )
        assert sol.state.casing is not None
        assert sol.state.ballistics is not None

        # Nominal FoS = 1.505 (barely passes >= 1.50 at nominal dimensions), so +/- 0.05 mm
        # throat + wall thickness tolerance stack-up pushes worst-case FoS below 1.50!
        knife_edge_vm = mat.yield_strength_Pa / 1.505
        knife_state = sol.state.evolve(
            structural=StructuralResult(
                governing_pressure_Pa=sol.state.ballistics.max_chamber_pressure_Pa,
                wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
                hoop_stress_Pa=0.85 * knife_edge_vm,
                axial_stress_Pa=0.425 * knife_edge_vm,
                von_mises_stress_Pa=knife_edge_vm,
                allowable_stress_Pa=mat.yield_strength_Pa,
                burst_pressure_Pa=1.5e7,
                margin_of_safety=(mat.yield_strength_Pa / (1.5 * knife_edge_vm)) - 1.0,
            )
        )

        mc = run_tolerance_monte_carlo(
            knife_state,
            n_samples=200,
            tolerance_m=5.0e-5,
            db_path=db_path,
        )
        assert mc.n_samples == 200
        assert mc.sampled_von_mises_Pa.shape == (200,)
        assert mc.nominal_safety_factor == pytest.approx(1.505, rel=1.0e-6)
        assert mc.worst_case_safety_factor < 1.50
        assert not mc.passed

        rep = validate_dfm(
            knife_state,
            profile=ManufacturingProfile.CNC_LATHE_MILL,
            output_dir=tmp_path / "knife_cad",
            db_path=db_path,
        )
        # Note: generate_motor_cad preserves knife_state.structural -> MC gate flags it
        assert not rep.passed
        assert not rep.monte_carlo.passed

        mem_db = tmp_path / "dfm_memory.db"
        rec = record_design_run(
            rep.state,
            dfm_report=rep,
            run_id="dfm-mc-fail-001",
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        fetched = get_design_run("dfm-mc-fail-001", db_path=mem_db)
        assert rec.status is DesignRunStatus.DFM_FAIL
        assert not fetched.dfm_passed
        assert fetched.dfm_profile == "CNC_LATHE_MILL"

    def test_cli_logs_thermal_soak_and_lpbf_dfm_into_design_store(
        self, tmp_path: Path, db_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mem_db = tmp_path / "cli_dfm_mem.db"
        out_dir = tmp_path / "cli_dfm_out"
        rc = polecat_cli_main(
            [
                "design",
                "--thrust",
                "750",
                "--burn-time",
                "2.0",
                "--max-od",
                "0.075",
                "--propellant",
                "KNSO",
                "--manufacturing-profile",
                "METAL_LPBF",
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
        assert "dfm=METAL_LPBF:PASS" in stdout
        assert "soak_margin=" in stdout

        runs = list_design_runs(db_path=mem_db)
        assert len(runs) == 1
        assert runs[0].dfm_passed is True
        assert runs[0].dfm_profile == "METAL_LPBF"
        assert runs[0].thermal_soak_margin > 0.0
