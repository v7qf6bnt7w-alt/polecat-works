"""Validation suite for headless Gmsh + CalculiX FEA verification and auto-redesign."""

from __future__ import annotations

from pathlib import Path

import pytest
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    EngineState,
    MaterialId,
    PropellantId,
)
from polecat_rt.database import build_database, get_material_props
from polecat_rt.external_solvers.structural_check import (
    PHYSICAL_SURFACE_GROUPS,
    WALL_THICKNESS_INCREMENT_M,
    get_fea_optimization_logs,
    optimize_wall_thickness,
    parse_frd_von_mises_and_radial_deflection,
    verify_structure_fea,
)
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    solve_ballistics_1d,
)


def _sample_requirements() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


@pytest.fixture
def fea_db_path(tmp_path: Path) -> Path:
    """Isolated writable SQLite database for FEA iteration logging tests."""
    return build_database(tmp_path / "materials_propellants.db")


class TestHeadlessGmshAndCalculiX:
    def test_meshing_boundary_conditions_and_ccx_execution(
        self, tmp_path: Path, fea_db_path: Path
    ) -> None:
        req = _sample_requirements()
        sol = solve_ballistics_1d(req, db_path=fea_db_path)
        mat = get_material_props(
            req.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=fea_db_path
        )

        cad, mesh, fea = verify_structure_fea(
            sol.state,
            output_dir=tmp_path / "single_fea",
            wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
            db_path=fea_db_path,
        )

        # 1. Verify Gmsh tagged all 3 physical surface groups and generated C3D10 elements
        assert mesh.inp_path.is_file()
        assert mesh.node_count > 1_000
        assert mesh.c3d10_element_count > 1_000
        for group_name in PHYSICAL_SURFACE_GROUPS:
            assert group_name in mesh.physical_surface_tags
            assert len(mesh.physical_surface_tags[group_name]) >= 1
        assert mesh.inner_pressure_face_count > 100
        assert mesh.aft_retainer_face_count > 10
        assert mesh.forward_mount_node_count > 50

        # 2. Verify CalculiX .inp deck contains C3D10, boundary conditions, pressure load, and E/nu
        inp_text = mesh.inp_path.read_text(encoding="utf-8")
        assert "*ELEMENT, TYPE=C3D10, ELSET=EALL" in inp_text
        assert "*NSET, NSET=inner_pressure_wall" in inp_text
        assert "*NSET, NSET=aft_retainer_face" in inp_text
        assert "*NSET, NSET=forward_thrust_mount" in inp_text
        assert "forward_thrust_mount, 1, 3, 0.0" in inp_text
        assert f"{mat.youngs_modulus_Pa:.9e}, {mat.poisson_ratio:.6f}" in inp_text
        assert cad.state.ballistics is not None
        assert f"{cad.state.ballistics.max_chamber_pressure_Pa:.9e}" in inp_text

        # 3. Verify CalculiX .dat and .frd outputs exist and report physically sound SI values
        assert fea.dat_path.is_file()
        assert fea.frd_path.is_file()
        assert 2.0e7 <= fea.S_vm_max_Pa <= 2.0e8
        assert 1.0e-6 <= fea.max_radial_deflection_m <= 1.0e-3
        assert fea.converged
        assert fea.S_vm_max_Pa <= fea.allowable_stress_Pa

        # Cross-check .frd nodal parser against .dat parser
        frd_vm, frd_dr, frd_u = parse_frd_von_mises_and_radial_deflection(
            fea.frd_path, mesh.node_coords_m
        )
        assert frd_vm > 1.0e7
        assert frd_dr == pytest.approx(fea.max_radial_deflection_m, rel=1.0e-3)
        assert frd_u == pytest.approx(fea.max_displacement_m, rel=1.0e-3)


class TestClosedLoopWallThicknessAutoRedesign:
    def test_auto_redesign_increments_by_025mm_until_convergence_and_logs_to_sqlite(
        self, tmp_path: Path, fea_db_path: Path
    ) -> None:
        req = _sample_requirements()
        sol = solve_ballistics_1d(req, db_path=fea_db_path)
        assert sol.state.casing is not None

        # Start from an intentionally under-sized 0.95 mm wall so iteration 0 fails
        # (S_vm_max ~ 212 MPa > allowable ~ 177.5 MPa) and triggers +0.25 mm redesign
        initial_wall_m = 0.95e-3
        thin_casing = CasingGeometry(
            inner_diameter_m=sol.state.casing.inner_diameter_m,
            wall_thickness_m=initial_wall_m,
            length_m=sol.state.casing.length_m,
        )
        under_sized_state: EngineState = sol.state.evolve(casing=thin_casing)

        opt = optimize_wall_thickness(
            under_sized_state,
            output_dir=tmp_path / "opt_loop",
            run_id="test_redesign_run",
            db_path=fea_db_path,
        )

        # Must take at least 2 iterations (iter 0 fails at 0.95 mm, iter 1 passes at 1.20 mm)
        assert opt.converged
        assert len(opt.history) >= 2
        assert not opt.history[0].converged
        assert opt.history[0].S_vm_max_Pa > opt.history[0].allowable_stress_Pa
        assert opt.history[-1].converged
        assert opt.history[-1].S_vm_max_Pa <= opt.history[-1].allowable_stress_Pa

        # Verify exact +0.25 mm (2.5e-4 m) wall thickness increments and monotonic stress reduction
        for prev_rec, next_rec in zip(opt.history, opt.history[1:], strict=False):
            assert next_rec.wall_thickness_m == pytest.approx(
                prev_rec.wall_thickness_m + WALL_THICKNESS_INCREMENT_M, rel=1.0e-12
            )
            assert next_rec.S_vm_max_Pa < prev_rec.S_vm_max_Pa
            assert next_rec.max_radial_deflection_m < prev_rec.max_radial_deflection_m
            assert next_rec.inp_path.is_file()

        # Verify SQLite3 persistence matches in-memory history
        db_logs = get_fea_optimization_logs("test_redesign_run", db_path=fea_db_path)
        assert len(db_logs) == len(opt.history)
        for mem_rec, db_rec in zip(opt.history, db_logs, strict=True):
            assert db_rec.iteration == mem_rec.iteration
            assert db_rec.wall_thickness_m == pytest.approx(mem_rec.wall_thickness_m, rel=1.0e-12)
            assert db_rec.S_vm_max_Pa == pytest.approx(mem_rec.S_vm_max_Pa, rel=1.0e-12)
            assert db_rec.max_radial_deflection_m == pytest.approx(
                mem_rec.max_radial_deflection_m, rel=1.0e-12
            )
            assert db_rec.converged == mem_rec.converged

        assert opt.state.structural is not None
        assert opt.state.structural.margin_of_safety >= 0.0
        assert opt.state.is_feasible


class TestStructuredFEAFailureDiagnostics:
    def test_exceeding_allowable_stress_returns_structured_diagnostics_and_ingests_cleanly(
        self, tmp_path: Path, fea_db_path: Path
    ) -> None:
        from polecat_rt.memory.design_store import (
            DesignRunStatus,
            get_failure_diagnostic,
            record_design_run,
        )

        req = _sample_requirements()
        sol = solve_ballistics_1d(req, db_path=fea_db_path)
        assert sol.state.casing is not None

        # 0.85 mm thin wall fails yield/FoS under 5+ MPa internal pressure
        thin_state: EngineState = sol.state.evolve(
            casing=CasingGeometry(
                inner_diameter_m=sol.state.casing.inner_diameter_m,
                wall_thickness_m=0.85e-3,
                length_m=sol.state.casing.length_m,
            )
        )

        # 1. Single-pass verify_structure_fea returns status="FEA_STRESS_FAIL" without raising
        cad, _mesh, fea = verify_structure_fea(
            thin_state,
            output_dir=tmp_path / "fail_single",
            db_path=fea_db_path,
        )
        assert not fea.converged
        assert fea.status == "FEA_STRESS_FAIL"
        assert fea.S_vm_max_Pa > fea.allowable_stress_Pa
        assert len(fea.peak_stress_coords_m) == 3
        assert any(c != 0.0 for c in fea.peak_stress_coords_m)
        assert fea.nominal_stress_Pa > 0.0
        assert fea.stress_concentration_ratio == pytest.approx(
            fea.S_vm_max_Pa / fea.nominal_stress_Pa, rel=1.0e-9
        )
        assert fea.stress_concentration_ratio > 1.0

        # 2. optimize_wall_thickness(max_iterations=1) also returns structured FEA_STRESS_FAIL
        opt_fail = optimize_wall_thickness(
            thin_state,
            output_dir=tmp_path / "fail_opt",
            max_iterations=1,
            run_id="single_iter_fail",
            db_path=fea_db_path,
        )
        assert not opt_fail.converged
        assert opt_fail.status == "FEA_STRESS_FAIL"
        assert opt_fail.peak_stress_coords_m == pytest.approx(fea.peak_stress_coords_m)
        assert opt_fail.stress_concentration_ratio == pytest.approx(fea.stress_concentration_ratio)

        # 3. Automatic ingestion into design_store.failure_diagnostics
        mem_db = tmp_path / "polecat_memory.db"
        rec = record_design_run(
            cad.state,
            fea_result=fea,
            run_id="fea-auto-ingest-001",
            db_path=mem_db,
            propellant_db_path=fea_db_path,
        )
        assert rec.status is DesignRunStatus.FEA_STRESS_FAIL
        diag = get_failure_diagnostic("fea-auto-ingest-001", db_path=mem_db)
        assert diag is not None
        assert diag.failure_mode is DesignRunStatus.FEA_STRESS_FAIL
        assert diag.failure_node_coords == pytest.approx(fea.peak_stress_coords_m)
        assert diag.stress_concentration_ratio == pytest.approx(fea.stress_concentration_ratio)
        assert diag.observed_value_SI == pytest.approx(fea.S_vm_max_Pa)
        assert diag.allowable_limit_SI == pytest.approx(fea.allowable_stress_Pa)
