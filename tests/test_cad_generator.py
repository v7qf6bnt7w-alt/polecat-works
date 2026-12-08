"""Validation suite for headless 3D CAD generation and STEP export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import pytest
from polecat_rt.cad_bridge.generator import (
    M10X1_MAJOR_RADIUS_M,
    M10X1_MINOR_RADIUS_M,
    Build123dCADBuilder,
    CADAssemblyResult,
    CADBuilder,
    derive_motor_cad_spec,
    generate_motor_cad,
    validate_step_file,
)
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.database import get_material_props
from polecat_rt.solvers.ballistics_1d import DEFAULT_CASING_WALL_TEMP_K, solve_ballistics_1d

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_PART_NAMES = ("casing", "nozzle", "forward_bulkhead", "aft_ring")


def _sample_requirements(
    *,
    propellant_id: PropellantId = PropellantId.KNSO,
    casing_material_id: MaterialId = MaterialId.AL_6061_T6,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=propellant_id,
        casing_material_id=casing_material_id,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


@pytest.fixture(scope="module")
def exported_cad_assembly(db_path: Path) -> CADAssemblyResult:
    """Build and export the motor assembly into ``<repo>/outputs/cad/``."""
    req = _sample_requirements()
    ballistics_sol = solve_ballistics_1d(req, db_path=db_path)
    out_dir = REPO_ROOT / "outputs" / "cad"
    return generate_motor_cad(ballistics_sol, output_dir=out_dir, db_path=db_path)


class TestCADBuilderArchitecture:
    def test_builder_implements_abstract_interface(self) -> None:
        builder = Build123dCADBuilder()
        assert isinstance(builder, CADBuilder)

    def test_derived_spec_dimensions_and_loads(
        self, exported_cad_assembly: CADAssemblyResult
    ) -> None:
        state = exported_cad_assembly.state
        spec = exported_cad_assembly.spec
        assert state.casing is not None
        assert state.nozzle is not None
        assert state.ballistics is not None

        assert spec.r_inner_m == pytest.approx(0.5 * state.casing.inner_diameter_m, rel=1.0e-12)
        assert spec.r_outer_m == pytest.approx(0.5 * state.casing.outer_diameter_m, rel=1.0e-12)
        assert spec.r_throat_m == pytest.approx(0.5 * state.nozzle.throat_diameter_m, rel=1.0e-12)
        assert spec.r_exit_m == pytest.approx(0.5 * state.nozzle.exit_diameter_m, rel=1.0e-12)

        # De Laval nozzle: 45 deg convergent half-angle & R = 1.5 * r_t throat fillet
        assert spec.nozzle_convergent_half_angle_rad == pytest.approx(
            math.radians(45.0), rel=1.0e-12
        )
        assert spec.throat_fillet_radius_m == pytest.approx(1.5 * spec.r_throat_m, rel=1.0e-12)

        # Forward bulkhead M10x1.0 igniter / pressure-tap port
        assert spec.m10_major_radius_m == pytest.approx(M10X1_MAJOR_RADIUS_M, rel=1.0e-12)
        assert spec.m10_minor_radius_m == pytest.approx(M10X1_MINOR_RADIUS_M, rel=1.0e-12)

        # Aft retaining ring axial ejection load F_axial = P_max * A_casing_inner
        expected_f_axial = state.ballistics.max_chamber_pressure_Pa * math.pi * spec.r_inner_m**2
        assert spec.axial_ejection_force_N == pytest.approx(expected_f_axial, rel=1.0e-12)
        assert exported_cad_assembly.axial_ejection_force_N == pytest.approx(
            expected_f_axial, rel=1.0e-12
        )

        # Casing total length equals sum of grain chamber + forward/aft closure zones
        expected_casing_len = (
            spec.fwd_insert_length_m
            + spec.chamber_length_m
            + spec.nozzle_insert_length_m
            + spec.aft_ring_zone_length_m
        )
        assert spec.casing_length_m == pytest.approx(expected_casing_len, rel=1.0e-12)


class TestSTEPExportsAndWatertightness:
    @pytest.mark.parametrize("part_name", EXPECTED_PART_NAMES)
    def test_individual_part_step_is_watertight_with_zero_self_intersections(
        self, exported_cad_assembly: CADAssemblyResult, part_name: str
    ) -> None:
        part_metrics = exported_cad_assembly.parts[part_name]
        assert part_metrics.step_path.name == f"{part_name}.step"
        assert part_metrics.step_path.is_file()
        assert part_metrics.step_path.stat().st_size > 1_000

        report = validate_step_file(part_metrics.step_path)
        assert report.is_valid_solid
        assert report.solid_count == 1
        assert report.shell_count == 1
        assert report.face_count >= 6
        assert report.is_brep_valid
        assert report.is_watertight_closed
        assert report.has_zero_self_intersections
        assert report.volume_m3 > 0.0
        assert report.volume_m3 == pytest.approx(part_metrics.volume_m3, rel=1.0e-4)

    def test_combined_motor_assembly_step_is_valid_and_interference_free(
        self, exported_cad_assembly: CADAssemblyResult
    ) -> None:
        asm_path = exported_cad_assembly.assembly_step_path
        assert asm_path.name == "motor_assembly.step"
        assert asm_path.is_file()

        report = validate_step_file(asm_path)
        assert report.is_valid_solid
        assert report.solid_count == 4
        assert report.shell_count == 4
        assert report.is_brep_valid
        assert report.is_watertight_closed
        assert report.has_zero_self_intersections

        sum_part_volumes = sum(p.volume_m3 for p in exported_cad_assembly.parts.values())
        assert report.volume_m3 == pytest.approx(sum_part_volumes, rel=1.0e-4)

    @pytest.mark.parametrize("contour", ["rao_parabolic", "conical_15deg"])
    def test_both_rao_parabolic_and_conical_nozzle_contours_export_cleanly(
        self,
        tmp_path: Path,
        db_path: Path,
        contour: Literal["rao_parabolic", "conical_15deg"],
    ) -> None:
        req = _sample_requirements(
            propellant_id=PropellantId.KNDX,
            casing_material_id=MaterialId.INCONEL_625,
        )
        res = generate_motor_cad(
            req,
            output_dir=tmp_path / contour,
            nozzle_contour=contour,
            db_path=db_path,
        )
        for name in EXPECTED_PART_NAMES:
            rep = validate_step_file(res.parts[name].step_path)
            assert rep.is_valid_solid
        asm_rep = validate_step_file(res.assembly_step_path)
        assert asm_rep.is_valid_solid
        assert asm_rep.solid_count == 4


class TestMassAndCenterOfGravity:
    def test_part_masses_match_volume_times_database_density(
        self, exported_cad_assembly: CADAssemblyResult, db_path: Path
    ) -> None:
        for name, pm in exported_cad_assembly.parts.items():
            mat_props = get_material_props(
                pm.material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=db_path
            )
            assert pm.density_kg_m3 == pytest.approx(mat_props.density_kg_m3, rel=1.0e-12)
            assert pm.mass_kg == pytest.approx(pm.volume_m3 * pm.density_kg_m3, rel=1.0e-12)
            assert pm.mass_kg > 0.0
            # Axisymmetric around the Z-axis -> X and Y CoG lie on the centerline
            assert pm.cog_m[0] == pytest.approx(0.0, abs=1.0e-7)
            assert pm.cog_m[1] == pytest.approx(0.0, abs=1.0e-7)
            assert math.isfinite(pm.cog_m[2]), name

    def test_axial_cog_ordering_and_assembly_mass_budget(
        self, exported_cad_assembly: CADAssemblyResult
    ) -> None:
        z_fwd = exported_cad_assembly.forward_bulkhead.cog_m[2]
        z_cas = exported_cad_assembly.casing.cog_m[2]
        z_noz = exported_cad_assembly.nozzle.cog_m[2]
        z_ring = exported_cad_assembly.aft_ring.cog_m[2]

        assert z_fwd < z_cas < z_noz
        assert z_cas < z_ring

        expected_dry_mass = sum(p.mass_kg for p in exported_cad_assembly.parts.values())
        assert exported_cad_assembly.total_dry_mass_kg == pytest.approx(
            expected_dry_mass, rel=1.0e-12
        )

        # Dry assembly CoG sits strictly between forward bulkhead CoG and nozzle CoG
        assert z_fwd < exported_cad_assembly.dry_cog_m[2] < z_noz

        state = exported_cad_assembly.state
        assert state.mass is not None
        assert state.mass.casing_mass_kg == pytest.approx(
            exported_cad_assembly.casing.mass_kg, rel=1.0e-12
        )
        assert state.mass.nozzle_mass_kg == pytest.approx(
            exported_cad_assembly.nozzle.mass_kg, rel=1.0e-12
        )
        assert state.mass.closures_mass_kg == pytest.approx(
            exported_cad_assembly.forward_bulkhead.mass_kg + exported_cad_assembly.aft_ring.mass_kg,
            rel=1.0e-12,
        )
        assert 0.25 < state.mass.propellant_mass_fraction < 0.85
        assert state.is_feasible

    def test_rejects_unsolved_engine_state_in_derive_spec(self) -> None:
        from polecat_rt.config import EngineState

        unsolved = EngineState(requirements=_sample_requirements())
        with pytest.raises(ValueError, match="solve_ballistics_1d"):
            derive_motor_cad_spec(unsolved)

    def test_dynamic_theta_conv_and_r_fillet_update_cad_spec_and_step(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = DesignRequirements(
            target_avg_thrust_N=800.0,
            burn_time_s=2.0,
            max_outer_diameter_m=0.075,
            design_chamber_pressure_Pa=5.0e6,
            safety_factor=1.5,
            propellant_id=PropellantId.KNSO,
            casing_material_id=MaterialId.AL_6061_T6,
            nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
            theta_conv=34.0,
            r_fillet=1.9,
        )
        sol = solve_ballistics_1d(req, db_path=db_path)
        assert sol.state.theta_conv == pytest.approx(34.0)
        assert sol.state.r_fillet == pytest.approx(1.9)

        cad_res = generate_motor_cad(
            sol.state, output_dir=tmp_path / "custom_nozzle", db_path=db_path
        )
        assert cad_res.spec.nozzle_convergent_half_angle_rad == pytest.approx(math.radians(34.0))
        assert cad_res.spec.throat_fillet_radius_m == pytest.approx(1.9 * cad_res.spec.r_throat_m)
        noz_report = validate_step_file(cad_res.nozzle.step_path)
        assert noz_report.is_valid_solid

        # Evolving theta_conv and r_fillet directly on EngineState also updates MotorCADSpec
        evolved = sol.state.evolve(theta_conv=52.0, r_fillet=1.15)
        evolved_spec = derive_motor_cad_spec(evolved, db_path=db_path)
        assert evolved_spec.nozzle_convergent_half_angle_rad == pytest.approx(math.radians(52.0))
        assert evolved_spec.throat_fillet_radius_m == pytest.approx(1.15 * evolved_spec.r_throat_m)
