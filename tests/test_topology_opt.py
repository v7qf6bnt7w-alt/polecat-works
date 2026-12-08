"""Validation suite for CalculiX BESO topology optimization and STL/STEP export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from polecat_rt.cad_bridge.generator import (
    M10X1_MINOR_RADIUS_M,
    derive_motor_cad_spec,
    derive_topology_design_space,
    validate_step_file,
)
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.external_solvers.topology_opt import (
    DEFAULT_TARGET_VOLUME_FRACTION,
    BESOTopologySolution,
    run_topology_optimization,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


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


@pytest.fixture(scope="module")
def beso_solution(tmp_path_factory: pytest.TempPathFactory, db_path: Path) -> BESOTopologySolution:
    out_dir = tmp_path_factory.mktemp("beso_topo")
    return run_topology_optimization(
        _sample_requirements(),
        output_dir=out_dir,
        db_path=db_path,
    )


class TestParametricDesignAndKeepOutSpaces:
    def test_keep_out_and_design_zone_classification(self, db_path: Path) -> None:
        sol = solve_ballistics_1d(_sample_requirements(), db_path=db_path)
        spec = derive_motor_cad_spec(sol.state, db_path=db_path)
        ds = derive_topology_design_space(spec, bolt_count=6)

        z_mid = 0.5 * (ds.flange_z_min_m + ds.bulkhead_seal_keep_out_z_m)

        # 1. Central M10x1.0 bore is void; surrounding boss collar is non_design keep-out
        assert ds.classify_bulkhead_point(0.5 * M10X1_MINOR_RADIUS_M, 0.0, z_mid) == "void"
        r_boss_collar = 0.5 * (M10X1_MINOR_RADIUS_M + ds.boss_keep_out_radius_m)
        assert ds.classify_bulkhead_point(r_boss_collar, 0.0, z_mid) == "non_design"
        assert ds.is_in_keep_out_zone(r_boss_collar, 0.0, z_mid)

        # 2. Bolt centers are void; bolt pads are non_design keep-out
        for bx, by in ds.bolt_pattern.bolt_centers_xy_m():
            assert ds.classify_bulkhead_point(bx, by, z_mid) == "void"
            pad_r = 0.5 * (ds.bolt_pattern.bolt_hole_radius_m + ds.bolt_pattern.keep_out_radius_m)
            assert ds.classify_bulkhead_point(bx + pad_r, by, z_mid) == "non_design"

        # 3. Pressure seal face backing plate (z >= bulkhead_seal_keep_out_z_m) is non_design
        r_web = ds.bolt_pattern.pitch_circle_radius_m
        theta_bisector = math.pi / ds.bolt_pattern.bolt_count
        wx = r_web * math.cos(theta_bisector)
        wy = r_web * math.sin(theta_bisector)
        z_seal = 0.5 * (ds.bulkhead_seal_keep_out_z_m + ds.flange_z_max_m)
        assert ds.classify_bulkhead_point(wx, wy, z_seal) == "non_design"

        # 4. Inter-bolt flange web forward of seal backing plate is optimizable design space
        assert ds.classify_bulkhead_point(wx, wy, z_mid) == "design"
        assert ds.is_in_design_space(wx, wy, z_mid)

        # 5. Nozzle inner shell is non_design keep-out; outer rib envelope is design space
        z_noz = 0.5 * (ds.nozzle_rib_z_min_m + ds.nozzle_rib_z_max_m)
        r_noz_shell = ds.nozzle_inner_shell_radius_m + 0.5 * ds.nozzle_shell_keep_out_thickness_m
        r_noz_rib = 0.5 * (
            ds.nozzle_inner_shell_radius_m
            + ds.nozzle_shell_keep_out_thickness_m
            + ds.nozzle_outer_envelope_radius_m
        )
        assert ds.classify_nozzle_rib_point(r_noz_shell, 0.0, z_noz) == "non_design"
        assert ds.classify_nozzle_rib_point(r_noz_rib, 0.0, z_noz) == "design"


class TestCalculiXBESOLoop:
    def test_converges_to_target_volume_fraction_055(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        assert beso_solution.achieved_volume_fraction == pytest.approx(
            DEFAULT_TARGET_VOLUME_FRACTION, abs=0.035
        )
        # Design space mass reduced by ~45%
        mass_ratio = beso_solution.optimized_design_mass_kg / beso_solution.initial_design_mass_kg
        assert mass_ratio == pytest.approx(DEFAULT_TARGET_VOLUME_FRACTION, abs=0.035)
        assert beso_solution.optimized_component_mass_kg < beso_solution.initial_component_mass_kg

    def test_non_design_keep_out_elements_never_removed(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        keep_out_densities = beso_solution.element_densities[~beso_solution.is_design_element]
        assert keep_out_densities.size > 100
        assert np.all(keep_out_densities == 1.0)

    def test_enforces_exact_cyclic_and_mirror_symmetry(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        # Every symmetry orbit must have uniform density across all cyclic sectors
        for oid in np.unique(beso_solution.orbit_ids):
            mask = beso_solution.orbit_ids == oid
            orbit_vals = beso_solution.element_densities[mask]
            assert np.all(orbit_vals == orbit_vals[0])

    def test_bidirectional_element_removal_and_addition_and_compliance_audit(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        assert len(beso_solution.history) >= 4
        total_removed = sum(m.removed_elements for m in beso_solution.history)
        assert total_removed > 100
        assert beso_solution.filter_radius_m > 0.0
        assert beso_solution.initial_compliance_J > 0.0
        assert beso_solution.peak_compliance_J >= beso_solution.initial_compliance_J
        assert beso_solution.final_compliance_J > 0.0
        # Stiffness preserved: compliance rise stays modest despite 45% design mass reduction
        assert beso_solution.final_compliance_J < 1.25 * beso_solution.initial_compliance_J


class TestSmoothedSTLANDSTEPExportAndEngineState:
    def test_exports_valid_smoothed_stl_and_watertight_step(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        assert beso_solution.stl_path.is_file()
        stl_text = beso_solution.stl_path.read_text(encoding="utf-8")
        assert stl_text.startswith("solid cem_topology_optimized")
        assert "facet normal" in stl_text
        assert stl_text.strip().endswith("endsolid cem_topology_optimized")

        assert beso_solution.step_path.is_file()
        report = validate_step_file(beso_solution.step_path)
        assert report.is_valid_solid
        assert report.solid_count == 1
        assert report.is_brep_valid
        assert report.is_watertight_closed
        assert report.has_zero_self_intersections
        assert report.volume_m3 > 0.0

    def test_records_mass_and_compliance_in_engine_state(
        self, beso_solution: BESOTopologySolution
    ) -> None:
        state = beso_solution.state
        assert state.topology is not None
        topo = state.topology
        assert topo.target_volume_fraction == pytest.approx(DEFAULT_TARGET_VOLUME_FRACTION)
        assert topo.achieved_volume_fraction == pytest.approx(
            beso_solution.achieved_volume_fraction
        )
        assert topo.initial_design_mass_kg == pytest.approx(beso_solution.initial_design_mass_kg)
        assert topo.optimized_design_mass_kg == pytest.approx(
            beso_solution.optimized_design_mass_kg
        )
        assert topo.initial_compliance_J == pytest.approx(beso_solution.initial_compliance_J)
        assert topo.peak_compliance_J == pytest.approx(beso_solution.peak_compliance_J)
        assert topo.final_compliance_J == pytest.approx(beso_solution.final_compliance_J)
        assert topo.design_mass_reduction_fraction == pytest.approx(0.45, abs=0.035)
        assert state.is_feasible
