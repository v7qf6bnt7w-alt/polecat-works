"""Validation suite for Polecat Works design lineage store and warm-start retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    EngineState,
    MaterialId,
    PropellantId,
    StructuralResult,
)
from polecat_rt.memory.design_store import (
    FEATURE_NAMES,
    DesignRunStatus,
    compute_warm_start_priors,
    featurize_design,
    featurize_requirements,
    get_design_lineage,
    get_design_run,
    get_failure_diagnostic,
    list_design_runs,
    query_nearest_designs,
    record_design_run,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


def _make_req(
    *,
    thrust_N: float = 800.0,
    burn_time_s: float = 2.0,
    max_od_m: float = 0.075,
    pc_Pa: float = 5.0e6,
    propellant_id: PropellantId = PropellantId.KNSO,
    casing_material_id: MaterialId = MaterialId.AL_6061_T6,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=thrust_N,
        burn_time_s=burn_time_s,
        max_outer_diameter_m=max_od_m,
        design_chamber_pressure_Pa=pc_Pa,
        safety_factor=1.5,
        propellant_id=propellant_id,
        casing_material_id=casing_material_id,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


@pytest.fixture
def memory_db_path(tmp_path: Path) -> Path:
    return tmp_path / "polecat_memory.db"


class TestFeatureVectorExtraction:
    def test_featurize_design_returns_fixed_length_finite_vector(self, db_path: Path) -> None:
        req = _make_req()
        sol = solve_ballistics_1d(req, db_path=db_path)

        vec_solved = featurize_design(req, sol.state, propellant_db_path=db_path)
        assert vec_solved.shape == (len(FEATURE_NAMES),)
        assert vec_solved.dtype == np.float64
        assert np.all(np.isfinite(vec_solved))

        # Partially solved/unsolved state produces a finite vector via analytical imputation
        vec_unsolved = featurize_design(
            req, EngineState(requirements=req), propellant_db_path=db_path
        )
        assert vec_unsolved.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(vec_unsolved))

        req_vec = featurize_requirements(req, propellant_db_path=db_path)
        assert req_vec.shape == (12,)
        assert np.all(np.isfinite(req_vec))

    def test_dimensionless_features_shift_with_physics_and_materials(self, db_path: Path) -> None:
        req_al = _make_req(
            casing_material_id=MaterialId.AL_6061_T6, propellant_id=PropellantId.KNSO
        )
        req_inc = _make_req(
            casing_material_id=MaterialId.INCONEL_625, propellant_id=PropellantId.KNDX
        )

        v_al = featurize_design(req_al, propellant_db_path=db_path)
        v_inc = featurize_design(req_inc, propellant_db_path=db_path)

        idx_stiff = FEATURE_NAMES.index("casing_stiffness_norm")
        idx_kndx = FEATURE_NAMES.index("is_propellant_KNDX")
        idx_mat = FEATURE_NAMES.index("casing_material_code")

        assert v_inc[idx_stiff] > v_al[idx_stiff]
        assert v_al[idx_kndx] == 0.0
        assert v_inc[idx_kndx] == 1.0
        assert v_inc[idx_mat] > v_al[idx_mat]


class TestDesignLineageAndFailureDiagnostics:
    def test_lineage_chain_and_failure_diagnostics_persistence(
        self, memory_db_path: Path, db_path: Path
    ) -> None:
        req = _make_req()
        sol = solve_ballistics_1d(req, db_path=db_path)
        base_state = sol.state
        assert base_state.casing is not None
        assert base_state.structural is not None

        # 1. Root attempt: rejected due to FEA stress concentration at O-ring groove
        thin_state = base_state.evolve(
            casing=CasingGeometry(
                inner_diameter_m=base_state.casing.inner_diameter_m,
                wall_thickness_m=0.90e-3,
                length_m=base_state.casing.length_m,
            ),
            structural=StructuralResult(
                governing_pressure_Pa=base_state.structural.governing_pressure_Pa,
                wall_temperature_K=base_state.structural.wall_temperature_K,
                hoop_stress_Pa=1.95e8,
                axial_stress_Pa=0.975e8,
                von_mises_stress_Pa=2.34e8,
                allowable_stress_Pa=base_state.structural.allowable_stress_Pa,
                burst_pressure_Pa=base_state.structural.burst_pressure_Pa,
                margin_of_safety=-0.24,
            ),
        )
        run0 = record_design_run(
            thin_state,
            status=DesignRunStatus.FEA_STRESS_FAIL,
            run_id="run-000-stress-fail",
            fea_iterations=1,
            wall_clock_s=1.25,
            failure_node_coords=(0.0355, 0.0, 0.0125),
            stress_concentration_ratio=1.82,
            peak_Kn_ratio=0.72,
            allowable_limit_SI=1.775e8,
            observed_value_SI=2.34e8,
            failure_notes="Yield exceeded at forward O-ring groove fillet root",
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )

        # 2. Child attempt: rejected due to erosive burning threshold
        run1 = record_design_run(
            base_state,
            status=DesignRunStatus.EROSIVE_BURN_FAIL,
            run_id="run-001-erosive-fail",
            parent_run_id=run0.run_id,
            fea_iterations=0,
            wall_clock_s=0.05,
            failure_node_coords=(0.008, 0.0, 0.180),
            stress_concentration_ratio=1.10,
            peak_Kn_ratio=1.38,
            allowable_limit_SI=250.0,
            observed_value_SI=345.0,
            failure_notes="Port-to-throat mass flux exceeded erosive threshold",
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )

        # 3. Grandchild attempt: converged FEA design with 3D groove stress factor K_t = 1.32
        barlow_hoop = (
            base_state.structural.governing_pressure_Pa
            * (0.5 * base_state.casing.inner_diameter_m)
            / base_state.casing.wall_thickness_m
        )
        converged_state = base_state.evolve(
            structural=StructuralResult(
                governing_pressure_Pa=base_state.structural.governing_pressure_Pa,
                wall_temperature_K=base_state.structural.wall_temperature_K,
                hoop_stress_Pa=barlow_hoop,
                axial_stress_Pa=0.5 * barlow_hoop,
                von_mises_stress_Pa=1.32 * barlow_hoop,
                allowable_stress_Pa=base_state.structural.allowable_stress_Pa,
                burst_pressure_Pa=base_state.structural.burst_pressure_Pa,
                margin_of_safety=0.18,
            )
        )
        run2 = record_design_run(
            converged_state,
            status=DesignRunStatus.CONVERGED,
            run_id="run-002-converged",
            parent_run_id=run1.run_id,
            fea_iterations=2,
            wall_clock_s=3.40,
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )

        # 4. Great-grandchild: static-fire verified hardware run
        run3 = record_design_run(
            converged_state,
            status=DesignRunStatus.STATIC_FIRE_VERIFIED,
            run_id="run-003-verified",
            parent_run_id=run2.run_id,
            calibration_version="KNSO-cal-20261130-v1",
            fea_iterations=2,
            wall_clock_s=3.55,
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )

        # Verify lineage traversal from leaf back to root
        lineage = get_design_lineage(run3.run_id, db_path=memory_db_path)
        assert [r.run_id for r in lineage] == [
            "run-000-stress-fail",
            "run-001-erosive-fail",
            "run-002-converged",
            "run-003-verified",
        ]

        # Verify failure diagnostic retrieval
        diag0 = get_failure_diagnostic("run-000-stress-fail", db_path=memory_db_path)
        assert diag0 is not None
        assert diag0.failure_mode is DesignRunStatus.FEA_STRESS_FAIL
        assert diag0.failure_node_coords == pytest.approx((0.0355, 0.0, 0.0125))
        assert diag0.stress_concentration_ratio == pytest.approx(1.82)
        assert diag0.peak_Kn_ratio == pytest.approx(0.72)
        assert "O-ring groove" in diag0.notes

        assert get_failure_diagnostic("run-002-converged", db_path=memory_db_path) is None
        fetched2 = get_design_run("run-002-converged", db_path=memory_db_path)
        assert fetched2.K_stress_actual == pytest.approx(1.32, rel=1.0e-6)


class TestWarmStartNearestNeighborRetrieval:
    def test_euclidean_and_cosine_warm_start_queries_retrieve_top_k_converged(
        self, memory_db_path: Path, db_path: Path
    ) -> None:
        # Seed memory DB with 3 converged designs across different thrust/material classes
        # plus 1 failed design that matches the query requirements identically.
        configs = [
            ("conv-small-al", _make_req(thrust_N=350.0, burn_time_s=1.5, max_od_m=0.054), 1.28),
            ("conv-mid-al", _make_req(thrust_N=820.0, burn_time_s=2.0, max_od_m=0.075), 1.36),
            (
                "conv-heavy-inc",
                _make_req(
                    thrust_N=3500.0,
                    burn_time_s=4.5,
                    max_od_m=0.180,
                    pc_Pa=8.0e6,
                    propellant_id=PropellantId.KNDX,
                    casing_material_id=MaterialId.INCONEL_625,
                ),
                1.44,
            ),
        ]
        for rid, r_cfg, k_stress in configs:
            sol = solve_ballistics_1d(r_cfg, db_path=db_path)
            st = sol.state
            assert st.casing is not None
            assert st.structural is not None
            barlow = (
                st.structural.governing_pressure_Pa
                * (0.5 * st.casing.inner_diameter_m)
                / st.casing.wall_thickness_m
            )
            st_k = st.evolve(
                structural=st.structural.model_copy(
                    update={"von_mises_stress_Pa": k_stress * barlow}
                )
            )
            record_design_run(
                st_k,
                status=DesignRunStatus.CONVERGED,
                run_id=rid,
                db_path=memory_db_path,
                propellant_db_path=db_path,
            )

        # Also log a failed design at the exact query point (must be excluded from warm-start!)
        query_req = _make_req(thrust_N=800.0, burn_time_s=2.0, max_od_m=0.075)
        record_design_run(
            query_req,
            status=DesignRunStatus.ENVELOPE_EXCEEDED,
            run_id="failed-exact-match",
            stress_concentration_ratio=2.10,
            peak_Kn_ratio=0.95,
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )

        all_runs = list_design_runs(db_path=memory_db_path)
        assert len(all_runs) == 4

        # Query top-2 nearest converged designs via Euclidean distance
        euclid_matches = query_nearest_designs(
            query_req,
            k=2,
            metric="euclidean",
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )
        assert len(euclid_matches) == 2
        assert euclid_matches[0].record.run_id == "conv-mid-al"
        assert euclid_matches[1].record.run_id == "conv-small-al"
        assert euclid_matches[0].distance < euclid_matches[1].distance
        assert euclid_matches[0].K_stress_actual == pytest.approx(1.36, rel=1.0e-6)

        # Query top-2 nearest converged designs via Cosine similarity
        cosine_matches = query_nearest_designs(
            query_req,
            k=2,
            metric="cosine",
            db_path=memory_db_path,
            propellant_db_path=db_path,
        )
        assert len(cosine_matches) == 2
        assert cosine_matches[0].record.run_id == "conv-mid-al"
        assert cosine_matches[0].similarity > cosine_matches[1].similarity

        priors = compute_warm_start_priors(euclid_matches)
        assert priors.nearest_run_id == "conv-mid-al"
        assert 1.28 <= priors.weighted_K_stress_actual <= 1.36
        assert priors.weighted_wall_thickness_scale > 1.0
