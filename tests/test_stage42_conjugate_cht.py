"""Stage 42 verification suite: 3D Conjugate Heat Transfer & closed-loop channel auto-tuner."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from polecat_rt.api.server import app
from polecat_rt.solvers.cht_optimizer import (
    CHTOptimizationConstraints,
    optimize_regen_channels_cht,
    solve_conjugate_cht_3d,
)
from polecat_rt.solvers.monolithic_synthesizer import (
    MonolithicSynthesisRequest,
    synthesize_monolithic_engine,
)


def _sample_nozzle_contour(n: int = 15) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, n)
    x = -0.06 + 0.14 * s
    r = np.where(
        s < 0.55,
        0.014 + 0.016 * np.maximum((0.55 - s) / 0.55, 0.0) ** 2,
        0.014 + 0.018 * np.maximum((s - 0.55) / 0.45, 0.0) ** 1.4,
    )
    return x, r


@pytest.mark.parametrize(
    ("liner_material", "expected_limit_k"),
    [
        ("CuCrZr", 780.0),
        ("Inconel_625", 1050.0),
        ("SS_316L", 920.0),
    ],
)
def test_conjugate_cht_converges_sub_05k_across_alloys(
    liner_material: str, expected_limit_k: float
) -> None:
    x, r = _sample_nozzle_contour(15)
    sol = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=32,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.1e-3,
        helix_angle_deg=18.0,
        liner_material=liner_material,
        anisotropy_scales=(1.0, 0.96, 0.90),
        chamber_pressure_Pa=3.5e6,
        chamber_temp_K=3050.0,
        mdot_coolant_kg_s=0.95,
        coolant_id="Ethanol",
        convergence_tol_K=0.5,
    )
    assert sol.converged is True
    assert sol.max_residual_K < 0.5
    assert sol.material_temp_limit_K == pytest.approx(expected_limit_k)
    assert sol.peak_wall_temp_K > sol.peak_coolant_wall_temp_K > sol.coolant_outlet_temp_K
    assert sol.total_pressure_drop_Pa > 0.0


def test_film_cooling_reduces_peak_wall_temperature() -> None:
    x, r = _sample_nozzle_contour(15)
    dry = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=32,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.1e-3,
        liner_material="Inconel_625",
        chamber_pressure_Pa=4.2e6,
        chamber_temp_K=3250.0,
        film_cooling_fraction=0.0,
    )
    filmed = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=32,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.1e-3,
        liner_material="Inconel_625",
        chamber_pressure_Pa=4.2e6,
        chamber_temp_K=3250.0,
        film_cooling_fraction=0.08,
    )
    assert filmed.converged is True
    assert float(filmed.eta_film[0]) > 0.25
    assert filmed.peak_wall_temp_K < dry.peak_wall_temp_K - 25.0


def test_aerospike_plume_impingement_and_base_bleed_balance() -> None:
    x, r = _sample_nozzle_contour(15)
    low_bleed = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=36,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.2e-3,
        liner_material="CuCrZr",
        nozzle_architecture="TOROIDAL_AEROSPIKE",
        aerospike_truncation_fraction=0.35,
        base_bleed_mass_fraction=0.002,
    )
    high_bleed = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=36,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.2e-3,
        liner_material="CuCrZr",
        nozzle_architecture="TOROIDAL_AEROSPIKE",
        aerospike_truncation_fraction=0.35,
        base_bleed_mass_fraction=0.05,
    )
    assert low_bleed.converged and high_bleed.converged
    assert float(np.max(low_bleed.plume_impingement_q_W_m2)) > 1.0e5
    assert float(np.min(low_bleed.centerbody_wall_temp_K)) > 250.0
    assert high_bleed.aerospike_base_bleed_cooling_W > low_bleed.aerospike_base_bleed_cooling_W
    assert high_bleed.aerospike_base_temp_K < low_bleed.aerospike_base_temp_K


def test_sparse_field_direct_voxel_fem_cht_coupling() -> None:
    import polecat_sk

    pipe = polecat_sk.BasePipe(
        -0.025,
        0.025,
        polecat_sk.SurfaceModulation.constant(0.014),
        polecat_sk.SurfaceModulation.constant(0.022),
    )
    field = polecat_sk.SparseField.from_sdf(pipe.as_sdf(), voxel_size_mm=2.5, padding_voxels=3.5)
    x = np.linspace(-0.025, 0.025, 11)
    r = np.full(11, 0.014, dtype=np.float64)
    sol = solve_conjugate_cht_3d(
        x_m=x,
        r_inner_m=r,
        channel_count=28,
        w_ch_m=1.4e-3,
        h_ch_m=1.8e-3,
        t_liner_m=1.2e-3,
        liner_material="CuCrZr_Inconel625_Bimetallic",
        sparse_field=field,
        voxel_fem_base_cell_mm=5.0,
    )
    assert sol.converged is True
    assert sol.voxel_fem_coupled is True
    assert sol.voxel_fem_thermal_converged is True
    assert sol.voxel_fem_cell_count > 0
    assert sol.voxel_fem_max_temp_K > sol.voxel_fem_min_temp_K


def test_closed_loop_auto_tuner_recovers_cucrzr_thermal_and_chf_margins() -> None:
    x, r = _sample_nozzle_contour(15)
    # Deliberately start with wide channels & low helix causing high T_wall / high CHF ratio
    res = optimize_regen_channels_cht(
        x_m=x,
        r_inner_m=r,
        channel_count=28,
        initial_w_ch_m=2.3e-3,
        initial_h_ch_m=2.8e-3,
        initial_t_liner_m=2.4e-3,
        initial_helix_angle_deg=2.0,
        liner_material="CuCrZr",
        chamber_pressure_Pa=4.5e6,
        chamber_temp_K=3200.0,
        c_star_m_s=1700.0,
        mdot_coolant_kg_s=1.05,
        coolant_inlet_pressure_Pa=5.8e6,
        coolant_id="Ethanol",
        constraints=CHTOptimizationConstraints(
            max_wall_temp_K=780.0,
            max_chf_ratio=0.70,
            max_pressure_drop_Pa=1.2e6,
        ),
    )
    assert res.all_constraints_satisfied is True, res.summary
    assert res.optimized_solution.peak_wall_temp_K < 780.0
    assert res.optimized_solution.peak_chf_ratio < 0.70
    assert res.optimized_solution.total_pressure_drop_Pa <= 1.2e6


def test_closed_loop_auto_tuner_recovers_inconel625_thick_liner_violation() -> None:
    x, r = _sample_nozzle_contour(15)
    # Inconel 625 starts too thick (2.6 mm -> T_wall > 1050 K); tuner thins liner & boosts v_cool
    res = optimize_regen_channels_cht(
        x_m=x,
        r_inner_m=r,
        channel_count=34,
        initial_w_ch_m=1.9e-3,
        initial_h_ch_m=2.4e-3,
        initial_t_liner_m=2.6e-3,
        initial_helix_angle_deg=5.0,
        liner_material="Inconel_625",
        chamber_pressure_Pa=3.5e6,
        chamber_temp_K=3100.0,
        film_cooling_fraction=0.05,
        mdot_coolant_kg_s=1.10,
        coolant_inlet_pressure_Pa=4.8e6,
        coolant_id="Ethanol",
        constraints=CHTOptimizationConstraints(
            max_wall_temp_K=1050.0,
            max_chf_ratio=0.70,
            max_pressure_drop_Pa=1.3e6,
        ),
    )
    assert res.initial_solution.peak_wall_temp_K > 1050.0
    assert res.all_constraints_satisfied is True, res.summary
    assert res.optimized_solution.peak_wall_temp_K < 1050.0
    assert res.optimized_solution.peak_chf_ratio < 0.70
    assert res.optimized_solution.total_pressure_drop_Pa <= 1.3e6


def test_closed_loop_auto_tuner_toroidal_aerospike_cucrzr() -> None:
    x, r = _sample_nozzle_contour(15)
    res = optimize_regen_channels_cht(
        x_m=x,
        r_inner_m=r,
        channel_count=36,
        initial_w_ch_m=2.0e-3,
        initial_h_ch_m=2.4e-3,
        initial_t_liner_m=2.0e-3,
        initial_helix_angle_deg=5.0,
        liner_material="CuCrZr",
        chamber_pressure_Pa=3.5e6,
        chamber_temp_K=3080.0,
        mdot_coolant_kg_s=1.15,
        coolant_inlet_pressure_Pa=4.8e6,
        coolant_id="Ethanol",
        nozzle_architecture="TOROIDAL_AEROSPIKE",
        aerospike_truncation_fraction=0.32,
        base_bleed_mass_fraction=0.03,
        constraints=CHTOptimizationConstraints(
            max_wall_temp_K=780.0,
            max_chf_ratio=0.70,
            max_pressure_drop_Pa=1.25e6,
        ),
    )
    assert res.all_constraints_satisfied is True, res.summary
    assert res.optimized_solution.peak_wall_temp_K < 780.0
    assert res.optimized_solution.peak_chf_ratio < 0.70
    assert res.optimized_solution.aerospike_base_margin_ok is True


def test_monolithic_synthesizer_and_api_cht_integration(tmp_path) -> None:
    req = MonolithicSynthesisRequest(
        voxel_size_mm=2.4,
        run_fem=False,
        export_vdb=False,
        run_cht_optimization=True,
        film_cooling_fraction=0.04,
        base_bleed_mass_fraction=0.03,
    )
    syn = synthesize_monolithic_engine(req, output_root=tmp_path)
    assert syn.cht_optimization is not None
    assert syn.cht_optimization["all_constraints_satisfied"] is True
    assert syn.regen_peak_wall_temp_K < 780.0
    assert syn.kernel_result.triangle_count > 0
    assert syn.kernel_result.glb_path.is_file()

    client = TestClient(app)
    resp = client.post(
        "/api/cht/optimize",
        json={
            "liner_material": "CuCrZr",
            "nozzle_architecture": "TOROIDAL_AEROSPIKE",
            "chamber_pressure_Pa": 3.5e6,
            "mdot_coolant_kg_s": 1.15,
            "max_pressure_drop_Pa": 1.25e6,
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["all_constraints_satisfied"] is True
    assert payload["optimized"]["peak_wall_temp_K"] < 780.0
    assert payload["optimized"]["peak_chf_ratio"] < 0.70
