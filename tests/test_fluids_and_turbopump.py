"""Tests for Stage 17 propellant feed-system graph, MOC transients, turbopump, and CAD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.generator import validate_step_file
from polecat_rt.cad_bridge.turbopump_generator import TurbopumpCADResult, generate_turbopump_cad
from polecat_rt.config import (
    DesignRequirements,
    FeedArchitecture,
    LiquidEngineConfig,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import build_database
from polecat_rt.fluids.feed_network import (
    CAVITATION_NPSH_SAFETY_RATIO,
    analyze_feed_network,
    simulate_valve_moc_transient,
)
from polecat_rt.fluids.turbopump import (
    TurbopumpDesign,
    size_centrifugal_impeller,
    size_turbopump_gg_cycle,
)
from polecat_rt.solvers.base_propulsion import PropulsionSolution, solve_propulsion
from pydantic import BaseModel

from polecat_rt import config as cfg


@pytest.fixture(scope="module")
def stage17_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_database(tmp_path_factory.mktemp("db") / "stage17_props.db")


@pytest.fixture(scope="module")
def liquid_solution(stage17_db: Path) -> PropulsionSolution:
    req = DesignRequirements(
        target_avg_thrust_N=5000.0,
        burn_time_s=6.0,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.INCONEL_625,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.6,
            l_star_m=1.1,
            coolant_channel_count=32,
            feed_architecture=FeedArchitecture.GAS_GENERATOR_PUMP_FED,
        ),
    )
    return solve_propulsion(req, db_path=stage17_db)


@pytest.fixture(scope="module")
def turbopump_and_cad(
    tmp_path_factory: pytest.TempPathFactory,
    stage17_db: Path,
    liquid_solution: PropulsionSolution,
) -> tuple[TurbopumpDesign, TurbopumpCADResult]:
    feed = analyze_feed_network(
        liquid_solution,
        feed_architecture=FeedArchitecture.GAS_GENERATOR_PUMP_FED,
        db_path=stage17_db,
    )
    tp = size_turbopump_gg_cycle(liquid_solution, feed_analysis=feed, db_path=stage17_db)
    cad_dir = tmp_path_factory.mktemp("tp_cad")
    cad = generate_turbopump_cad(tp.summary, output_dir=cad_dir, stage="oxidizer")
    return tp, cad


# --------------------------------------------------------------------------- #
# 1. Strict-SI Unit Audit on New Stage 17 Config Models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model",
    [
        cfg.FeedLineSummary,
        cfg.FeedNetworkResult,
        cfg.ImpellerStageSummary,
        cfg.TurbopumpResult,
    ],
    ids=lambda m: m.__name__,
)
def test_stage17_models_enforce_strict_si_units(model: type[BaseModel]) -> None:
    units = cfg.field_units(model)
    for name, info in model.model_fields.items():
        if info.annotation is float:
            assert name in units
    for name, unit in units.items():
        if unit.suffix:
            assert name.endswith("_" + unit.suffix)


# --------------------------------------------------------------------------- #
# 2. 1D Feed Graph, Cavitation NPSH & MOC Water-Hammer Solver
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "arch",
    [FeedArchitecture.PRESSURE_FED, FeedArchitecture.GAS_GENERATOR_PUMP_FED],
)
def test_feed_network_cascade_cavitation_and_chugging(
    stage17_db: Path,
    liquid_solution: PropulsionSolution,
    arch: FeedArchitecture,
) -> None:
    analysis = analyze_feed_network(liquid_solution, feed_architecture=arch, db_path=stage17_db)
    res = analysis.result
    assert res.feed_architecture is arch
    assert res.all_checks_passed is True

    # Pressure cascade monotonicity (downstream of pump if pump-fed, full line if pressure-fed)
    assert "Tank Ullage" in analysis.oxidizer.cascade_labels
    assert "Injector Manifold" in analysis.oxidizer.cascade_labels
    assert "Regen Jacket" in analysis.fuel.cascade_labels
    assert (
        analysis.oxidizer.summary.npsh_available_m
        > CAVITATION_NPSH_SAFETY_RATIO * analysis.oxidizer.summary.npsh_required_m
    )
    assert (
        analysis.fuel.summary.npsh_available_m
        > CAVITATION_NPSH_SAFETY_RATIO * analysis.fuel.summary.npsh_required_m
    )

    if arch is FeedArchitecture.PRESSURE_FED:
        assert res.oxidizer_line.required_tank_pressure_Pa > analysis.chamber_pressure_Pa
    else:
        assert res.oxidizer_line.required_tank_pressure_Pa < 1.0e6
        assert analysis.oxidizer.pump_boost_Pa > 0.7 * analysis.chamber_pressure_Pa


def test_moc_50ms_valve_transient_captures_water_hammer(
    stage17_db: Path,
    liquid_solution: PropulsionSolution,
) -> None:
    analysis = analyze_feed_network(
        liquid_solution,
        feed_architecture=FeedArchitecture.PRESSURE_FED,
        db_path=stage17_db,
    )
    moc = simulate_valve_moc_transient(
        fluid=analysis.oxidizer.fluid,
        mdot_steady_kg_s=analysis.oxidizer.mdot_kg_s,
        pipe_diameter_m=analysis.oxidizer.pipe_diameter_m,
        pipe_length_m=analysis.oxidizer.pipe_length_m,
        upstream_pressure_Pa=analysis.oxidizer.summary.required_tank_pressure_Pa,
        downstream_pressure_Pa=analysis.chamber_pressure_Pa * 1.32,
        transient_duration_s=0.050,
    )
    assert 550.0 <= moc.wave_speed_m_s <= 1400.0
    assert moc.P_surge_max_Pa > moc.P_steady_Pa
    assert moc.surge_ratio > 1.01
    assert float(np.max(moc.valve_opening)) == pytest.approx(1.0, abs=1e-3)
    assert float(moc.valve_opening[-1]) == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# 3. Centrifugal Turbopump, GG Cycle & Impeller/Volute CAD
# --------------------------------------------------------------------------- #
def test_turbopump_sizing_axial_balance_and_tw_rollup(
    turbopump_and_cad: tuple[TurbopumpDesign, TurbopumpCADResult],
) -> None:
    tp, _ = turbopump_and_cad
    s = tp.summary
    assert s.shaft_rpm >= 15000.0
    assert s.oxidizer_impeller.tip_diameter_m >= 0.018
    assert s.fuel_impeller.tip_diameter_m >= 0.018
    assert s.oxidizer_impeller.blade_exit_angle_deg == pytest.approx(24.0)
    assert s.turbine_power_W > (s.oxidizer_impeller.shaft_power_W + s.fuel_impeller.shaft_power_W)
    assert s.turbine_mdot_gg_kg_s > 0.0
    assert s.axial_balance_ok is True
    assert s.net_thrust_to_weight > 5.0
    assert tp.state.turbopump == s
    assert tp.state.mass is not None
    assert tp.state.mass.other_mass_kg == pytest.approx(s.turbopump_mass_kg)

    # Standalone impeller helper check
    imp = size_centrifugal_impeller(
        fluid_name="RP-1",
        mdot_kg_s=1.2,
        rho_kg_m3=810.0,
        delta_p_Pa=6.0e6,
        omega_rad_s=3500.0,
    )
    assert 0.1 < imp.summary.specific_speed_ns < 2.0


def test_turbopump_impeller_and_volute_step_and_glb(
    turbopump_and_cad: tuple[TurbopumpDesign, TurbopumpCADResult],
) -> None:
    _, cad = turbopump_and_cad
    for p in (cad.impeller_step_path, cad.volute_step_path):
        rep = validate_step_file(p)
        assert rep.is_valid_solid, f"Invalid turbopump STEP {p.name}: {rep}"
    assert cad.assembly_step_path.is_file()
    assert cad.turbopump_glb_path.is_file()

    scene = trimesh.load(cad.turbopump_glb_path)
    assert isinstance(scene, trimesh.Scene)
    assert {"impeller", "volute"} <= set(scene.geometry.keys())


# --------------------------------------------------------------------------- #
# 4. FastAPI Feed & Turbopump Endpoint + Catalog Integration
# --------------------------------------------------------------------------- #
def test_fastapi_catalog_and_interactive_fluids_endpoint(
    tmp_path: Path,
    stage17_db: Path,
) -> None:
    mem_db = tmp_path / "mem.db"
    out_root = tmp_path / "out"
    app = create_app(
        outputs_root=out_root,
        memory_db_path=mem_db,
        propellant_db_path=stage17_db,
    )
    with TestClient(app) as client:
        cat = client.get("/api/catalog").json()
        assert set(cat["feed_architectures"]) == {
            "PRESSURE_FED",
            "GAS_GENERATOR_PUMP_FED",
        }

        # Submit a quick HYBRID run to obtain a run_id, then invoke /api/runs/{run_id}/fluids
        sub = client.post(
            "/api/designs/run",
            json={
                "target_avg_thrust_N": 1200.0,
                "burn_time_s": 3.5,
                "max_outer_diameter_m": 0.105,
                "design_chamber_pressure_Pa": 3.5e6,
                "safety_factor": 1.5,
                "propulsion_regime": "HYBRID",
                "propellant_pair_id": "N2O/HTPB",
            },
        ).json()
        with client.websocket_connect(sub["ws_url"]) as ws:
            while True:
                evt = ws.receive_json()
                if evt["status"] != "RUNNING":
                    break

        fluids_resp = client.post(
            f"/api/runs/{sub['run_id']}/fluids",
            json={"feed_architecture": "GAS_GENERATOR_PUMP_FED"},
        )
        assert fluids_resp.status_code == 200
        fdata = fluids_resp.json()
        assert fdata["feed_architecture"] == "GAS_GENERATOR_PUMP_FED"
        assert fdata["feed_network"]["all_checks_passed"] is True
        assert len(fdata["feed_network"]["moc_transient"]["t_ms"]) > 20
        assert fdata["turbopump"]["shaft_rpm"] >= 15000.0

        glb_resp = client.get(fdata["artifacts"]["turbopump_glb"])
        assert glb_resp.status_code == 200
        assert len(glb_resp.content) > 1000
