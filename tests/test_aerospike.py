"""Tests for Stage 18 truncated toroidal aerospike MOC solver, cooled CAD, DFM, and README."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.aerospike_generator import AerospikeCADResult, generate_aerospike_cad
from polecat_rt.cad_bridge.dfm_validator import validate_aerospike_dfm
from polecat_rt.cad_bridge.generator import validate_step_file
from polecat_rt.config import ManufacturingProfile
from polecat_rt.database import build_database
from polecat_rt.external_solvers.rocketpy_twin import compare_aerospike_vs_rao_mission
from polecat_rt.solvers.aerospike_moc import (
    AerospikeMOCSolution,
    mach_from_prandtl_meyer,
    prandtl_meyer_rad,
    solve_aerospike_moc,
    standard_atmosphere_pressure_Pa,
)
from pydantic import BaseModel

from polecat_rt import config as cfg

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def aerospike_sol_and_cad(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[AerospikeMOCSolution, AerospikeCADResult]:
    sol = solve_aerospike_moc(
        chamber_pressure_Pa=5.0e6,
        expansion_ratio=20.0,
        gamma=1.21,
        target_thrust_N=4000.0,
        c_star_m_s=1660.0,
        truncation_fraction=0.32,
    )
    out_dir = tmp_path_factory.mktemp("aero_cad")
    cad = generate_aerospike_cad(sol, output_dir=out_dir)
    return sol, cad


# --------------------------------------------------------------------------- #
# 1. Config Strict-SI & Prandtl-Meyer MOC Math
# --------------------------------------------------------------------------- #
def test_aerospike_result_enforces_strict_si() -> None:
    units = cfg.field_units(cfg.AerospikeResult)
    for name, info in cfg.AerospikeResult.model_fields.items():
        if info.annotation is float:
            assert name in units
    for name, unit in units.items():
        if unit.suffix:
            assert name.endswith("_" + unit.suffix)


def test_prandtl_meyer_and_inverse_round_trip() -> None:
    for m_val in (1.2, 2.0, 3.2, 4.5):
        nu = prandtl_meyer_rad(m_val, 1.22)
        assert nu > 0.0
        m_back = mach_from_prandtl_meyer(nu, 1.22)
        assert m_back == pytest.approx(m_val, rel=1.0e-7)

    assert standard_atmosphere_pressure_Pa(0.0) == pytest.approx(101_325.0)
    assert standard_atmosphere_pressure_Pa(100_000.0) < 1.0


@pytest.mark.parametrize("trunc", [0.20, 0.32, 0.40])
def test_moc_aerospike_contour_altitude_compensation_and_base_bleed(trunc: float) -> None:
    sol = solve_aerospike_moc(
        chamber_pressure_Pa=5.0e6,
        expansion_ratio=20.0,
        gamma=1.21,
        target_thrust_N=4000.0,
        truncation_fraction=trunc,
    )
    s = sol.summary
    assert s.truncation_fraction == pytest.approx(trunc)
    assert s.truncated_spike_length_m == pytest.approx(trunc * s.full_spike_length_m, rel=1e-3)
    assert np.all(np.diff(sol.x_trunc_m) > 0.0)
    assert np.all(np.diff(sol.r_trunc_m) <= 1.0e-9)
    assert s.base_bleed_thrust_sl_N > 0.0
    assert s.sea_level_thrust_N > s.rao_sea_level_thrust_N
    assert s.sl_thrust_gain_pct > 10.0
    assert float(sol.F_aerospike_N[-1]) > float(sol.F_aerospike_N[0])
    assert float(sol.altitude_m[0]) == pytest.approx(0.0)
    assert float(sol.altitude_m[-1]) == pytest.approx(100_000.0)


def test_rocketpy_aerospike_outperforms_equivalent_rao_bell(
    aerospike_sol_and_cad: tuple[AerospikeMOCSolution, AerospikeCADResult],
) -> None:
    sol, _ = aerospike_sol_and_cad
    cmp_res = compare_aerospike_vs_rao_mission(sol, burn_time_s=5.0)
    assert cmp_res.aerospike_apogee_m > cmp_res.rao_bell_apogee_m
    assert cmp_res.apogee_gain_pct > 5.0
    assert cmp_res.sl_thrust_gain_pct > 10.0


# --------------------------------------------------------------------------- #
# 2. Cooled Annular Chamber & Central Spike CAD + LPBF DFM
# --------------------------------------------------------------------------- #
def test_aerospike_cad_step_glb_and_lpbf_dfm(
    aerospike_sol_and_cad: tuple[AerospikeMOCSolution, AerospikeCADResult],
) -> None:
    _, cad = aerospike_sol_and_cad
    for p in (cad.outer_cowl.step_path, cad.central_spike.step_path):
        rep = validate_step_file(p)
        assert rep.is_valid_solid, f"Invalid aerospike STEP {p.name}: {rep}"

    assert cad.assembly_step_path.is_file()
    assert cad.assembly_glb_path.is_file()
    scene = trimesh.load(cad.assembly_glb_path)
    assert isinstance(scene, trimesh.Scene)
    assert {"outer_cowl", "central_spike", "spike_channels", "coax_return"} <= set(
        scene.geometry.keys()
    )

    dfm_ok = validate_aerospike_dfm(cad, profile=ManufacturingProfile.METAL_LPBF)
    assert dfm_ok.passed is True, f"LPBF DFM failed: {dfm_ok.violations}"
    assert dfm_ok.min_observed_overhang_deg >= 45.0

    # Negative check: < 0.7 mm rib fails DFM
    bad_cad = replace(cad, spec=replace(cad.spec, min_rib_thickness_m=0.45e-3))
    dfm_bad = validate_aerospike_dfm(bad_cad, profile=ManufacturingProfile.METAL_LPBF)
    assert dfm_bad.passed is False


# --------------------------------------------------------------------------- #
# 3. FastAPI Aerospike Catalog & Pipeline + README Install Guide
# --------------------------------------------------------------------------- #
def test_fastapi_aerospike_pipeline_and_catalog(tmp_path: Path) -> None:
    db_file = build_database(tmp_path / "aero_props.db")
    app = create_app(
        outputs_root=tmp_path / "out",
        memory_db_path=tmp_path / "mem.db",
        propellant_db_path=db_file,
    )
    with TestClient(app) as client:
        cat = client.get("/api/catalog").json()
        assert set(cat["nozzle_architectures"]) == {
            "CONICAL",
            "RAO_BELL",
            "TOROIDAL_AEROSPIKE",
        }

        sub = client.post(
            "/api/designs/run",
            json={
                "target_avg_thrust_N": 4000.0,
                "burn_time_s": 5.0,
                "max_outer_diameter_m": 0.14,
                "design_chamber_pressure_Pa": 5.0e6,
                "safety_factor": 1.5,
                "propulsion_regime": "LIQUID_REGEN",
                "propellant_pair_id": "LOX/Ethanol_E100",
                "nozzle_architecture": "TOROIDAL_AEROSPIKE",
                "aerospike_truncation_fraction": 0.30,
                "aerospike_expansion_ratio": 20.0,
                "manufacturing_profile": "METAL_LPBF",
            },
        ).json()

        final_event = None
        with client.websocket_connect(sub["ws_url"]) as ws:
            while True:
                evt = ws.receive_json()
                if evt["status"] != "RUNNING":
                    final_event = evt
                    break

        assert final_event is not None
        assert final_event["status"] == "CONVERGED"
        m = final_event["intermediate_metrics"]
        assert m["nozzle_architecture"] == "TOROIDAL_AEROSPIKE"
        assert m["aerospike"]["sl_thrust_gain_pct"] > 10.0
        assert len(m["aerospike"]["altitude_km"]) >= 20

        glb = client.get(m["artifacts"]["assembly_glb"])
        assert glb.status_code == 200
        assert len(glb.content) > 1000


def test_readme_contains_ubuntu_2604_install_guide() -> None:
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Ubuntu 26.04 LTS" in readme
    assert "v1.1.0" in readme
    assert "apt-get install" in readme
    assert "uv sync" in readme
    assert "cargo build" in readme
    _ = BaseModel
