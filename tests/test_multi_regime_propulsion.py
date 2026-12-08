"""Tests for Stage 16B multi-regime propulsion, liquid regen CAD/DFM, hybrid blowdown, and logo."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.dfm_validator import validate_liquid_regen_dfm
from polecat_rt.cad_bridge.generator import CADBuilder, validate_step_file
from polecat_rt.cad_bridge.liquid_generator import (
    Build123dLiquidRegenBuilder,
    LiquidRegenCADResult,
    generate_liquid_regen_cad,
)
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    HybridMotorConfig,
    HybridPortGeometry,
    InjectorType,
    LiquidEngineConfig,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import (
    R_UNIVERSAL_J_molK,
    build_database,
    get_bipropellant_pair_info,
    get_bipropellant_thermochem,
    list_bipropellant_pairs,
)
from polecat_rt.solvers.base_propulsion import (
    PropulsionBackend,
    PropulsionSolution,
    SolidMotorBackend,
    get_propulsion_backend,
    solve_propulsion,
)
from polecat_rt.solvers.hybrid_motor import HybridMotorBackend, port_geometry_metrics
from polecat_rt.solvers.liquid_bipropellant import LiquidBipropellantBackend

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def multi_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_file = tmp_path_factory.mktemp("db") / "multi_regime_props.db"
    return build_database(db_file)


@pytest.fixture(scope="module")
def liquid_solution_and_cad(
    tmp_path_factory: pytest.TempPathFactory,
    multi_db_path: Path,
) -> tuple[PropulsionSolution, LiquidRegenCADResult]:
    out_dir = tmp_path_factory.mktemp("liquid_cad")
    req = DesignRequirements(
        target_avg_thrust_N=2500.0,
        burn_time_s=5.0,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.INCONEL_625,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.6,
            l_star_m=1.1,
            coolant_channel_count=20,
            helical_twist_deg=15.0,
            injector_type=InjectorType.IMPINGING_DOUBLET,
            liner_material="CuCrZr",
        ),
    )
    sol = solve_propulsion(req, db_path=multi_db_path)
    cad_res = generate_liquid_regen_cad(sol, output_dir=out_dir, db_path=multi_db_path)
    return sol, cad_res


# --------------------------------------------------------------------------- #
# 1. Database Thermochemical Tables
# --------------------------------------------------------------------------- #
def test_bipropellant_pairs_seeded_and_interpolated(multi_db_path: Path) -> None:
    all_pairs = list_bipropellant_pairs(db_path=multi_db_path)
    assert {p.pair_id for p in all_pairs} == set(PropellantPairId)

    liq_pairs = list_bipropellant_pairs(PropulsionRegime.LIQUID_REGEN, db_path=multi_db_path)
    assert {p.pair_id for p in liq_pairs} >= {
        PropellantPairId.LOX_ETHANOL_E100,
        PropellantPairId.LOX_RP1,
        PropellantPairId.N2O_ETHANOL,
    }
    hyb_pairs = list_bipropellant_pairs(PropulsionRegime.HYBRID, db_path=multi_db_path)
    assert {p.pair_id for p in hyb_pairs} >= {
        PropellantPairId.N2O_HTPB,
        PropellantPairId.N2O_PARAFFIN,
    }

    # Check linear interpolation across O/F in [1.2, 3.5] and thermodynamic c* consistency
    pt = get_bipropellant_thermochem(PropellantPairId.LOX_ETHANOL_E100, 1.65, db_path=multi_db_path)
    assert pt.of_ratio == pytest.approx(1.65)
    assert 1500.0 < pt.c_star_ideal_m_s < 1900.0
    assert 2800.0 < pt.flame_temp_K < 3600.0
    g = pt.gamma
    vdk = math.sqrt(g) * math.pow(2.0 / (g + 1.0), (g + 1.0) / (2.0 * (g - 1.0)))
    c_star_check = math.sqrt(R_UNIVERSAL_J_molK * pt.flame_temp_K / pt.molar_mass_kg_mol) / vdk
    assert pt.c_star_ideal_m_s == pytest.approx(c_star_check, rel=0.02)

    with pytest.raises(ValueError, match="outside tabulated range"):
        get_bipropellant_thermochem(PropellantPairId.LOX_RP1, 0.9, db_path=multi_db_path)


# --------------------------------------------------------------------------- #
# 2. Pluggable Propulsion Backends & Liquid Regenerative Cooling
# --------------------------------------------------------------------------- #
def test_propulsion_backend_factory_polymorphism() -> None:
    assert isinstance(get_propulsion_backend(PropulsionRegime.SOLID), SolidMotorBackend)
    assert isinstance(
        get_propulsion_backend(PropulsionRegime.LIQUID_REGEN), LiquidBipropellantBackend
    )
    assert isinstance(get_propulsion_backend(PropulsionRegime.HYBRID), HybridMotorBackend)
    for reg in PropulsionRegime:
        b = get_propulsion_backend(reg)
        assert isinstance(b, PropulsionBackend)
        assert b.regime is reg


def test_solid_backend_matches_unified_contract(multi_db_path: Path) -> None:
    req = DesignRequirements(
        target_avg_thrust_N=600.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )
    sol = solve_propulsion(req, db_path=multi_db_path)
    assert sol.regime is PropulsionRegime.SOLID
    assert isinstance(sol.state, EngineState)
    assert sol.state.propulsion_regime is PropulsionRegime.SOLID
    assert sol.q_wall_W_m2.shape == sol.x_axial_m.shape
    assert float(np.max(sol.q_wall_W_m2)) > 5.0e6
    assert sol.cad_descriptor.throat_radius_m > 0.0


@pytest.mark.parametrize(
    ("pair_id", "of_ratio", "inj_type"),
    [
        (PropellantPairId.LOX_ETHANOL_E100, 1.6, InjectorType.IMPINGING_DOUBLET),
        (PropellantPairId.N2O_ETHANOL, 2.6, InjectorType.COAXIAL_SWIRL),
        (PropellantPairId.LOX_RP1, 2.4, InjectorType.IMPINGING_DOUBLET),
    ],
)
def test_liquid_bipropellant_regen_and_injector(
    multi_db_path: Path,
    pair_id: PropellantPairId,
    of_ratio: float,
    inj_type: InjectorType,
) -> None:
    thrust = 5000.0 if pair_id is PropellantPairId.LOX_RP1 else 2500.0
    req = DesignRequirements(
        target_avg_thrust_N=thrust,
        burn_time_s=4.5,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.INCONEL_625,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=pair_id,
            of_ratio=of_ratio,
            l_star_m=1.1,
            coolant_channel_count=32,
            helical_twist_deg=15.0,
            injector_type=inj_type,
            liner_material="CuCrZr",
        ),
    )
    sol = solve_propulsion(req, db_path=multi_db_path)
    state = sol.state
    assert state.propulsion_regime is PropulsionRegime.LIQUID_REGEN
    assert state.liquid_injector is not None
    assert state.regen_cooling is not None

    inj = state.liquid_injector
    assert inj.injector_type is inj_type
    assert inj.stiffness_ratio == pytest.approx(0.18, abs=1.0e-4)
    assert inj.delta_p_inj_Pa == pytest.approx(0.18 * req.design_chamber_pressure_Pa, rel=1.0e-4)
    assert inj.orifice_d_ox_m >= 0.45e-3
    assert inj.orifice_d_fuel_m >= 0.45e-3

    rc = state.regen_cooling
    assert rc.thermal_margin_ok is True
    assert rc.hot_wall_temp_ratio < 0.75
    assert rc.peak_hot_wall_temp_K < 0.75 * rc.liner_melt_temp_K
    assert rc.coolant_boiling_margin_K >= 15.0
    assert rc.min_rib_thickness_m >= 0.70e-3
    assert float(sol.extra["T_coolant_K"][0]) > float(sol.extra["T_coolant_K"][-1])


# --------------------------------------------------------------------------- #
# 3. Hybrid Motor Blowdown & Regression
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "port_geom", [HybridPortGeometry.SINGLE_PORT, HybridPortGeometry.WAGON_WHEEL]
)
def test_hybrid_motor_n2o_blowdown_and_regression(
    multi_db_path: Path,
    port_geom: HybridPortGeometry,
) -> None:
    pair = (
        PropellantPairId.N2O_HTPB
        if port_geom is HybridPortGeometry.SINGLE_PORT
        else PropellantPairId.N2O_PARAFFIN
    )
    req = DesignRequirements(
        target_avg_thrust_N=1200.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.105,
        design_chamber_pressure_Pa=3.4e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.HYBRID,
        hybrid_config=HybridMotorConfig(
            propellant_pair_id=pair,
            oxidizer_tank_pressure_Pa=5.4e6,
            port_geometry=port_geom,
            of_ratio_target=2.8,
        ),
    )
    sol = solve_propulsion(req, db_path=multi_db_path)
    hr = sol.state.hybrid_result
    assert hr is not None
    assert hr.port_geometry is port_geom
    assert hr.final_port_radius_m > hr.initial_port_radius_m
    assert hr.final_tank_pressure_Pa < hr.initial_tank_pressure_Pa
    assert sol.state.ballistics is not None
    assert sol.state.ballistics.avg_thrust_N == pytest.approx(1200.0, rel=0.12)
    assert hr.fuel_mass_burned_kg > 0.0
    assert hr.oxidizer_mass_kg > hr.fuel_mass_burned_kg
    assert float(np.max(sol.q_wall_W_m2)) > 1.0e6

    # Verify wagon wheel gives strictly larger burn area than single port at equal radius
    _, ab_single = port_geometry_metrics(
        port_geometry=HybridPortGeometry.SINGLE_PORT,
        r_port_m=0.012,
        grain_outer_radius_m=0.04,
        grain_length_m=0.25,
    )
    _, ab_wagon = port_geometry_metrics(
        port_geometry=HybridPortGeometry.WAGON_WHEEL,
        r_port_m=0.012,
        grain_outer_radius_m=0.04,
        grain_length_m=0.25,
    )
    assert ab_wagon > 2.0 * ab_single


# --------------------------------------------------------------------------- #
# 4. Liquid Regen Code-to-CAD & LPBF DFM Validation
# --------------------------------------------------------------------------- #
def test_liquid_regen_cad_step_glb_and_lpbf_dfm(
    liquid_solution_and_cad: tuple[PropulsionSolution, LiquidRegenCADResult],
) -> None:
    _, cad_res = liquid_solution_and_cad
    assert issubclass(Build123dLiquidRegenBuilder, CADBuilder)

    for pname in ("regen_chamber", "injector_plate"):
        step_rep = validate_step_file(cad_res.parts[pname].step_path)
        assert step_rep.is_valid_solid, f"{pname} invalid STEP: {step_rep}"

    assert cad_res.cooling_channels.step_path.is_file()
    assert cad_res.assembly_step_path.is_file()
    assert cad_res.assembly_glb_path.is_file()

    loaded_scene = trimesh.load(cad_res.assembly_glb_path)
    assert isinstance(loaded_scene, trimesh.Scene)
    assert {"regen_liner", "cooling_channels", "injector_plate"} <= set(
        loaded_scene.geometry.keys()
    )

    dfm_ok = validate_liquid_regen_dfm(cad_res, profile=ManufacturingProfile.METAL_LPBF)
    assert dfm_ok.passed is True, f"Unexpected LPBF DFM failure: {dfm_ok.violations}"
    assert dfm_ok.min_observed_overhang_deg >= 45.0

    # Negative test: thin rib (< 0.7 mm) must trigger a DFM violation
    bad_spec = replace(cad_res.spec, min_rib_thickness_m=0.45e-3)
    bad_cad = replace(cad_res, spec=bad_spec)
    dfm_bad = validate_liquid_regen_dfm(bad_cad, profile=ManufacturingProfile.METAL_LPBF)
    assert dfm_bad.passed is False
    assert any("rib thickness" in v.lower() for v in dfm_bad.violations)


# --------------------------------------------------------------------------- #
# 5. FastAPI Catalog & Multi-Regime Pipeline
# --------------------------------------------------------------------------- #
def test_fastapi_multi_regime_catalog_and_hybrid_run(
    tmp_path: Path,
    multi_db_path: Path,
) -> None:
    mem_db = tmp_path / "memory.db"
    out_root = tmp_path / "outputs"
    app = create_app(
        outputs_root=out_root,
        memory_db_path=mem_db,
        propellant_db_path=multi_db_path,
    )
    with TestClient(app) as client:
        cat_resp = client.get("/api/catalog")
        assert cat_resp.status_code == 200
        cat = cat_resp.json()
        # Preserve backward-compatible solid catalog list (expanded in Stage 38)
        assert {p["propellant_id"] for p in cat["propellants"]} >= {"KNSO", "KNDX"}
        assert set(cat["propulsion_regimes"]) == {"SOLID", "LIQUID_REGEN", "HYBRID"}
        assert {p["pair_id"] for p in cat["propellant_pairs"]} == {
            p.value for p in PropellantPairId
        }

        # Execute a HYBRID design run over WebSocket/REST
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
                "hybrid_port_geometry": "WAGON_WHEEL",
                "oxidizer_tank_pressure_Pa": 5.5e6,
                "of_ratio": 2.8,
            },
        )
        assert sub.status_code == 200
        sub_data = sub.json()
        run_id = sub_data["run_id"]

        final_event = None
        with client.websocket_connect(sub_data["ws_url"]) as ws:
            while True:
                evt = ws.receive_json()
                if evt["status"] != "RUNNING":
                    final_event = evt
                    break

        assert final_event is not None
        assert final_event["status"] == "CONVERGED"
        metrics = final_event["intermediate_metrics"]
        assert metrics["run_id"] == run_id
        assert metrics["propulsion_regime"] == "HYBRID"
        assert metrics["hybrid_telemetry"]["port_geometry"] == "WAGON_WHEEL"
        assert len(metrics["hybrid_telemetry"]["P_tank_bar"]) > 5

        glb_resp = client.get(metrics["artifacts"]["assembly_glb"])
        assert glb_resp.status_code == 200
        assert len(glb_resp.content) > 1000


# --------------------------------------------------------------------------- #
# 6. Uploaded Desktop Logo Integration
# --------------------------------------------------------------------------- #
def test_desktop_logo_rgba_icons_and_manifest() -> None:
    icon_dir = _REPO_ROOT / "polecatworks_app" / "src-tauri" / "icons"
    for fname in ("icon.png", "32x32.png", "128x128.png", "128x128@2x.png"):
        fpath = icon_dir / fname
        assert fpath.is_file(), f"Missing icon: {fpath}"
        im = Image.open(fpath)
        assert im.format == "PNG"
        assert im.mode == "RGBA"

    public_logo = _REPO_ROOT / "polecatworks_app" / "public" / "polecat_works_logo.png"
    assert public_logo.is_file()
    assert Image.open(public_logo).mode == "RGBA"
    assert (_REPO_ROOT / "polecatworks_app" / "public" / "logo_desktop.png").is_file()

    tauri_conf = json.loads(
        (_REPO_ROOT / "polecatworks_app" / "src-tauri" / "tauri.conf.json").read_text()
    )
    assert "icons/icon.png" in tauri_conf["bundle"]["icon"]

    index_html = (_REPO_ROOT / "polecatworks_app" / "index.html").read_text(encoding="utf-8")
    assert "logo_desktop.png" in index_html or "polecat_works_logo.png" in index_html

    install_sh = (_REPO_ROOT / "scripts" / "install_desktop.sh").read_text(encoding="utf-8")
    assert "polecatworks_app/src-tauri/icons/icon.png" in install_sh

    # Silence unused import warning cleanly
    _ = get_bipropellant_pair_info(
        PropellantPairId.LOX_ETHANOL_E100, db_path=_REPO_ROOT / "data" / "materials_propellants.db"
    )
