"""Stage 38 validation: propellants, steels/composites, closures, threads & engine cycles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from polecat_rt.api.server import create_app
from polecat_rt.config import (
    DesignRequirements,
    HybridMotorConfig,
    LiquidEngineConfig,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import (
    build_database,
    burn_rate_m_s,
    get_bipropellant_pair_info,
    get_bipropellant_thermochem,
    get_material_props,
    get_propellant_props,
    list_bipropellant_pairs,
    material_temperature_range,
)
from polecat_rt.geom_sdf import SdfNode, SparseField
from polecat_rt.reasoning.causal_engine import build_causal_graph
from polecat_rt.solvers.liquid_bipropellant import solve_liquid_bipropellant

from polecat_rt import (
    ClosureType,
    EngineCycle,
    HelicalThreadField,
    MaterialId,
    PropellantId,
    check_cryogenic_embrittlement,
    generate_closure_cad,
    get_orthotropic_tensor,
    solve_closure_mechanics,
    solve_engine_cycle,
    solve_native_voxel_fem,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def db_v4(tmp_path: Path) -> Path:
    return build_database(tmp_path / "stage38_props.db")


def test_expanded_solid_and_liquid_hybrid_propellant_catalog(db_v4: Path) -> None:
    """Verify all 8 solid propellants (two-phase KNPSB) and 6 new liquid/hybrid pairs."""
    expected_solids = (
        PropellantId.KNDX,
        PropellantId.KNSB,
        PropellantId.KNSO,
        PropellantId.KNSU,
        PropellantId.KNER,
        PropellantId.KNMN,
        PropellantId.KNFR,
        PropellantId.KNPSB,
    )
    for pid in expected_solids:
        pr = get_propellant_props(pid, db_path=db_v4)
        assert pr.c_star_delivered_m_s > 750.0
        assert 3.0e-3 <= burn_rate_m_s(pid, 5.0e6, db_path=db_v4) <= 2.5e-2

    knpsb = get_propellant_props(PropellantId.KNPSB, db_path=db_v4)
    knsb = get_propellant_props(PropellantId.KNSB, db_path=db_v4)
    assert knpsb.c_star_ideal_m_s == pytest.approx(1000.0, rel=1e-3)
    assert knpsb.molar_mass_kg_mol == pytest.approx(0.03639, rel=1e-4)
    assert knpsb.condensed_phase_fraction == pytest.approx(0.258, abs=1e-3)
    assert knpsb.condensed_phase_fraction < knsb.condensed_phase_fraction
    assert knpsb.two_phase_nozzle_efficiency > knsb.two_phase_nozzle_efficiency

    # Liquid & Hybrid pairs with O/F sweep lookup tables
    for lpair, of_test, min_tc in (
        (PropellantPairId.LOX_KEROSENE, 2.56, 3550.0),
        (PropellantPairId.LOX_METHANE, 3.50, 3500.0),
    ):
        info = get_bipropellant_pair_info(lpair, db_path=db_v4)
        assert info.regime is PropulsionRegime.LIQUID_REGEN
        tc = get_bipropellant_thermochem(lpair, of_test, db_path=db_v4)
        assert tc.flame_temp_K >= min_tc

    hybrid_pairs = {
        p.pair_id for p in list_bipropellant_pairs(PropulsionRegime.HYBRID, db_path=db_v4)
    }
    assert {
        PropellantPairId.HYBRID_LOX_HTPB,
        PropellantPairId.HYBRID_LOX_PARAFFIN,
        PropellantPairId.HYBRID_LOX_METHANE_SOLID,
        PropellantPairId.HYBRID_LOX_KEROSENE_GEL,
    } <= hybrid_pairs


def test_steels_stainless_composites_cryo_and_orthotropic_fem(db_v4: Path) -> None:
    """Verify 77-1400 K alloy/composite curves, cryo DBTT flag & orthotropic FEM stiffness."""
    for mid in (
        MaterialId.AISI_4130_CHROMOLY,
        MaterialId.AISI_4340_STEEL,
        MaterialId.MARAGING_STEEL_C300,
        MaterialId.SS_304L,
        MaterialId.SS_316L,
        MaterialId.SS_17_4_PH,
        MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        MaterialId.AL6061_SIC_MMC,
        MaterialId.TI6AL4V_AL_CLAD,
        MaterialId.CARBON_OVERWRAPPED_SS316L,
    ):
        lo, hi = material_temperature_range(mid, db_path=db_v4)
        assert lo <= 77.0 + 1e-6
        assert hi >= 550.0
        p_rt = get_material_props(mid, 293.15, db_path=db_v4)
        assert p_rt.yield_strength_Pa > 1.0e8

    # High-temperature curves reach 1400 K on SS_316L and CuCrZr/Inconel bimetallic
    assert material_temperature_range(MaterialId.SS_316L, db_path=db_v4)[1] >= 1400.0
    assert (
        material_temperature_range(MaterialId.CUCRZR_INCONEL625_BIMETALLIC, db_path=db_v4)[1]
        >= 1400.0
    )

    # Cryogenic embrittlement check in 90 K LOX
    ok_4130, msg_4130 = check_cryogenic_embrittlement(
        MaterialId.AISI_4130_CHROMOLY, 90.0, db_path=db_v4
    )
    ok_316, _ = check_cryogenic_embrittlement(MaterialId.SS_316L, 90.0, db_path=db_v4)
    assert ok_4130 is False
    assert "CRYO_EMBRITTLEMENT_RISK" in msg_4130
    assert ok_316 is True

    # Orthotropic hoop stiffening tensor reduces radial deflection vs isotropic baseline in Rust FEM
    tensor = get_orthotropic_tensor(MaterialId.CARBON_OVERWRAPPED_SS316L, 293.15, db_path=db_v4)
    assert tensor is not None
    assert tensor[1] > tensor[0]

    sdf_cls = cast(Any, SdfNode)
    sf_cls = cast(Any, SparseField)
    pipe = sdf_cls.cylinder(0.016, 0.032).subtract(sdf_cls.cylinder(0.012, 0.036))
    field = sf_cls.from_sdf(
        pipe,
        voxel_size_mm=2.5,
        bounds_min=(-0.020, -0.020, -0.020),
        bounds_max=(0.020, 0.020, 0.020),
    )
    res_copv = solve_native_voxel_fem(
        field,
        material_id=MaterialId.CARBON_OVERWRAPPED_SS316L,
        solve_thermal=False,
        couple_thermal_strain=False,
        chamber_pressure_Pa=1.0e7,
        base_cell_size_mm=3.5,
        octree_levels=0,
        db_path=db_v4,
    )
    unwound_tensor = (
        tensor[0],
        tensor[2],
        tensor[2],
        tensor[3],
        tensor[4],
        tensor[5],
        tensor[6],
        tensor[7],
        tensor[8],
    )
    res_unwound = solve_native_voxel_fem(
        field,
        material_id=MaterialId.CARBON_OVERWRAPPED_SS316L,
        solve_thermal=False,
        couple_thermal_strain=False,
        chamber_pressure_Pa=1.0e7,
        base_cell_size_mm=3.5,
        octree_levels=0,
        orthotropic_stiffness=unwound_tensor,
        db_path=db_v4,
    )
    assert res_copv.structural_converged is True
    assert res_unwound.structural_converged is True
    assert res_copv.max_radial_deflection_m < res_unwound.max_radial_deflection_m


def test_closures_galling_helical_thread_sdf_and_brep_step(db_v4: Path, tmp_path: Path) -> None:
    """Verify threaded (galling check), radial screw ring, bolted flange & B-Rep STEP + SDF GLB."""
    req_ss_galled = DesignRequirements(
        target_avg_thrust_N=900.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSB,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        closure_type=ClosureType.THREADED_CLOSURE,
    )
    res_galled = solve_closure_mechanics(
        req_ss_galled,
        bulkhead_material_id=MaterialId.SS_316L,
        anti_seize_applied=False,
        db_path=db_v4,
    )
    assert res_galled.galling_risk is True
    assert res_galled.passed is False
    assert res_galled.engagement_length_m >= 0.010
    assert res_galled.relief_undercut_width_m > 0.0
    assert res_galled.internal_shear_area_m2 > 0.0
    assert res_galled.external_shear_area_m2 > 0.0

    res_lube = solve_closure_mechanics(
        req_ss_galled,
        bulkhead_material_id=MaterialId.SS_316L,
        anti_seize_applied=True,
        db_path=db_v4,
    )
    assert res_lube.galling_risk is False
    assert res_lube.passed is True

    # Radial screw ring & bolted flange verification + B-Rep STEP & SDF GLB generation
    for ctype in (
        ClosureType.THREADED_CLOSURE,
        ClosureType.RADIAL_SCREW_RING,
        ClosureType.BOLTED_FLANGE,
    ):
        req_c = req_ss_galled.model_copy(
            update={"casing_material_id": MaterialId.AISI_4130_CHROMOLY, "closure_type": ctype}
        )
        c_res = solve_closure_mechanics(req_c, db_path=db_v4)
        assert c_res.passed is True
        if ctype is ClosureType.RADIAL_SCREW_RING:
            assert c_res.edge_margin_m >= 2.0 * c_res.screw_diameter_m - 1e-6
        if ctype is ClosureType.BOLTED_FLANGE:
            assert c_res.bolt_preload_torque_Nm > 0.0
            assert c_res.separation_margin >= 1.25

        art = generate_closure_cad(
            c_res,
            r_inner_m=0.028,
            wall_thickness_m=0.005,
            output_dir=tmp_path / f"cad_{ctype.value}",
            build_sdf=(ctype is ClosureType.THREADED_CLOSURE),
            voxel_size_mm=1.2,
        )
        assert art.step_path.is_file()
        assert art.step_validation.is_valid_solid is True
        if ctype is ClosureType.THREADED_CLOSURE:
            assert art.glb_path is not None
            assert art.glb_path.is_file()
            assert art.vertex_count > 100

    assert HelicalThreadField is not None


def test_engine_cycles_ffsc_vs_gg_and_causal_graph(db_v4: Path) -> None:
    """Verify all 5 EngineCycle modes, FFSC cooling/Isp advantage & CausalGraph coupling."""
    results: dict[EngineCycle, Any] = {}
    for cyc in EngineCycle:
        req = DesignRequirements(
            target_avg_thrust_N=25_000.0,
            burn_time_s=12.0,
            max_outer_diameter_m=0.22,
            design_chamber_pressure_Pa=1.2e7,
            safety_factor=1.5,
            propellant_id=PropellantId.KNSO,
            casing_material_id=MaterialId.INCONEL_625,
            nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
            propulsion_regime=PropulsionRegime.LIQUID_REGEN,
            engine_cycle=cyc,
            liquid_config=LiquidEngineConfig(
                propellant_pair_id=PropellantPairId.LOX_METHANE,
                of_ratio=3.5,
                engine_cycle=cyc,
            ),
        )
        results[cyc] = solve_engine_cycle(req, db_path=db_v4)

    gg = results[EngineCycle.OPEN_CYCLE_GG]
    orsc = results[EngineCycle.CLOSED_CYCLE_ORSC]
    frsc = results[EngineCycle.CLOSED_CYCLE_FRSC]
    ffsc = results[EngineCycle.FULL_FLOW_STAGED_COMBUSTION]

    assert gg.bleed_mass_fraction > 0.01
    assert orsc.bleed_mass_fraction == 0.0
    assert frsc.bleed_mass_fraction == 0.0
    assert ffsc.bleed_mass_fraction == 0.0
    assert ffsc.ox_preburner_of is not None
    assert ffsc.fuel_preburner_of is not None
    assert ffsc.turbine_inlet_temp_K < orsc.turbine_inlet_temp_K
    assert ffsc.isp_system_s > gg.isp_system_s
    assert ffsc.total_shaft_power_W > 0.0

    # Hybrid cycle evaluation also succeeds cleanly
    hyb_req = DesignRequirements(
        target_avg_thrust_N=3000.0,
        burn_time_s=6.0,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AISI_4130_CHROMOLY,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.HYBRID,
        engine_cycle=EngineCycle.OPEN_CYCLE_GG,
        hybrid_config=HybridMotorConfig(
            propellant_pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
            of_ratio_target=2.5,
            engine_cycle=EngineCycle.OPEN_CYCLE_GG,
        ),
    )
    hyb_cyc = solve_engine_cycle(hyb_req, db_path=db_v4)
    assert hyb_cyc.total_shaft_power_W > 0.0

    # Full liquid solve wires engine_cycle + closure into CausalGraph
    liq_req = DesignRequirements(
        target_avg_thrust_N=4000.0,
        burn_time_s=6.0,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=6.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.SS_316L,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        closure_type=ClosureType.BOLTED_FLANGE,
        engine_cycle=EngineCycle.FULL_FLOW_STAGED_COMBUSTION,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_KEROSENE,
            of_ratio=2.56,
            engine_cycle=EngineCycle.FULL_FLOW_STAGED_COMBUSTION,
        ),
    )
    liq_sol = solve_liquid_bipropellant(liq_req, db_path=db_v4)
    assert liq_sol.state.closure is not None
    assert liq_sol.state.engine_cycle is not None
    graph = build_causal_graph(liq_sol, db_path=db_v4)
    assert "isp_system_s" in graph.nodes["mass_and_impulse"].outputs
    assert "closure_fos" in graph.nodes["mechanical_loads"].outputs


def test_stage38_api_catalog_preview_and_tauri_ui(db_v4: Path, tmp_path: Path) -> None:
    """Verify /api/catalog, /api/stage38/cycle-closure-preview, and polecatworks_app UI controls."""
    app = create_app(
        outputs_root=tmp_path / "api_out",
        memory_db_path=tmp_path / "api_mem.db",
        propellant_db_path=db_v4,
    )
    with TestClient(app) as client:
        cat = client.get("/api/catalog").json()
        assert len(cat["propellants"]) >= 8
        assert len(cat["propellant_pairs"]) >= 11
        assert len(cat["casing_materials"]) >= 12
        assert "FULL_FLOW_STAGED_COMBUSTION" in cat["engine_cycles"]
        assert "RADIAL_SCREW_RING" in cat["closure_types"]

        prev = client.post(
            "/api/stage38/cycle-closure-preview",
            json={
                "target_avg_thrust_N": 6000.0,
                "burn_time_s": 8.0,
                "max_outer_diameter_m": 0.14,
                "design_chamber_pressure_Pa": 1.0e7,
                "safety_factor": 1.5,
                "propellant_id": "KNPSB",
                "casing_material_id": "Maraging_Steel_C300",
                "nozzle_material_id": "Isomolded_Graphite",
                "propulsion_regime": "LIQUID_REGEN",
                "propellant_pair_id": "LOX_METHANE",
                "of_ratio": 3.5,
                "engine_cycle": "FULL_FLOW_STAGED_COMBUSTION",
                "closure_type": "THREADED_CLOSURE",
            },
        )
        assert prev.status_code == 200
        body = prev.json()
        assert body["closure"]["closure_type"] == "THREADED_CLOSURE"
        assert body["engine_cycle"]["cycle"] == "FULL_FLOW_STAGED_COMBUSTION"

    app_tsx = (REPO_ROOT / "polecatworks_app" / "src" / "App.tsx").read_text(encoding="utf-8")
    drawer_tsx = (
        REPO_ROOT / "polecatworks_app" / "src" / "components" / "AnalyticsDrawer.tsx"
    ).read_text(encoding="utf-8")
    assert "Engine Cycle" in app_tsx
    assert "Closure Type" in app_tsx
    assert "THREADED_CLOSURE" in app_tsx
    assert "RADIAL_SCREW_RING" in app_tsx
    assert "BOLTED_FLANGE" in app_tsx
    assert "FULL_FLOW_STAGED_COMBUSTION" in app_tsx
    assert "Closure &amp; Cycle Balance" in drawer_tsx
