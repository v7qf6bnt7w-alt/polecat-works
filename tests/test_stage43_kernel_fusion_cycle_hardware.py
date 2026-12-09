"""Stage 43 verification suite: Polecat + PicoGK Kernel Fusion & Cycle Hardware Synthesis."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from polecat_rt.api.server import app
from polecat_rt.cad_bridge.kernel_router import (
    GeometryKernelMode,
    execute_dual_kernel_fusion,
    is_picogk_available,
)
from polecat_rt.config import EngineCycle, PropellantPairId
from polecat_rt.solvers.cycle_hardware import CycleHardwareRequest, synthesize_cycle_hardware


def test_variable_sweep_bishop_frames_and_clearance() -> None:
    import polecat_sk

    pts_a = [
        [0.085, 0.0, -0.025],
        [0.100, 0.018, 0.015],
        [0.090, 0.025, 0.065],
        [0.055, 0.010, 0.115],
    ]
    pts_b = [
        [-0.085, 0.0, -0.025],
        [-0.100, -0.018, 0.015],
        [-0.090, -0.025, 0.065],
        [-0.055, -0.010, 0.115],
    ]
    sw_a = polecat_sk.VariableSweepField(pts_a, [0.009] * 4, inner_radii_m=[0.006] * 4)
    sw_b = polecat_sk.VariableSweepField(pts_b, [0.009] * 4, inner_radii_m=[0.006] * 4)

    assert sw_a.total_length_m > 0.12
    assert sw_a.sample_count == 13
    assert len(sw_a.sample_beam_segments_mm()) == sw_a.sample_count - 1
    assert sw_a.distance(pts_a[1][0], pts_a[1][1], pts_a[1][2]) > 0.004
    assert sw_a.distance(pts_a[1][0] + 0.0075, pts_a[1][1], pts_a[1][2]) < 0.0
    assert sw_a.min_clearance_to_cylinder([0.0, 0.0], 0.050, -0.10, 0.10) > 0.005
    assert sw_a.min_clearance_to_sweep(sw_b) > 0.090


def test_dual_kernel_fusion_native_and_picogk_vdb_handoff(tmp_path) -> None:
    import polecat_sk

    outer = polecat_sk.SdfNode.cylinder(0.018, 0.044)
    bore = polecat_sk.SdfNode.cylinder(0.011, 0.050)
    collar = polecat_sk.SdfNode.cylinder(0.022, 0.010)
    body = outer.smooth_union(collar, 0.0018, mode="g2").subtract(bore)
    zone = polecat_sk.RefinementZone.aabb(
        "thread_band_0_02mm", [-0.014, -0.014, 0.019], [0.014, 0.014, 0.023], 0.02
    )

    qx = polecat_sk.QuasiCrystalLatticeField(
        -0.016, 0.016, 0.0185, 0.024, [0.0, 0.0], unit_cell_mm=4.5, relative_density=0.35
    )
    beams = qx.generate_lattice_beams_mm(0.65, n_circumferential=16, n_axial=4)

    native_res = execute_dual_kernel_fusion(
        body,
        name="native_chamber",
        backend_mode=GeometryKernelMode.POLECAT_NATIVE,
        refinement_zones=[zone],
        use_adaptive_octree=True,
        min_cell_size_mm=0.02,
        max_cell_size_mm=2.2,
        reconstruct_brep=True,
        evaluate_dfm=True,
    )
    rep_nat = native_res["report"]
    assert rep_nat.backend_mode == "POLECAT_NATIVE"
    assert rep_nat.octree_leaf_count > 100
    assert rep_nat.min_cell_size_mm_achieved <= 0.25
    assert rep_nat.brep_analytical_face_count >= 2
    assert rep_nat.brep_analytical_coverage_pct > 50.0

    # Zero-copy LE-bytes roundtrip
    mbuf = rep_nat.mesh_buffer()
    rt_buf = polecat_sk.ZeroCopyMeshBuffer.from_le_bytes(
        "roundtrip", mbuf.to_vertex_le_bytes(), mbuf.to_index_le_bytes()
    )
    assert rt_buf.vertex_count == mbuf.vertex_count
    assert rt_buf.triangle_count == mbuf.triangle_count

    vdb_target = tmp_path / "fused_qx.vdb"
    fusion_res = execute_dual_kernel_fusion(
        body,
        name="fusion_chamber",
        backend_mode=GeometryKernelMode.POLECAT_PICOGK_FUSION,
        refinement_zones=[zone],
        lattice_beams_mm=beams,
        use_adaptive_octree=True,
        min_cell_size_mm=0.02,
        max_cell_size_mm=2.2,
        voxel_size_mm=1.6,
        reconstruct_brep=True,
        evaluate_dfm=False,
        vdb_out_path=vdb_target,
    )
    rep_fus = fusion_res["report"]
    assert rep_fus.backend_mode == "POLECAT_PICOGK_FUSION"
    assert rep_fus.lattice_beam_count == len(beams)
    if is_picogk_available():
        assert fusion_res["picogk_native_loaded"] is True
        assert fusion_res["vdb_path"] is not None and fusion_res["vdb_path"].is_file()
        assert fusion_res["picogk_mesh"] is not None
        assert len(fusion_res["picogk_mesh"].faces) > 100
        assert len(fusion_res["mesh"].faces) > len(native_res["mesh"].faces)


@pytest.mark.parametrize(
    ("cycle", "expected_pb_count", "expected_scroll_count", "min_ducts"),
    [
        (EngineCycle.OPEN_CYCLE_GG, 1, 1, 3),
        (EngineCycle.CLOSED_CYCLE_ORSC, 1, 1, 3),
        (EngineCycle.CLOSED_CYCLE_FRSC, 1, 1, 3),
        (EngineCycle.FULL_FLOW_STAGED_COMBUSTION, 2, 2, 4),
    ],
)
def test_cycle_hardware_synthesizer_all_power_cycles(
    tmp_path,
    cycle: EngineCycle,
    expected_pb_count: int,
    expected_scroll_count: int,
    min_ducts: int,
) -> None:
    req = CycleHardwareRequest(
        engine_cycle=cycle,
        propellant_pair_id=PropellantPairId.LOX_METHANE,
        of_ratio=3.50,
        target_avg_thrust_N=25000.0,
        design_chamber_pressure_Pa=1.2e7,
        chamber_outer_radius_m=0.056,
        chamber_length_m=0.22,
        backend_mode=GeometryKernelMode.POLECAT_PICOGK_FUSION,
        voxel_size_mm=2.2,
        min_octree_cell_mm=0.02,
        max_octree_cell_mm=2.8,
        include_hx_lattice=True,
        reconstruct_brep=True,
        export_vdb=True,
        export_step=(cycle is EngineCycle.CLOSED_CYCLE_ORSC),
    )
    res = synthesize_cycle_hardware(req, output_root=tmp_path)

    assert len(res.preburners) == expected_pb_count
    assert len(res.pump_volutes) == 2
    assert len(res.turbine_scrolls) == expected_scroll_count
    assert len(res.transfer_ducts) >= min_ducts
    if cycle is EngineCycle.FULL_FLOW_STAGED_COMBUSTION:
        richness_set = {p.richness for p in res.preburners}
        assert richness_set == {"OX_RICH", "FUEL_RICH"}

    assert res.collision_free is True
    assert res.min_chamber_clearance_mm > 2.0
    assert res.min_inter_duct_clearance_mm > 2.0
    assert res.glb_path.is_file()
    assert res.triangle_count > 500
    assert res.brep_analytical_face_count >= 2
    if is_picogk_available():
        assert res.vdb_path is not None and res.vdb_path.is_file()
    if cycle is EngineCycle.CLOSED_CYCLE_ORSC:
        assert res.step_path is not None and res.step_path.is_file()


def test_cycle_hardware_fastapi_and_preserved_picogk_route() -> None:
    client = TestClient(app)

    resp = client.post(
        "/api/cycle-hardware/synthesize",
        json={
            "engine_cycle": "FULL_FLOW_STAGED_COMBUSTION",
            "propellant_pair_id": "LOX_METHANE",
            "of_ratio": 3.5,
            "target_avg_thrust_N": 25000.0,
            "design_chamber_pressure_Pa": 1.2e7,
            "backend_mode": "POLECAT_PICOGK_FUSION",
            "voxel_size_mm": 2.4,
            "include_hx_lattice": True,
            "export_vdb": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["collision_free"] is True
    assert len(data["preburners"]) == 2
    assert len(data["pump_volutes"]) == 2
    assert len(data["turbine_scrolls"]) == 2
    assert len(data["transfer_ducts"]) == 4

    glb_resp = client.get(data["glb_url"])
    assert glb_resp.status_code == 200 and len(glb_resp.content) > 1000
    if data["vdb_url"] is not None:
        vdb_resp = client.get(data["vdb_url"])
        assert vdb_resp.status_code == 200 and len(vdb_resp.content) > 100

    # Verify preserved POST /api/picogk/voxel-kernel endpoint still executes cleanly
    pico_resp = client.post(
        "/api/picogk/voxel-kernel",
        json={
            "preset": "regen_jacket_lattice",
            "kernel_mode": "HYBRID_FUSION",
            "voxel_size_mm": 2.2,
            "run_fem": False,
        },
    )
    assert pico_resp.status_code == 200, pico_resp.text
    assert pico_resp.json()["glb_url"].endswith(".glb")
