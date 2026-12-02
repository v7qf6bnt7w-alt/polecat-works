"""Stage 31 tests: CNC Turning/Grooving G-Code compiler, LPBF SDF slicer & 3D CAM overlay."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from polecat.cad.generator import MotorCADSpec, derive_motor_cad_spec
from polecat.cad.voxel_kernel import build_regen_cooling_jacket_sdf
from polecat.cam import (
    CAM_KERNEL_AVAILABLE,
    build_cam_overlay_bundle,
    compile_motor_cnc_turn_pack,
    export_cam_slice_pack,
    slice_sdf_for_lpbf,
)
from polecat.config import DesignRequirements, EngineState, MaterialId, PropellantId
from polecat.geom_sdf import SparseField
from polecat.gui.main_window import PolecatMainWindow
from polecat.solvers.ballistics_1d import solve_ballistics_1d


def _sample_motor_spec() -> tuple[EngineState, MotorCADSpec]:
    req = DesignRequirements(
        target_avg_thrust_N=260.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )
    sol = solve_ballistics_1d(req)
    return sol.state, derive_motor_cad_spec(sol.state, nozzle_contour="rao_parabolic")


@pytest.mark.parametrize("dialect", ["linuxcnc", "fanuc"])
def test_cnc_lathe_motor_pack_linuxcnc_and_fanuc(
    tmp_path: Path,
    dialect: str,
) -> None:
    """Verify collision-free CNC G-code generation across all 4 axisymmetric parts."""
    assert CAM_KERNEL_AVAILABLE
    _state, spec = _sample_motor_spec()
    pack = compile_motor_cnc_turn_pack(
        spec,
        output_dir=tmp_path / dialect,
        dialect=dialect,  # type: ignore[arg-type]
        r_nose_mm=0.4,
        depth_of_cut_mm=1.0,
    )

    assert set(pack.programs.keys()) == {"casing", "nozzle", "forward_bulkhead", "aft_ring"}
    assert pack.total_collision_count == 0
    assert pack.total_cycle_time_s > 5.0
    assert pack.peak_cutting_force_n > 10.0

    for part_name, prog in pack.programs.items():
        ngc_path = pack.ngc_paths[part_name]
        assert ngc_path.is_file()
        text = ngc_path.read_text(encoding="utf-8")
        assert len(text) > 100
        assert prog.line_count > 10
        assert prog.collision_count == 0
        assert prog.estimated_cycle_time_s > 0.0
        assert "G96" in text

    assert "G75" in pack.programs["casing"].gcode
    assert "G75" in pack.programs["nozzle"].gcode
    assert "G75" in pack.programs["forward_bulkhead"].gcode
    assert "G76" in pack.programs["forward_bulkhead"].gcode

    nozzle_comp = pack.programs["nozzle"].compensated_id_profile_zr_mm
    assert len(nozzle_comp) > 12
    # Check Rao parabolic bore minimum radius matches throat plus TNRC radial check
    min_r_comp = min(r for _, r in nozzle_comp)
    assert min_r_comp < spec.r_throat_m * 1e3 + 0.5
    assert min_r_comp > spec.r_throat_m * 1e3 - 0.6


def test_lpbf_zero_tessellation_sdf_slicer_cli_and_svg(tmp_path: Path) -> None:
    """Slice a helical regenerative cooling chamber SparseField directly into CLI & SVG."""
    assert SparseField is not None
    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        [0.0, 0.03, 0.06, 0.08, 0.11],
        [0.022, 0.022, 0.011, 0.014, 0.024],
        n_channels=16,
        channel_width_m=0.0024,
        channel_height_m=0.0020,
        inner_liner_thickness_m=0.0018,
        outer_closeout_thickness_m=0.0020,
        helix_angle_deg=[15.0, 25.0, 32.0, 24.0, 16.0],
        inlet_manifold_width_m=0.005,
        inlet_manifold_height_m=0.0025,
        outlet_manifold_width_m=0.005,
        outlet_manifold_height_m=0.0025,
    )
    field = SparseField.from_sdf(jacket_sdf, voxel_size_mm=0.80, padding_voxels=4.0)

    cli_path = tmp_path / "regen_chamber.cli"
    svg_path = tmp_path / "layer_mid.svg"
    res = slice_sdf_for_lpbf(
        field,
        layer_height_mm=0.08,
        hatch_spacing_mm=0.22,
        beam_offset_mm=0.05,
        contour_count=2,
        hatch_rotation_deg=67.0,
        z_min_mm=18.0,
        z_max_mm=42.0,
        max_layers=12,
        output_cli_path=cli_path,
        preview_svg_path=svg_path,
    )

    assert res.stack.layer_count >= 6
    assert res.stack.total_domain_layers > res.stack.layer_count
    assert res.stack.slice_elapsed_ms >= 0.0
    assert cli_path.is_file()
    assert svg_path.is_file()

    mid_summary = res.stack.layer_summary(res.preview_layer_index)
    assert int(mid_summary["outer_contour_count"]) >= 1
    assert int(mid_summary["inner_contour_count"]) >= 4
    assert int(mid_summary["secondary_contour_count"]) >= 1
    assert int(mid_summary["hatch_count"]) >= 10
    assert float(mid_summary["contour_length_mm"]) > 20.0
    assert float(mid_summary["hatch_length_mm"]) > 20.0

    s0 = res.stack.layer_summary(0)
    s1 = res.stack.layer_summary(1)
    idx_delta = int(s1["layer_index"]) - int(s0["layer_index"])
    expected_angle_diff = (idx_delta * 67.0) % 180.0
    angle_diff = (float(s1["hatch_angle_deg"]) - float(s0["hatch_angle_deg"])) % 180.0
    assert abs(angle_diff - expected_angle_diff) < 1.0e-3

    cli_text = cli_path.read_text(encoding="utf-8")
    assert "$$HEADERSTART" in cli_text
    assert "$$LAYER/" in cli_text
    assert "$$POLYLINE/" in cli_text
    assert "$$HATCHES/" in cli_text

    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "<polygon" in svg_text
    assert "<line" in svg_text
    assert 'stroke="#10B981"' in svg_text
    assert 'stroke="#EF4444"' in svg_text


def test_gui_cam_toolpath_overlay_and_export_pack(tmp_path: Path) -> None:
    """Verify 3D 'CAM & Toolpath' viewport overlay and ZIP G-Code / CLI slice pack export."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=tmp_path / "mem.db",
    )
    try:
        bundle = win.preview_cam_toolpaths(
            dialect="linuxcnc",
            layer_height_mm=0.10,
            max_lpbf_layers=10,
            voxel_size_mm=1.0,
        )
        assert bundle.cnc_pack.total_collision_count == 0
        assert win.viewport_3d.active_mode == "cam_toolpath"

        actor_names = set(win.viewport_3d.named_actor_names)
        assert "cam_ghost_assembly" in actor_names
        assert "cam_rapid_moves" in actor_names
        assert "cam_feed_cuts" in actor_names
        assert "cam_special_cycles" in actor_names
        assert "cam_lpbf_scan_layers" in actor_names

        pack = win.export_cam_toolpath_pack(tmp_path / "cam_export", dialect="linuxcnc")
        assert pack.zip_path.is_file()
        assert pack.manifest_path.is_file()
        assert pack.file_count >= 6

        manifest = json.loads(pack.manifest_path.read_text(encoding="utf-8"))
        assert manifest["dialect"] == "linuxcnc"
        assert int(manifest["total_collision_count"]) == 0
        assert int(manifest["lpbf_slice_count"]) >= 4

        with zipfile.ZipFile(pack.zip_path, "r") as zf:
            names = set(zf.namelist())
        assert "cam_manifest.json" in names
        assert "gcode/casing_linuxcnc.ngc" in names
        assert "gcode/nozzle_linuxcnc.ngc" in names
        assert "gcode/forward_bulkhead_linuxcnc.ngc" in names
        assert "gcode/aft_ring_linuxcnc.ngc" in names
        assert "lpbf/regen_chamber.cli" in names
        assert "lpbf/layer_preview.svg" in names
    finally:
        win.close()
        app.processEvents()


def test_direct_build_cam_overlay_bundle_roundtrip(tmp_path: Path) -> None:
    """Direct API smoke check on build_cam_overlay_bundle + export_cam_slice_pack."""
    state, spec = _sample_motor_spec()
    bundle = build_cam_overlay_bundle(
        spec,
        output_dir=tmp_path / "cam_bundle",
        state=state,
        dialect="fanuc",
        layer_height_mm=0.10,
        max_lpbf_layers=8,
        voxel_size_mm=1.0,
    )
    assert bundle.lpbf_result.stack.layer_count >= 4
    pack = export_cam_slice_pack(bundle, output_dir=tmp_path / "pack")
    assert pack.zip_path.is_file()
    assert pack.file_count >= 6
