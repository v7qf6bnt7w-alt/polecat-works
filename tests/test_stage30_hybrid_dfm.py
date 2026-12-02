"""Tests for Stage 30 SDF DFM Analyzer, Hybrid B-Rep+SDF Compiler, Gmsh/CalculiX FEA, & GUI."""

from __future__ import annotations

import json
import math
import struct
import zipfile
from pathlib import Path

import trimesh
from PySide6.QtWidgets import QApplication

from polecat import (
    GeometryKernel,
    SdfNode,
    SparseField,
    build_revolved_nozzle_sdf,
    compile_hybrid_engine,
    export_hybrid_manufacturing_bundle,
    validate_step_file,
)
from polecat.gui.main_window import PolecatMainWindow
from polecat.gui.viewport_3d import VIEWPORT_MODES


def test_sdf_dfm_build_angle_overhang_and_glb_attributes(tmp_path: Path) -> None:
    """Narrow-band overhang analysis flags horizontal ledges and exports colored GLB."""
    assert SdfNode is not None
    assert SparseField is not None

    # 1. Self-supporting upright cylinder (flat base ignored on build plate)
    cyl = SdfNode.cylinder(0.018, 0.040)
    cyl_field = SparseField.from_sdf(cyl, voxel_size_mm=0.60, padding_voxels=4.0)
    cyl_dfm = cyl_field.analyze_dfm(
        build_dir=(0.0, 0.0, 1.0),
        max_overhang_angle_deg=45.0,
        min_wall_mm=0.70,
    )
    assert cyl_dfm.overhang_area_pct < 0.5
    assert cyl_dfm.total_surface_area_mm2 > 5000.0

    # 2. T-flange assembly with elevated 90-deg horizontal ceiling
    stem = SdfNode.cylinder(0.012, 0.040)
    top_flange = SdfNode.cylinder(0.030, 0.010).translate(0.0, 0.0, 0.015)
    t_part = stem.union(top_flange)
    t_field = SparseField.from_sdf(t_part, voxel_size_mm=0.60, padding_voxels=4.0)
    t_dfm = t_field.analyze_dfm(
        build_dir=(0.0, 0.0, 1.0),
        max_overhang_angle_deg=45.0,
        min_wall_mm=0.70,
    )
    assert t_dfm.overhang_area_pct > 10.0
    assert t_dfm.max_overhang_angle_deg_observed > 80.0
    assert t_dfm.passed is False

    # Export overhang-colored GLB and verify _OVERHANG_SEVERITY + COLOR_0 attributes
    t_mesh = t_field.extract_mesh()
    sev = t_mesh.compute_overhang_severity(build_dir=(0.0, 0.0, 1.0), max_overhang_angle_deg=45.0)
    assert len(sev) == t_mesh.vertex_count
    assert max(sev) > 0.9
    assert min(sev) == 0.0

    glb_path = tmp_path / "t_flange_overhang.glb"
    t_mesh.export_overhang_glb(glb_path, severities=sev)
    raw = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", raw, 12)[0]
    gltf_json = json.loads(raw[20 : 20 + json_len].decode("utf-8").strip())
    attrs = gltf_json["meshes"][0]["primitives"][0]["attributes"]
    assert "COLOR_0" in attrs
    assert "_OVERHANG_SEVERITY" in attrs

    loaded = trimesh.load(glb_path, force="mesh")
    assert len(loaded.faces) == t_mesh.triangle_count
    assert loaded.visual.vertex_colors is not None


def test_sdf_dfm_min_wall_thickness_raymarch() -> None:
    """Inward ray-marching accurately distinguishes 3.0 mm shells from 0.50 mm thin walls."""
    assert SdfNode is not None
    assert SparseField is not None

    thick_shell = SparseField.from_sdf(
        SdfNode.cylinder(0.020, 0.040), voxel_size_mm=0.45, padding_voxels=5.0
    ).hollow_body(3.0)
    thick_dfm = thick_shell.analyze_dfm(min_wall_mm=0.70)
    assert thick_dfm.wall_samples_evaluated > 500
    assert thick_dfm.p01_wall_thickness_mm >= 2.4
    assert thick_dfm.thin_wall_area_pct < 1.0

    thin_shell = SparseField.from_sdf(
        SdfNode.cylinder(0.015, 0.028), voxel_size_mm=0.22, padding_voxels=5.0
    ).hollow_body(0.50)
    thin_dfm = thin_shell.analyze_dfm(min_wall_mm=0.70)
    assert thin_dfm.wall_samples_evaluated > 500
    assert thin_dfm.min_wall_thickness_mm < 0.70
    assert thin_dfm.p01_wall_thickness_mm < 0.70
    assert thin_dfm.thin_wall_area_pct > 50.0
    assert thin_dfm.passed is False


def test_sdf_dfm_trapped_powder_flood_fill() -> None:
    """Parallel exterior flood-fill isolates trapped cavities while passing drained shells."""
    assert SdfNode is not None
    assert SparseField is not None

    # 1. Sealed hollow cylinder encloses a trapped internal void
    sealed = SparseField.from_sdf(
        SdfNode.cylinder(0.018, 0.036), voxel_size_mm=0.60, padding_voxels=5.0
    ).hollow_body(3.0)
    sealed_dfm = sealed.analyze_dfm(min_wall_mm=0.70)
    assert sealed_dfm.has_trapped_powder is True
    assert sealed_dfm.trapped_pocket_count == 1
    expected_cavity_mm3 = math.pi * (15.0**2) * 30.0
    assert (
        abs(sealed_dfm.trapped_void_volume_mm3 - expected_cavity_mm3) / expected_cavity_mm3 < 0.12
    )
    assert sealed_dfm.passed is False

    # 2. Vented/open-ended hollow nozzle has full powder drainage (0 trapped pockets)
    axial_z = [-0.040, -0.015, 0.0, 0.020, 0.045]
    outer_r = [0.024, 0.024, 0.015, 0.021, 0.026]
    outer = build_revolved_nozzle_sdf(axial_z, outer_r, wall_thickness_m=None)
    inner = build_revolved_nozzle_sdf(
        [-0.055, *axial_z, 0.060],
        [0.0205, 0.0205, 0.0205, 0.0115, 0.0175, 0.0225, 0.0225],
        wall_thickness_m=None,
    )
    open_nozzle = SparseField.from_sdf(
        outer.subtract(inner), voxel_size_mm=0.60, padding_voxels=4.0
    )
    open_dfm = open_nozzle.analyze_dfm(min_wall_mm=0.70)
    assert open_dfm.has_trapped_powder is False
    assert open_dfm.trapped_pocket_count == 0
    assert open_dfm.exterior_reachable_void_fraction > 0.999


def test_hybrid_compiler_kernels_brep_step_and_gmsh_calculix_fea(tmp_path: Path) -> None:
    """compile_hybrid_engine produces SDF STL/GLB + build123d STEP + live Gmsh/CalculiX FEA."""
    hybrid_res = compile_hybrid_engine(
        kernel=GeometryKernel.HYBRID_POLECAT_SDF_BREP,
        output_dir=tmp_path / "hybrid",
        voxel_size_mm=1.05,
        n_channels=16,
        tpms_type="gyroid",
        min_wall_mm=0.70,
        run_calculix_fea=True,
        chamber_pressure_Pa=5.0e6,
    )
    assert hybrid_res.kernel == GeometryKernel.HYBRID_POLECAT_SDF_BREP
    assert "regen_chamber_jacket" in hybrid_res.sdf_stl_paths
    assert "tpms_injector_core" in hybrid_res.sdf_stl_paths
    assert "gimbal_lattice_cage" in hybrid_res.sdf_stl_paths
    assert "cnc_interfaces_assembly" in hybrid_res.step_paths
    assert hybrid_res.primary_dfm is not None
    assert hybrid_res.primary_dfm.has_trapped_powder is False

    for step_p in hybrid_res.step_paths.values():
        assert validate_step_file(step_p).is_valid_solid is True

    fea = hybrid_res.fea_result
    assert fea is not None
    assert fea.converged is True
    assert fea.tet_element_count > 1000
    assert fea.S_vm_max_Pa > 1.0e7
    assert fea.max_temp_K > 600.0
    assert fea.max_radial_deflection_m > 0.0

    bundle = export_hybrid_manufacturing_bundle(hybrid_res)
    assert bundle.zip_path.is_file()
    with zipfile.ZipFile(bundle.zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "hybrid_manifest.json" in names
        assert "sdf_dfm_report.json" in names
        assert any(n.endswith(".step") for n in names)
        assert any(n.endswith("_overhang.glb") for n in names)

    pure_res = compile_hybrid_engine(
        kernel=GeometryKernel.PURE_POLECAT_SDF,
        output_dir=tmp_path / "pure_sdf",
        voxel_size_mm=1.10,
        run_calculix_fea=False,
    )
    assert "pure_sdf_mounting_flange" in pure_res.sdf_stl_paths
    assert len(pure_res.step_paths) == 0

    classic_res = compile_hybrid_engine(
        kernel=GeometryKernel.CLASSIC_BREP,
        output_dir=tmp_path / "classic_brep",
        run_calculix_fea=False,
    )
    assert len(classic_res.sdf_stl_paths) == 0
    assert "interfaces_assembly" in classic_res.step_paths


def test_workstation_gui_geometry_kernel_selector_and_overhang_viewport(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """PolecatMainWindow exposes Geometry Kernel selector and renders DFM overhang in 3D."""
    import os

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    _ = monkeypatch

    app = QApplication.instance() or QApplication([])
    assert "overhang" in VIEWPORT_MODES

    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_stage30",
        memory_db_path=tmp_path / "mem.db",
    )
    items = [
        win.geometry_kernel_combo.itemText(i) for i in range(win.geometry_kernel_combo.count())
    ]
    assert items == [
        GeometryKernel.HYBRID_POLECAT_SDF_BREP.value,
        GeometryKernel.PURE_POLECAT_SDF.value,
        GeometryKernel.CLASSIC_BREP.value,
    ]

    win.set_geometry_kernel(GeometryKernel.PURE_POLECAT_SDF)
    assert win.current_geometry_kernel() == GeometryKernel.PURE_POLECAT_SDF

    win.set_geometry_kernel(GeometryKernel.HYBRID_POLECAT_SDF_BREP)
    res = win.compile_active_geometry_kernel(voxel_size_mm=1.15, run_calculix_fea=False)
    assert res.kernel == GeometryKernel.HYBRID_POLECAT_SDF_BREP
    assert win.viewport_3d.active_mode == "overhang"
    assert "dfm_overhang_mesh" in win.viewport_3d.named_actor_names

    z_bundle = win.export_hybrid_bundle(tmp_path / "gui_export")
    assert z_bundle is not None
    assert z_bundle.zip_path.is_file()

    win.close()
    app.processEvents()
