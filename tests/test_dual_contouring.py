"""Tests for Stage 28 Eikonal re-initialization, morphological offsets, and Dual Contouring."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

from polecat_rt import (
    SDF_KERNEL_AVAILABLE,
    SdfNode,
    SparseField,
    build_revolved_nozzle_sdf,
    extracted_mesh_to_numpy,
    extracted_mesh_to_trimesh,
)


def _triangle_normals(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    unit_normals = cross / np.maximum(norms, 1.0e-12)
    centroids = (v0 + v1 + v2) / 3.0
    return unit_normals, centroids


def test_eikonal_reinitialization_restores_unit_gradient() -> None:
    """Distorted non-Eikonal SDF recovers |grad(phi)| ~= 1.0 and preserves zero isosurface."""
    assert SDF_KERNEL_AVAILABLE is True
    assert SdfNode is not None
    assert SparseField is not None

    radius_m = 0.024
    sphere = SdfNode.sphere(radius_m)
    base_field = SparseField.from_sdf(sphere, voxel_size_mm=0.45, padding_voxels=6.0)
    assert 0.96 <= base_field.mean_surface_gradient_norm() <= 1.04

    warped = base_field.warp_values(linear_scale=2.5, radial_quadratic_warp=450.0)
    warped_grad = warped.mean_surface_gradient_norm()
    assert warped_grad > 2.0

    reinit = warped.reinitialize_eikonal(max_iters=6)
    reinit_grad = reinit.mean_surface_gradient_norm()
    assert 0.95 <= reinit_grad <= 1.05

    # Interface position must stay anchored at r = 0.024 m.
    assert abs(reinit.sample(radius_m, 0.0, 0.0)) < 5.0e-4
    assert abs(reinit.sample(0.0, radius_m, 0.0)) < 5.0e-4
    analytical_vol = (4.0 / 3.0) * math.pi * (radius_m**3)
    rel_vol_err = abs(reinit.estimate_volume_m3() - analytical_vol) / analytical_vol
    assert rel_vol_err < 0.015


def test_morphological_offset_shell_and_hollow_body_accuracy() -> None:
    """offset_shell and hollow_body produce exact dimensional wall thicknesses."""
    assert SdfNode is not None
    assert SparseField is not None

    r0 = 0.020
    h0 = 0.050
    cyl = SdfNode.cylinder(r0, h0)
    field = SparseField.from_sdf(cyl, voxel_size_mm=0.40, padding_voxels=6.0)

    # +2.0 mm outward offset -> cylinder r = 0.022 m, h = 0.054 m (ignoring micro corner rounding)
    expanded = field.offset_shell(2.0)
    vol_exp_ref = math.pi * (0.022**2) * 0.054
    assert abs(expanded.estimate_volume_m3() - vol_exp_ref) / vol_exp_ref < 0.02
    assert expanded.sample(0.0219, 0.0, 0.0) < 5.0e-4

    # -2.0 mm inward erosion -> cylinder r = 0.018 m, h = 0.046 m
    eroded = field.offset_shell(-2.0)
    vol_ero_ref = math.pi * (0.018**2) * 0.046
    assert abs(eroded.estimate_volume_m3() - vol_ero_ref) / vol_ero_ref < 0.02
    assert eroded.sample(0.0190, 0.0, 0.0) > 5.0e-4

    # Exact 3.0 mm hollow pressure-vessel wall around original outer boundary
    wall_mm = 3.0
    hollow = field.hollow_body(wall_mm)
    r_in = r0 - wall_mm * 1.0e-3
    h_in = h0 - 2.0 * wall_mm * 1.0e-3
    vol_hollow_ref = math.pi * (r0**2 * h0 - r_in**2 * h_in)

    assert abs(hollow.estimate_volume_m3() - vol_hollow_ref) / vol_hollow_ref < 0.02
    # Center is empty hollow cavity (phi > 0); mid-wall (r = 18.5 mm) is solid (phi < 0).
    assert hollow.sample(0.0, 0.0, 0.0) > 0.0
    assert hollow.sample(0.0185, 0.0, 0.0) < -5.0e-4

    mesh = hollow.extract_mesh()
    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0
    # Sealed hollow cylinder = two disconnected genus-0 closed surfaces (chi = 2 + 2 = 4).
    assert mesh.euler_characteristic == 4
    assert abs(mesh.volume_m3 - vol_hollow_ref) / vol_hollow_ref < 0.02


def test_dual_contouring_sharp_flanged_cylinder_and_angle_preservation() -> None:
    """Dual Contouring extracts a watertight sharp-edged flanged cylinder (< 1.5 deg error)."""
    assert SdfNode is not None
    assert SparseField is not None

    # Shaft cylinder (r=22mm, z in [-30, +30]mm) unioned with flange (r=32mm, z in [+16, +30]mm)
    shaft = SdfNode.cylinder(0.022, 0.060)
    flange = SdfNode.cylinder(0.032, 0.014).translate(0.0, 0.0, 0.023)
    assembly = shaft.union(flange)

    field = SparseField.from_sdf(assembly, voxel_size_mm=0.45, padding_voxels=6.0)
    mesh = field.extract_mesh()

    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0
    assert mesh.euler_characteristic == 2
    assert mesh.triangle_count > 1000

    analytical_vol = math.pi * (0.022**2 * 0.046 + 0.032**2 * 0.014)
    assert abs(mesh.volume_m3 - analytical_vol) / analytical_vol < 0.015

    arrays = extracted_mesh_to_numpy(mesh)
    normals, centroids = _triangle_normals(arrays.vertices, arrays.triangles)

    # Top flat flange face at z = +0.030 m
    top_mask = (centroids[:, 2] > 0.0297) & (np.hypot(centroids[:, 0], centroids[:, 1]) < 0.0315)
    assert np.count_nonzero(top_mask) > 50
    top_dots = np.clip(normals[top_mask, 2], -1.0, 1.0)
    top_err_deg = float(np.degrees(np.mean(np.arccos(top_dots))))
    assert top_err_deg < 1.5

    # Flange outer radial rim at r = 0.032 m, z in [0.017, 0.029]
    radii = np.hypot(centroids[:, 0], centroids[:, 1])
    rim_mask = (radii > 0.0316) & (centroids[:, 2] > 0.0170) & (centroids[:, 2] < 0.0290)
    assert np.count_nonzero(rim_mask) > 50
    radial_dirs = centroids[rim_mask, :2] / radii[rim_mask, None]
    rim_dots = np.clip(
        normals[rim_mask, 0] * radial_dirs[:, 0] + normals[rim_mask, 1] * radial_dirs[:, 1],
        -1.0,
        1.0,
    )
    rim_err_deg = float(np.degrees(np.mean(np.arccos(rim_dots))))
    assert rim_err_deg < 1.5

    # Verify mean corner dihedral angle between rim and top cap matches 90 deg within < 1.5 deg
    mean_top = np.mean(normals[top_mask], axis=0)
    mean_top /= np.linalg.norm(mean_top)
    # Check an angular sector around +X for local dihedral orthogonality
    x_sector = rim_mask & (centroids[:, 0] > 0.030) & (np.abs(centroids[:, 1]) < 0.005)
    assert np.count_nonzero(x_sector) > 5
    mean_rim_x = np.mean(normals[x_sector], axis=0)
    mean_rim_x /= np.linalg.norm(mean_rim_x)
    corner_angle_deg = float(
        np.degrees(np.arccos(np.clip(np.dot(mean_top, mean_rim_x), -1.0, 1.0)))
    )
    assert abs(corner_angle_deg - 90.0) < 1.5


def test_hollow_nozzle_dual_contouring_and_trimesh_stl_glb_roundtrip(tmp_path: Path) -> None:
    """Watertight hollow de Laval nozzle exports cleanly to STL & GLB and loads in trimesh."""
    assert SparseField is not None

    axial_z = [-0.045, -0.020, 0.0, 0.022, 0.050]
    outer_r = [0.025, 0.025, 0.015, 0.022, 0.027]
    outer = build_revolved_nozzle_sdf(
        axial_z,
        outer_r,
        wall_thickness_m=None,
        interpolation="cubic",
        axis_is_x=False,
    )
    inner_z = [-0.060, -0.045, -0.020, 0.0, 0.022, 0.050, 0.065]
    inner_r = [0.022, 0.022, 0.022, 0.012, 0.019, 0.024, 0.024]
    inner = build_revolved_nozzle_sdf(
        inner_z,
        inner_r,
        wall_thickness_m=None,
        interpolation="cubic",
        axis_is_x=False,
    )
    hollow_field = SparseField.from_sdf(
        outer.subtract(inner), voxel_size_mm=0.45, padding_voxels=6.0
    )
    mesh = hollow_field.extract_mesh()

    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0
    # A through-bore hollow nozzle is topologically a genus-1 thick tube (chi == 0).
    assert mesh.euler_characteristic == 0
    assert mesh.volume_m3 > 0.0

    # Sharp nozzle exit lip planar check at z = +0.050 m
    arrays = extracted_mesh_to_numpy(mesh)
    normals, centroids = _triangle_normals(arrays.vertices, arrays.triangles)
    radii = np.hypot(centroids[:, 0], centroids[:, 1])
    exit_lip_mask = (centroids[:, 2] > 0.0497) & (radii > 0.0244) & (radii < 0.0266)
    assert np.count_nonzero(exit_lip_mask) > 20
    exit_lip_err_deg = float(
        np.degrees(np.mean(np.arccos(np.clip(normals[exit_lip_mask, 2], -1.0, 1.0))))
    )
    assert exit_lip_err_deg < 1.5

    # In-memory Trimesh conversion
    tm = extracted_mesh_to_trimesh(mesh)
    assert tm.is_watertight is True
    assert abs(tm.volume - mesh.volume_m3) / mesh.volume_m3 < 1.0e-5

    # Export binary STL and reload via trimesh
    stl_path = tmp_path / "hollow_nozzle.stl"
    stl_bytes_written = mesh.export_stl(stl_path)
    assert stl_bytes_written == 84 + 50 * mesh.triangle_count
    stl_loaded = trimesh.load(stl_path, force="mesh")
    assert len(stl_loaded.faces) == mesh.triangle_count
    assert stl_loaded.is_watertight is True

    # Export glTF 2.0 GLB and reload via trimesh
    glb_path = tmp_path / "hollow_nozzle.glb"
    glb_bytes_written = mesh.export_glb(glb_path)
    assert glb_bytes_written > 100
    glb_loaded = trimesh.load(glb_path, force="mesh")
    assert len(glb_loaded.faces) == mesh.triangle_count
    assert glb_loaded.is_watertight is True
