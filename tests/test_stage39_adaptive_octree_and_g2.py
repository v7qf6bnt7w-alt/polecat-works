"""Stage 39 validation: adaptive multiresolution octree, crack-free DC & G2 blending."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import pytest

from polecat_rt import (
    AdaptiveSdfTree,
    ConstantVelocityManifold,
    HelicalThreadField,
    LineModulation,
    MonolithicInjectorCrown,
    RefinementZone,
    RibbedPressureShell,
    SdfNode,
    estimate_fillet_kt,
    smin_g2,
    ssub_g2,
)


def test_quintic_g2_blending_continuity_curvatures_and_kt() -> None:
    """Verify G2 smooth-min/subtract continuity, analytic mean curvature, and Kt < 1.10."""
    k = 0.004
    eps = 1.0e-4

    def f_min(d: float) -> float:
        return smin_g2(0.0, d, k)

    def d2(d: float) -> float:
        return (f_min(d + eps) - 2.0 * f_min(d) + f_min(d - eps)) / (eps * eps)

    # Symmetry plane (a == b) & outer blend shoulder (|a - b| == k)
    assert d2(0.0) == pytest.approx(-1.0 / k, rel=0.01)
    assert abs(d2(k)) < 0.25
    assert abs(d2(k + 2.0 * eps)) < 1.0e-3
    assert ssub_g2(-0.002, 0.010, k) == pytest.approx(-0.002, abs=1.0e-6)

    kt_g2 = estimate_fillet_kt(0.0012, 0.0040, "quintic_g2")
    kt_poly = estimate_fillet_kt(0.0012, 0.0040, "polynomial")
    assert kt_g2 < 1.10
    assert kt_g2 < kt_poly

    sdf_cls = cast(Any, SdfNode)
    sph = sdf_cls.sphere(0.025)
    assert sph.mean_curvature(0.025, 0.0, 0.0, 4.0e-4) == pytest.approx(1.0 / 0.025, rel=0.01)

    chamber = sdf_cls.cylinder(0.022, 0.060)
    flange = sdf_cls.cylinder(0.036, 0.010).translate(0.0, 0.0, 0.025)
    blended = chamber.smooth_union_g2(flange, 0.003)
    carved = blended.smooth_subtract_g2(sdf_cls.cylinder(0.018, 0.080), 0.0015)
    assert carved.distance(0.020, 0.0, 0.0) < 0.0
    assert carved.distance(0.0, 0.0, 0.0) > 0.0


def test_adaptive_octree_crack_free_coarse_to_fine_mesh(tmp_path: Path) -> None:
    """Verify AdaptiveSdfTree + Ju minimal-edge DC yields watertight zero-crack STL/GLB."""
    sdf_cls = cast(Any, SdfNode)
    tree_cls = cast(Any, AdaptiveSdfTree)
    zone_cls = cast(Any, RefinementZone)

    radius = 0.024
    sphere = sdf_cls.sphere(radius)
    zone = zone_cls.aabb("hemisphere_fine", [0.0, -0.03, -0.03], [0.03, 0.03, 0.03], 0.30)

    tree = tree_cls.from_sdf(
        sphere,
        min_cell_size_mm=0.30,
        max_cell_size_mm=2.40,
        curvature_threshold_inv_m=100.0,
        refinement_zones=[zone],
        enforce_2to1_balance=True,
    )
    fine_mm = tree.leaf_cell_size_mm_at(radius, 0.0, 0.0)
    coarse_mm = tree.leaf_cell_size_mm_at(-radius, 0.0, 0.0)
    assert fine_mm is not None
    assert fine_mm <= 0.35
    assert coarse_mm is not None
    assert coarse_mm >= 1.20
    assert tree.sample(0.0, 0.0, 0.0) < 0.0

    mesh = tree.extract_mesh()
    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0
    assert mesh.euler_characteristic == 2

    exact_vol = (4.0 / 3.0) * math.pi * (radius**3)
    assert mesh.volume_m3 == pytest.approx(exact_vol, rel=0.015)

    stl_path = tmp_path / "adaptive_sphere.stl"
    glb_path = tmp_path / "adaptive_sphere.glb"
    mesh.export_stl(stl_path)
    mesh.export_glb(glb_path)
    assert stl_path.stat().st_size == 84 + 50 * mesh.triangle_count
    assert glb_path.read_bytes()[:4] == b"glTF"


def test_thread_zone_injector_zones_and_g2_aerospace_shapes() -> None:
    """Verify thread/injector RefinementZones span 0.02-2.5 mm & G2 aerospace shapes."""
    sdf_cls = cast(Any, SdfNode)
    tree_cls = cast(Any, AdaptiveSdfTree)

    thread_obj = cast(Any, HelicalThreadField)(
        z_min_m=0.005,
        z_max_m=0.020,
        major_radius_m=0.026,
        pitch_m=0.0015,
        is_internal=True,
        unj_root_fillet=True,
        relief_undercut_width_m=0.002,
        relief_depth_m=0.0004,
    )
    sleeve = sdf_cls.cylinder(0.032, 0.050).translate(0.0, 0.0, 0.025)
    body = sleeve.intersect(
        thread_obj.as_sdf().union(sdf_cls.cylinder(0.035, 0.030).translate(0.0, 0.0, 0.035))
    )
    th_zone = thread_obj.refinement_zone(target_cell_size_mm=0.04)
    assert th_zone.target_cell_size_mm == pytest.approx(0.04, rel=1e-4)

    # Tighten sector AABB inside the thread zone so 0.02-0.04 mm test executes rapidly
    sector_zone = cast(Any, RefinementZone).aabb(
        "thread_crest_sector",
        [0.0235, -0.003, 0.009],
        [0.0275, 0.003, 0.013],
        0.025,
    )
    tree = tree_cls.from_sdf(
        body,
        min_cell_size_mm=0.025,
        max_cell_size_mm=2.5,
        curvature_threshold_inv_m=150.0,
        curvature_angle_tol=0.25,
        refinement_zones=[sector_zone],
        enforce_2to1_balance=False,
        max_nodes=1_500_000,
    )
    assert tree.min_leaf_cell_size_mm <= 0.04
    assert tree.max_leaf_cell_size_mm >= 1.25
    assert tree.compression_ratio > 100.0

    # Injector crown RefinementZones & G2-blended aerospace generators
    crown = cast(Any, MonolithicInjectorCrown)()
    zones = crown.refinement_zones(orifice_target_cell_mm=0.04)
    assert len(zones) >= 2
    assert any("orifice" in z.name for z in zones)

    manifold = cast(Any, ConstantVelocityManifold)(
        z_center_m=0.02,
        r_major_m=0.030,
        area_inlet_m2=6.0e-5,
        inlet_phi_rad=0.0,
        min_area_fraction=0.20,
    )
    assert manifold.area_at_phi(0.0) > manifold.area_at_phi(math.pi)
    line_mod = cast(Any, LineModulation).constant(0.004)
    shell = cast(Any, RibbedPressureShell)(
        z_coords_m=[0.0, 0.08],
        r_inner_m=[0.025, 0.025],
        wall_thickness=line_mod,
        n_ribs=8,
        rib_height_m=0.002,
        rib_width_m=0.0025,
        helix_angle_deg=20.0,
        blend_k_m=0.0012,
    )
    assert shell.distance(0.027, 0.0, 0.04) < 0.0
    assert shell.distance(0.015, 0.0, 0.04) > 0.0
