"""Benchmarks & analytical convergence tests for Stage 27 Rust SDF Geometry Kernel."""

from __future__ import annotations

import math

import pytest
from polecat_rt.geom_sdf import benchmark_volume_convergence

from polecat_rt import (
    SDF_KERNEL_AVAILABLE,
    SdfNode,
    SparseField,
    build_blended_chamber_flange_sdf,
    build_revolved_nozzle_sdf,
)


def test_analytical_sdf_primitives_and_mat4_transforms() -> None:
    """Verify exact Euclidean SDF primitives and rigid Mat4 transforms."""
    assert SDF_KERNEL_AVAILABLE is True
    assert SdfNode is not None

    sph = SdfNode.sphere(0.020)
    assert sph.distance(0.0, 0.0, 0.0) == pytest.approx(-0.020, abs=1.0e-6)
    assert sph.distance(0.020, 0.0, 0.0) == pytest.approx(0.0, abs=1.0e-6)
    assert sph.distance(0.030, 0.0, 0.0) == pytest.approx(0.010, abs=1.0e-6)

    cyl = SdfNode.cylinder(0.015, 0.040)
    assert cyl.distance(0.015, 0.0, 0.0) == pytest.approx(0.0, abs=1.0e-6)
    assert cyl.distance(0.0, 0.0, 0.020) == pytest.approx(0.0, abs=1.0e-6)
    assert cyl.distance(0.0, 0.0, 0.0) == pytest.approx(-0.015, abs=1.0e-6)

    cone = SdfNode.cone_frustum(0.020, 0.010, 0.030)
    assert cone.distance(0.0, 0.0, -0.015) == pytest.approx(0.0, abs=1.0e-6)
    assert cone.distance(0.0, 0.0, 0.015) == pytest.approx(0.0, abs=1.0e-6)
    assert cone.distance(0.015, 0.0, 0.0) == pytest.approx(0.0, abs=5.0e-4)

    tor = SdfNode.torus(0.025, 0.005)
    assert tor.distance(0.030, 0.0, 0.0) == pytest.approx(0.0, abs=1.0e-6)
    assert tor.distance(0.025, 0.0, 0.0) == pytest.approx(-0.005, abs=1.0e-6)

    cap = SdfNode.capsule((0.0, 0.0, -0.010), (0.0, 0.0, 0.010), 0.006)
    assert cap.distance(0.0, 0.0, 0.016) == pytest.approx(0.0, abs=1.0e-6)
    assert cap.distance(0.006, 0.0, 0.0) == pytest.approx(0.0, abs=1.0e-6)

    # Translate & rotate Mat4 check (translation by +0.05 in X)
    mat_tx = [
        1.0,
        0.0,
        0.0,
        0.05,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    sph_shifted = sph.transform_mat4(mat_tx)
    assert sph_shifted.distance(0.05, 0.0, 0.0) == pytest.approx(-0.020, abs=1.0e-6)
    assert sph_shifted.distance(0.07, 0.0, 0.0) == pytest.approx(0.0, abs=1.0e-6)

    pts = sph.sample_points([(0.0, 0.0, 0.0), (0.020, 0.0, 0.0), (0.030, 0.0, 0.0)])
    assert len(pts) == 3
    assert pts[1] == pytest.approx(0.0, abs=1.0e-6)


def test_revolved_contour_primitive_solid_and_hollow_shell() -> None:
    """Verify exact revolved 1D radial contours (Rao/conical) as both solids and shells."""
    assert SparseField is not None

    # Linear conical frustum contour (r_1=18mm -> r_2=10mm over L=30mm)
    axial = [0.0, 0.015, 0.030]
    radial = [0.018, 0.014, 0.010]
    solid_cone = build_revolved_nozzle_sdf(axial, radial, interpolation="linear")
    v_exact = (math.pi * 0.030 / 3.0) * (0.018**2 + 0.018 * 0.010 + 0.010**2)
    field_cone = SparseField.from_sdf(solid_cone, voxel_size_mm=0.20)
    v_est = field_cone.estimate_volume_m3()
    assert abs(v_est - v_exact) / v_exact < 0.005

    # Cubic spline Rao nozzle shell (4 mm wall thickness around bell profile)
    z_bell = [0.0, 0.015, 0.030, 0.050, 0.075]
    r_bell = [0.022, 0.012, 0.008, 0.016, 0.024]
    bell_shell = build_revolved_nozzle_sdf(
        z_bell, r_bell, wall_thickness_m=0.004, interpolation="cubic"
    )
    # Exactly on throat curve (z=0.030, r=0.008) -> distance == -wall_thickness/2 == -0.002 m
    assert bell_shell.distance(0.008, 0.0, 0.030) == pytest.approx(-0.002, abs=2.0e-5)
    # Outer surface at +2 mm radial offset -> near 0
    assert abs(bell_shell.distance(0.010, 0.0, 0.030)) < 5.0e-4


def test_csg_and_stress_relieving_smooth_blends() -> None:
    """Verify Polynomial & Exponential SmoothUnion/SmoothSubtract stress-relief fillets."""
    assert SdfNode is not None

    cyl = SdfNode.cylinder(0.018, 0.060)
    flange = SdfNode.cylinder(0.032, 0.010).translate(0.0, 0.0, 0.025)

    sharp = cyl.union(flange)
    poly_fillet = cyl.smooth_union(flange, 0.006, mode="polynomial")
    exp_fillet = cyl.smooth_union(flange, 0.006, mode="exponential")

    # Right at the sharp 90-deg re-entrant corner (r=0.018, z=0.020), sharp=0, smooth < 0
    d_sharp = sharp.distance(0.018, 0.0, 0.020)
    d_poly = poly_fillet.distance(0.018, 0.0, 0.020)
    d_exp = exp_fillet.distance(0.018, 0.0, 0.020)
    assert abs(d_sharp) < 1.0e-6
    assert d_poly < -0.001
    assert d_exp < -0.001

    # Complete blended chamber-flange builder + smooth subtract
    chamber = build_blended_chamber_flange_sdf(blend_mode="polynomial")
    assert chamber.distance(0.0, 0.0, 0.0) > 0.020  # hollow bore is exterior
    assert chamber.distance(0.034, 0.0, 0.0) < 0.0  # inside solid wall

    block = SdfNode.cylinder(0.030, 0.030)
    bore = SdfNode.cylinder(0.010, 0.050)
    filleted_bore = block.smooth_subtract(bore, 0.004, mode="polynomial")
    # Near top edge of bore (r=0.010, z=0.015), smooth subtract rounds off material (> 0)
    assert filleted_bore.distance(0.010, 0.0, 0.015) > 0.0005


def test_sparse_narrow_band_pruning_trilinear_sampling_and_volume_convergence() -> None:
    """Verify 0.5 mm -> 0.1 mm analytical volume convergence, memory pruning & speed."""
    assert SdfNode is not None
    assert SparseField is not None

    radius = 0.020
    sphere = SdfNode.sphere(radius)
    v_sphere_exact = (4.0 / 3.0) * math.pi * (radius**3)

    conv_sph = benchmark_volume_convergence(
        sphere,
        analytical_volume_m3=v_sphere_exact,
        voxel_sizes_mm=(0.5, 0.25, 0.1),
    )
    print("\n--- Stage 27 Sphere (R=20 mm) Volume Convergence ---")
    for pt in conv_sph:
        print(
            f"h={pt.voxel_size_mm:.2f} mm | err={pt.relative_error_pct:.4f}% | "
            f"active={pt.active_brick_count}/{pt.total_domain_bricks} bricks | "
            f"interior={pt.interior_brick_count} | comp={pt.compression_ratio:.1f}x | "
            f"time={pt.build_elapsed_ms:.2f} ms"
        )

    assert conv_sph[0].relative_error_pct > conv_sph[1].relative_error_pct
    assert conv_sph[1].relative_error_pct >= conv_sph[2].relative_error_pct
    assert conv_sph[2].relative_error_pct < 0.15
    assert conv_sph[2].active_brick_count < conv_sph[2].total_domain_bricks
    assert conv_sph[2].interior_brick_count > 0
    assert conv_sph[2].compression_ratio > 5.0
    assert conv_sph[2].build_elapsed_ms < 2000.0

    # Verify Cylinder, ConeFrustum, and Torus convergence at 0.15 mm
    cyl = SdfNode.cylinder(0.015, 0.040)
    v_cyl = math.pi * (0.015**2) * 0.040
    conv_cyl = benchmark_volume_convergence(
        cyl, analytical_volume_m3=v_cyl, voxel_sizes_mm=(0.5, 0.15)
    )
    assert conv_cyl[-1].relative_error_pct < 0.25

    tor = SdfNode.torus(0.020, 0.006)
    v_tor = 2.0 * (math.pi**2) * 0.020 * (0.006**2)
    conv_tor = benchmark_volume_convergence(
        tor, analytical_volume_m3=v_tor, voxel_sizes_mm=(0.5, 0.15)
    )
    assert conv_tor[-1].relative_error_pct < 0.35

    # Trilinear sample & outward unit gradient check
    field_15 = SparseField.from_sdf(sphere, voxel_size_mm=0.15)
    assert abs(field_15.sample(0.020, 0.0, 0.0)) < 1.0e-4
    gx, gy, gz = field_15.gradient(0.020, 0.0, 0.0)
    assert gx > 0.99
    assert abs(gy) < 0.02
    assert abs(gz) < 0.02
