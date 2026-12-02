"""Tests for Stage 29 aerospace SDF primitives (Helical channels, Lattice BVH, TPMS, Viewport)."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtWidgets import QApplication

from polecat import (
    HelicalChannelField,
    LatticeField,
    SdfNode,
    SparseField,
    TpmsField,
    build_gimbal_truss_lattice,
    build_helical_channel_field,
    build_regen_cooling_jacket_sdf,
    build_regen_tpms_preview_preset,
    build_tpms_injector_core_sdf,
)
from polecat.cad.voxel_kernel import VOXEL_AEROSPACE_AVAILABLE, TpmsKind
from polecat.gui.viewport_3d import VIEWPORT_MODES, Polecat3DViewport


def test_helical_channel_field_closed_form_twist_and_leak_free_jacket() -> None:
    """HelicalChannelField computes variable-pitch twisted passages & manifolds leak-free."""
    assert VOXEL_AEROSPACE_AVAILABLE is True
    assert HelicalChannelField is not None
    assert SparseField is not None

    axial_z = [-0.045, -0.020, 0.0, 0.020, 0.045]
    r_inner = [0.024, 0.024, 0.015, 0.020, 0.025]
    helix_deg = [12.0, 22.0, 38.0, 26.0, 14.0]
    n_channels = 20

    ch_field = build_helical_channel_field(
        axial_z,
        r_inner,
        n_channels=n_channels,
        channel_width_m=[0.0026, 0.0026, 0.0020, 0.0024, 0.0028],
        channel_height_m=0.0022,
        inner_liner_thickness_m=0.0018,
        helix_angle_deg=helix_deg,
        inlet_manifold_width_m=0.006,
        inlet_manifold_height_m=0.0030,
        outlet_manifold_width_m=0.006,
        outlet_manifold_height_m=0.0030,
        manifold_blend_m=0.0007,
    )

    assert ch_field.n_channels == n_channels
    twist_in = ch_field.helix_twist_at(-0.045)
    twist_throat = ch_field.helix_twist_at(0.0)
    twist_exit = ch_field.helix_twist_at(0.045)
    assert twist_in == 0.0
    assert twist_throat > 0.2
    assert twist_exit > twist_throat

    # Rotational periodicity: stepping theta by 2*pi/N preserves exact channel SDF distance.
    z_q = 0.005
    r_q = 0.019
    dtheta_pitch = 2.0 * math.pi / n_channels
    d0 = ch_field.distance(r_q, 0.0, z_q)
    d1 = ch_field.distance(r_q * math.cos(dtheta_pitch), r_q * math.sin(dtheta_pitch), z_q)
    d5 = ch_field.distance(r_q * math.cos(5 * dtheta_pitch), r_q * math.sin(5 * dtheta_pitch), z_q)
    assert abs(d0 - d1) < 1.0e-5
    assert abs(d0 - d5) < 1.0e-5

    # Channel center along twisted locus at throat (z=0): r_mid = 0.015 + 0.0018 + 0.0011 = 0.0179 m
    r_mid_throat = 0.015 + 0.0018 + 0.0011
    th = twist_throat
    assert (
        ch_field.distance(r_mid_throat * math.cos(th), r_mid_throat * math.sin(th), 0.0) < -5.0e-4
    )

    # Annular inlet & outlet manifolds are open around full 360 deg circumference
    r_in_man = 0.024 + 0.0018 + 0.0015
    assert ch_field.distance(r_in_man, 0.0, -0.042) < -5.0e-4
    assert ch_field.distance(0.0, r_in_man, -0.042) < -5.0e-4

    # Subtracted cooling jacket preserves solid inner liner and outer closeout (no leaks)
    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        axial_z,
        r_inner,
        n_channels=n_channels,
        channel_width_m=0.0024,
        channel_height_m=0.0022,
        inner_liner_thickness_m=0.0020,
        outer_closeout_thickness_m=0.0024,
        helix_angle_deg=helix_deg,
        inlet_manifold_width_m=0.006,
        inlet_manifold_height_m=0.0028,
        outlet_manifold_width_m=0.006,
        outlet_manifold_height_m=0.0028,
        manifold_blend_m=0.0007,
    )
    # Mid inner liner at throat (r = 0.015 + 0.0010 = 0.0160) & mid closeout (r = 0.0204) are solid
    assert jacket_sdf.distance(0.0160, 0.0, 0.0) < -4.0e-4
    assert jacket_sdf.distance(0.0204, 0.0, 0.0) < -4.0e-4
    # Hot gas core (r = 0.005) and coolant channel (r = 0.0181 at twist) are open (d > 0)
    assert jacket_sdf.distance(0.005, 0.0, 0.0) > 5.0e-3
    r_ch_open = 0.015 + 0.0020 + 0.0011
    assert jacket_sdf.distance(r_ch_open * math.cos(th), r_ch_open * math.sin(th), 0.0) > 4.0e-4

    mesh = SparseField.from_sdf(jacket_sdf, voxel_size_mm=0.80, padding_voxels=4.0).extract_mesh()
    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0


def test_lattice_field_bvh_matches_brute_force_and_smooth_fillets() -> None:
    """BVH-accelerated LatticeField matches brute-force distances within < 1e-5 m."""
    assert LatticeField is not None
    assert SparseField is not None

    lattice = build_gimbal_truss_lattice(
        z_rings_m=(-0.050, -0.015, 0.020, 0.055),
        ring_radii_m=(0.032, 0.030, 0.032, 0.036),
        n_bays=12,
        node_radius_m=0.0028,
        strut_root_radius_m=0.0022,
        strut_tip_radius_m=0.0015,
        blend_radius_m=0.0018,
    )
    assert lattice.node_count == 48
    assert lattice.strut_count == 120
    assert lattice.bvh_node_count >= 30

    rng = np.random.default_rng(2026)
    pts = rng.uniform(low=[-0.055, -0.055, -0.065], high=[0.055, 0.055, 0.070], size=(400, 3))
    # Also include points right near joints and struts
    ring_pts = np.array(
        [
            [0.032 * math.cos(a), 0.032 * math.sin(a), z]
            for a in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
            for z in (-0.050, -0.032, 0.020, 0.055)
        ]
    )
    all_pts = np.vstack([pts, ring_pts])

    max_err = 0.0
    for x, y, z in all_pts:
        d_bvh = lattice.distance(float(x), float(y), float(z))
        d_bf = lattice.brute_force_distance(float(x), float(y), float(z))
        err = abs(d_bvh - d_bf)
        if err > max_err:
            max_err = err
    assert max_err < 1.0e-5

    # Compare against unblended version at a strut-node junction neighborhood to verify fillet
    unblended = build_gimbal_truss_lattice(
        z_rings_m=(-0.050, -0.015, 0.020, 0.055),
        ring_radii_m=(0.032, 0.030, 0.032, 0.036),
        n_bays=12,
        node_radius_m=0.0028,
        strut_root_radius_m=0.0022,
        strut_tip_radius_m=0.0015,
        blend_radius_m=0.0,
    )
    probe = (0.032, 0.0030, -0.0485)
    assert lattice.distance(*probe) < unblended.distance(*probe)

    mesh = SparseField.from_sdf(
        lattice.as_sdf(), voxel_size_mm=0.90, padding_voxels=4.0
    ).extract_mesh()
    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0


def test_tpms_gyroid_schwarz_d_split_p_grading_and_skin() -> None:
    """Gyroid, Schwarz-D, and Split-P TPMS cores support spatial grading and sealed outer skin."""
    assert SdfNode is not None
    assert SparseField is not None
    assert TpmsField is not None

    families: tuple[TpmsKind, ...] = ("gyroid", "schwarz_d", "split_p")
    seen_vals: dict[str, float] = {}

    for fam in families:
        core = build_tpms_injector_core_sdf(
            radius_m=0.024,
            height_m=0.020,
            z_center_m=0.0,
            tpms_type=fam,
            cell_size_mm=8.0,
            base_thickness_mm=1.0,
            radial_grad_mm=0.8,
            axial_grad_mm=0.6,
            skin_thickness_mm=1.6,
        )
        assert core.tpms_type == fam
        assert abs(core.skin_thickness_m - 0.0016) < 1.0e-6

        # Spatial thickness grading increases monotonically with radius and axial Z
        t_center = core.local_thickness_at(0.0, 0.0, -0.010)
        t_outer_mid = core.local_thickness_at(0.020, 0.0, 0.0)
        t_outer_top = core.local_thickness_at(0.020, 0.0, 0.010)
        assert t_outer_top > t_outer_mid > t_center

        # Outer skin is sealed all around circumference (r = 0.0232 m inside 1.6mm skin)
        for ang in (0.0, 0.7, 1.9, 3.5, 5.1):
            assert core.distance(0.0232 * math.cos(ang), 0.0232 * math.sin(ang), 0.0) < -2.0e-4

        # Exterior outside container radius remains strictly positive (no protrusion)
        assert core.distance(0.0255, 0.0, 0.0) > 1.0e-3
        seen_vals[fam] = core.surface_distance(0.002, 0.003, 0.001)

    assert len({round(v, 5) for v in seen_vals.values()}) == 3

    # Extract Gyroid core watertight mesh
    gyroid = build_tpms_injector_core_sdf(tpms_type="gyroid")
    mesh = SparseField.from_sdf(
        gyroid.as_sdf(), voxel_size_mm=0.75, padding_voxels=4.0
    ).extract_mesh()
    assert mesh.is_watertight is True
    assert mesh.boundary_edge_count == 0
    assert mesh.non_manifold_edge_count == 0
    assert mesh.volume_m3 > 0.0


def test_regen_tpms_preview_preset_and_viewport_3d_integration(
    monkeypatch: object,
) -> None:
    """Sectioned regen chamber + TPMS injector preset renders in offscreen Polecat3DViewport."""
    import os

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    _ = monkeypatch

    bundle = build_regen_tpms_preview_preset(
        voxel_size_mm=0.90,
        n_channels=24,
        tpms_type="gyroid",
        cutaway_270=True,
    )
    assert bundle.chamber_jacket_mesh.is_watertight is True
    assert bundle.chamber_jacket_mesh.boundary_edge_count == 0
    assert bundle.chamber_jacket_mesh.non_manifold_edge_count == 0
    assert bundle.chamber_jacket_mesh.triangle_count > 1000

    assert bundle.tpms_injector_mesh.is_watertight is True
    assert bundle.tpms_injector_mesh.boundary_edge_count == 0
    assert bundle.tpms_injector_mesh.non_manifold_edge_count == 0
    assert bundle.tpms_injector_mesh.triangle_count > 1000

    assert bundle.gimbal_lattice_mesh.is_watertight is True
    assert bundle.gimbal_lattice_mesh.boundary_edge_count == 0
    assert bundle.gimbal_lattice_mesh.non_manifold_edge_count == 0

    app = QApplication.instance() or QApplication([])
    assert "voxel_regen" in VIEWPORT_MODES
    vp = Polecat3DViewport()
    loaded = vp.load_regen_tpms_preview_preset(bundle)
    assert loaded is bundle
    assert vp.active_mode == "voxel_regen"

    actors = vp.named_actor_names
    assert "regen_chamber_jacket" in actors
    assert "tpms_injector_core" in actors
    assert "gimbal_lattice_cage" in actors
    state = vp.actor_state
    assert state["regen_chamber_jacket"]["n_points"] > 500
    assert state["tpms_injector_core"]["n_points"] > 500
    assert state["gimbal_lattice_cage"]["n_points"] > 500

    vp.set_section_slice_pct(50)
    assert vp.actor_state["regen_chamber_jacket"]["clipped"] is True

    vp.close()
    app.processEvents()
