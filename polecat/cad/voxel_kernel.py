"""Stage 29: Generative Aerospace & Additive-Manufacturing Implicit Primitives.

Python API over ``polecat_core.HelicalChannelField``, ``polecat_core.LatticeField``,
and ``polecat_core.TpmsField``, plus a one-call sectioned regenerative chamber + TPMS
injector core preset builder for the 3D viewport.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from polecat.geom_sdf import (
    ExtractedMeshProtocol,
    ProfileInterp,
    SdfNode,
    SdfNodeProtocol,
    SparseField,
    build_revolved_nozzle_sdf,
)

__all__ = [
    "VOXEL_AEROSPACE_AVAILABLE",
    "HelicalChannelField",
    "HelicalChannelFieldProtocol",
    "LatticeField",
    "LatticeFieldProtocol",
    "RegenTpmsPreviewBundle",
    "TpmsField",
    "TpmsFieldProtocol",
    "TpmsKind",
    "build_gimbal_truss_lattice",
    "build_helical_channel_field",
    "build_regen_cooling_jacket_sdf",
    "build_regen_tpms_preview_preset",
    "build_tpms_field",
    "build_tpms_injector_core_sdf",
]

type TpmsKind = Literal["gyroid", "schwarz_d", "split_p"]


class HelicalChannelFieldProtocol(Protocol):
    """Typed protocol matching ``polecat_core.HelicalChannelField``."""

    def __init__(
        self,
        axial_coords_m: Sequence[float],
        r_inner_m: Sequence[float],
        n_channels: int,
        channel_width_m: Sequence[float],
        channel_height_m: Sequence[float],
        inner_liner_thickness_m: Sequence[float],
        helix_angle_deg: Sequence[float],
        *,
        inlet_manifold_width_m: float = 0.006,
        inlet_manifold_height_m: float = 0.004,
        outlet_manifold_width_m: float = 0.006,
        outlet_manifold_height_m: float = 0.004,
        manifold_blend_m: float = 0.001,
        channel_fillet_m: float = 0.00025,
        interpolation: ProfileInterp = "cubic",
        axis_is_x: bool = False,
    ) -> None: ...
    @property
    def n_channels(self) -> int: ...
    @property
    def axis_is_x(self) -> bool: ...
    def helix_twist_at(self, x_m: float) -> float: ...
    def as_sdf(self) -> SdfNodeProtocol: ...
    def distance(self, x: float, y: float, z: float) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample_points(self, points: Sequence[Sequence[float]]) -> list[float]: ...
    def translate(self, dx: float, dy: float, dz: float) -> SdfNodeProtocol: ...
    def rotate_xyz(self, rx_rad: float, ry_rad: float, rz_rad: float) -> SdfNodeProtocol: ...
    def union(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def subtract(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def intersect(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...


class LatticeFieldProtocol(Protocol):
    """Typed protocol matching ``polecat_core.LatticeField``."""

    def __init__(
        self,
        nodes: Sequence[tuple[Sequence[float], float]],
        struts: Sequence[tuple[int, int, float, float]],
        *,
        blend_radius_m: float = 0.0015,
    ) -> None: ...
    @property
    def node_count(self) -> int: ...
    @property
    def strut_count(self) -> int: ...
    @property
    def bvh_node_count(self) -> int: ...
    @property
    def blend_radius_m(self) -> float: ...
    def as_sdf(self) -> SdfNodeProtocol: ...
    def distance(self, x: float, y: float, z: float) -> float: ...
    def brute_force_distance(self, x: float, y: float, z: float) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample_points(self, points: Sequence[Sequence[float]]) -> list[float]: ...
    def translate(self, dx: float, dy: float, dz: float) -> SdfNodeProtocol: ...
    def rotate_xyz(self, rx_rad: float, ry_rad: float, rz_rad: float) -> SdfNodeProtocol: ...
    def union(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def subtract(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def intersect(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...


class TpmsFieldProtocol(Protocol):
    """Typed protocol matching ``polecat_core.TpmsField``."""

    def __init__(
        self,
        container: SdfNodeProtocol,
        *,
        tpms_type: TpmsKind = "gyroid",
        cell_size_m: Sequence[float] = (0.008, 0.008, 0.008),
        base_thickness_m: float = 0.0012,
        radial_grad_m: float = 0.0,
        axial_grad_m: float = 0.0,
        min_thickness_m: float = 0.0005,
        max_thickness_m: float = 0.0040,
        skin_thickness_m: float = 0.0015,
        skin_blend_m: float = 0.0008,
        axis_is_x: bool = False,
        solid_network: bool = False,
    ) -> None: ...
    @property
    def tpms_type(self) -> str: ...
    @property
    def cell_size_m(self) -> list[float]: ...
    @property
    def skin_thickness_m(self) -> float: ...
    def local_thickness_at(self, x: float, y: float, z: float) -> float: ...
    def surface_distance(self, x: float, y: float, z: float) -> float: ...
    def as_sdf(self) -> SdfNodeProtocol: ...
    def distance(self, x: float, y: float, z: float) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample_points(self, points: Sequence[Sequence[float]]) -> list[float]: ...
    def translate(self, dx: float, dy: float, dz: float) -> SdfNodeProtocol: ...
    def rotate_xyz(self, rx_rad: float, ry_rad: float, rz_rad: float) -> SdfNodeProtocol: ...
    def union(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def subtract(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def intersect(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...


try:
    import polecat_core as _polecat_core

    HelicalChannelField: type[HelicalChannelFieldProtocol] | None = (
        _polecat_core.HelicalChannelField  # type: ignore[attr-defined]
    )
    LatticeField: type[LatticeFieldProtocol] | None = _polecat_core.LatticeField  # type: ignore[attr-defined]
    TpmsField: type[TpmsFieldProtocol] | None = _polecat_core.TpmsField  # type: ignore[attr-defined]
    VOXEL_AEROSPACE_AVAILABLE: bool = True
except ImportError:
    HelicalChannelField = None
    LatticeField = None
    TpmsField = None
    VOXEL_AEROSPACE_AVAILABLE = False


def _broadcast_curve(val: float | Sequence[float], n: int, name: str) -> list[float]:
    if isinstance(val, int | float):
        return [float(val)] * n
    seq = [float(v) for v in val]
    if len(seq) != n:
        raise ValueError(f"{name} length ({len(seq)}) must match axial_coords_m ({n}).")
    return seq


def _require_aerospace_kernel() -> tuple[
    type[HelicalChannelFieldProtocol],
    type[LatticeFieldProtocol],
    type[TpmsFieldProtocol],
]:
    if (
        HelicalChannelField is None
        or LatticeField is None
        or TpmsField is None
        or SdfNode is None
        or SparseField is None
    ):
        raise RuntimeError(
            "polecat_core Stage 29 primitives not available; rebuild via maturin develop --release."
        )
    return HelicalChannelField, LatticeField, TpmsField


def build_helical_channel_field(
    axial_coords_m: Sequence[float],
    r_inner_m: Sequence[float],
    *,
    n_channels: int = 24,
    channel_width_m: float | Sequence[float] = 0.0028,
    channel_height_m: float | Sequence[float] = 0.0020,
    inner_liner_thickness_m: float | Sequence[float] = 0.0018,
    helix_angle_deg: float | Sequence[float] = 25.0,
    inlet_manifold_width_m: float = 0.006,
    inlet_manifold_height_m: float = 0.0032,
    outlet_manifold_width_m: float = 0.006,
    outlet_manifold_height_m: float = 0.0032,
    manifold_blend_m: float = 0.0008,
    channel_fillet_m: float = 0.00025,
    interpolation: ProfileInterp = "cubic",
    axis_is_x: bool = False,
) -> HelicalChannelFieldProtocol:
    """Create a closed-form variable-pitch ``HelicalChannelField`` with manifold plenums."""
    hcf_cls, _, _ = _require_aerospace_kernel()
    xs = [float(x) for x in axial_coords_m]
    rs = [float(r) for r in r_inner_m]
    n = len(xs)
    if n < 2 or len(rs) != n:
        raise ValueError("axial_coords_m and r_inner_m must match in length (>= 2).")

    ws = _broadcast_curve(channel_width_m, n, "channel_width_m")
    hs = _broadcast_curve(channel_height_m, n, "channel_height_m")
    tls = _broadcast_curve(inner_liner_thickness_m, n, "inner_liner_thickness_m")
    alphas = _broadcast_curve(helix_angle_deg, n, "helix_angle_deg")

    return hcf_cls(
        xs,
        rs,
        int(n_channels),
        ws,
        hs,
        tls,
        alphas,
        inlet_manifold_width_m=float(inlet_manifold_width_m),
        inlet_manifold_height_m=float(inlet_manifold_height_m),
        outlet_manifold_width_m=float(outlet_manifold_width_m),
        outlet_manifold_height_m=float(outlet_manifold_height_m),
        manifold_blend_m=float(manifold_blend_m),
        channel_fillet_m=float(channel_fillet_m),
        interpolation=interpolation,
        axis_is_x=axis_is_x,
    )


def build_regen_cooling_jacket_sdf(
    axial_coords_m: Sequence[float],
    r_inner_m: Sequence[float],
    *,
    n_channels: int = 24,
    channel_width_m: float | Sequence[float] = 0.0028,
    channel_height_m: float | Sequence[float] = 0.0020,
    inner_liner_thickness_m: float | Sequence[float] = 0.0018,
    outer_closeout_thickness_m: float | Sequence[float] = 0.0022,
    helix_angle_deg: float | Sequence[float] = 25.0,
    inlet_manifold_width_m: float = 0.006,
    inlet_manifold_height_m: float = 0.0030,
    outlet_manifold_width_m: float = 0.006,
    outlet_manifold_height_m: float = 0.0030,
    manifold_blend_m: float = 0.0008,
    channel_fillet_m: float = 0.00025,
    interpolation: ProfileInterp = "cubic",
    axis_is_x: bool = False,
) -> tuple[SdfNodeProtocol, HelicalChannelFieldProtocol]:
    """Build a complete leak-free regenerative cooling jacket by subtracting helical channels."""
    xs = [float(x) for x in axial_coords_m]
    rs = [float(r) for r in r_inner_m]
    n = len(xs)
    hs = _broadcast_curve(channel_height_m, n, "channel_height_m")
    tls = _broadcast_curve(inner_liner_thickness_m, n, "inner_liner_thickness_m")
    clos = _broadcast_curve(outer_closeout_thickness_m, n, "outer_closeout_thickness_m")

    max_ch_or_man_h = [max(h, inlet_manifold_height_m, outlet_manifold_height_m) for h in hs]
    r_outer = [
        r + tl + ch_h + co for r, tl, ch_h, co in zip(rs, tls, max_ch_or_man_h, clos, strict=True)
    ]

    outer_wall = build_revolved_nozzle_sdf(
        xs, r_outer, wall_thickness_m=None, interpolation=interpolation, axis_is_x=axis_is_x
    )
    pad_ax = 0.015
    bore_xs = [xs[0] - pad_ax, *xs, xs[-1] + pad_ax]
    bore_rs = [rs[0], *rs, rs[-1]]
    inner_bore = build_revolved_nozzle_sdf(
        bore_xs, bore_rs, wall_thickness_m=None, interpolation=interpolation, axis_is_x=axis_is_x
    )

    channels = build_helical_channel_field(
        xs,
        rs,
        n_channels=n_channels,
        channel_width_m=channel_width_m,
        channel_height_m=channel_height_m,
        inner_liner_thickness_m=inner_liner_thickness_m,
        helix_angle_deg=helix_angle_deg,
        inlet_manifold_width_m=inlet_manifold_width_m,
        inlet_manifold_height_m=inlet_manifold_height_m,
        outlet_manifold_width_m=outlet_manifold_width_m,
        outlet_manifold_height_m=outlet_manifold_height_m,
        manifold_blend_m=manifold_blend_m,
        channel_fillet_m=channel_fillet_m,
        interpolation=interpolation,
        axis_is_x=axis_is_x,
    )
    jacket = outer_wall.subtract(inner_bore).subtract(channels.as_sdf())
    return jacket, channels


def build_gimbal_truss_lattice(
    *,
    z_rings_m: Sequence[float] = (-0.072, -0.025, 0.022),
    ring_radii_m: Sequence[float] = (0.036, 0.036, 0.038),
    n_bays: int = 8,
    node_radius_m: float = 0.0028,
    strut_root_radius_m: float = 0.0022,
    strut_tip_radius_m: float = 0.0016,
    blend_radius_m: float = 0.0014,
) -> LatticeFieldProtocol:
    """Generate a parametric tapered node-and-strut thrust stiffener / gimbal lattice."""
    _, lat_cls, _ = _require_aerospace_kernel()
    if len(z_rings_m) < 2 or len(z_rings_m) != len(ring_radii_m):
        raise ValueError("z_rings_m and ring_radii_m must have matching length >= 2.")

    nodes: list[tuple[tuple[float, float, float], float]] = []
    struts: list[tuple[int, int, float, float]] = []

    bays = max(3, int(n_bays))
    ring_count = len(z_rings_m)
    for r_idx, (z_val, rad) in enumerate(zip(z_rings_m, ring_radii_m, strict=True)):
        twist_offset = 0.5 * (2.0 * math.pi / bays) if (r_idx % 2 == 1) else 0.0
        for b in range(bays):
            ang = twist_offset + 2.0 * math.pi * (b / bays)
            nodes.append(
                ((rad * math.cos(ang), rad * math.sin(ang), float(z_val)), float(node_radius_m))
            )

    # Circumferential rings
    for r_idx in range(ring_count):
        base = r_idx * bays
        for b in range(bays):
            nxt = (b + 1) % bays
            struts.append(
                (base + b, base + nxt, float(strut_tip_radius_m), float(strut_tip_radius_m))
            )

    # Tapered diagonal Warren-truss members between adjacent rings
    for r_idx in range(ring_count - 1):
        b0 = r_idx * bays
        b1 = (r_idx + 1) * bays
        for b in range(bays):
            nxt = (b + 1) % bays
            struts.append((b0 + b, b1 + b, float(strut_root_radius_m), float(strut_tip_radius_m)))
            if r_idx % 2 == 0:
                prev_idx = (b - 1) % bays
                struts.append(
                    (b0 + b, b1 + prev_idx, float(strut_root_radius_m), float(strut_tip_radius_m))
                )
            else:
                struts.append(
                    (b0 + b, b1 + nxt, float(strut_root_radius_m), float(strut_tip_radius_m))
                )

    return lat_cls(nodes, struts, blend_radius_m=float(blend_radius_m))


def build_tpms_field(
    container: SdfNodeProtocol,
    *,
    tpms_type: TpmsKind = "gyroid",
    cell_size_m: tuple[float, float, float] = (0.008, 0.008, 0.008),
    base_thickness_m: float = 0.0012,
    radial_grad_m: float = 0.0006,
    axial_grad_m: float = 0.0004,
    min_thickness_m: float = 0.0006,
    max_thickness_m: float = 0.0032,
    skin_thickness_m: float = 0.0014,
    skin_blend_m: float = 0.0006,
    axis_is_x: bool = False,
    solid_network: bool = False,
) -> TpmsFieldProtocol:
    """Construct a spatially graded TPMS implicit field with optional outer skin blending."""
    _, _, tpms_cls = _require_aerospace_kernel()
    return tpms_cls(
        container,
        tpms_type=tpms_type,
        cell_size_m=list(cell_size_m),
        base_thickness_m=float(base_thickness_m),
        radial_grad_m=float(radial_grad_m),
        axial_grad_m=float(axial_grad_m),
        min_thickness_m=float(min_thickness_m),
        max_thickness_m=float(max_thickness_m),
        skin_thickness_m=float(skin_thickness_m),
        skin_blend_m=float(skin_blend_m),
        axis_is_x=axis_is_x,
        solid_network=solid_network,
    )


def build_tpms_injector_core_sdf(
    *,
    radius_m: float = 0.0258,
    height_m: float = 0.020,
    z_center_m: float = -0.058,
    tpms_type: TpmsKind = "gyroid",
    cell_size_mm: float = 7.5,
    base_thickness_mm: float = 1.2,
    radial_grad_mm: float = 0.7,
    axial_grad_mm: float = 0.4,
    skin_thickness_mm: float = 1.6,
) -> TpmsFieldProtocol:
    """Create a cylindrical porous TPMS injector face core with graded walls and blended skin."""
    if SdfNode is None:
        raise RuntimeError("SdfNode is unavailable; rebuild polecat_core.")
    container = SdfNode.cylinder(float(radius_m), float(height_m)).translate(
        0.0, 0.0, float(z_center_m)
    )
    cs = cell_size_mm * 1.0e-3
    return build_tpms_field(
        container,
        tpms_type=tpms_type,
        cell_size_m=(cs, cs, cs),
        base_thickness_m=base_thickness_mm * 1.0e-3,
        radial_grad_m=radial_grad_mm * 1.0e-3,
        axial_grad_m=axial_grad_mm * 1.0e-3,
        min_thickness_m=0.0005,
        max_thickness_m=0.0035,
        skin_thickness_m=skin_thickness_mm * 1.0e-3,
        skin_blend_m=0.0006,
    )


@dataclass(frozen=True, slots=True)
class RegenTpmsPreviewBundle:
    """Watertight meshes for the regenerative chamber + TPMS injector 3D viewport preset."""

    chamber_jacket_mesh: ExtractedMeshProtocol
    tpms_injector_mesh: ExtractedMeshProtocol
    gimbal_lattice_mesh: ExtractedMeshProtocol
    n_channels: int
    tpms_type: TpmsKind
    voxel_size_mm: float
    build_elapsed_ms: float


def build_regen_tpms_preview_preset(
    *,
    voxel_size_mm: float = 0.75,
    n_channels: int = 24,
    tpms_type: TpmsKind = "gyroid",
    cutaway_270: bool = True,
) -> RegenTpmsPreviewBundle:
    """Generate a live 3D preset of a sectioned regen chamber, TPMS injector, and lattice ring."""
    _require_aerospace_kernel()
    assert SdfNode is not None
    assert SparseField is not None

    t0 = time.perf_counter()
    axial_z = [-0.070, -0.045, -0.020, 0.0, 0.025, 0.050, 0.075]
    r_inner = [0.026, 0.026, 0.026, 0.015, 0.021, 0.027, 0.031]
    ch_w = [0.0030, 0.0030, 0.0028, 0.0022, 0.0028, 0.0032, 0.0034]
    ch_h = [0.0024, 0.0024, 0.0022, 0.0020, 0.0022, 0.0024, 0.0024]
    helix_deg = [18.0, 24.0, 32.0, 38.0, 30.0, 22.0, 14.0]

    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        axial_z,
        r_inner,
        n_channels=n_channels,
        channel_width_m=ch_w,
        channel_height_m=ch_h,
        inner_liner_thickness_m=0.0018,
        outer_closeout_thickness_m=0.0022,
        helix_angle_deg=helix_deg,
        inlet_manifold_width_m=0.007,
        inlet_manifold_height_m=0.0030,
        outlet_manifold_width_m=0.007,
        outlet_manifold_height_m=0.0030,
        manifold_blend_m=0.0008,
        channel_fillet_m=0.00025,
    )
    if cutaway_270:
        quarter_cut = SdfNode.box_primitive(0.10, 0.10, 0.20).translate(0.05, 0.05, 0.0)
        jacket_sdf = jacket_sdf.subtract(quarter_cut)

    tpms_field = build_tpms_injector_core_sdf(
        radius_m=0.0256,
        height_m=0.020,
        z_center_m=-0.058,
        tpms_type=tpms_type,
        cell_size_mm=7.5,
        base_thickness_mm=1.2,
        radial_grad_mm=0.6,
        axial_grad_mm=0.4,
        skin_thickness_mm=1.5,
    )
    lattice_field = build_gimbal_truss_lattice(
        z_rings_m=(-0.072, -0.024, 0.024),
        ring_radii_m=(0.0365, 0.0365, 0.0385),
        n_bays=8,
        node_radius_m=0.0026,
        strut_root_radius_m=0.0020,
        strut_tip_radius_m=0.0015,
        blend_radius_m=0.0012,
    )

    h_mm = float(voxel_size_mm)
    jacket_mesh = SparseField.from_sdf(
        jacket_sdf, voxel_size_mm=h_mm, padding_voxels=4.0
    ).extract_mesh()
    tpms_mesh = SparseField.from_sdf(
        tpms_field.as_sdf(), voxel_size_mm=h_mm, padding_voxels=4.0
    ).extract_mesh()
    lattice_mesh = SparseField.from_sdf(
        lattice_field.as_sdf(), voxel_size_mm=max(h_mm, 0.85), padding_voxels=4.0
    ).extract_mesh()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RegenTpmsPreviewBundle(
        chamber_jacket_mesh=jacket_mesh,
        tpms_injector_mesh=tpms_mesh,
        gimbal_lattice_mesh=lattice_mesh,
        n_channels=int(n_channels),
        tpms_type=tpms_type,
        voxel_size_mm=h_mm,
        build_elapsed_ms=elapsed_ms,
    )
