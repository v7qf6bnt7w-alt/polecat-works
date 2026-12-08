"""Stage 27: Custom Sparse Narrow-Band Signed Distance Field (SDF) Geometry Kernel.

Typed Python facade over ``polecat_core.SdfNode`` and ``polecat_core.SparseField``
(backed by ``glam``, ``rayon``, and ``rustc-hash``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, cast

import numpy as np
import numpy.typing as npt

__all__ = [
    "DEFAULT_VOXEL_SIZE_MM",
    "SDF_KERNEL_AVAILABLE",
    "AdaptiveSdfTree",
    "AdaptiveSdfTreeProtocol",
    "BlendMode",
    "BrepReconstructionReport",
    "BrepReconstructionReportProtocol",
    "ExtractedMesh",
    "ExtractedMeshProtocol",
    "MeshNumpyArrays",
    "MetrologyReport",
    "MetrologyReportProtocol",
    "ProfileInterp",
    "RefinementZone",
    "RefinementZoneProtocol",
    "SdfDfmReport",
    "SdfDfmReportProtocol",
    "SdfDiffReport",
    "SdfDiffReportProtocol",
    "SdfNode",
    "SdfNodeProtocol",
    "SparseField",
    "SparseFieldProtocol",
    "VolumeConvergencePoint",
    "align_scan_to_sdf",
    "benchmark_volume_convergence",
    "build_blended_chamber_flange_sdf",
    "build_revolved_nozzle_sdf",
    "diff_sparse_fields",
    "estimate_fillet_kt",
    "extracted_mesh_to_numpy",
    "extracted_mesh_to_trimesh",
    "perturb_sdf_as_built",
    "reconstruct_brep_primitives",
    "smin_g2",
    "ssub_g2",
]

Float32Array = npt.NDArray[np.float32]
UInt32Array = npt.NDArray[np.uint32]
type BlendMode = Literal["polynomial", "exponential", "quintic_g2", "g2"]
type ProfileInterp = Literal["linear", "cubic"]

DEFAULT_VOXEL_SIZE_MM: Final[float] = 0.15


class SdfNodeProtocol(Protocol):
    """Typed protocol matching ``polecat_core.SdfNode``."""

    def translate(self, dx: float, dy: float, dz: float) -> SdfNodeProtocol: ...
    def rotate_xyz(self, rx_rad: float, ry_rad: float, rz_rad: float) -> SdfNodeProtocol: ...
    def transform_mat4(self, row_major_16: Sequence[float]) -> SdfNodeProtocol: ...
    def union(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def subtract(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def intersect(self, other: SdfNodeProtocol) -> SdfNodeProtocol: ...
    def shell(self, wall_thickness_m: float) -> SdfNodeProtocol: ...
    def offset(self, delta_m: float) -> SdfNodeProtocol: ...
    def smooth_union(
        self, other: SdfNodeProtocol, k_m: float, mode: BlendMode = "polynomial"
    ) -> SdfNodeProtocol: ...
    def smooth_subtract(
        self, other: SdfNodeProtocol, k_m: float, mode: BlendMode = "polynomial"
    ) -> SdfNodeProtocol: ...
    def smooth_union_g2(self, other: SdfNodeProtocol, k_m: float) -> SdfNodeProtocol: ...
    def smooth_subtract_g2(self, other: SdfNodeProtocol, k_m: float) -> SdfNodeProtocol: ...
    def mean_curvature(self, x: float, y: float, z: float, eps_m: float = 1.0e-4) -> float: ...
    def total_curvature(self, x: float, y: float, z: float, eps_m: float = 1.0e-4) -> float: ...
    def distance(self, x: float, y: float, z: float) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample_points(self, points: Sequence[Sequence[float]]) -> list[float]: ...


class SdfDfmReportProtocol(Protocol):
    """Typed protocol matching ``polecat_core.SdfDfmReport``."""

    @property
    def overhang_area_pct(self) -> float: ...
    @property
    def total_surface_area_mm2(self) -> float: ...
    @property
    def overhang_area_mm2(self) -> float: ...
    @property
    def max_overhang_angle_deg_observed(self) -> float: ...
    @property
    def overhang_threshold_deg(self) -> float: ...
    @property
    def min_wall_thickness_mm(self) -> float: ...
    @property
    def p01_wall_thickness_mm(self) -> float: ...
    @property
    def thin_wall_area_pct(self) -> float: ...
    @property
    def min_wall_threshold_mm(self) -> float: ...
    @property
    def min_wall_location_m(self) -> list[float]: ...
    @property
    def wall_samples_evaluated(self) -> int: ...
    @property
    def has_trapped_powder(self) -> bool: ...
    @property
    def trapped_pocket_count(self) -> int: ...
    @property
    def trapped_void_voxel_count(self) -> int: ...
    @property
    def trapped_void_volume_mm3(self) -> float: ...
    @property
    def exterior_reachable_void_fraction(self) -> float: ...
    @property
    def trapped_pocket_centroids_m(self) -> list[list[float]]: ...
    @property
    def passed(self) -> bool: ...
    @property
    def elapsed_ms(self) -> float: ...
    def to_dict(self) -> dict[str, object]: ...


class SdfDiffReportProtocol(Protocol):
    """Typed protocol matching ``polecat_core.SdfDiffReport``."""

    @property
    def max_added_material_mm(self) -> float: ...
    @property
    def max_removed_material_mm(self) -> float: ...
    @property
    def rms_surface_deviation_mm(self) -> float: ...
    @property
    def mean_signed_deviation_mm(self) -> float: ...
    @property
    def volume_a_cm3(self) -> float: ...
    @property
    def volume_b_cm3(self) -> float: ...
    @property
    def volume_delta_cm3(self) -> float: ...
    @property
    def unchanged_area_pct(self) -> float: ...
    @property
    def added_area_pct(self) -> float: ...
    @property
    def removed_area_pct(self) -> float: ...
    @property
    def tolerance_mm(self) -> float: ...
    @property
    def color_scale_mm(self) -> float: ...
    @property
    def vertex_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...
    @property
    def vertex_delta_phi_mm(self) -> list[float]: ...
    @property
    def mesh(self) -> ExtractedMeshProtocol: ...
    @property
    def elapsed_ms(self) -> float: ...
    def to_glb_bytes(self) -> bytes: ...
    def export_glb(self, path: str | Path) -> int: ...
    def to_dict(self) -> dict[str, object]: ...


class MetrologyReportProtocol(Protocol):
    """Typed protocol matching ``polecat_core.MetrologyReport``."""

    @property
    def icp_iterations(self) -> int: ...
    @property
    def icp_converged(self) -> bool: ...
    @property
    def point_count(self) -> int: ...
    @property
    def rotation_matrix(self) -> list[list[float]]: ...
    @property
    def translation_m(self) -> list[float]: ...
    @property
    def rms_deviation_mm(self) -> float: ...
    @property
    def mean_signed_deviation_mm(self) -> float: ...
    @property
    def max_positive_deviation_mm(self) -> float: ...
    @property
    def max_negative_deviation_mm(self) -> float: ...
    @property
    def max_abs_deviation_mm(self) -> float: ...
    @property
    def print_distortion_mm(self) -> float: ...
    @property
    def min_as_built_wall_mm(self) -> float: ...
    @property
    def mean_as_built_wall_mm(self) -> float: ...
    @property
    def max_as_built_wall_mm(self) -> float: ...
    @property
    def oring_glands_compliant(self) -> bool: ...
    @property
    def oring_max_deviation_mm(self) -> float: ...
    @property
    def aligned_points_m(self) -> list[list[float]]: ...
    @property
    def point_deviations_mm(self) -> list[float]: ...
    @property
    def point_wall_thickness_mm(self) -> list[float]: ...
    @property
    def vertex_deviation_mm(self) -> list[float]: ...
    @property
    def tolerance_mm(self) -> float: ...
    @property
    def color_scale_mm(self) -> float: ...
    @property
    def mesh(self) -> ExtractedMeshProtocol: ...
    @property
    def elapsed_ms(self) -> float: ...
    def to_glb_bytes(self) -> bytes: ...
    def export_glb(self, path: str | Path) -> int: ...


class ExtractedMeshProtocol(Protocol):
    """Typed protocol matching ``polecat_core.ExtractedMesh``."""

    @property
    def vertex_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...
    @property
    def quad_count(self) -> int: ...
    @property
    def boundary_edge_count(self) -> int: ...
    @property
    def non_manifold_edge_count(self) -> int: ...
    @property
    def euler_characteristic(self) -> int: ...
    @property
    def is_watertight(self) -> bool: ...
    @property
    def volume_m3(self) -> float: ...
    @property
    def surface_area_m2(self) -> float: ...
    @property
    def extract_elapsed_ms(self) -> float: ...
    @property
    def vertices(self) -> list[list[float]]: ...
    @property
    def normals(self) -> list[list[float]]: ...
    @property
    def triangles(self) -> list[list[int]]: ...
    @property
    def quads(self) -> list[list[int]]: ...
    def vertices_bytes(self) -> bytes: ...
    def normals_bytes(self) -> bytes: ...
    def triangles_bytes(self) -> bytes: ...
    def quads_bytes(self) -> bytes: ...
    def to_stl_bytes(self) -> bytes: ...
    def to_glb_bytes(self) -> bytes: ...
    def export_stl(self, path: str | Path) -> int: ...
    def export_glb(self, path: str | Path) -> int: ...
    def compute_overhang_severity(
        self,
        build_dir: Sequence[float] = (0.0, 0.0, 1.0),
        max_overhang_angle_deg: float = 45.0,
        ignore_bottom_mm: float = 0.5,
    ) -> list[float]: ...
    def to_overhang_glb_bytes(
        self,
        severities: Sequence[float] | None = None,
        build_dir: Sequence[float] = (0.0, 0.0, 1.0),
        max_overhang_angle_deg: float = 45.0,
        ignore_bottom_mm: float = 0.5,
    ) -> bytes: ...
    def export_overhang_glb(
        self,
        path: str | Path,
        severities: Sequence[float] | None = None,
        build_dir: Sequence[float] = (0.0, 0.0, 1.0),
        max_overhang_angle_deg: float = 45.0,
        ignore_bottom_mm: float = 0.5,
    ) -> int: ...


class SparseFieldProtocol(Protocol):
    """Typed protocol matching ``polecat_core.SparseField``."""

    @property
    def voxel_size_mm(self) -> float: ...
    @property
    def voxel_size_m(self) -> float: ...
    @property
    def narrow_band_m(self) -> float: ...
    @property
    def active_brick_count(self) -> int: ...
    @property
    def interior_brick_count(self) -> int: ...
    @property
    def total_domain_bricks(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...
    @property
    def dense_equivalent_bytes(self) -> int: ...
    @property
    def compression_ratio(self) -> float: ...
    @property
    def build_elapsed_ms(self) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample(self, x: float, y: float, z: float) -> float: ...
    def gradient(self, x: float, y: float, z: float) -> tuple[float, float, float]: ...
    def estimate_volume_m3(self) -> float: ...
    def mean_surface_gradient_norm(self) -> float: ...
    def reinitialize_eikonal(self, max_iters: int = 4) -> SparseFieldProtocol: ...
    def offset_shell(self, delta_mm: float) -> SparseFieldProtocol: ...
    def hollow_body(self, wall_thickness_mm: float) -> SparseFieldProtocol: ...
    def extract_mesh(self) -> ExtractedMeshProtocol: ...
    def analyze_dfm(
        self,
        build_dir: Sequence[float] = (0.0, 0.0, 1.0),
        max_overhang_angle_deg: float = 45.0,
        min_wall_mm: float = 0.70,
        ignore_bottom_mm: float | None = None,
    ) -> SdfDfmReportProtocol: ...
    def diff_against(
        self,
        other: SparseFieldProtocol,
        tolerance_mm: float = 0.05,
        color_scale_mm: float | None = None,
    ) -> SdfDiffReportProtocol: ...
    def slice_lpbf(
        self,
        layer_height_mm: float = 0.05,
        hatch_spacing_mm: float = 0.11,
        beam_offset_mm: float = 0.05,
        contour_count: int = 2,
        hatch_rotation_deg: float = 67.0,
        grid_step_mm: float | None = None,
        z_min_mm: float | None = None,
        z_max_mm: float | None = None,
        max_layers: int | None = None,
    ) -> object: ...
    def to_bytes(self) -> bytes: ...
    def warp_values(
        self, linear_scale: float = 1.0, radial_quadratic_warp: float = 0.0
    ) -> SparseFieldProtocol: ...


class _SdfNodeClassProtocol(Protocol):
    def sphere(self, radius_m: float) -> SdfNodeProtocol: ...
    def box_primitive(
        self, size_x_m: float, size_y_m: float, size_z_m: float
    ) -> SdfNodeProtocol: ...
    def cylinder(self, radius_m: float, height_m: float) -> SdfNodeProtocol: ...
    def cone_frustum(
        self, r_bottom_m: float, r_top_m: float, height_m: float
    ) -> SdfNodeProtocol: ...
    def torus(self, major_radius_m: float, minor_radius_m: float) -> SdfNodeProtocol: ...
    def capsule(
        self, a: Sequence[float], b: Sequence[float], radius_m: float
    ) -> SdfNodeProtocol: ...
    def revolved_profile(
        self,
        axial_coords_m: Sequence[float],
        radial_coords_m: Sequence[float],
        wall_thickness_m: float | None = None,
        interpolation: ProfileInterp = "cubic",
        axis_is_x: bool = False,
    ) -> SdfNodeProtocol: ...


class _SparseFieldClassProtocol(Protocol):
    def from_sdf(
        self,
        node: SdfNodeProtocol,
        voxel_size_mm: float = DEFAULT_VOXEL_SIZE_MM,
        padding_voxels: float = 4.0,
        bounds_min: Sequence[float] | None = None,
        bounds_max: Sequence[float] | None = None,
    ) -> SparseFieldProtocol: ...


class RefinementZoneProtocol(Protocol):
    """Typed protocol matching ``polecat_sk.RefinementZone``."""

    @property
    def name(self) -> str: ...
    @property
    def target_cell_size_m(self) -> float: ...
    @property
    def target_cell_size_mm(self) -> float: ...


class _RefinementZoneClassProtocol(Protocol):
    def aabb(
        self,
        name: str,
        bounds_min: Sequence[float],
        bounds_max: Sequence[float],
        target_cell_size_mm: float = 0.04,
    ) -> RefinementZoneProtocol: ...
    def cylinder(
        self,
        name: str,
        z_min_m: float,
        z_max_m: float,
        r_inner_m: float,
        r_outer_m: float,
        target_cell_size_mm: float = 0.04,
        center_xy: Sequence[float] = (0.0, 0.0),
    ) -> RefinementZoneProtocol: ...


class AdaptiveSdfTreeProtocol(Protocol):
    """Typed protocol matching ``polecat_sk.AdaptiveSdfTree``."""

    @property
    def total_nodes(self) -> int: ...
    @property
    def leaf_count(self) -> int: ...
    @property
    def active_surface_leaf_count(self) -> int: ...
    @property
    def min_leaf_cell_size_mm(self) -> float: ...
    @property
    def max_leaf_cell_size_mm(self) -> float: ...
    @property
    def max_depth_reached(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...
    @property
    def equivalent_uniform_voxel_count(self) -> int: ...
    @property
    def compression_ratio(self) -> float: ...
    @property
    def build_elapsed_ms(self) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    def sample(self, x: float, y: float, z: float) -> float: ...
    def leaf_cell_size_mm_at(self, x: float, y: float, z: float) -> float | None: ...
    def mean_curvature_at(self, x: float, y: float, z: float, eps_m: float = 1.0e-4) -> float: ...
    def extract_mesh(self) -> ExtractedMeshProtocol: ...


class _AdaptiveSdfTreeClassProtocol(Protocol):
    def from_sdf(
        self,
        node: SdfNodeProtocol,
        min_cell_size_mm: float = 0.02,
        max_cell_size_mm: float = 2.5,
        narrow_band_factor: float = 2.5,
        curvature_threshold_inv_m: float = 80.0,
        curvature_angle_tol: float = 0.15,
        refinement_zones: Sequence[RefinementZoneProtocol] | None = None,
        enforce_2to1_balance: bool = True,
        max_nodes: int = 4_000_000,
        bounds_min: Sequence[float] | None = None,
        bounds_max: Sequence[float] | None = None,
    ) -> AdaptiveSdfTreeProtocol: ...


class BrepReconstructionReportProtocol(Protocol):
    """Typed protocol matching ``polecat_sk.BrepReconstructionReport``."""

    @property
    def face_count(self) -> int: ...
    @property
    def plane_count(self) -> int: ...
    @property
    def cylinder_count(self) -> int: ...
    @property
    def cone_count(self) -> int: ...
    @property
    def sphere_count(self) -> int: ...
    @property
    def torus_count(self) -> int: ...
    @property
    def revolution_count(self) -> int: ...
    @property
    def bspline_patch_count(self) -> int: ...
    @property
    def total_vertices(self) -> int: ...
    @property
    def analytical_vertex_count(self) -> int: ...
    @property
    def analytical_coverage_fraction(self) -> float: ...
    @property
    def mean_rms_error_mm(self) -> float: ...
    @property
    def max_fit_error_mm(self) -> float: ...
    @property
    def dominant_axis(self) -> tuple[float, float, float]: ...
    @property
    def elapsed_ms(self) -> float: ...
    def faces_as_dicts(self) -> list[dict[str, object]]: ...
    def to_dict(self) -> dict[str, object]: ...


try:
    import polecat_sk as _polecat_sk

    AdaptiveSdfTree: _AdaptiveSdfTreeClassProtocol | None = _polecat_sk.AdaptiveSdfTree  # type: ignore[attr-defined]
    BrepReconstructionReport: type[BrepReconstructionReportProtocol] | None = (
        _polecat_sk.BrepReconstructionReport  # type: ignore[attr-defined]
    )
    ExtractedMesh: type[ExtractedMeshProtocol] | None = _polecat_sk.ExtractedMesh  # type: ignore[attr-defined]
    MetrologyReport: type[MetrologyReportProtocol] | None = _polecat_sk.MetrologyReport  # type: ignore[attr-defined]
    RefinementZone: _RefinementZoneClassProtocol | None = _polecat_sk.RefinementZone  # type: ignore[attr-defined]
    SdfDfmReport: type[SdfDfmReportProtocol] | None = _polecat_sk.SdfDfmReport  # type: ignore[attr-defined]
    SdfDiffReport: type[SdfDiffReportProtocol] | None = _polecat_sk.SdfDiffReport  # type: ignore[attr-defined]
    SdfNode: _SdfNodeClassProtocol | None = _polecat_sk.SdfNode  # type: ignore[attr-defined]
    SparseField: _SparseFieldClassProtocol | None = _polecat_sk.SparseField  # type: ignore[attr-defined]
    _rust_align_scan_to_sdf = _polecat_sk.align_scan_to_sdf  # type: ignore[attr-defined]
    _rust_diff_sparse_fields = _polecat_sk.diff_sparse_fields  # type: ignore[attr-defined]
    _rust_perturb_sdf_as_built = _polecat_sk.perturb_sdf_as_built  # type: ignore[attr-defined]
    _rust_smin_g2 = _polecat_sk.smin_g2  # type: ignore[attr-defined]
    _rust_ssub_g2 = _polecat_sk.ssub_g2  # type: ignore[attr-defined]
    _rust_estimate_fillet_kt = _polecat_sk.estimate_fillet_kt  # type: ignore[attr-defined]
    _rust_reconstruct_brep_primitives = _polecat_sk.reconstruct_brep_primitives  # type: ignore[attr-defined]
    SDF_KERNEL_AVAILABLE: bool = True
except ImportError:
    AdaptiveSdfTree = None
    BrepReconstructionReport = None
    ExtractedMesh = None
    MetrologyReport = None
    RefinementZone = None
    SdfDfmReport = None
    SdfDiffReport = None
    SdfNode = None
    SparseField = None
    _rust_align_scan_to_sdf = None
    _rust_diff_sparse_fields = None
    _rust_perturb_sdf_as_built = None
    _rust_smin_g2 = None
    _rust_ssub_g2 = None
    _rust_estimate_fillet_kt = None
    _rust_reconstruct_brep_primitives = None
    SDF_KERNEL_AVAILABLE = False


def reconstruct_brep_primitives(
    mesh: ExtractedMeshProtocol,
    sdf: SdfNodeProtocol,
    *,
    dist_tol_mm: float = 0.25,
    normal_tol_deg: float = 14.0,
    min_inliers: int = 18,
    ransac_iterations: int = 96,
    bspline_grid_dim: int = 6,
) -> BrepReconstructionReportProtocol:
    """Segment mesh vertices and exact SDF gradients into analytical B-Rep primitives in Rust."""
    if not SDF_KERNEL_AVAILABLE or _rust_reconstruct_brep_primitives is None:
        raise RuntimeError("polecat_sk B-Rep reconstructor is not compiled.")
    return cast(
        BrepReconstructionReportProtocol,
        _rust_reconstruct_brep_primitives(
            mesh,
            sdf,
            dist_tol_mm=float(dist_tol_mm),
            normal_tol_deg=float(normal_tol_deg),
            min_inliers=int(min_inliers),
            ransac_iterations=int(ransac_iterations),
            bspline_grid_dim=int(bspline_grid_dim),
        ),
    )


def smin_g2(a: float, b: float, k: float) -> float:
    """Quintic G2-continuous smooth minimum `smin_g2(a, b, k)`."""
    if _rust_smin_g2 is not None:
        return float(_rust_smin_g2(float(a), float(b), float(k)))
    if k <= 1.0e-9:
        return min(a, b)
    h = max(0.0, k - abs(a - b)) / k
    return min(a, b) - k * (h**4) * (5.0 - 2.0 * h) * 0.05


def ssub_g2(a: float, b: float, k: float) -> float:
    """Quintic G2-continuous smooth subtraction `ssub_g2(a, b, k)`."""
    if _rust_ssub_g2 is not None:
        return float(_rust_ssub_g2(float(a), float(b), float(k)))
    return -smin_g2(-a, b, k)


def estimate_fillet_kt(
    blend_k_m: float, wall_thickness_m: float, mode: BlendMode = "quintic_g2"
) -> float:
    """Estimate analytical stress concentration `Kt` for blended wall/manifold junctions."""
    if _rust_estimate_fillet_kt is not None:
        return float(_rust_estimate_fillet_kt(float(blend_k_m), float(wall_thickness_m), str(mode)))
    raise RuntimeError("polecat_sk curvature kernel is not compiled.")


def align_scan_to_sdf(
    nominal_field: SparseFieldProtocol,
    *,
    scan_points_m: Sequence[Sequence[float]] | None = None,
    scan_file_path: str | Path | None = None,
    unit_scale: float = 1.0,
    oring_glands: Sequence[Sequence[float]] | None = None,
    max_iters: int = 40,
    trim_fraction: float = 0.90,
    initial_centroid_align: bool = True,
    tolerance_mm: float = 0.05,
    color_scale_mm: float = 0.50,
) -> MetrologyReportProtocol:
    """Register a 3D hardware scan onto ``nominal_field`` via parallel ICP in Rust."""
    if not SDF_KERNEL_AVAILABLE or _rust_align_scan_to_sdf is None:
        raise RuntimeError(
            "polecat_core metrology kernel is not compiled. Run maturin develop --release."
        )
    pts_arg = (
        [[float(p[0]), float(p[1]), float(p[2])] for p in scan_points_m]
        if scan_points_m is not None
        else None
    )
    glands_arg = (
        [[float(g[0]), float(g[1]), float(g[2]), float(g[3])] for g in oring_glands]
        if oring_glands is not None
        else None
    )
    return cast(
        MetrologyReportProtocol,
        _rust_align_scan_to_sdf(
            nominal_field,
            scan_points_m=pts_arg,
            scan_file_path=Path(scan_file_path) if scan_file_path is not None else None,
            unit_scale=float(unit_scale),
            oring_glands=glands_arg,
            max_iters=int(max_iters),
            trim_fraction=float(trim_fraction),
            initial_centroid_align=bool(initial_centroid_align),
            tolerance_mm=float(tolerance_mm),
            color_scale_mm=float(color_scale_mm),
        ),
    )


def perturb_sdf_as_built(
    nominal_field: SparseFieldProtocol,
    aligned_points_m: Sequence[Sequence[float]],
    signed_deviations_mm: Sequence[float],
    *,
    influence_radius_mm: float = 8.0,
    reinit_iters: int = 4,
) -> SparseFieldProtocol:
    """Perturb ``nominal_field`` by measured scan deviations & re-initialize Eikonal distances."""
    if not SDF_KERNEL_AVAILABLE or _rust_perturb_sdf_as_built is None:
        raise RuntimeError(
            "polecat_core metrology kernel is not compiled. Run maturin develop --release."
        )
    pts_arg = [[float(p[0]), float(p[1]), float(p[2])] for p in aligned_points_m]
    devs_arg = [float(d) for d in signed_deviations_mm]
    return cast(
        SparseFieldProtocol,
        _rust_perturb_sdf_as_built(
            nominal_field,
            pts_arg,
            devs_arg,
            influence_radius_mm=float(influence_radius_mm),
            reinit_iters=int(reinit_iters),
        ),
    )


def diff_sparse_fields(
    field_rev_a: SparseFieldProtocol,
    field_rev_b: SparseFieldProtocol,
    *,
    tolerance_mm: float = 0.05,
    color_scale_mm: float | None = None,
) -> SdfDiffReportProtocol:
    """Compute 3D spatial SDF deviation (``delta_phi_mm = phi_b - phi_a``) in Rust."""
    if not SDF_KERNEL_AVAILABLE or _rust_diff_sparse_fields is None:
        raise RuntimeError(
            "polecat_core SDF diff kernel is not compiled. Run maturin develop --release."
        )
    return cast(
        SdfDiffReportProtocol,
        _rust_diff_sparse_fields(
            field_rev_a,
            field_rev_b,
            float(tolerance_mm),
            float(color_scale_mm) if color_scale_mm is not None else None,
        ),
    )


@dataclass(frozen=True, slots=True)
class MeshNumpyArrays:
    """Zero-copy buffer-backed NumPy arrays extracted from an ``ExtractedMesh``."""

    vertices: Float32Array
    normals: Float32Array
    triangles: UInt32Array
    quads: UInt32Array


def extracted_mesh_to_numpy(mesh: ExtractedMeshProtocol) -> MeshNumpyArrays:
    """Convert a Rust ``ExtractedMesh`` into contiguous NumPy arrays for visualization or export."""
    verts = np.frombuffer(mesh.vertices_bytes(), dtype=np.float32).reshape(-1, 3).copy()
    norms = np.frombuffer(mesh.normals_bytes(), dtype=np.float32).reshape(-1, 3).copy()
    tris = np.frombuffer(mesh.triangles_bytes(), dtype=np.uint32).reshape(-1, 3).copy()
    quads = np.frombuffer(mesh.quads_bytes(), dtype=np.uint32).reshape(-1, 4).copy()
    return MeshNumpyArrays(vertices=verts, normals=norms, triangles=tris, quads=quads)


class TrimeshProtocol(Protocol):
    """Subset of ``trimesh.Trimesh`` attributes inspected by Polecat geometry checks."""

    @property
    def vertices(self) -> Float32Array: ...
    @property
    def faces(self) -> UInt32Array: ...
    @property
    def is_watertight(self) -> bool: ...
    @property
    def volume(self) -> float: ...
    @property
    def area(self) -> float: ...


def extracted_mesh_to_trimesh(mesh: ExtractedMeshProtocol) -> TrimeshProtocol:
    """Wrap an ``ExtractedMesh`` into a ``trimesh.Trimesh`` without recomputing vertices."""
    import trimesh

    arrays = extracted_mesh_to_numpy(mesh)
    tm = trimesh.Trimesh(
        vertices=arrays.vertices,
        faces=arrays.triangles,
        vertex_normals=arrays.normals,
        process=False,
    )
    return cast(TrimeshProtocol, tm)


@dataclass(frozen=True, slots=True)
class VolumeConvergencePoint:
    """Single voxel resolution convergence sample from ``SparseField``."""

    voxel_size_mm: float
    estimated_volume_m3: float
    analytical_volume_m3: float
    relative_error_pct: float
    active_brick_count: int
    interior_brick_count: int
    total_domain_bricks: int
    compression_ratio: float
    build_elapsed_ms: float


def _require_sdf() -> tuple[_SdfNodeClassProtocol, _SparseFieldClassProtocol]:
    if SdfNode is None or SparseField is None:
        raise RuntimeError(
            "polecat_core SDF kernel is not built; run maturin develop --release on polecat_core."
        )
    return SdfNode, SparseField


def build_revolved_nozzle_sdf(
    axial_coords_m: Sequence[float],
    radial_coords_m: Sequence[float],
    *,
    wall_thickness_m: float | None = None,
    interpolation: ProfileInterp = "cubic",
    axis_is_x: bool = False,
) -> SdfNodeProtocol:
    """Create a revolved axisymmetric nozzle/aerospike SDF primitive."""
    sdf_cls, _ = _require_sdf()
    return sdf_cls.revolved_profile(
        [float(x) for x in axial_coords_m],
        [float(r) for r in radial_coords_m],
        wall_thickness_m=wall_thickness_m,
        interpolation=interpolation,
        axis_is_x=axis_is_x,
    )


def build_blended_chamber_flange_sdf(
    *,
    chamber_radius_m: float = 0.032,
    chamber_length_m: float = 0.140,
    wall_thickness_m: float = 0.004,
    flange_outer_radius_m: float = 0.048,
    flange_thickness_m: float = 0.012,
    blend_radius_m: float = 0.004,
    blend_mode: BlendMode = "polynomial",
) -> SdfNodeProtocol:
    """Construct a stress-relieved filleted chamber-to-flange SDF assembly."""
    sdf_cls, _ = _require_sdf()
    outer_cyl = sdf_cls.cylinder(chamber_radius_m + wall_thickness_m, chamber_length_m)
    flange = sdf_cls.cylinder(flange_outer_radius_m, flange_thickness_m).translate(
        0.0, 0.0, 0.5 * chamber_length_m - 0.5 * flange_thickness_m
    )
    junction = outer_cyl.smooth_union(flange, blend_radius_m, mode=blend_mode)
    inner_bore = sdf_cls.cylinder(chamber_radius_m, chamber_length_m + 0.020)
    return junction.subtract(inner_bore)


def benchmark_volume_convergence(
    node: SdfNodeProtocol,
    *,
    analytical_volume_m3: float,
    voxel_sizes_mm: Sequence[float] = (0.5, 0.25, 0.1),
) -> tuple[VolumeConvergencePoint, ...]:
    """Sweep ``SparseField.from_sdf`` across resolutions and record volume error & speed."""
    _, field_cls = _require_sdf()
    results: list[VolumeConvergencePoint] = []
    for h_mm in voxel_sizes_mm:
        field = field_cls.from_sdf(node, voxel_size_mm=float(h_mm))
        est_vol = field.estimate_volume_m3()
        rel_err = abs(est_vol - analytical_volume_m3) / max(1.0e-18, analytical_volume_m3) * 100.0
        results.append(
            VolumeConvergencePoint(
                voxel_size_mm=float(h_mm),
                estimated_volume_m3=est_vol,
                analytical_volume_m3=analytical_volume_m3,
                relative_error_pct=rel_err,
                active_brick_count=field.active_brick_count,
                interior_brick_count=field.interior_brick_count,
                total_domain_bricks=field.total_domain_bricks,
                compression_ratio=field.compression_ratio,
                build_elapsed_ms=field.build_elapsed_ms,
            )
        )
    return tuple(results)
