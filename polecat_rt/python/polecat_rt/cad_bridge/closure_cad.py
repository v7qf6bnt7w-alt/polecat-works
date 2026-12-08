"""Closure CAD generator: build123d B-Rep STEP + polecat_sk SDF thread/screw GLB."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import build123d as bd

from polecat_rt.cad_bridge.generator import STEPValidationReport, validate_step_file
from polecat_rt.cad_bridge.shape_kernel import (
    SHAPE_KERNEL_AVAILABLE,
    HelicalThreadField,
    RadialScrewRingField,
)
from polecat_rt.config import ClosureAnalysisResult, ClosureType
from polecat_rt.geom_sdf import SdfNode, SparseField

__all__ = [
    "ClosureCADArtifacts",
    "generate_closure_cad",
]

_M_TO_MM: Final[float] = 1.0e3


@dataclass(frozen=True, slots=True)
class ClosureCADArtifacts:
    """Exported B-Rep STEP and ShapeKernel SDF GLB artifacts for a closure joint."""

    closure_type: ClosureType
    step_path: Path
    step_validation: STEPValidationReport
    glb_path: Path | None
    vertex_count: int
    triangle_count: int


def _build_closure_brep(
    closure: ClosureAnalysisResult,
    *,
    r_inner_m: float,
    wall_thickness_m: float,
) -> bd.Part:
    """Construct a manifold build123d B-Rep solid for the closure assembly interface."""
    ri_mm = float(r_inner_m) * _M_TO_MM
    w_mm = max(2.5, float(wall_thickness_m) * _M_TO_MM)
    ro_mm = ri_mm + w_mm

    if closure.closure_type is ClosureType.THREADED_CLOSURE:
        l_eng_mm = max(10.0, float(closure.engagement_length_m) * _M_TO_MM)
        relief_mm = max(1.5, float(closure.relief_undercut_width_m) * _M_TO_MM)
        flange_mm = 6.0
        r_maj_mm = ri_mm + min(0.45 * w_mm, 1.5)
        r_rel_mm = max(3.0, r_maj_mm - 1.2)
        with bd.BuildPart() as part:
            with bd.BuildSketch(bd.Plane.XZ):
                pts = [
                    (0.0, 0.0),
                    (ro_mm + 2.5, 0.0),
                    (ro_mm + 2.5, flange_mm),
                    (r_rel_mm, flange_mm),
                    (r_rel_mm, flange_mm + relief_mm),
                    (r_maj_mm, flange_mm + relief_mm),
                    (r_maj_mm, flange_mm + relief_mm + l_eng_mm),
                    (0.0, flange_mm + relief_mm + l_eng_mm),
                ]
                with bd.BuildLine():
                    bd.Polyline(*pts, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z)
        assert part.part is not None
        return part.part

    if closure.closure_type is ClosureType.RADIAL_SCREW_RING:
        n_screws = max(4, int(closure.screw_count))
        d_s_mm = max(2.5, float(closure.screw_diameter_m) * _M_TO_MM)
        e_mm = max(2.0 * d_s_mm, float(closure.edge_margin_m) * _M_TO_MM)
        collar_len_mm = max(18.0, 2.2 * e_mm)
        z_ring_mm = 0.5 * collar_len_mm
        with bd.BuildPart() as part:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Circle(ro_mm)
                bd.Circle(ri_mm, mode=bd.Mode.SUBTRACT)
            bd.extrude(amount=collar_len_mm)
            for idx in range(n_screws):
                ang = (360.0 * idx) / n_screws
                with bd.Locations(
                    bd.Location((0.0, 0.0, z_ring_mm))
                    * bd.Rotation(0.0, 0.0, ang)
                    * bd.Rotation(0.0, 90.0, 0.0)
                ):
                    bd.Cylinder(
                        radius=0.5 * d_s_mm,
                        height=2.2 * ro_mm,
                        mode=bd.Mode.SUBTRACT,
                    )
        assert part.part is not None
        return part.part

    if closure.closure_type is ClosureType.BOLTED_FLANGE:
        n_bolts = max(6, int(closure.screw_count))
        d_b_mm = max(4.0, float(closure.screw_diameter_m) * _M_TO_MM)
        r_pcd_mm = ro_mm + 1.45 * d_b_mm
        r_flange_mm = r_pcd_mm + 1.35 * d_b_mm
        flange_t_mm = max(8.0, 1.4 * d_b_mm)
        with bd.BuildPart() as part:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Circle(r_flange_mm)
                bd.Circle(ri_mm, mode=bd.Mode.SUBTRACT)
            bd.extrude(amount=flange_t_mm)
            with bd.Locations(
                *[
                    bd.Location(
                        (
                            r_pcd_mm * math.cos(2.0 * math.pi * k / n_bolts),
                            r_pcd_mm * math.sin(2.0 * math.pi * k / n_bolts),
                            0.5 * flange_t_mm,
                        )
                    )
                    for k in range(n_bolts)
                ]
            ):
                bd.Cylinder(
                    radius=0.53 * d_b_mm,
                    height=flange_t_mm + 4.0,
                    mode=bd.Mode.SUBTRACT,
                )
        assert part.part is not None
        return part.part

    # SNAP_RING collar with internal retaining groove
    groove_d_mm = max(1.0, 0.25 * w_mm)
    land_mm = max(3.5, float(closure.edge_margin_m) * _M_TO_MM)
    total_h_mm = land_mm + 6.0
    with bd.BuildPart() as part:
        with bd.BuildSketch(bd.Plane.XZ):
            pts = [
                (ri_mm, 0.0),
                (ro_mm, 0.0),
                (ro_mm, total_h_mm),
                (ri_mm, total_h_mm),
                (ri_mm, total_h_mm - 2.0),
                (ri_mm + groove_d_mm, total_h_mm - 2.0),
                (ri_mm + groove_d_mm, total_h_mm - 4.5),
                (ri_mm, total_h_mm - 4.5),
            ]
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)
    assert part.part is not None
    return part.part


def _build_closure_sdf_glb(
    closure: ClosureAnalysisResult,
    *,
    r_inner_m: float,
    wall_thickness_m: float,
    glb_path: Path,
    voxel_size_mm: float,
) -> tuple[int, int]:
    """Build exact ShapeKernel SDF (`HelicalThreadField` or `RadialScrewRingField`) & export GLB."""
    if not SHAPE_KERNEL_AVAILABLE or SdfNode is None or SparseField is None:
        return 0, 0
    sdf_cls = cast(Any, SdfNode)
    sf_cls = cast(Any, SparseField)
    r_outer_m = r_inner_m + wall_thickness_m

    if closure.closure_type is ClosureType.THREADED_CLOSURE and HelicalThreadField is not None:
        pitch = max(1.0e-3, float(closure.thread_pitch_m))
        l_eng = max(10.0e-3, float(closure.engagement_length_m))
        r_maj = r_inner_m + min(0.45 * wall_thickness_m, 1.5e-3)
        th_cls = cast(Any, HelicalThreadField)
        thread_node = th_cls(
            0.0,
            l_eng,
            r_maj,
            pitch,
            is_internal=True,
            unj_root_fillet=True,
            relief_undercut_width_m=float(closure.relief_undercut_width_m),
            relief_depth_m=0.4e-3,
        ).as_sdf()
        sleeve = sdf_cls.cylinder(r_outer_m + 2.0e-3, l_eng).translate(0.0, 0.0, 0.5 * l_eng)
        node = sleeve.intersect(thread_node)
        bound_r = r_outer_m + 0.005
        field = sf_cls.from_sdf(
            node,
            voxel_size_mm=float(voxel_size_mm),
            bounds_min=(-bound_r, -bound_r, -0.002),
            bounds_max=(bound_r, bound_r, l_eng + 0.002),
        )
    elif closure.closure_type is ClosureType.RADIAL_SCREW_RING and RadialScrewRingField is not None:
        n_screws = max(4, int(closure.screw_count))
        d_s = max(2.5e-3, float(closure.screw_diameter_m))
        ring_len = max(0.018, 2.2 * float(closure.edge_margin_m))
        z_ring = 0.5 * ring_len
        sleeve = (
            sdf_cls.cylinder(r_outer_m, ring_len)
            .subtract(sdf_cls.cylinder(r_inner_m, ring_len + 0.004))
            .translate(0.0, 0.0, z_ring)
        )
        rs_cls = cast(Any, RadialScrewRingField)
        holes = rs_cls(
            n_screws,
            d_s,
            1.6 * d_s,
            min(0.45 * wall_thickness_m, 0.65 * d_s),
            z_ring,
            r_inner_m - 0.002,
            r_outer_m + 0.002,
        ).as_sdf()
        node = sleeve.subtract(holes)
        bound_r = r_outer_m + 0.003
        field = sf_cls.from_sdf(
            node,
            voxel_size_mm=float(voxel_size_mm),
            bounds_min=(-bound_r, -bound_r, -0.002),
            bounds_max=(bound_r, bound_r, ring_len + 0.002),
        )
    else:
        ring_h = 0.014
        r_flange = r_outer_m + (0.012 if closure.closure_type is ClosureType.BOLTED_FLANGE else 0.0)
        node = (
            sdf_cls.cylinder(r_flange, ring_h)
            .subtract(sdf_cls.cylinder(r_inner_m, ring_h + 0.004))
            .translate(0.0, 0.0, 0.5 * ring_h)
        )
        bound_r = r_flange + 0.003
        field = sf_cls.from_sdf(
            node,
            voxel_size_mm=float(voxel_size_mm),
            bounds_min=(-bound_r, -bound_r, -0.002),
            bounds_max=(bound_r, bound_r, ring_h + 0.002),
        )

    mesh = field.extract_mesh()
    mesh.export_glb(glb_path)
    return int(mesh.vertex_count), int(mesh.triangle_count)


def generate_closure_cad(
    closure: ClosureAnalysisResult,
    *,
    r_inner_m: float,
    wall_thickness_m: float,
    output_dir: str | os.PathLike[str],
    build_sdf: bool = True,
    voxel_size_mm: float = 0.75,
) -> ClosureCADArtifacts:
    """Export closure B-Rep STEP file and optional ShapeKernel SDF GLB model."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = closure.closure_type.value.lower()
    step_path = out_dir / f"closure_{tag}.step"
    part = _build_closure_brep(closure, r_inner_m=r_inner_m, wall_thickness_m=wall_thickness_m)
    bd.export_step(part, str(step_path))
    step_rep = validate_step_file(step_path)

    glb_path: Path | None = None
    v_count = 0
    t_count = 0
    if build_sdf:
        glb_candidate = out_dir / f"closure_{tag}_sdf.glb"
        v_count, t_count = _build_closure_sdf_glb(
            closure,
            r_inner_m=r_inner_m,
            wall_thickness_m=wall_thickness_m,
            glb_path=glb_candidate,
            voxel_size_mm=voxel_size_mm,
        )
        if glb_candidate.is_file():
            glb_path = glb_candidate

    return ClosureCADArtifacts(
        closure_type=closure.closure_type,
        step_path=step_path,
        step_validation=step_rep,
        glb_path=glb_path,
        vertex_count=v_count,
        triangle_count=t_count,
    )
