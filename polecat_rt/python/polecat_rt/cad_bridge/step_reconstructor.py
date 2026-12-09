"""Stage 40: Native AP214 STEP B-Rep Reconstruction from Polecat SDF & Adaptive Octree.

Consumes exact primitive fits (``Plane``, ``Cylinder``, ``Cone``, ``Sphere``, ``Torus``,
``SurfaceOfRevolution``, and freeform ``BsplinePatch`` fallback) produced in Rust by
``polecat_gk::brep_reconstructor`` and builds watertight OpenCascade B-Rep solids exported
to ISO 10303-21 AP214 ``.step`` files with native CAD surface entity recognition.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import build123d as bd
import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

from polecat_rt.cad_bridge.generator import STEPValidationReport, validate_step_file
from polecat_rt.geom_sdf import (
    AdaptiveSdfTree,
    BrepReconstructionReportProtocol,
    ExtractedMeshProtocol,
    RefinementZoneProtocol,
    SdfNodeProtocol,
    SparseField,
    reconstruct_brep_primitives,
)

__all__ = [
    "AnalyticalStepAudit",
    "StepReconstructionResult",
    "inspect_step_analytical_surfaces",
    "reconstruct_step_from_sdf",
]

_M_TO_MM: Final[float] = 1.0e3


@dataclass(frozen=True, slots=True)
class AnalyticalStepAudit:
    """OpenCascade & AP214 `.step` surface-type census on re-import."""

    step_path: Path
    validation: STEPValidationReport
    is_ap214: bool
    plane_faces: int
    cylinder_faces: int
    cone_faces: int
    sphere_faces: int
    torus_faces: int
    revolution_faces: int
    bspline_faces: int
    total_faces: int
    step_entities_present: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StepReconstructionResult:
    """Artifacts & telemetry produced by :func:`reconstruct_step_from_sdf`."""

    step_path: Path
    mesh: ExtractedMeshProtocol
    primitive_report: BrepReconstructionReportProtocol
    step_audit: AnalyticalStepAudit


def _unit(v: Sequence[float]) -> tuple[float, float, float]:
    arr = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(arr))
    if n < 1.0e-12:
        return (0.0, 0.0, 1.0)
    arr = arr / n
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _orthonormal_frame(axis_dir: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.asarray(_unit(axis_dir), dtype=float)
    helper = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax, helper)
    u = u / max(1.0e-12, float(np.linalg.norm(u)))
    v = np.cross(ax, u)
    return u, v, ax


def _locate_on_axis(
    axis_origin_mm: Sequence[float],
    axis_dir: Sequence[float],
    z_mid_mm: float,
) -> bd.Location:
    u, _, ax = _orthonormal_frame(axis_dir)
    o_proj = np.asarray(axis_origin_mm, dtype=float)
    o_perp = o_proj - np.dot(o_proj, ax) * ax
    pos = o_perp + z_mid_mm * ax
    plane = bd.Plane(
        origin=(float(pos[0]), float(pos[1]), float(pos[2])),
        x_dir=(float(u[0]), float(u[1]), float(u[2])),
        z_dir=(float(ax[0]), float(ax[1]), float(ax[2])),
    )
    return bd.Location(plane)


def _meridian_sketch_plane(ax: np.ndarray) -> bd.Plane:
    helper = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, ax)
    u = u / max(1.0e-12, float(np.linalg.norm(u)))
    z_sketch = np.cross(u, ax)
    return bd.Plane(
        origin=(0.0, 0.0, 0.0),
        x_dir=(float(u[0]), float(u[1]), float(u[2])),
        z_dir=(float(z_sketch[0]), float(z_sketch[1]), float(z_sketch[2])),
    )


def _collect_cylinders(
    faces: list[dict[str, Any]],
    dom_ax: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    coax_ext: list[dict[str, Any]] = []
    coax_int: list[dict[str, Any]] = []
    off_axis_int: list[dict[str, Any]] = []
    for f in faces:
        if f["kind"] != "Cylinder":
            continue
        p = dict(f["params"])
        c_ax = np.asarray(_unit(p["axis_dir"]), dtype=float)
        aligned = abs(float(np.dot(c_ax, dom_ax))) >= 0.96
        o = np.asarray(p["axis_origin"], dtype=float)
        o_perp = o - float(np.dot(o, dom_ax)) * dom_ax
        centered = float(np.linalg.norm(o_perp)) * _M_TO_MM < 1.5
        if p["is_internal_bore"]:
            if aligned and centered:
                coax_int.append(p)
            else:
                off_axis_int.append(p)
        elif aligned and centered:
            coax_ext.append(p)
        else:
            coax_ext.append(p)
    return coax_ext, coax_int, off_axis_int


def _build_revolved_contour_solid(
    faces: list[dict[str, Any]],
    dom_ax: np.ndarray,
) -> bd.Part | None:
    """Revolve exact meridian curves (`Line` for Cylinder/Cone/Plane, `Spline` for Revolution)."""
    sketch_plane = _meridian_sketch_plane(dom_ax)
    rev_axis = bd.Axis((0.0, 0.0, 0.0), (float(dom_ax[0]), float(dom_ax[1]), float(dom_ax[2])))

    ext_segments: list[tuple[float, float, str, list[tuple[float, float]]]] = []
    coax_ext, coax_int, off_axis_int = _collect_cylinders(faces, dom_ax)

    for f in faces:
        kind = f["kind"]
        p = f["params"]
        if kind == "SurfaceOfRevolution" and not p["is_internal"]:
            raw = p["profile_zr_m"]
            pts = sorted(
                ((float(r) * _M_TO_MM, float(z) * _M_TO_MM) for z, r in raw),
                key=lambda pt: pt[1],
            )
            # Collapse near-identical Z points
            cleaned: list[tuple[float, float]] = []
            for r_mm, z_mm in pts:
                if not cleaned or abs(z_mm - cleaned[-1][1]) >= 0.15:
                    cleaned.append((max(0.25, r_mm), z_mm))
            if len(cleaned) >= 2:
                ext_segments.append((cleaned[0][1], cleaned[-1][1], "spline", cleaned))
        elif kind == "Cone" and not p["is_internal"]:
            c_ax = np.asarray(_unit(p["axis_dir"]), dtype=float)
            sign_z = 1.0 if float(np.dot(c_ax, dom_ax)) >= 0.0 else -1.0
            apex_z = float(np.dot(np.asarray(p["apex"], dtype=float), dom_ax)) * _M_TO_MM
            z0 = apex_z + sign_z * float(p["z_min_m"]) * _M_TO_MM
            z1 = apex_z + sign_z * float(p["z_max_m"]) * _M_TO_MM
            r0 = max(0.25, float(p["r_at_z_min_m"]) * _M_TO_MM)
            r1 = max(0.25, float(p["r_at_z_max_m"]) * _M_TO_MM)
            pair = [(r0, z0), (r1, z1)] if z0 <= z1 else [(r1, z1), (r0, z0)]
            ext_segments.append((pair[0][1], pair[1][1], "line", pair))

    for cp in coax_ext:
        r_mm = float(cp["radius_m"]) * _M_TO_MM
        z0 = float(cp["z_min_m"]) * _M_TO_MM
        z1 = float(cp["z_max_m"]) * _M_TO_MM
        lo_z, hi_z = min(z0, z1), max(z0, z1)
        if hi_z - lo_z > 0.2:
            ext_segments.append((lo_z, hi_z, "line", [(r_mm, lo_z), (r_mm, hi_z)]))

    if not ext_segments:
        return None

    # Deduplicate overlapping segments along Z cleanly (prefer spline/cone where Z spans match)
    ext_segments.sort(key=lambda s: (0.5 * (s[0] + s[1]), -(s[1] - s[0])))
    chosen: list[tuple[float, float, str, list[tuple[float, float]]]] = []
    for seg in ext_segments:
        z0, z1, _, _ = seg
        overlaps = any(min(z1, c1) - max(z0, c0) > 0.65 * (z1 - z0) for c0, c1, _, _ in chosen)
        if not overlaps:
            chosen.append(seg)
    chosen.sort(key=lambda s: s[0])
    if not chosen:
        return None

    with bd.BuildPart() as part:
        with bd.BuildSketch(sketch_plane):
            with bd.BuildLine():
                first_r, first_z = chosen[0][3][0]
                last_pt = (0.0, first_z)
                if first_r > 1.0e-3:
                    bd.Line(last_pt, (first_r, first_z))
                    last_pt = (first_r, first_z)
                for _z0, _z1, kind, pts in chosen:
                    start_pt = pts[0]
                    if math.hypot(start_pt[0] - last_pt[0], start_pt[1] - last_pt[1]) > 0.05:
                        bd.Line(last_pt, start_pt)
                    if kind == "spline" and len(pts) >= 3:
                        bd.Spline(*pts)
                    else:
                        bd.Line(pts[0], pts[-1])
                    last_pt = pts[-1]
                end_z = last_pt[1]
                if last_pt[0] > 1.0e-3:
                    bd.Line(last_pt, (0.0, end_z))
                bd.Line((0.0, end_z), (0.0, first_z))
            bd.make_face()
        bd.revolve(axis=rev_axis)

        z_global_lo = chosen[0][0]
        z_global_hi = chosen[-1][1]
        for bp in coax_int + off_axis_int:
            r_b = float(bp["radius_m"]) * _M_TO_MM
            bz0 = float(bp["z_min_m"]) * _M_TO_MM
            bz1 = float(bp["z_max_m"]) * _M_TO_MM
            if bz0 <= z_global_lo + 1.5:
                bz0 -= 1.0
            if bz1 >= z_global_hi - 1.5:
                bz1 += 1.0
            h_b = max(0.5, bz1 - bz0)
            with bd.Locations(
                _locate_on_axis(
                    [v * _M_TO_MM for v in bp["axis_origin"]], bp["axis_dir"], 0.5 * (bz0 + bz1)
                )
            ):
                bd.Cylinder(radius=r_b, height=h_b, mode=bd.Mode.SUBTRACT)

    return part.part


def _build_analytical_solid_from_report(
    faces: list[dict[str, Any]],
    dom_ax: np.ndarray,
) -> bd.Part | None:
    planes = [f for f in faces if f["kind"] == "Plane"]
    cylinders = [f for f in faces if f["kind"] == "Cylinder"]
    cones = [f for f in faces if f["kind"] == "Cone"]
    spheres = [f for f in faces if f["kind"] == "Sphere"]
    tori = [f for f in faces if f["kind"] == "Torus"]
    revs = [f for f in faces if f["kind"] == "SurfaceOfRevolution"]

    # Case 1: Pure Sphere(s)
    if spheres and not cylinders and not cones and not revs and not planes:
        ext_s = [s["params"] for s in spheres if not s["params"]["is_internal"]]
        int_s = [s["params"] for s in spheres if s["params"]["is_internal"]]
        if ext_s:
            with bd.BuildPart() as part:
                for sp in ext_s:
                    cx, cy, cz = (float(v) * _M_TO_MM for v in sp["center"])
                    with bd.Locations((cx, cy, cz)):
                        bd.Sphere(radius=float(sp["radius_m"]) * _M_TO_MM)
                for sp in int_s:
                    cx, cy, cz = (float(v) * _M_TO_MM for v in sp["center"])
                    with bd.Locations((cx, cy, cz)):
                        bd.Sphere(radius=float(sp["radius_m"]) * _M_TO_MM, mode=bd.Mode.SUBTRACT)
            return part.part

    # Case 2: Pure Torus(es)
    if tori and not cylinders and not cones and not revs and not planes:
        ext_t = [t["params"] for t in tori if not t["params"]["is_internal"]]
        if ext_t:
            with bd.BuildPart() as part:
                for tp in ext_t:
                    loc = _locate_on_axis(
                        [float(v) * _M_TO_MM for v in tp["center"]],
                        tp["axis_dir"],
                        0.0,
                    )
                    with bd.Locations(loc):
                        bd.Torus(
                            major_radius=float(tp["major_radius_m"]) * _M_TO_MM,
                            minor_radius=float(tp["minor_radius_m"]) * _M_TO_MM,
                        )
            return part.part

    # Case 3: Revolved nozzle / aerospike / conical frustum assemblies
    if cones or revs:
        try:
            rev_part = _build_revolved_contour_solid(faces, dom_ax)
            if rev_part is not None:
                return rev_part
        except Exception:
            pass

    # Case 4: Flanged / stepped cylindrical shells + internal bores
    coax_ext, coax_int, off_axis_int = _collect_cylinders(faces, dom_ax)
    if coax_ext:
        z_all_lo = min(min(float(c["z_min_m"]), float(c["z_max_m"])) for c in coax_ext) * _M_TO_MM
        z_all_hi = max(max(float(c["z_min_m"]), float(c["z_max_m"])) for c in coax_ext) * _M_TO_MM
        # Snap plane bounds cleanly onto global axial limits
        for f in planes:
            pp = f["params"]
            p_n = np.asarray(_unit(pp["normal"]), dtype=float)
            if abs(float(np.dot(p_n, dom_ax))) >= 0.96:
                pz = float(np.dot(np.asarray(pp["origin"], dtype=float), dom_ax)) * _M_TO_MM
                if abs(pz - z_all_lo) < 1.5:
                    z_all_lo = min(z_all_lo, pz)
                if abs(pz - z_all_hi) < 1.5:
                    z_all_hi = max(z_all_hi, pz)

        with bd.BuildPart() as part:
            for cp in coax_ext:
                r_mm = float(cp["radius_m"]) * _M_TO_MM
                z0 = float(cp["z_min_m"]) * _M_TO_MM
                z1 = float(cp["z_max_m"]) * _M_TO_MM
                lo_z = z_all_lo if abs(min(z0, z1) - z_all_lo) < 1.5 else min(z0, z1)
                hi_z = z_all_hi if abs(max(z0, z1) - z_all_hi) < 1.5 else max(z0, z1)
                h_mm = max(0.5, hi_z - lo_z)
                loc = _locate_on_axis(
                    [float(v) * _M_TO_MM for v in cp["axis_origin"]],
                    cp["axis_dir"],
                    0.5 * (lo_z + hi_z),
                )
                with bd.Locations(loc):
                    bd.Cylinder(radius=r_mm, height=h_mm)

            for bp in coax_int + off_axis_int:
                r_b = float(bp["radius_m"]) * _M_TO_MM
                bz0 = min(float(bp["z_min_m"]), float(bp["z_max_m"])) * _M_TO_MM
                bz1 = max(float(bp["z_min_m"]), float(bp["z_max_m"])) * _M_TO_MM
                if bz0 <= z_all_lo + 1.5:
                    bz0 = z_all_lo - 1.0
                if bz1 >= z_all_hi - 1.5:
                    bz1 = z_all_hi + 1.0
                h_b = max(0.5, bz1 - bz0)
                loc = _locate_on_axis(
                    [float(v) * _M_TO_MM for v in bp["axis_origin"]],
                    bp["axis_dir"],
                    0.5 * (bz0 + bz1),
                )
                with bd.Locations(loc):
                    bd.Cylinder(radius=r_b, height=h_b, mode=bd.Mode.SUBTRACT)

            for tf in tori:
                tp = tf["params"]
                loc = _locate_on_axis(
                    [float(v) * _M_TO_MM for v in tp["center"]],
                    tp["axis_dir"],
                    0.0,
                )
                mode = bd.Mode.SUBTRACT if tp["is_internal"] else bd.Mode.ADD
                with bd.Locations(loc):
                    bd.Torus(
                        major_radius=float(tp["major_radius_m"]) * _M_TO_MM,
                        minor_radius=float(tp["minor_radius_m"]) * _M_TO_MM,
                        mode=mode,
                    )
        return part.part

    return None


def _build_bspline_patch_shape(patch_params: dict[str, Any]) -> TopoDS_Shape | None:
    gu = int(patch_params["grid_u"])
    gv = int(patch_params["grid_v"])
    pts = patch_params["control_points_m"]
    if gu < 2 or gv < 2 or len(pts) != gu * gv:
        return None
    grid_mm: list[list[tuple[float, float, float]]] = []
    idx = 0
    for _ in range(gu):
        row: list[tuple[float, float, float]] = []
        for _ in range(gv):
            x, y, z = (float(c) * _M_TO_MM for c in pts[idx])
            row.append((x, y, z))
            idx += 1
        grid_mm.append(row)
    face = bd.Face.make_surface_from_array_of_points(cast(Any, grid_mm))
    return face.wrapped if face.is_valid else None


def inspect_step_analytical_surfaces(step_path: str | os.PathLike[str]) -> AnalyticalStepAudit:
    """Re-import an AP214 `.step` file via OpenCascade and audit analytical B-Rep surface types."""
    path = Path(step_path)
    validation = validate_step_file(path)
    imported = bd.import_step(path)

    counts = {
        GeomAbs_Plane: 0,
        GeomAbs_Cylinder: 0,
        GeomAbs_Cone: 0,
        GeomAbs_Sphere: 0,
        GeomAbs_Torus: 0,
        GeomAbs_SurfaceOfRevolution: 0,
        GeomAbs_BSplineSurface: 0,
    }
    total_faces = 0
    for face in imported.faces():
        total_faces += 1
        surf = BRepAdaptor_Surface(face.wrapped)
        stype = surf.GetType()
        if stype in counts:
            counts[stype] += 1

    text = path.read_text(encoding="utf-8", errors="ignore")
    is_ap214 = "AUTOMOTIVE_DESIGN" in text
    tokens = [
        tok
        for tok in (
            "PLANE",
            "CYLINDRICAL_SURFACE",
            "CONICAL_SURFACE",
            "SPHERICAL_SURFACE",
            "TOROIDAL_SURFACE",
            "SURFACE_OF_REVOLUTION",
            "B_SPLINE_SURFACE",
        )
        if tok in text
    ]

    return AnalyticalStepAudit(
        step_path=path,
        validation=validation,
        is_ap214=is_ap214,
        plane_faces=counts[GeomAbs_Plane],
        cylinder_faces=counts[GeomAbs_Cylinder],
        cone_faces=counts[GeomAbs_Cone],
        sphere_faces=counts[GeomAbs_Sphere],
        torus_faces=counts[GeomAbs_Torus],
        revolution_faces=counts[GeomAbs_SurfaceOfRevolution],
        bspline_faces=counts[GeomAbs_BSplineSurface],
        total_faces=total_faces,
        step_entities_present=tuple(tokens),
    )


def reconstruct_step_from_sdf(
    sdf_node: SdfNodeProtocol,
    output_step_path: str | os.PathLike[str],
    *,
    adaptive_octree: bool = True,
    min_cell_size_mm: float = 0.80,
    max_cell_size_mm: float = 2.0,
    refinement_zones: Sequence[RefinementZoneProtocol] | None = None,
    dist_tol_mm: float = 0.25,
    normal_tol_deg: float = 14.0,
    min_inliers: int = 18,
) -> StepReconstructionResult:
    """Reconstruct exact analytical B-Rep solids & AP214 `.step` directly from a Polecat SDF."""
    out_path = Path(output_step_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if adaptive_octree and AdaptiveSdfTree is not None:
        tree = cast(Any, AdaptiveSdfTree).from_sdf(
            sdf_node,
            min_cell_size_mm=float(min_cell_size_mm),
            max_cell_size_mm=float(max_cell_size_mm),
            refinement_zones=list(refinement_zones) if refinement_zones else None,
        )
        mesh = cast(ExtractedMeshProtocol, tree.extract_mesh())
    elif SparseField is not None:
        field = cast(Any, SparseField).from_sdf(sdf_node, voxel_size_mm=float(min_cell_size_mm))
        mesh = cast(ExtractedMeshProtocol, field.extract_mesh())
    else:
        raise RuntimeError("polecat_sk geometry kernel is not compiled.")

    report = reconstruct_brep_primitives(
        mesh,
        sdf_node,
        dist_tol_mm=dist_tol_mm,
        normal_tol_deg=normal_tol_deg,
        min_inliers=min_inliers,
    )
    faces = [cast(dict[str, Any], f) for f in report.faces_as_dicts()]
    dom_ax = np.asarray(_unit(report.dominant_axis), dtype=float)

    analytical_part = _build_analytical_solid_from_report(faces, dom_ax)
    patch_shapes = [
        shp
        for f in faces
        if f["kind"] == "BsplinePatch"
        and (shp := _build_bspline_patch_shape(f["params"])) is not None
    ]

    if analytical_part is None and not patch_shapes:
        raise RuntimeError(
            "Unable to reconstruct any valid B-Rep solid or patch from segmented primitives."
        )

    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()

    if analytical_part is not None and not patch_shapes:
        shape_to_export: TopoDS_Shape = analytical_part.wrapped
    else:
        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)
        if analytical_part is not None:
            builder.Add(comp, analytical_part.wrapped)
        for pshp in patch_shapes:
            builder.Add(comp, pshp)
        shape_to_export = comp

    writer.Transfer(shape_to_export, STEPControl_AsIs)
    writer.Write(str(out_path))

    audit = inspect_step_analytical_surfaces(out_path)
    return StepReconstructionResult(
        step_path=out_path,
        mesh=mesh,
        primitive_report=report,
        step_audit=audit,
    )
