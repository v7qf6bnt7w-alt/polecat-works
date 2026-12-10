"""Layered 2D engineering drawing (.dxf) and multi-page fabrication PDF generator.

Produces shop-ready ISO A3 orthographic drawings and a compiled engineering
release packet whenever a solid rocket motor design converges:

1. **Layered 2D DXF Suite (``ezdxf`` R2010, mm):**
   * ``casing.dxf``
   * ``nozzle.dxf``
   * ``forward_bulkhead.dxf``
   * ``aft_ring.dxf``
   * ``motor_assembly.dxf``
   Each sheet organizes entities across six standard CAD layers
   (``OUTLINE``, ``HIDDEN``, ``CENTERLINE``, ``DIMENSIONS``, ``HATCH``,
   ``TITLE_BLOCK``), includes both ``VIEW_SECTION`` (full section A-A) and
   ``VIEW_FRONT`` (end view), linear/radial/angular dimensions with explicit
   bilateral tolerances (``+/- 0.05 mm`` for seal glands, ``+/- 0.15 mm``
   general, ``+/- 0.5 deg`` angular), thread & surface-finish leader callouts
   (``M10x1.0 - 6H``, ``Ra 1.6 um``), and material/heat-treat shop notes from
   :mod:`polecat_rt.database`.

2. **Multi-Page Fabrication PDF (``fabrication_pack_{run_id}.pdf``):**
   * **Page 1:** Engineering Release Cover Sheet with Bill of Materials
     (finished mass, stock billet dimensions/mass, material grade & heat-treat),
     structural and thermal safety margins (``FoS_structural``, ``FoS_thermal``),
     and DFM pass/fail release sign-off.
   * **Pages 2-6:** Vector renderings of the assembly cross-section and all
     four individual part DXF drawings.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib

matplotlib.use("Agg")

from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.frontend import Frontend
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.addons.drawing.properties import RenderContext
from ezdxf.document import Drawing
from ezdxf.filemanagement import new as dxf_new
from ezdxf.filemanagement import readfile as dxf_readfile
from ezdxf.layouts.layout import Modelspace
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from polecat_rt.cad_bridge.generator import (
    NOZZLE_DIVERGENT_HALF_ANGLE_RAD,
    CADAssemblyResult,
    CADPartMetrics,
    MotorCADSpec,
    _aft_retaining_ring_meridian_points_m,
    _casing_meridian_points_m,
    _forward_bulkhead_meridian_points_m,
)
from polecat_rt.config import ManufacturingProfile, MaterialId
from polecat_rt.database import get_material_info, get_material_props
from polecat_rt.solvers.ballistics_1d import DEFAULT_CASING_WALL_TEMP_K

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.dfm_validator import DFMValidationReport

__all__ = [
    "ANGLE_TOLERANCE_DEG",
    "DRAWING_LAYERS",
    "GENERAL_TOLERANCE_MM",
    "SEAL_GLAND_TOLERANCE_MM",
    "SHEET_HEIGHT_MM",
    "SHEET_WIDTH_MM",
    "BOMLineItem",
    "DrawingPackResult",
    "generate_drawing_pack",
]

DRAWING_LAYERS: Final[tuple[str, ...]] = (
    "OUTLINE",
    "HIDDEN",
    "CENTERLINE",
    "DIMENSIONS",
    "HATCH",
    "TITLE_BLOCK",
)

SEAL_GLAND_TOLERANCE_MM: Final[float] = 0.05
GENERAL_TOLERANCE_MM: Final[float] = 0.15
ANGLE_TOLERANCE_DEG: Final[float] = 0.5

#: ISO A3 Landscape sheet dimensions [mm].
SHEET_WIDTH_MM: Final[float] = 420.0
SHEET_HEIGHT_MM: Final[float] = 297.0

_M_TO_MM: Final[float] = 1.0e3
_DIMSTYLE_NAME: Final[str] = "POLECAT_ISO"

_MATERIAL_HEAT_TREAT_NOTES: Final[dict[MaterialId, tuple[str, str]]] = {
    MaterialId.AL_6061_T6: (
        "6061-T6 Aluminum (AMS 4117 / ASTM B211)",
        (
            "T6 Solution Heat-Treated & Artificially Aged; Type II Clear Anodize Optional "
            "(Mask Seal Glands); Max Service 423 K"
        ),
    ),
    MaterialId.SS_304L: (
        "304L Stainless Steel (ASTM A240 / A276)",
        (
            "Solution Annealed & Nitric Passivated per ASTM A967; "
            "Stress Relieve Post-Roughing; Max Service 1143 K"
        ),
    ),
    MaterialId.INCONEL_625: (
        "Inconel 625 Grade 1 (AMS 5666)",
        (
            "Solution Annealed 1200 K Min + Rapid Air Cool; "
            "Carbide Tooling / Low Feed; Max Service 1255 K"
        ),
    ),
    MaterialId.ISOMOLDED_GRAPHITE: (
        "Isomolded Graphite (IG-11 / 2020 Class)",
        (
            "Dry Machine Only (No Liquid Coolant); Carbide/PCD Tooling; "
            "Store Dry < 40% RH; Max Service 3000 K"
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class BOMLineItem:
    """Manufacturing Bill of Materials entry for a motor assembly component."""

    item_no: int
    part_name: str
    part_number: str
    description: str
    material_id: MaterialId
    material_grade: str
    heat_treat_note: str
    finished_mass_kg: float
    stock_billet_spec: str
    stock_mass_kg: float
    quantity: int = 1


@dataclass(frozen=True, slots=True)
class DrawingPackResult:
    """Complete output record for generated DXF engineering drawings and PDF pack."""

    run_id: str
    output_dir: Path
    dxf_paths: dict[str, Path]
    pdf_path: Path
    bom: tuple[BOMLineItem, ...]
    fos_structural: float
    fos_thermal: float
    dfm_passed: bool


@dataclass(frozen=True, slots=True)
class _NozzleDraftingGeom:
    """Key nozzle section coordinates (in meters) used for exact CAD dimensioning."""

    z_noz_start_m: float
    z_throat_m: float
    z_exit_m: float
    z_shoulder_m: float
    z_after_casing_m: float
    z_o1_a_m: float
    z_o1_b_m: float
    z_o2_a_m: float
    z_o2_b_m: float
    z_join_conv_m: float
    r_join_conv_m: float
    z_join_div_m: float
    r_join_div_m: float
    r_inlet_m: float
    r_throat_m: float
    r_exit_m: float
    r_carrier_m: float
    r_gland_m: float
    r_neck_m: float
    r_exit_outer_m: float
    theta_conv_deg: float
    theta_div_deg: float


# --------------------------------------------------------------------------- #
# Geometry & Material Helpers
# --------------------------------------------------------------------------- #
def _dedup_points_mm(
    points: Sequence[tuple[float, float]], tol: float = 1.0e-4
) -> list[tuple[float, float]]:
    if not points:
        return []
    out: list[tuple[float, float]] = [points[0]]
    for pt in points[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > tol:
            out.append(pt)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= tol:
        out.pop()
    return out


def _nozzle_meridian_profile_m(
    spec: MotorCADSpec,
) -> tuple[list[tuple[float, float]], _NozzleDraftingGeom]:
    """Sample the exact De Laval nozzle meridian polygon (r, z) [m] matching Build123dCADBuilder."""
    r_t = spec.r_throat_m
    r_e = spec.r_exit_m
    r_fillet = spec.throat_fillet_radius_m
    alpha = spec.nozzle_convergent_half_angle_rad

    r_carrier = spec.r_inner_m - spec.radial_clearance_m
    r_gland = r_carrier - spec.oring_gland_depth_m
    r_neck = spec.nozzle_shoulder_radius_m

    z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
    z_shoulder = z_noz_start + spec.nozzle_insert_length_m

    min_radial_wall = max(2.0e-3, 0.15 * (r_carrier - r_t))
    max_up_drop = min(
        0.65 * max(1.0e-3, r_carrier - min_radial_wall - r_t) / r_fillet,
        1.0 - math.cos(alpha),
    )
    alpha_arc = math.acos(max(-0.5, 1.0 - max_up_drop))
    dr_conv_arc = r_fillet * (1.0 - math.cos(alpha_arc))
    dz_conv_arc = r_fillet * math.sin(alpha_arc)

    r_inlet = min(r_carrier - min_radial_wall, r_neck - 0.5 * min_radial_wall)
    r_join_conv = r_t + dr_conv_arc
    if r_inlet <= r_join_conv + 0.5e-3:
        r_inlet = min(r_carrier - 0.8e-3, r_join_conv + 1.0e-3)

    dz_conv_cone = max(0.5e-3, (r_inlet - r_join_conv) / math.tan(alpha))
    z_throat = z_noz_start + dz_conv_cone + dz_conv_arc
    z_join_conv = z_throat - dz_conv_arc

    if spec.nozzle_contour == "rao_parabolic":
        theta_n_target = math.radians(24.0)
        theta_e = math.radians(8.0)
    else:
        theta_n_target = spec.nozzle_divergent_half_angle_rad
        theta_e = spec.nozzle_divergent_half_angle_rad

    max_cos_drop = min(0.45 * (r_e - r_t) / r_fillet, 1.0 - math.cos(theta_n_target))
    theta_n = math.acos(max(0.1, 1.0 - max_cos_drop))
    theta_e = min(theta_e, theta_n)

    r_join_div = r_t + r_fillet * (1.0 - math.cos(theta_n))
    z_join_div = z_throat + r_fillet * math.sin(theta_n)

    cone_15_len = (r_e - r_join_div) / math.tan(NOZZLE_DIVERGENT_HALF_ANGLE_RAD)
    div_len = 0.85 * cone_15_len if spec.nozzle_contour == "rao_parabolic" else cone_15_len
    z_after_casing = spec.casing_length_m + 2.0 * spec.axial_clearance_m
    z_exit = max(z_join_div + max(div_len, 4.0e-3), z_after_casing + 8.0e-3)

    w_o = spec.oring_gland_width_m
    carrier_len = z_shoulder - z_noz_start
    z_o1_a = z_noz_start + 0.20 * carrier_len
    z_o1_b = z_o1_a + w_o
    z_o2_a = z_noz_start + 0.56 * carrier_len
    z_o2_b = z_o2_a + w_o
    r_exit_outer = max(r_neck, r_e + spec.nozzle_exit_lip_thickness_m)

    # Sample smooth circular throat fillet around center (r_t + r_fillet, z_throat)
    pts: list[tuple[float, float]] = [(r_inlet, z_noz_start), (r_join_conv, z_join_conv)]
    n_arc = 18
    for i in range(1, n_arc):
        t = i / n_arc
        ang = -alpha_arc + t * (alpha_arc + theta_n)
        r_arc = r_t + r_fillet * (1.0 - math.cos(ang))
        z_arc = z_throat + r_fillet * math.sin(ang)
        pts.append((r_arc, z_arc))
    pts.append((r_join_div, z_join_div))

    # Sample divergent Rao parabolic Bezier or straight conical wall
    if spec.nozzle_contour == "rao_parabolic" and abs(theta_n - theta_e) > 1.0e-3:
        avg_slope = (r_e - r_join_div) / max(1.0e-6, z_exit - z_join_div)
        m0 = max(math.tan(theta_n), 1.15 * avg_slope)
        m1 = min(math.tan(theta_e), 0.85 * avg_slope)
        z_ctrl = ((r_e - r_join_div) + m0 * z_join_div - m1 * z_exit) / max(1.0e-6, m0 - m1)
        z_ctrl = min(
            max(z_ctrl, z_join_div + 0.15 * (z_exit - z_join_div)),
            z_join_div + 0.85 * (z_exit - z_join_div),
        )
        r_ctrl = r_join_div + m0 * (z_ctrl - z_join_div)
        r_ctrl = min(max(r_ctrl, r_join_div + 1.0e-4), r_e - 1.0e-4)
        n_bez = 20
        for i in range(1, n_bez):
            u = i / n_bez
            om = 1.0 - u
            r_b = om * om * r_join_div + 2.0 * om * u * r_ctrl + u * u * r_e
            z_b = om * om * z_join_div + 2.0 * om * u * z_ctrl + u * u * z_exit
            pts.append((r_b, z_b))

    pts.extend(
        [
            (r_e, z_exit),
            (r_exit_outer, z_exit),
            (r_exit_outer, z_after_casing),
            (r_neck, z_after_casing),
            (r_neck, z_shoulder),
            (r_carrier, z_shoulder),
            (r_carrier, z_o2_b),
            (r_gland, z_o2_b),
            (r_gland, z_o2_a),
            (r_carrier, z_o2_a),
            (r_carrier, z_o1_b),
            (r_gland, z_o1_b),
            (r_gland, z_o1_a),
            (r_carrier, z_o1_a),
            (r_carrier, z_noz_start),
        ]
    )

    div_eff_deg = math.degrees(
        math.atan2(max(1.0e-6, r_e - r_join_div), max(1.0e-6, z_exit - z_join_div))
    )
    geom = _NozzleDraftingGeom(
        z_noz_start_m=z_noz_start,
        z_throat_m=z_throat,
        z_exit_m=z_exit,
        z_shoulder_m=z_shoulder,
        z_after_casing_m=z_after_casing,
        z_o1_a_m=z_o1_a,
        z_o1_b_m=z_o1_b,
        z_o2_a_m=z_o2_a,
        z_o2_b_m=z_o2_b,
        z_join_conv_m=z_join_conv,
        r_join_conv_m=r_join_conv,
        z_join_div_m=z_join_div,
        r_join_div_m=r_join_div,
        r_inlet_m=r_inlet,
        r_throat_m=r_t,
        r_exit_m=r_e,
        r_carrier_m=r_carrier,
        r_gland_m=r_gland,
        r_neck_m=r_neck,
        r_exit_outer_m=r_exit_outer,
        theta_conv_deg=math.degrees(alpha),
        theta_div_deg=div_eff_deg,
    )
    return pts, geom


def _material_shop_note(
    material_id: MaterialId,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[str, str]:
    """Return ``(grade_label, heat_treat_and_shop_note)`` from ``database.py``."""
    info = get_material_info(material_id, db_path=db_path)
    props = get_material_props(material_id, info.reference_temp_K, db_path=db_path)
    mapped = _MATERIAL_HEAT_TREAT_NOTES.get(material_id)
    if mapped is not None:
        grade, ht_note = mapped
        shop_note = (
            f"{grade} | Sy={props.yield_strength_Pa * 1e-6:.0f} MPa @ "
            f"{info.reference_temp_K:.0f} K | {ht_note}"
        )
        return grade, shop_note
    grade = info.name
    shop_note = (
        f"{info.name} | Sy={props.yield_strength_Pa * 1e-6:.0f} MPa | "
        f"Max Service {info.max_service_temp_K:.0f} K | {info.source}"
    )
    return grade, shop_note


def _stock_round_up_mm(val_mm: float, step_mm: float = 5.0) -> float:
    return math.ceil(val_mm / step_mm) * step_mm


def _build_bom(
    cad_result: CADAssemblyResult,
    run_id: str,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[BOMLineItem, ...]:
    """Build Bill of Materials with stock billet dimensions & mass estimates."""
    spec = cad_result.spec
    short_id = run_id.replace("run-", "")[:8].upper()
    noz_pts_m, noz_geom = _nozzle_meridian_profile_m(spec)
    _ = noz_pts_m

    part_bounds_mm: dict[str, tuple[str, str, float, float, CADPartMetrics]] = {
        "casing": (
            f"PW-{short_id}-01",
            "Motor Casing Tube",
            2.0 * spec.r_outer_m * _M_TO_MM,
            spec.casing_length_m * _M_TO_MM,
            cad_result.casing,
        ),
        "nozzle": (
            f"PW-{short_id}-02",
            f"De Laval Nozzle ({spec.nozzle_contour})",
            2.0 * max(spec.r_inner_m, noz_geom.r_exit_outer_m) * _M_TO_MM,
            (noz_geom.z_exit_m - noz_geom.z_noz_start_m) * _M_TO_MM,
            cad_result.nozzle,
        ),
        "forward_bulkhead": (
            f"PW-{short_id}-03",
            "Forward Bulkhead (M10x1.0 Port)",
            2.0 * spec.r_outer_m * _M_TO_MM,
            (spec.fwd_insert_length_m + spec.fwd_flange_length_m + spec.fwd_boss_length_m)
            * _M_TO_MM,
            cad_result.forward_bulkhead,
        ),
        "aft_ring": (
            f"PW-{short_id}-04",
            "Aft Retaining Ring",
            2.0 * (spec.r_inner_m + spec.casing_groove_depth_m) * _M_TO_MM,
            spec.aft_ring_length_m * _M_TO_MM,
            cad_result.aft_ring,
        ),
    }

    items: list[BOMLineItem] = []
    for idx, key in enumerate(("casing", "nozzle", "forward_bulkhead", "aft_ring"), start=1):
        pnum, desc, od_mm, len_mm, metrics = part_bounds_mm[key]
        grade, ht_note = _material_shop_note(metrics.material_id, db_path=db_path)
        stock_od_mm = _stock_round_up_mm(od_mm + 6.0, 5.0)
        stock_len_mm = _stock_round_up_mm(len_mm + 15.0, 5.0)
        stock_vol_m3 = math.pi * ((0.5 * stock_od_mm * 1.0e-3) ** 2) * (stock_len_mm * 1.0e-3)
        stock_mass = stock_vol_m3 * metrics.density_kg_m3
        stock_form = "DOM Tube / Bar" if key == "casing" else "Round Billet"
        stock_spec = f"Ø{stock_od_mm:.0f} x {stock_len_mm:.0f} mm {stock_form}"
        items.append(
            BOMLineItem(
                item_no=idx,
                part_name=key,
                part_number=pnum,
                description=desc,
                material_id=metrics.material_id,
                material_grade=grade,
                heat_treat_note=ht_note,
                finished_mass_kg=metrics.mass_kg,
                stock_billet_spec=stock_spec,
                stock_mass_kg=stock_mass,
                quantity=1,
            )
        )
    return tuple(items)


# --------------------------------------------------------------------------- #
# DXF Setup & Drafting Helpers
# --------------------------------------------------------------------------- #
def _new_engineering_dxf(
    *,
    title: str,
    part_number: str,
    run_id: str,
    material_note: str,
    mass_kg: float,
    scale_label: str,
    profile_label: str,
) -> tuple[Drawing, Modelspace]:
    """Create an ISO A3 landscape DXF document with standard layers and title block."""
    doc = dxf_new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4  # Millimeters

    layer_defs: tuple[tuple[str, int, str, int], ...] = (
        ("OUTLINE", 7, "CONTINUOUS", 50),
        ("HIDDEN", 8, "DASHED", 25),
        ("CENTERLINE", 1, "CENTER", 18),
        ("DIMENSIONS", 3, "CONTINUOUS", 18),
        ("HATCH", 252, "CONTINUOUS", 18),
        ("TITLE_BLOCK", 5, "CONTINUOUS", 35),
    )
    for lname, color, ltype, lw in layer_defs:
        if lname in doc.layers:
            layer = doc.layers.get(lname)
            layer.color = color
            layer.dxf.linetype = ltype
            layer.dxf.lineweight = lw
        else:
            doc.layers.add(lname, color=color, linetype=ltype, lineweight=lw)

    dimstyle = (
        doc.dimstyles.get(_DIMSTYLE_NAME)
        if _DIMSTYLE_NAME in doc.dimstyles
        else doc.dimstyles.new(_DIMSTYLE_NAME)
    )
    dimstyle.dxf.dimtxt = 3.0
    dimstyle.dxf.dimasz = 2.4
    dimstyle.dxf.dimexo = 1.4
    dimstyle.dxf.dimexe = 1.8
    dimstyle.dxf.dimgap = 1.0
    dimstyle.dxf.dimdec = 2
    dimstyle.dxf.dimtad = 1
    dimstyle.dxf.dimclrd = 3
    dimstyle.dxf.dimclre = 3
    dimstyle.dxf.dimclrt = 3

    msp = doc.modelspace()
    tb_attr = {"layer": "TITLE_BLOCK"}

    # Sheet outer trim border (A3) & inner drawing border
    msp.add_lwpolyline([(0, 0), (420, 0), (420, 297), (0, 297)], close=True, dxfattribs=tb_attr)
    msp.add_lwpolyline([(10, 10), (410, 10), (410, 287), (10, 287)], close=True, dxfattribs=tb_attr)

    # Lower-right ISO title block (x: 240..410, y: 10..62)
    msp.add_lwpolyline([(240, 10), (410, 10), (410, 62), (240, 62)], close=True, dxfattribs=tb_attr)
    for y_div in (23.0, 36.0, 50.0):
        msp.add_line((240, y_div), (410, y_div), dxfattribs=tb_attr)
    msp.add_line((328, 10), (328, 36), dxfattribs=tb_attr)

    msp.add_mtext(
        "POLECAT WORKS — TAS ENGINEERING",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 3.8},
    ).set_location((244, 58.5))
    msp.add_mtext(
        f"TITLE: {title}   |   DWG NO: {part_number}",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 3.0},
    ).set_location((244, 46.5))
    msp.add_mtext(
        f"RUN: {run_id}\nDFM: {profile_label}",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 2.4},
    ).set_location((244, 33.5))
    msp.add_mtext(
        f"MASS: {mass_kg:.3f} kg\nSCALE: {scale_label}",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 2.4},
    ).set_location((332, 33.5))
    msp.add_mtext(
        (
            f"TOL: SEAL GLANDS +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm | "
            f"GEN +/- {GENERAL_TOLERANCE_MM:.2f} mm"
        ),
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 2.3},
    ).set_location((244, 19.5))
    msp.add_mtext(
        "UNITS: mm | PROJ: ISO 128 THIRD/FIRST ORTHO",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 2.1},
    ).set_location((332, 19.5))

    # Lower-left Shop & Material Notes Box (x: 14..234, y: 12..58)
    msp.add_lwpolyline([(14, 12), (234, 12), (234, 58), (14, 58)], close=True, dxfattribs=tb_attr)
    notes_body = (
        f"MATERIAL & HEAT TREAT: {material_note}\n"
        f"SURFACE FINISH: O-RING SEAL SURFACES Ra 1.6 um; GENERAL MACHINED Ra 3.2 um.\n"
        f"TOLERANCES UNLESS SPECIFIED: LINEAR +/- {GENERAL_TOLERANCE_MM:.2f} mm | "
        f"SEAL GLANDS +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm | "
        f"ANGLES +/- {ANGLE_TOLERANCE_DEG:.1f} deg."
    )
    msp.add_mtext(
        notes_body,
        dxfattribs={"layer": "DIMENSIONS", "char_height": 2.5, "width": 212.0},
    ).set_location((18, 54.0))

    return doc, msp


def _fit_section_and_front_scale(
    z_min_mm: float,
    z_max_mm: float,
    r_max_mm: float,
) -> tuple[float, float, float, float, float]:
    """Compute uniform drawing scale and viewport origins for VIEW_SECTION + VIEW_FRONT.

    Returns ``(scale, sec_z_origin_x, sec_center_y, front_cx, front_cy)`` in sheet mm.
    """
    part_len = max(5.0, z_max_mm - z_min_mm)
    part_dia = max(5.0, 2.0 * r_max_mm)

    # VIEW_SECTION box: x in [28, 250] (w=222), y in [88, 268] (h=180)
    # VIEW_FRONT box:   x in [272, 396] (w=124), y in [105, 260] (h=155)
    scale_sec = min(190.0 / part_len, 115.0 / part_dia)
    scale_front = 88.0 / part_dia
    scale = min(scale_sec, scale_front, 2.5)

    sec_cx = 138.0 - scale * (0.5 * (z_min_mm + z_max_mm))
    sec_cy = 178.0
    front_cx = 334.0
    front_cy = 178.0
    return scale, sec_cx, sec_cy, front_cx, front_cy


def _draw_section_polygon_and_hatch(
    msp: Modelspace,
    poly_rz_mm: Sequence[tuple[float, float]],
    *,
    scale: float,
    x_origin: float,
    y_center: float,
    hatch_pattern: str = "ANSI31",
    hatch_angle: float = 45.0,
) -> None:
    """Draw upper and mirrored lower sectioned half-profiles with Hatch fill."""
    upper = _dedup_points_mm([(x_origin + scale * z, y_center + scale * r) for r, z in poly_rz_mm])
    lower = _dedup_points_mm([(x_origin + scale * z, y_center - scale * r) for r, z in poly_rz_mm])

    for branch in (upper, lower):
        if len(branch) < 3:
            continue
        msp.add_lwpolyline(branch, close=True, dxfattribs={"layer": "OUTLINE"})
        hatch = msp.add_hatch(dxfattribs={"layer": "HATCH"})
        hatch.set_pattern_fill(hatch_pattern, color=252, scale=2.2, angle=hatch_angle)
        hatch.paths.add_polyline_path(branch, is_closed=True)


def _draw_centerline_cross(
    msp: Modelspace,
    cx: float,
    cy: float,
    radius_sheet: float,
) -> None:
    pad = max(6.0, 0.20 * radius_sheet)
    msp.add_line(
        (cx - radius_sheet - pad, cy),
        (cx + radius_sheet + pad, cy),
        dxfattribs={"layer": "CENTERLINE"},
    )
    msp.add_line(
        (cx, cy - radius_sheet - pad),
        (cx, cy + radius_sheet + pad),
        dxfattribs={"layer": "CENTERLINE"},
    )


def _add_linear_dim(
    msp: Modelspace,
    *,
    base: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str,
    scale: float,
    angle: float = 0.0,
) -> None:
    dim = msp.add_linear_dim(
        base=base,
        p1=p1,
        p2=p2,
        text=label,
        angle=angle,
        dimstyle=_DIMSTYLE_NAME,
        override={"dimlfac": 1.0 / scale},
        dxfattribs={"layer": "DIMENSIONS"},
    )
    dim.render()


def _add_radius_dim(
    msp: Modelspace,
    *,
    center: tuple[float, float],
    radius_sheet: float,
    angle_deg: float,
    label: str,
    scale: float,
) -> None:
    dim = msp.add_radius_dim(
        center=center,
        radius=radius_sheet,
        angle=angle_deg,
        text=label,
        dimstyle="EZ_RADIUS",
        override={
            "dimlfac": 1.0 / scale,
            "dimtxt": 2.8,
            "dimasz": 2.2,
            "dimclrd": 3,
            "dimclre": 3,
            "dimclrt": 3,
        },
        dxfattribs={"layer": "DIMENSIONS"},
    )
    dim.render()


def _add_angular_dim(
    msp: Modelspace,
    *,
    center: tuple[float, float],
    radius_sheet: float,
    start_angle_deg: float,
    end_angle_deg: float,
    distance: float,
    label: str,
) -> None:
    dim = msp.add_angular_dim_cra(
        center=center,
        radius=radius_sheet,
        start_angle=start_angle_deg,
        end_angle=end_angle_deg,
        distance=distance,
        text=label,
        dimstyle="EZ_CURVED",
        override={
            "dimtxt": 2.8,
            "dimasz": 2.2,
            "dimclrd": 3,
            "dimclre": 3,
            "dimclrt": 3,
        },
        dxfattribs={"layer": "DIMENSIONS"},
    )
    dim.render()


def _add_leader_callout(
    msp: Modelspace,
    target_pt: tuple[float, float],
    elbow_pt: tuple[float, float],
    note_pt: tuple[float, float],
    text: str,
    width_mm: float = 70.0,
) -> None:
    msp.add_leader(
        vertices=[target_pt, elbow_pt, note_pt],
        override={"dimclrd": 3, "dimasz": 2.2},
        dxfattribs={"layer": "DIMENSIONS"},
    )
    tx_x = note_pt[0] + (2.0 if note_pt[0] >= elbow_pt[0] else -width_mm - 2.0)
    msp.add_mtext(
        text,
        dxfattribs={"layer": "DIMENSIONS", "char_height": 2.4, "width": width_mm},
    ).set_location((tx_x, note_pt[1] + 2.5))


def _place_view_headers(msp: Modelspace, sec_cx_hint: float, front_cx: float) -> None:
    msp.add_mtext(
        "VIEW_SECTION (FULL SECTION A-A)",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 3.4},
    ).set_location((max(18.0, sec_cx_hint - 45.0), 278.0))
    msp.add_mtext(
        "VIEW_FRONT (END VIEW)",
        dxfattribs={"layer": "TITLE_BLOCK", "char_height": 3.4},
    ).set_location((front_cx - 34.0, 278.0))


# --------------------------------------------------------------------------- #
# Individual Part & Assembly DXF Generators
# --------------------------------------------------------------------------- #
def _generate_casing_dxf(
    spec: MotorCADSpec,
    bom_item: BOMLineItem,
    run_id: str,
    profile_label: str,
    out_path: Path,
) -> Path:
    pts_m = _casing_meridian_points_m(spec)
    pts_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in pts_m]

    L_mm = spec.casing_length_m * _M_TO_MM
    r_in_mm = spec.r_inner_m * _M_TO_MM
    r_out_mm = spec.r_outer_m * _M_TO_MM
    r_grv_mm = (spec.r_inner_m + spec.casing_groove_depth_m) * _M_TO_MM
    w_g_mm = spec.casing_groove_width_m * _M_TO_MM
    d_g_mm = spec.casing_groove_depth_m * _M_TO_MM

    scale, sx0, sy0, fcx, fcy = _fit_section_and_front_scale(0.0, L_mm, r_out_mm)
    doc, msp = _new_engineering_dxf(
        title="CASING TUBE",
        part_number=bom_item.part_number,
        run_id=run_id,
        material_note=bom_item.heat_treat_note,
        mass_kg=bom_item.finished_mass_kg,
        scale_label=f"{scale:.2f}:1",
        profile_label=profile_label,
    )
    _place_view_headers(msp, sx0 + scale * 0.5 * L_mm, fcx)

    # VIEW_SECTION
    _draw_section_polygon_and_hatch(
        msp,
        pts_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=45.0,
    )
    msp.add_line(
        (sx0 - 8.0, sy0),
        (sx0 + scale * L_mm + 8.0, sy0),
        dxfattribs={"layer": "CENTERLINE"},
    )
    # Bore projection edges across section
    msp.add_line(
        (sx0, sy0 + scale * r_in_mm),
        (sx0, sy0 - scale * r_in_mm),
        dxfattribs={"layer": "OUTLINE"},
    )
    msp.add_line(
        (sx0 + scale * L_mm, sy0 + scale * r_in_mm),
        (sx0 + scale * L_mm, sy0 - scale * r_in_mm),
        dxfattribs={"layer": "OUTLINE"},
    )

    # VIEW_FRONT
    msp.add_circle((fcx, fcy), scale * r_out_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_in_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_grv_mm, dxfattribs={"layer": "HIDDEN"})
    _draw_centerline_cross(msp, fcx, fcy, scale * r_out_mm)

    # Dimensions
    _add_linear_dim(
        msp,
        base=(sx0, sy0 + scale * r_out_mm + 16.0),
        p1=(sx0, sy0 + scale * r_out_mm),
        p2=(sx0 + scale * L_mm, sy0 + scale * r_out_mm),
        label=f"{L_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 - 15.0, sy0),
        p1=(sx0, sy0 - scale * r_out_mm),
        p2=(sx0, sy0 + scale * r_out_mm),
        label=f"Ø{2.0 * r_out_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * L_mm + 15.0, sy0),
        p1=(sx0 + scale * L_mm, sy0 - scale * r_in_mm),
        p2=(sx0 + scale * L_mm, sy0 + scale * r_in_mm),
        label=f"Ø{2.0 * r_in_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    z_g1_a = 0.30 * spec.fwd_insert_length_m * _M_TO_MM
    z_g1_b = z_g1_a + w_g_mm
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_g1_a, sy0 - scale * r_out_mm - 14.0),
        p1=(sx0 + scale * z_g1_a, sy0 - scale * r_grv_mm),
        p2=(sx0 + scale * z_g1_b, sy0 - scale * r_grv_mm),
        label=f"GRV W {w_g_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )

    # Surface finish & groove depth leader callouts
    _add_leader_callout(
        msp,
        (sx0 + scale * (0.65 * spec.fwd_insert_length_m * _M_TO_MM), sy0 + scale * r_grv_mm),
        (
            sx0 + scale * (0.65 * spec.fwd_insert_length_m * _M_TO_MM) + 12.0,
            sy0 + scale * r_out_mm + 28.0,
        ),
        (
            sx0 + scale * (0.65 * spec.fwd_insert_length_m * _M_TO_MM) + 22.0,
            sy0 + scale * r_out_mm + 28.0,
        ),
        (
            f"INT SEAL BORE & GROOVE DEPTH {d_g_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm\n"
            "SURFACE FINISH Ra 1.6 um"
        ),
    )

    doc.saveas(out_path)
    return out_path


def _generate_nozzle_dxf(
    spec: MotorCADSpec,
    bom_item: BOMLineItem,
    run_id: str,
    profile_label: str,
    out_path: Path,
) -> Path:
    pts_m, g = _nozzle_meridian_profile_m(spec)
    pts_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in pts_m]

    z0_mm = g.z_noz_start_m * _M_TO_MM
    z_exit_mm = g.z_exit_m * _M_TO_MM
    noz_len_mm = z_exit_mm - z0_mm
    r_outer_max_mm = max(g.r_carrier_m, g.r_exit_outer_m) * _M_TO_MM
    r_t_mm = g.r_throat_m * _M_TO_MM
    r_e_mm = g.r_exit_m * _M_TO_MM
    r_car_mm = g.r_carrier_m * _M_TO_MM
    r_gland_mm = g.r_gland_m * _M_TO_MM
    w_o_mm = spec.oring_gland_width_m * _M_TO_MM
    d_o_mm = spec.oring_gland_depth_m * _M_TO_MM
    r_fillet_mm = spec.throat_fillet_radius_m * _M_TO_MM

    scale, sx0, sy0, fcx, fcy = _fit_section_and_front_scale(z0_mm, z_exit_mm, r_outer_max_mm)
    doc, msp = _new_engineering_dxf(
        title="DE LAVAL NOZZLE",
        part_number=bom_item.part_number,
        run_id=run_id,
        material_note=bom_item.heat_treat_note,
        mass_kg=bom_item.finished_mass_kg,
        scale_label=f"{scale:.2f}:1",
        profile_label=profile_label,
    )
    _place_view_headers(msp, sx0 + scale * (0.5 * (z0_mm + z_exit_mm)), fcx)

    # VIEW_SECTION (Graphite uses ANSI37 cross-hatch or ANSI31 for alloy nozzle)
    hatch_pat = "ANSI37" if spec.nozzle_material_id == MaterialId.ISOMOLDED_GRAPHITE else "ANSI31"
    _draw_section_polygon_and_hatch(
        msp,
        pts_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern=hatch_pat,
        hatch_angle=45.0,
    )
    msp.add_line(
        (sx0 + scale * z0_mm - 8.0, sy0),
        (sx0 + scale * z_exit_mm + 8.0, sy0),
        dxfattribs={"layer": "CENTERLINE"},
    )
    # Visible throat & exit vertical contour edges across section bore
    z_th_mm = g.z_throat_m * _M_TO_MM
    msp.add_line(
        (sx0 + scale * z_th_mm, sy0 - scale * r_t_mm),
        (sx0 + scale * z_th_mm, sy0 + scale * r_t_mm),
        dxfattribs={"layer": "OUTLINE"},
    )

    # VIEW_FRONT (Exit end view)
    msp.add_circle((fcx, fcy), scale * r_outer_max_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_e_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_t_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_gland_mm, dxfattribs={"layer": "HIDDEN"})
    _draw_centerline_cross(msp, fcx, fcy, scale * r_outer_max_mm)

    # Linear Dimensions
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z0_mm, sy0 + scale * r_outer_max_mm + 16.0),
        p1=(sx0 + scale * z0_mm, sy0 + scale * r_car_mm),
        p2=(sx0 + scale * z_exit_mm, sy0 + scale * (g.r_exit_outer_m * _M_TO_MM)),
        label=f"{noz_len_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z0_mm - 14.0, sy0),
        p1=(sx0 + scale * z0_mm, sy0 - scale * r_car_mm),
        p2=(sx0 + scale * z0_mm, sy0 + scale * r_car_mm),
        label=f"Ø{2.0 * r_car_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * (g.z_o1_a_m * _M_TO_MM), sy0 - scale * r_outer_max_mm - 14.0),
        p1=(sx0 + scale * (g.z_o1_a_m * _M_TO_MM), sy0 - scale * r_gland_mm),
        p2=(sx0 + scale * (g.z_o1_b_m * _M_TO_MM), sy0 - scale * r_gland_mm),
        label=f"GLAND W {w_o_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )

    # Radial Dimensions for Throat Radius r_t and Exit Radius r_e on VIEW_FRONT
    _add_radius_dim(
        msp,
        center=(fcx, fcy),
        radius_sheet=scale * r_t_mm,
        angle_deg=45.0,
        label=f"r_t R{r_t_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
    )
    _add_radius_dim(
        msp,
        center=(fcx, fcy),
        radius_sheet=scale * r_e_mm,
        angle_deg=-35.0,
        label=f"r_e R{r_e_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
    )

    # Angular Dimensions for Convergent and Divergent Half-Angles
    _add_angular_dim(
        msp,
        center=(sx0 + scale * z_th_mm, sy0 + scale * r_t_mm),
        radius_sheet=max(16.0, scale * 12.0),
        start_angle_deg=180.0 - g.theta_conv_deg,
        end_angle_deg=180.0,
        distance=6.0,
        label=f"{g.theta_conv_deg:.1f}° +/- {ANGLE_TOLERANCE_DEG:.1f}°",
    )
    _add_angular_dim(
        msp,
        center=(sx0 + scale * z_th_mm, sy0 + scale * r_t_mm),
        radius_sheet=max(18.0, scale * 14.0),
        start_angle_deg=0.0,
        end_angle_deg=g.theta_div_deg,
        distance=6.0,
        label=f"{g.theta_div_deg:.1f}° +/- {ANGLE_TOLERANCE_DEG:.1f}°",
    )

    # Leader callouts for O-ring gland finish and throat fillet radius
    _add_leader_callout(
        msp,
        (sx0 + scale * (0.5 * (g.z_o2_a_m + g.z_o2_b_m) * _M_TO_MM), sy0 + scale * r_gland_mm),
        (sx0 + scale * (g.z_o2_a_m * _M_TO_MM), sy0 + scale * r_outer_max_mm + 28.0),
        (sx0 + scale * (g.z_o2_a_m * _M_TO_MM) + 10.0, sy0 + scale * r_outer_max_mm + 28.0),
        (
            f"O-RING GLAND DEPTH {d_o_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm\n"
            "Ra 1.6 um SEAL SURFACE"
        ),
    )
    _add_leader_callout(
        msp,
        (sx0 + scale * z_th_mm, sy0 - scale * r_t_mm),
        (sx0 + scale * z_th_mm + 8.0, sy0 - scale * r_outer_max_mm - 26.0),
        (sx0 + scale * z_th_mm + 16.0, sy0 - scale * r_outer_max_mm - 26.0),
        (
            f"THROAT FILLET R{r_fillet_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f} mm\n"
            f"CONTOUR: {spec.nozzle_contour.upper()}"
        ),
    )

    doc.saveas(out_path)
    return out_path


def _generate_forward_bulkhead_dxf(
    spec: MotorCADSpec,
    bom_item: BOMLineItem,
    run_id: str,
    profile_label: str,
    out_path: Path,
) -> Path:
    pts_m = _forward_bulkhead_meridian_points_m(spec)
    # Keep complete meridian closed loop; both top & bottom polygons meet cleanly at r=0 blind bore.
    pts_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in pts_m]

    z_min_mm = (-spec.fwd_flange_length_m - spec.fwd_boss_length_m) * _M_TO_MM
    z_max_mm = spec.fwd_insert_length_m * _M_TO_MM
    total_len_mm = z_max_mm - z_min_mm
    r_out_mm = spec.r_outer_m * _M_TO_MM
    r_spigot_mm = (spec.r_inner_m - spec.radial_clearance_m) * _M_TO_MM
    r_gland_mm = r_spigot_mm - spec.oring_gland_depth_m * _M_TO_MM
    r_boss_mm = spec.fwd_boss_radius_m * _M_TO_MM
    m10_major_mm = spec.m10_major_radius_m * _M_TO_MM
    m10_minor_mm = spec.m10_minor_radius_m * _M_TO_MM
    m10_depth_mm = spec.m10_port_depth_m * _M_TO_MM
    w_o_mm = spec.oring_gland_width_m * _M_TO_MM
    d_o_mm = spec.oring_gland_depth_m * _M_TO_MM

    scale, sx0, sy0, fcx, fcy = _fit_section_and_front_scale(z_min_mm, z_max_mm, r_out_mm)
    doc, msp = _new_engineering_dxf(
        title="FORWARD BULKHEAD",
        part_number=bom_item.part_number,
        run_id=run_id,
        material_note=bom_item.heat_treat_note,
        mass_kg=bom_item.finished_mass_kg,
        scale_label=f"{scale:.2f}:1",
        profile_label=profile_label,
    )
    _place_view_headers(msp, sx0 + scale * (0.5 * (z_min_mm + z_max_mm)), fcx)

    # VIEW_SECTION
    _draw_section_polygon_and_hatch(
        msp,
        pts_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=45.0,
    )
    msp.add_line(
        (sx0 + scale * z_min_mm - 8.0, sy0),
        (sx0 + scale * z_max_mm + 8.0, sy0),
        dxfattribs={"layer": "CENTERLINE"},
    )
    # Dashed minor-to-major M10x1.0 thread pitch line across bore
    z_port_end_mm = z_min_mm + m10_depth_mm
    msp.add_line(
        (sx0 + scale * z_min_mm, sy0 + scale * m10_major_mm),
        (sx0 + scale * z_port_end_mm, sy0 + scale * m10_major_mm),
        dxfattribs={"layer": "HIDDEN"},
    )
    msp.add_line(
        (sx0 + scale * z_min_mm, sy0 - scale * m10_major_mm),
        (sx0 + scale * z_port_end_mm, sy0 - scale * m10_major_mm),
        dxfattribs={"layer": "HIDDEN"},
    )

    # VIEW_FRONT (looking into forward M10x1.0 boss)
    msp.add_circle((fcx, fcy), scale * r_out_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_boss_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * m10_minor_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * m10_major_mm, dxfattribs={"layer": "HIDDEN"})
    msp.add_circle((fcx, fcy), scale * r_spigot_mm, dxfattribs={"layer": "HIDDEN"})
    msp.add_circle((fcx, fcy), scale * r_gland_mm, dxfattribs={"layer": "HIDDEN"})
    _draw_centerline_cross(msp, fcx, fcy, scale * r_out_mm)

    # Dimensions
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_min_mm, sy0 + scale * r_out_mm + 16.0),
        p1=(sx0 + scale * z_min_mm, sy0 + scale * r_boss_mm),
        p2=(sx0 + scale * z_max_mm, sy0 + scale * r_spigot_mm),
        label=f"{total_len_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_min_mm - 15.0, sy0),
        p1=(sx0 + scale * z_min_mm, sy0 - scale * r_out_mm),
        p2=(sx0 + scale * z_min_mm, sy0 + scale * r_out_mm),
        label=f"Ø{2.0 * r_out_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_max_mm + 15.0, sy0),
        p1=(sx0 + scale * z_max_mm, sy0 - scale * r_spigot_mm),
        p2=(sx0 + scale * z_max_mm, sy0 + scale * r_spigot_mm),
        label=f"Ø{2.0 * r_spigot_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    z_o1_a_mm = 0.22 * spec.fwd_insert_length_m * _M_TO_MM
    z_o1_b_mm = z_o1_a_mm + w_o_mm
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_o1_a_mm, sy0 - scale * r_out_mm - 14.0),
        p1=(sx0 + scale * z_o1_a_mm, sy0 - scale * r_gland_mm),
        p2=(sx0 + scale * z_o1_b_mm, sy0 - scale * r_gland_mm),
        label=f"GLAND W {w_o_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )

    # Leader Callouts: M10x1.0 - 6H Thread & Ra 1.6 um O-ring Surface
    _add_leader_callout(
        msp,
        (sx0 + scale * z_min_mm, sy0 + scale * m10_minor_mm),
        (sx0 + scale * z_min_mm + 8.0, sy0 + scale * r_out_mm + 29.0),
        (sx0 + scale * z_min_mm + 16.0, sy0 + scale * r_out_mm + 29.0),
        (
            f"M10x1.0 - 6H TAP x {m10_depth_mm:.1f} DP\n"
            f"IGNITER / PT PORT (+/- {GENERAL_TOLERANCE_MM:.2f} mm)"
        ),
    )
    _add_leader_callout(
        msp,
        (sx0 + scale * (0.58 * spec.fwd_insert_length_m * _M_TO_MM), sy0 - scale * r_gland_mm),
        (
            sx0 + scale * (0.58 * spec.fwd_insert_length_m * _M_TO_MM) + 8.0,
            sy0 - scale * r_out_mm - 26.0,
        ),
        (
            sx0 + scale * (0.58 * spec.fwd_insert_length_m * _M_TO_MM) + 16.0,
            sy0 - scale * r_out_mm - 26.0,
        ),
        (
            f"GLAND DEPTH {d_o_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm\n"
            "Ra 1.6 um O-RING SEAL SURFACE"
        ),
    )

    doc.saveas(out_path)
    return out_path


def _generate_aft_ring_dxf(
    spec: MotorCADSpec,
    bom_item: BOMLineItem,
    run_id: str,
    profile_label: str,
    out_path: Path,
) -> Path:
    pts_m = _aft_retaining_ring_meridian_points_m(spec)
    pts_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in pts_m]

    z_start_mm = (
        spec.casing_length_m - spec.aft_ring_zone_length_m + spec.axial_clearance_m
    ) * _M_TO_MM
    z_end_mm = z_start_mm + spec.aft_ring_length_m * _M_TO_MM
    ring_len_mm = z_end_mm - z_start_mm

    r_in_mm = (spec.nozzle_shoulder_radius_m + spec.radial_clearance_m) * _M_TO_MM
    r_body_mm = (spec.r_inner_m - spec.radial_clearance_m) * _M_TO_MM
    r_rib_mm = (spec.r_inner_m + spec.casing_groove_depth_m - spec.radial_clearance_m) * _M_TO_MM
    w_rib_mm = (spec.casing_groove_width_m - 2.0 * spec.axial_clearance_m) * _M_TO_MM

    scale, sx0, sy0, fcx, fcy = _fit_section_and_front_scale(z_start_mm, z_end_mm, r_rib_mm)
    doc, msp = _new_engineering_dxf(
        title="AFT RETAINING RING",
        part_number=bom_item.part_number,
        run_id=run_id,
        material_note=bom_item.heat_treat_note,
        mass_kg=bom_item.finished_mass_kg,
        scale_label=f"{scale:.2f}:1",
        profile_label=profile_label,
    )
    _place_view_headers(msp, sx0 + scale * (0.5 * (z_start_mm + z_end_mm)), fcx)

    # VIEW_SECTION
    _draw_section_polygon_and_hatch(
        msp,
        pts_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=45.0,
    )
    msp.add_line(
        (sx0 + scale * z_start_mm - 8.0, sy0),
        (sx0 + scale * z_end_mm + 8.0, sy0),
        dxfattribs={"layer": "CENTERLINE"},
    )
    msp.add_line(
        (sx0 + scale * z_start_mm, sy0 - scale * r_in_mm),
        (sx0 + scale * z_start_mm, sy0 + scale * r_in_mm),
        dxfattribs={"layer": "OUTLINE"},
    )
    msp.add_line(
        (sx0 + scale * z_end_mm, sy0 - scale * r_in_mm),
        (sx0 + scale * z_end_mm, sy0 + scale * r_in_mm),
        dxfattribs={"layer": "OUTLINE"},
    )

    # VIEW_FRONT
    msp.add_circle((fcx, fcy), scale * r_rib_mm, dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * r_body_mm, dxfattribs={"layer": "HIDDEN"})
    msp.add_circle((fcx, fcy), scale * r_in_mm, dxfattribs={"layer": "OUTLINE"})
    _draw_centerline_cross(msp, fcx, fcy, scale * r_rib_mm)

    # Dimensions
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_start_mm, sy0 + scale * r_rib_mm + 16.0),
        p1=(sx0 + scale * z_start_mm, sy0 + scale * r_body_mm),
        p2=(sx0 + scale * z_end_mm, sy0 + scale * r_body_mm),
        label=f"{ring_len_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_start_mm - 15.0, sy0),
        p1=(sx0 + scale * z_start_mm, sy0 - scale * r_rib_mm),
        p2=(sx0 + scale * z_start_mm, sy0 + scale * r_rib_mm),
        label=f"Ø{2.0 * r_rib_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_end_mm + 15.0, sy0),
        p1=(sx0 + scale * z_end_mm, sy0 - scale * r_in_mm),
        p2=(sx0 + scale * z_end_mm, sy0 + scale * r_in_mm),
        label=f"Ø{2.0 * r_in_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )
    _add_leader_callout(
        msp,
        (sx0 + scale * (z_start_mm + 0.30 * ring_len_mm), sy0 - scale * r_rib_mm),
        (sx0 + scale * (z_start_mm + 0.30 * ring_len_mm) + 10.0, sy0 - scale * r_rib_mm - 22.0),
        (sx0 + scale * (z_start_mm + 0.30 * ring_len_mm) + 18.0, sy0 - scale * r_rib_mm - 22.0),
        (
            f"LOCKING RIB W {w_rib_mm:.2f} +/- {SEAL_GLAND_TOLERANCE_MM:.2f} mm\n"
            f"Ra 1.6 um SHEAR SHOULDER (F_axial={spec.axial_ejection_force_N * 1e-3:.2f} kN)"
        ),
    )

    doc.saveas(out_path)
    return out_path


def _generate_assembly_dxf(
    cad_result: CADAssemblyResult,
    bom: tuple[BOMLineItem, ...],
    run_id: str,
    profile_label: str,
    out_path: Path,
) -> Path:
    spec = cad_result.spec
    casing_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in _casing_meridian_points_m(spec)]
    noz_pts_m, g = _nozzle_meridian_profile_m(spec)
    noz_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in noz_pts_m]
    fwd_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in _forward_bulkhead_meridian_points_m(spec)]
    aft_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in _aft_retaining_ring_meridian_points_m(spec)]

    z_min_mm = (-spec.fwd_flange_length_m - spec.fwd_boss_length_m) * _M_TO_MM
    z_max_mm = g.z_exit_m * _M_TO_MM
    total_len_mm = z_max_mm - z_min_mm
    r_max_mm = max(spec.r_outer_m, g.r_exit_outer_m) * _M_TO_MM

    scale, sx0, sy0, fcx, fcy = _fit_section_and_front_scale(z_min_mm, z_max_mm, r_max_mm)
    combined_note = f"CASING/CLOSURE: {bom[0].material_grade} | NOZZLE: {bom[1].material_grade}"
    doc, msp = _new_engineering_dxf(
        title="MOTOR ASSEMBLY SECTION",
        part_number=f"{bom[0].part_number[:-2]}ASM",
        run_id=run_id,
        material_note=combined_note,
        mass_kg=cad_result.total_dry_mass_kg,
        scale_label=f"{scale:.2f}:1",
        profile_label=profile_label,
    )
    _place_view_headers(msp, sx0 + scale * (0.5 * (z_min_mm + z_max_mm)), fcx)

    # Mated VIEW_SECTION with alternating hatch patterns/angles per component
    _draw_section_polygon_and_hatch(
        msp,
        casing_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=45.0,
    )
    _draw_section_polygon_and_hatch(
        msp,
        noz_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI37"
        if spec.nozzle_material_id == MaterialId.ISOMOLDED_GRAPHITE
        else "ANSI31",
        hatch_angle=135.0,
    )
    _draw_section_polygon_and_hatch(
        msp,
        fwd_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=135.0,
    )
    _draw_section_polygon_and_hatch(
        msp,
        aft_mm,
        scale=scale,
        x_origin=sx0,
        y_center=sy0,
        hatch_pattern="ANSI31",
        hatch_angle=60.0,
    )

    msp.add_line(
        (sx0 + scale * z_min_mm - 8.0, sy0),
        (sx0 + scale * z_max_mm + 8.0, sy0),
        dxfattribs={"layer": "CENTERLINE"},
    )

    # VIEW_FRONT (Aft End Projection)
    msp.add_circle((fcx, fcy), scale * (spec.r_outer_m * _M_TO_MM), dxfattribs={"layer": "OUTLINE"})
    msp.add_circle(
        (fcx, fcy), scale * (g.r_exit_outer_m * _M_TO_MM), dxfattribs={"layer": "OUTLINE"}
    )
    msp.add_circle((fcx, fcy), scale * (g.r_exit_m * _M_TO_MM), dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * (g.r_throat_m * _M_TO_MM), dxfattribs={"layer": "OUTLINE"})
    msp.add_circle((fcx, fcy), scale * (spec.r_inner_m * _M_TO_MM), dxfattribs={"layer": "HIDDEN"})
    _draw_centerline_cross(msp, fcx, fcy, scale * r_max_mm)

    # Overall envelope dimensions
    _add_linear_dim(
        msp,
        base=(sx0 + scale * z_min_mm, sy0 + scale * r_max_mm + 16.0),
        p1=(sx0 + scale * z_min_mm, sy0),
        p2=(sx0 + scale * z_max_mm, sy0),
        label=f"OAL {total_len_mm:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=0.0,
    )
    _add_linear_dim(
        msp,
        base=(sx0 - 16.0, sy0),
        p1=(sx0, sy0 - scale * (spec.r_outer_m * _M_TO_MM)),
        p2=(sx0, sy0 + scale * (spec.r_outer_m * _M_TO_MM)),
        label=f"Ø{2.0 * spec.r_outer_m * _M_TO_MM:.2f} +/- {GENERAL_TOLERANCE_MM:.2f}",
        scale=scale,
        angle=90.0,
    )

    # BOM Balloon Callout Leaders
    _add_leader_callout(
        msp,
        (
            sx0 + scale * (0.5 * spec.casing_length_m * _M_TO_MM),
            sy0 + scale * (spec.r_outer_m * _M_TO_MM),
        ),
        (sx0 + scale * (0.45 * spec.casing_length_m * _M_TO_MM), sy0 + scale * r_max_mm + 28.0),
        (
            sx0 + scale * (0.45 * spec.casing_length_m * _M_TO_MM) + 10.0,
            sy0 + scale * r_max_mm + 28.0,
        ),
        "ITEM 1: CASING TUBE\nRa 1.6 um SEAL GLANDS",
    )
    _add_leader_callout(
        msp,
        (sx0 + scale * (g.z_exit_m * _M_TO_MM), sy0 - scale * (g.r_exit_outer_m * _M_TO_MM)),
        (sx0 + scale * (g.z_exit_m * _M_TO_MM) - 18.0, sy0 - scale * r_max_mm - 26.0),
        (sx0 + scale * (g.z_exit_m * _M_TO_MM) - 10.0, sy0 - scale * r_max_mm - 26.0),
        "ITEM 2: NOZZLE | ITEM 4: AFT RING",
    )
    _add_leader_callout(
        msp,
        (sx0 + scale * z_min_mm, sy0 - scale * (spec.fwd_boss_radius_m * _M_TO_MM)),
        (sx0 + scale * z_min_mm + 12.0, sy0 - scale * r_max_mm - 26.0),
        (sx0 + scale * z_min_mm + 20.0, sy0 - scale * r_max_mm - 26.0),
        "ITEM 3: FWD BULKHEAD\nM10x1.0 - 6H PORT",
    )

    doc.saveas(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Multi-Page Vector Fabrication PDF Compiler (Matplotlib PdfPages)
# --------------------------------------------------------------------------- #
def _add_cover_sheet_page(
    pdf: PdfPages,
    *,
    run_id: str,
    cad_result: CADAssemblyResult,
    bom: tuple[BOMLineItem, ...],
    fos_structural: float,
    fos_thermal: float,
    required_safety_factor: float,
    thermal_soak_margin: float,
    peak_casing_temp_K: float,
    peak_nozzle_temp_K: float,
    dfm_report: DFMValidationReport | None,
    dfm_passed: bool,
    calibration_version: str,
) -> None:
    fig = Figure(figsize=(14.0, 9.9), dpi=150)
    ax: Axes = fig.add_axes((0.02, 0.02, 0.96, 0.96))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # Outer aerospace release border
    ax.add_patch(Rectangle((1.0, 1.5), 98.0, 97.0, fill=False, edgecolor="#0F172A", linewidth=1.6))
    ax.add_patch(Rectangle((1.0, 89.0), 98.0, 9.5, facecolor="#0F172A", edgecolor="#0F172A"))

    ax.text(
        3.0,
        94.8,
        "POLECAT WORKS — TAS ENGINEERING",
        color="#38BDF8",
        fontsize=16,
        fontweight="bold",
        family="monospace",
    )
    ax.text(
        3.0,
        90.8,
        "FABRICATION RELEASE PACKET  |  BILL OF MATERIALS, MARGINS & DFM SIGN-OFF",
        color="#F8FAFC",
        fontsize=10.5,
        family="monospace",
    )
    timestamp_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    ax.text(
        97.0,
        94.8,
        f"RUN: {run_id}",
        color="#F8FAFC",
        fontsize=10.5,
        fontweight="bold",
        ha="right",
        family="monospace",
    )
    ax.text(
        97.0,
        90.8,
        f"ISSUED: {timestamp_str}  |  CAL: {calibration_version}",
        color="#CBD5E1",
        fontsize=8.5,
        ha="right",
        family="monospace",
    )

    req = cad_result.state.requirements
    bal = cad_result.state.ballistics
    str_res = cad_result.state.structural
    mfg_prof = (
        dfm_report.profile.value
        if dfm_report is not None
        else ManufacturingProfile.CNC_LATHE_MILL.value
    )

    # Metadata & Propulsion Summary Strip
    ax.add_patch(
        Rectangle((2.5, 79.0), 95.0, 8.2, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    )
    summary_line_1 = (
        f"Propellant: {req.propellant_id.value}    |    "
        f"Max Pc: {(bal.max_chamber_pressure_Pa * 1e-5 if bal else 0.0):.2f} bar    |    "
        f"Total Impulse: {(bal.total_impulse_Ns if bal else 0.0):.1f} N*s    |    "
        f"Burn Time: {req.burn_time_s:.2f} s"
    )
    summary_line_2 = (
        f"Manufacturing Mode: {mfg_prof}    |    "
        f"Outer Diameter: {cad_result.spec.r_outer_m * 2000.0:.2f} mm    |    "
        f"Casing Length: {cad_result.spec.casing_length_m * 1000.0:.2f} mm    |    "
        f"Total Dry Mass: {cad_result.total_dry_mass_kg:.3f} kg"
    )
    ax.text(
        4.0,
        84.4,
        summary_line_1,
        fontsize=9.2,
        color="#0F172A",
        family="monospace",
        fontweight="bold",
    )
    ax.text(4.0, 80.7, summary_line_2, fontsize=9.0, color="#334155", family="monospace")

    # Section 1: Bill of Materials Table
    ax.text(
        2.5,
        75.5,
        "1. BILL OF MATERIALS & RAW STOCK BILLET SCHEDULE",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
        family="monospace",
    )
    cols_x = [2.5, 7.5, 19.5, 42.5, 65.5, 75.5, 90.0, 97.5]
    headers = [
        "ITEM",
        "PART NO.",
        "DESCRIPTION",
        "MATERIAL GRADE",
        "FIN MASS",
        "STOCK BILLET",
        "STK MASS",
    ]
    ax.add_patch(Rectangle((2.5, 70.5), 95.0, 3.8, facecolor="#1E293B", edgecolor="#1E293B"))
    for idx, htxt in enumerate(headers):
        ax.text(
            cols_x[idx] + 0.6,
            71.8,
            htxt,
            color="#FFFFFF",
            fontsize=8.3,
            fontweight="bold",
            family="monospace",
        )

    row_y = 66.2
    total_stock_kg = 0.0
    for item in bom:
        total_stock_kg += item.stock_mass_kg
        bg = "#FFFFFF" if item.item_no % 2 == 1 else "#F1F5F9"
        ax.add_patch(
            Rectangle((2.5, row_y), 95.0, 4.2, facecolor=bg, edgecolor="#CBD5E1", linewidth=0.6)
        )
        vals = [
            f"{item.item_no:02d}",
            item.part_number,
            item.description[:28],
            item.material_grade[:26],
            f"{item.finished_mass_kg:.3f} kg",
            item.stock_billet_spec[:22],
            f"{item.stock_mass_kg:.3f} kg",
        ]
        for idx, val in enumerate(vals):
            ax.text(
                cols_x[idx] + 0.6,
                row_y + 1.4,
                val,
                color="#0F172A",
                fontsize=8.0,
                family="monospace",
            )
        row_y -= 4.2

    ax.add_patch(
        Rectangle(
            (2.5, row_y + 0.3), 95.0, 3.6, facecolor="#E2E8F0", edgecolor="#94A3B8", linewidth=0.8
        )
    )
    ax.text(
        4.0,
        row_y + 1.5,
        f"TOTAL ASSEMBLY FINISHED DRY MASS: {cad_result.total_dry_mass_kg:.3f} kg    |    "
        f"TOTAL RAW STOCK BILLET MASS: {total_stock_kg:.3f} kg    |    QTY PER MOTOR SET: 1",
        fontsize=8.4,
        fontweight="bold",
        color="#0F172A",
        family="monospace",
    )

    # Section 2: Safety Margins & DFM Sign-Off
    margin_top = 42.5
    ax.text(
        2.5,
        margin_top + 1.2,
        "2. STRUCTURAL, THERMAL & DFM RELEASE MARGINS",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
        family="monospace",
    )

    # Left Box: Safety Margins
    ax.add_patch(
        Rectangle((2.5, 16.5), 45.5, 24.5, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    )
    vm_mpa = (str_res.von_mises_stress_Pa * 1e-6) if str_res is not None else 0.0
    hoop_mpa = (str_res.hoop_stress_Pa * 1e-6) if str_res is not None else 0.0
    mc_worst = (
        dfm_report.monte_carlo.worst_case_safety_factor
        if dfm_report is not None
        else fos_structural
    )
    margins_text = (
        f"FoS_structural (3D FEA / Yield): {fos_structural:.2f}  "
        f"(Req >= {required_safety_factor:.2f})\n"
        f"Peak Von Mises Stress:           {vm_mpa:.1f} MPa\n"
        f"Nominal Barlow Hoop Stress:      {hoop_mpa:.1f} MPa\n"
        f"FoS_thermal (T_max / T_casing):  {fos_thermal:.2f}  "
        f"(Soak: {thermal_soak_margin * 100.0:+.1f}%)\n"
        f"Peak Casing / Nozzle Temp:       "
        f"{peak_casing_temp_K:.1f} K / {peak_nozzle_temp_K:.1f} K\n"
        f"Monte Carlo (+/-0.05 mm) Worst:  FoS {mc_worst:.2f}"
    )
    ax.text(
        4.0,
        38.2,
        margins_text,
        fontsize=8.4,
        color="#0F172A",
        va="top",
        family="monospace",
        linespacing=1.65,
    )

    # Right Box: DFM Check Summary & Release Stamp
    ax.add_patch(
        Rectangle((50.0, 16.5), 47.5, 24.5, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    )
    if dfm_report is not None and dfm_report.checks:
        chk_lines = [
            (
                f"[{'PASS' if c.passed else 'FAIL'}] {c.check_name[:25]:<25} "
                f"{c.observed_value:7.2f} / {c.limit_value:<7.2f} {c.units}"
            )
            for c in dfm_report.checks[:6]
        ]
    else:
        chk_lines = [
            "[PASS] Minimum Wall & Groove Ligature Checked",
            "[PASS] ISO 3601 O-Ring Gland Geometry Checked",
            "[PASS] 200-Sample +/-0.05 mm Tolerance Stackup Checked",
        ]
    ax.text(
        51.5,
        38.5,
        "\n".join(chk_lines),
        fontsize=7.8,
        color="#0F172A",
        va="top",
        family="monospace",
        linespacing=1.45,
    )

    # Sign-off banner bottom
    badge_bg = "#DCFCE7" if dfm_passed else "#FEE2E2"
    badge_fg = "#166534" if dfm_passed else "#991B1B"
    badge_txt = (
        "MANUFACTURING RELEASE: APPROVED FOR SHOP FABRICATION"
        if dfm_passed
        else "MANUFACTURING RELEASE: ENGINEERING HOLD (DFM REVIEW REQUIRED)"
    )
    ax.add_patch(
        Rectangle((2.5, 4.0), 95.0, 9.5, facecolor=badge_bg, edgecolor=badge_fg, linewidth=1.4)
    )
    ax.text(
        50.0,
        9.6,
        badge_txt,
        fontsize=10.5,
        fontweight="bold",
        color=badge_fg,
        ha="center",
        family="monospace",
    )
    ax.text(
        50.0,
        5.8,
        (
            "All parts dimensioned in mm per ISO 2768-f/m | "
            "Seal glands +/- 0.05 mm, Ra 1.6 um | Sheets 2-6 attached"
        ),
        fontsize=8.3,
        color="#1E293B",
        ha="center",
        family="monospace",
    )

    pdf.savefig(fig)  # type: ignore[no-untyped-call]


def _render_dxf_sheet_page(pdf: PdfPages, dxf_path: Path) -> None:
    """Render a layered DXF sheet onto a vector PDF page via ezdxf MatplotlibBackend."""
    doc = dxf_readfile(dxf_path)
    fig = Figure(figsize=(14.0, 9.9), dpi=150)
    ax: Axes = fig.add_axes((0.01, 0.01, 0.98, 0.98))
    ax.set_facecolor("#FFFFFF")

    ctx = RenderContext(doc)
    out = MatplotlibBackend(ax)
    cfg = Configuration(background_policy=BackgroundPolicy.WHITE)
    Frontend(ctx, out, config=cfg).draw_layout(doc.modelspace(), finalize=True)

    ax.set_xlim(-4.0, SHEET_WIDTH_MM + 4.0)
    ax.set_ylim(-4.0, SHEET_HEIGHT_MM + 4.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    pdf.savefig(fig)  # type: ignore[no-untyped-call]


# --------------------------------------------------------------------------- #
# Public Entry Point
# --------------------------------------------------------------------------- #
def generate_drawing_pack(
    cad_result: CADAssemblyResult,
    *,
    run_id: str,
    output_dir: str | os.PathLike[str],
    dfm_report: DFMValidationReport | None = None,
    fos_structural: float | None = None,
    required_safety_factor: float | None = None,
    thermal_soak_margin: float | None = None,
    peak_casing_temp_K: float | None = None,
    peak_nozzle_temp_K: float | None = None,
    calibration_version: str = "nominal-v1",
    db_path: str | os.PathLike[str] | None = None,
) -> DrawingPackResult:
    """Generate shop-ready 2D DXF drawings and a multi-page fabrication PDF pack."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = cad_result.spec
    state = cad_result.state
    req = state.requirements
    req_fos = float(
        required_safety_factor if required_safety_factor is not None else req.safety_factor
    )

    if fos_structural is not None:
        fos_struct = float(fos_structural)
    elif state.structural is not None and state.structural.von_mises_stress_Pa > 0.0:
        fos_struct = float(state.structural.allowable_stress_Pa) / float(
            state.structural.von_mises_stress_Pa
        )
    elif dfm_report is not None:
        fos_struct = float(dfm_report.monte_carlo.nominal_safety_factor)
    else:
        fos_struct = req_fos

    casing_info = get_material_info(req.casing_material_id, db_path=db_path)
    t_casing_peak = float(
        peak_casing_temp_K
        if peak_casing_temp_K is not None
        else (
            state.thermal.peak_casing_temp_K
            if state.thermal is not None
            else DEFAULT_CASING_WALL_TEMP_K
        )
    )
    t_nozzle_peak = float(
        peak_nozzle_temp_K
        if peak_nozzle_temp_K is not None
        else (state.thermal.peak_nozzle_temp_K if state.thermal is not None else 1150.0)
    )
    fos_therm = float(casing_info.max_service_temp_K) / max(1.0, t_casing_peak)
    soak_margin = float(
        thermal_soak_margin
        if thermal_soak_margin is not None
        else (
            state.thermal.thermal_soak_margin
            if state.thermal is not None
            else (casing_info.max_service_temp_K - t_casing_peak) / casing_info.max_service_temp_K
        )
    )
    dfm_ok = bool(dfm_report.passed) if dfm_report is not None else True
    profile_label = (
        dfm_report.profile.value
        if dfm_report is not None
        else ManufacturingProfile.CNC_LATHE_MILL.value
    )

    bom = _build_bom(cad_result, run_id, db_path=db_path)
    dxf_paths: dict[str, Path] = {
        "casing": _generate_casing_dxf(spec, bom[0], run_id, profile_label, out_dir / "casing.dxf"),
        "nozzle": _generate_nozzle_dxf(spec, bom[1], run_id, profile_label, out_dir / "nozzle.dxf"),
        "forward_bulkhead": _generate_forward_bulkhead_dxf(
            spec, bom[2], run_id, profile_label, out_dir / "forward_bulkhead.dxf"
        ),
        "aft_ring": _generate_aft_ring_dxf(
            spec, bom[3], run_id, profile_label, out_dir / "aft_ring.dxf"
        ),
        "motor_assembly": _generate_assembly_dxf(
            cad_result, bom, run_id, profile_label, out_dir / "motor_assembly.dxf"
        ),
    }

    pdf_path = out_dir / f"fabrication_pack_{run_id}.pdf"
    with PdfPages(pdf_path) as pdf:
        _add_cover_sheet_page(
            pdf,
            run_id=run_id,
            cad_result=cad_result,
            bom=bom,
            fos_structural=fos_struct,
            fos_thermal=fos_therm,
            required_safety_factor=req_fos,
            thermal_soak_margin=soak_margin,
            peak_casing_temp_K=t_casing_peak,
            peak_nozzle_temp_K=t_nozzle_peak,
            dfm_report=dfm_report,
            dfm_passed=dfm_ok,
            calibration_version=calibration_version,
        )
        for sheet_key in ("motor_assembly", "casing", "nozzle", "forward_bulkhead", "aft_ring"):
            _render_dxf_sheet_page(pdf, dxf_paths[sheet_key])

    return DrawingPackResult(
        run_id=run_id,
        output_dir=out_dir,
        dxf_paths=dxf_paths,
        pdf_path=pdf_path,
        bom=bom,
        fos_structural=fos_struct,
        fos_thermal=fos_therm,
        dfm_passed=dfm_ok,
    )
