"""Stage 31: Direct Mathematical CNC Lathe G-Code & Zero-Tessellation LPBF Slicer.

Compiles LinuxCNC / Fanuc turning, boring, grooving (`G75`), and threading (`G76`)
programs directly from exact axisymmetric CAD contours with Tool Nose Radius Compensation
(TNRC), and slices ``SparseField`` SDFs directly along Z build planes into ``.cli`` and
``.svg`` laser scan paths without intermediate ``.stl`` tessellation.
"""

from __future__ import annotations

import json
import math
import os
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from polecat_rt.cad_bridge.generator import (
    NOZZLE_DIVERGENT_HALF_ANGLE_RAD,
    CADAssemblyResult,
    MotorCADSpec,
)
from polecat_rt.cad_bridge.voxel_kernel import build_regen_cooling_jacket_sdf
from polecat_rt.config import EngineState
from polecat_rt.geom_sdf import SdfNode, SparseField, SparseFieldProtocol

__all__ = [
    "CAM_KERNEL_AVAILABLE",
    "CamExportPack",
    "CamOverlayBundle",
    "GCodeDialect",
    "LatheProgram",
    "LatheProgramProtocol",
    "LpbfSliceResult",
    "LpbfSliceStack",
    "LpbfSliceStackProtocol",
    "MotorCncPackResult",
    "build_cam_overlay_bundle",
    "compile_cnc_lathe_program",
    "compile_motor_cnc_turn_pack",
    "export_cam_slice_pack",
    "slice_sdf_for_lpbf",
]

type GCodeDialect = Literal["linuxcnc", "fanuc"]


class LatheProgramProtocol(Protocol):
    """Typed protocol matching ``polecat_core.LatheProgram``."""

    @property
    def part_name(self) -> str: ...
    @property
    def dialect(self) -> str: ...
    @property
    def gcode(self) -> str: ...
    @property
    def line_count(self) -> int: ...
    @property
    def collision_count(self) -> int: ...
    @property
    def estimated_cycle_time_s(self) -> float: ...
    @property
    def peak_cutting_force_n(self) -> float: ...
    @property
    def peak_spindle_power_kw(self) -> float: ...
    @property
    def material_removal_volume_mm3(self) -> float: ...
    @property
    def compensated_od_profile_zr_mm(self) -> list[tuple[float, float]]: ...
    @property
    def compensated_id_profile_zr_mm(self) -> list[tuple[float, float]]: ...
    @property
    def segments(self) -> list[tuple[int, list[float], list[float]]]: ...
    def export_ngc(self, path: str | Path) -> int: ...


class LpbfSliceStackProtocol(Protocol):
    """Typed protocol matching ``polecat_core.LpbfSliceStack``."""

    @property
    def layer_height_mm(self) -> float: ...
    @property
    def hatch_spacing_mm(self) -> float: ...
    @property
    def beam_offset_mm(self) -> float: ...
    @property
    def layer_count(self) -> int: ...
    @property
    def total_domain_layers(self) -> int: ...
    @property
    def slice_elapsed_ms(self) -> float: ...
    @property
    def bounds_mm(self) -> tuple[list[float], list[float]]: ...
    def layer_z_mm(self) -> list[float]: ...
    def layer_summary(self, layer_index: int) -> dict[str, object]: ...
    def to_cli(self) -> str: ...
    def export_cli(self, path: str | Path) -> int: ...
    def layer_to_svg(self, layer_index: int) -> str: ...
    def export_layer_svg(self, path: str | Path, layer_index: int) -> int: ...
    def to_3d_segments_m(self) -> tuple[list[list[float]], list[list[float]]]: ...


class _CompileLatheFn(Protocol):
    def __call__(
        self,
        part_name: str,
        stock_outer_radius_mm: float,
        stock_inner_radius_mm: float,
        stock_z_min_mm: float,
        stock_z_max_mm: float,
        od_profile_zr_mm: Sequence[tuple[float, float]],
        id_profile_zr_mm: Sequence[tuple[float, float]] = (),
        grooves: Sequence[tuple[str, float, float, float, float, bool, float, float]] = (),
        threads: Sequence[tuple[str, float, float, float, float, bool, int]] = (),
        dialect: str = "linuxcnc",
        r_nose_mm: float = 0.4,
        depth_of_cut_mm: float = 1.0,
        finish_allowance_mm: float = 0.2,
        rough_feed_mm_rev: float = 0.18,
        finish_feed_mm_rev: float = 0.08,
        groove_feed_mm_rev: float = 0.05,
        surface_speed_m_min: float = 160.0,
        max_rpm: float = 2800.0,
        specific_cutting_force_n_mm2: float = 1800.0,
    ) -> LatheProgramProtocol: ...


class _SliceFieldFn(Protocol):
    def __call__(
        self,
        field: SparseFieldProtocol,
        layer_height_mm: float = 0.05,
        hatch_spacing_mm: float = 0.11,
        beam_offset_mm: float = 0.05,
        contour_count: int = 2,
        hatch_rotation_deg: float = 67.0,
        grid_step_mm: float | None = None,
        z_min_mm: float | None = None,
        z_max_mm: float | None = None,
        max_layers: int | None = None,
    ) -> LpbfSliceStackProtocol: ...


try:
    import polecat_sk as _polecat_sk

    LatheProgram: type[LatheProgramProtocol] | None = _polecat_sk.LatheProgram  # type: ignore[attr-defined]
    LpbfSliceStack: type[LpbfSliceStackProtocol] | None = _polecat_sk.LpbfSliceStack  # type: ignore[attr-defined]
    _compile_lathe_gcode_rs: _CompileLatheFn | None = _polecat_sk.compile_lathe_gcode  # type: ignore[attr-defined]
    _slice_sparse_field_rs: _SliceFieldFn | None = _polecat_sk.slice_sparse_field_for_lpbf  # type: ignore[attr-defined]
    CAM_KERNEL_AVAILABLE: bool = True
except ImportError:
    LatheProgram = None
    LpbfSliceStack = None
    _compile_lathe_gcode_rs = None
    _slice_sparse_field_rs = None
    CAM_KERNEL_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class MotorCncPackResult:
    """All compiled CNC lathe G-code programs across the 4-part axisymmetric motor assembly."""

    dialect: GCodeDialect
    output_dir: Path
    programs: dict[str, LatheProgramProtocol]
    ngc_paths: dict[str, Path]
    total_cycle_time_s: float
    total_collision_count: int
    peak_cutting_force_n: float


@dataclass(frozen=True, slots=True)
class LpbfSliceResult:
    """Result of zero-tessellation direct implicit LPBF slicing on ``SparseField``."""

    stack: LpbfSliceStackProtocol
    cli_path: Path | None
    svg_preview_path: Path | None
    preview_layer_index: int


@dataclass(frozen=True, slots=True)
class CamOverlayBundle:
    """Combined CNC lathe toolpaths & LPBF laser scan layers ready for 3D viewport overlay."""

    cnc_pack: MotorCncPackResult
    lpbf_result: LpbfSliceResult
    build_elapsed_ms: float


@dataclass(frozen=True, slots=True)
class CamExportPack:
    """Packaged `.zip` archive of CNC `.ngc`, LPBF `.cli`, layer `.svg`, and `cam_manifest.json`."""

    output_dir: Path
    zip_path: Path
    manifest_path: Path
    file_count: int


def compile_cnc_lathe_program(
    part_name: str,
    *,
    stock_outer_radius_mm: float,
    stock_inner_radius_mm: float,
    stock_z_min_mm: float,
    stock_z_max_mm: float,
    od_profile_zr_mm: Sequence[tuple[float, float]],
    id_profile_zr_mm: Sequence[tuple[float, float]] = (),
    grooves: Sequence[tuple[str, float, float, float, float, bool, float, float]] = (),
    threads: Sequence[tuple[str, float, float, float, float, bool, int]] = (),
    dialect: GCodeDialect = "linuxcnc",
    r_nose_mm: float = 0.4,
    depth_of_cut_mm: float = 1.0,
    finish_allowance_mm: float = 0.2,
    rough_feed_mm_rev: float = 0.18,
    finish_feed_mm_rev: float = 0.08,
    groove_feed_mm_rev: float = 0.05,
    surface_speed_m_min: float = 160.0,
    max_rpm: float = 2800.0,
    specific_cutting_force_n_mm2: float = 1800.0,
) -> LatheProgramProtocol:
    """Compile a collision-checked CNC turning, boring, grooving & threading ``.ngc`` program."""
    if _compile_lathe_gcode_rs is None:
        raise RuntimeError(
            "polecat_core Stage 31 CAM kernel is unavailable; rebuild via maturin develop."
        )
    return _compile_lathe_gcode_rs(
        part_name,
        float(stock_outer_radius_mm),
        float(stock_inner_radius_mm),
        float(stock_z_min_mm),
        float(stock_z_max_mm),
        [(float(z), float(r)) for z, r in od_profile_zr_mm],
        [(float(z), float(r)) for z, r in id_profile_zr_mm],
        grooves,
        threads,
        dialect,
        float(r_nose_mm),
        float(depth_of_cut_mm),
        float(finish_allowance_mm),
        float(rough_feed_mm_rev),
        float(finish_feed_mm_rev),
        float(groove_feed_mm_rev),
        float(surface_speed_m_min),
        float(max_rpm),
        float(specific_cutting_force_n_mm2),
    )


def _sample_nozzle_id_contour_mm(spec: MotorCADSpec) -> list[tuple[float, float]]:
    """Evaluate exact mathematical inner bore meridian ``(z_mm, r_mm)`` for De Laval nozzle."""
    r_t = spec.r_throat_m
    r_e = spec.r_exit_m
    r_f = spec.throat_fillet_radius_m
    alpha = spec.nozzle_convergent_half_angle_rad
    r_carrier = spec.r_inner_m - spec.radial_clearance_m
    r_neck = spec.nozzle_shoulder_radius_m

    z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
    min_radial_wall = max(2.0e-3, 0.15 * (r_carrier - r_t))
    max_up_drop = min(
        0.65 * max(1.0e-3, r_carrier - min_radial_wall - r_t) / r_f,
        1.0 - math.cos(alpha),
    )
    alpha_arc = math.acos(max(-0.5, 1.0 - max_up_drop))
    dr_conv_arc = r_f * (1.0 - math.cos(alpha_arc))
    dz_conv_arc = r_f * math.sin(alpha_arc)
    r_inlet = min(r_carrier - min_radial_wall, r_neck - 0.5 * min_radial_wall)
    r_join_conv = r_t + dr_conv_arc
    if r_inlet <= r_join_conv + 0.5e-3:
        r_inlet = min(r_carrier - 0.8e-3, r_join_conv + 1.0e-3)
    dz_conv_cone = max(0.5e-3, (r_inlet - r_join_conv) / math.tan(alpha))
    z_throat = z_noz_start + dz_conv_cone + dz_conv_arc

    if spec.nozzle_contour == "rao_parabolic":
        theta_n_target = math.radians(24.0)
        theta_e = math.radians(8.0)
    else:
        theta_n_target = spec.nozzle_divergent_half_angle_rad
        theta_e = spec.nozzle_divergent_half_angle_rad
    max_cos_drop = min(0.45 * (r_e - r_t) / r_f, 1.0 - math.cos(theta_n_target))
    theta_n = math.acos(max(0.1, 1.0 - max_cos_drop))
    theta_e = min(theta_e, theta_n)

    r_join_div = r_t + r_f * (1.0 - math.cos(theta_n))
    z_join_div = z_throat + r_f * math.sin(theta_n)

    cone_15_len = (r_e - r_join_div) / math.tan(NOZZLE_DIVERGENT_HALF_ANGLE_RAD)
    div_len = 0.85 * cone_15_len if spec.nozzle_contour == "rao_parabolic" else cone_15_len
    z_after_casing = spec.casing_length_m + 2.0 * spec.axial_clearance_m
    z_exit = max(z_join_div + max(div_len, 4.0e-3), z_after_casing + 8.0e-3)

    pts: list[tuple[float, float]] = [(z_noz_start * 1e3, r_inlet * 1e3)]
    # Circular throat arc from z_join_conv -> z_join_div
    for k in range(13):
        frac = k / 12.0
        ang = -alpha_arc + frac * (alpha_arc + theta_n)
        zk = (z_throat + r_f * math.sin(ang)) * 1e3
        rk = (r_t + r_f * (1.0 - math.cos(ang))) * 1e3
        pts.append((zk, rk))

    # Divergent bell (Rao quadratic Bezier or linear conical)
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
        for k in range(1, 21):
            t = k / 20.0
            mt = 1.0 - t
            zb = (mt * mt * z_join_div + 2.0 * mt * t * z_ctrl + t * t * z_exit) * 1e3
            rb = (mt * mt * r_join_div + 2.0 * mt * t * r_ctrl + t * t * r_e) * 1e3
            pts.append((zb, rb))
    else:
        pts.append((z_exit * 1e3, r_e * 1e3))

    return pts


def compile_motor_cnc_turn_pack(
    spec_or_cad: MotorCADSpec | CADAssemblyResult,
    *,
    output_dir: str | os.PathLike[str],
    dialect: GCodeDialect = "linuxcnc",
    r_nose_mm: float = 0.4,
    depth_of_cut_mm: float = 1.0,
) -> MotorCncPackResult:
    """Generate CNC lathe ``.ngc`` programs for Casing, Nozzle, Bulkhead, and Aft Ring."""
    spec = spec_or_cad.spec if isinstance(spec_or_cad, CADAssemblyResult) else spec_or_cad
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r_in_mm = spec.r_inner_m * 1e3
    r_out_mm = spec.r_outer_m * 1e3
    cas_len_mm = spec.casing_length_m * 1e3

    # 1. Casing tube: OD turn + ID bore + internal O-ring & retaining ring grooves
    w_g = spec.casing_groove_width_m * 1e3
    r_grv = r_in_mm + spec.casing_groove_depth_m * 1e3
    z_fwd_g1 = 0.30 * spec.fwd_insert_length_m * 1e3
    z_fwd_g2 = 0.65 * spec.fwd_insert_length_m * 1e3
    z_aft_zone = (spec.casing_length_m - spec.aft_ring_zone_length_m + spec.axial_clearance_m) * 1e3
    z_aft_g = z_aft_zone + 0.25 * spec.aft_ring_length_m * 1e3
    casing_prog = compile_cnc_lathe_program(
        "casing",
        stock_outer_radius_mm=r_out_mm + 2.0,
        stock_inner_radius_mm=max(4.0, r_in_mm - 3.0),
        stock_z_min_mm=0.0,
        stock_z_max_mm=cas_len_mm,
        od_profile_zr_mm=[(0.0, r_out_mm), (cas_len_mm, r_out_mm)],
        id_profile_zr_mm=[(0.0, r_in_mm), (cas_len_mm, r_in_mm)],
        grooves=[
            ("FWD_SEAL_1", z_fwd_g1, z_fwd_g1 + w_g, r_in_mm, r_grv, True, 0.5, 1.5),
            ("FWD_SEAL_2", z_fwd_g2, z_fwd_g2 + w_g, r_in_mm, r_grv, True, 0.5, 1.5),
            ("AFT_SNAP_RING", z_aft_g, z_aft_g + w_g, r_in_mm, r_grv, True, 0.5, 1.5),
        ],
        dialect=dialect,
        r_nose_mm=r_nose_mm,
        depth_of_cut_mm=depth_of_cut_mm,
    )

    # 2. De Laval Nozzle: OD stepped carrier + G75 O-ring glands + ID Rao/conical contour
    z_noz_start = (spec.fwd_insert_length_m + spec.chamber_length_m) * 1e3
    z_shoulder = z_noz_start + spec.nozzle_insert_length_m * 1e3
    z_after_cas = cas_len_mm + 2.0 * spec.axial_clearance_m * 1e3
    id_pts_noz = _sample_nozzle_id_contour_mm(spec)
    z_exit_mm = id_pts_noz[-1][0]
    r_carrier = (spec.r_inner_m - spec.radial_clearance_m) * 1e3
    r_neck = spec.nozzle_shoulder_radius_m * 1e3
    r_exit_out = max(r_neck, spec.r_exit_m * 1e3 + spec.nozzle_exit_lip_thickness_m * 1e3)
    w_o = spec.oring_gland_width_m * 1e3
    r_o_gland = r_carrier - spec.oring_gland_depth_m * 1e3
    carrier_len = z_shoulder - z_noz_start
    z_no1 = z_noz_start + 0.20 * carrier_len
    z_no2 = z_noz_start + 0.56 * carrier_len
    noz_prog = compile_cnc_lathe_program(
        "nozzle",
        stock_outer_radius_mm=max(r_carrier, r_exit_out) + 2.5,
        stock_inner_radius_mm=max(3.0, spec.r_throat_m * 1e3 - 2.0),
        stock_z_min_mm=z_noz_start,
        stock_z_max_mm=z_exit_mm,
        od_profile_zr_mm=[
            (z_noz_start, r_carrier),
            (z_shoulder, r_carrier),
            (z_shoulder, r_neck),
            (z_after_cas, r_neck),
            (z_after_cas, r_exit_out),
            (z_exit_mm, r_exit_out),
        ],
        id_profile_zr_mm=id_pts_noz,
        grooves=[
            ("NOZ_ORING_1", z_no1, z_no1 + w_o, r_carrier, r_o_gland, False, 0.5, 1.5),
            ("NOZ_ORING_2", z_no2, z_no2 + w_o, r_carrier, r_o_gland, False, 0.5, 1.5),
        ],
        dialect=dialect,
        r_nose_mm=r_nose_mm,
        depth_of_cut_mm=depth_of_cut_mm,
        specific_cutting_force_n_mm2=1400.0,
    )

    # 3. Forward Bulkhead: stepped OD + M10x1.0 internal port + dual G75 O-ring glands
    z_flange = -spec.fwd_flange_length_m * 1e3
    z_boss = z_flange - spec.fwd_boss_length_m * 1e3
    z_spigot_end = spec.fwd_insert_length_m * 1e3
    r_spigot = (spec.r_inner_m - spec.radial_clearance_m) * 1e3
    r_boss = spec.fwd_boss_radius_m * 1e3
    r_gland_fwd = r_spigot - spec.oring_gland_depth_m * 1e3
    z_fo1 = 0.22 * z_spigot_end
    z_fo2 = 0.58 * z_spigot_end
    bulkhead_prog = compile_cnc_lathe_program(
        "forward_bulkhead",
        stock_outer_radius_mm=r_out_mm + 2.0,
        stock_inner_radius_mm=0.0,
        stock_z_min_mm=z_boss,
        stock_z_max_mm=z_spigot_end,
        od_profile_zr_mm=[
            (z_boss, r_boss),
            (z_flange, r_boss),
            (z_flange, r_out_mm),
            (0.0, r_out_mm),
            (0.0, r_spigot),
            (z_spigot_end, r_spigot),
        ],
        id_profile_zr_mm=[
            (z_boss, spec.m10_minor_radius_m * 1e3),
            (z_boss + spec.m10_port_depth_m * 1e3, spec.m10_minor_radius_m * 1e3),
        ],
        grooves=[
            ("FWD_ORING_1", z_fo1, z_fo1 + w_o, r_spigot, r_gland_fwd, False, 0.5, 1.5),
            ("FWD_ORING_2", z_fo2, z_fo2 + w_o, r_spigot, r_gland_fwd, False, 0.5, 1.5),
        ],
        threads=[
            (
                "M10x1_IGNITER_PORT",
                z_boss,
                z_boss + spec.m10_port_depth_m * 1e3 * 0.85,
                spec.m10_major_radius_m * 1e3,
                spec.m10_pitch_m * 1e3 if hasattr(spec, "m10_pitch_m") else 1.0,
                True,
                6,
            ),
        ],
        dialect=dialect,
        r_nose_mm=r_nose_mm,
        depth_of_cut_mm=depth_of_cut_mm,
    )

    # 4. Aft Retaining Ring: stepped locking collar
    z_ring_end = z_aft_zone + spec.aft_ring_length_m * 1e3
    r_ring_in = (spec.nozzle_shoulder_radius_m + spec.radial_clearance_m) * 1e3
    r_ring_rib = r_grv - spec.radial_clearance_m * 1e3
    ring_prog = compile_cnc_lathe_program(
        "aft_ring",
        stock_outer_radius_mm=r_ring_rib + 2.0,
        stock_inner_radius_mm=max(3.0, r_ring_in - 2.0),
        stock_z_min_mm=z_aft_zone,
        stock_z_max_mm=z_ring_end,
        od_profile_zr_mm=[
            (z_aft_zone, r_spigot),
            (z_aft_g, r_spigot),
            (z_aft_g, r_ring_rib),
            (z_aft_g + w_g, r_ring_rib),
            (z_aft_g + w_g, r_spigot),
            (z_ring_end, r_spigot),
        ],
        id_profile_zr_mm=[(z_aft_zone, r_ring_in), (z_ring_end, r_ring_in)],
        dialect=dialect,
        r_nose_mm=r_nose_mm,
        depth_of_cut_mm=depth_of_cut_mm,
    )

    programs = {
        "casing": casing_prog,
        "nozzle": noz_prog,
        "forward_bulkhead": bulkhead_prog,
        "aft_ring": ring_prog,
    }
    ngc_paths: dict[str, Path] = {}
    for name, prog in programs.items():
        p = out_dir / f"{name}_{dialect}.ngc"
        prog.export_ngc(p)
        ngc_paths[name] = p

    return MotorCncPackResult(
        dialect=dialect,
        output_dir=out_dir,
        programs=programs,
        ngc_paths=ngc_paths,
        total_cycle_time_s=sum(p.estimated_cycle_time_s for p in programs.values()),
        total_collision_count=sum(p.collision_count for p in programs.values()),
        peak_cutting_force_n=max(p.peak_cutting_force_n for p in programs.values()),
    )


def slice_sdf_for_lpbf(
    field: SparseFieldProtocol,
    *,
    layer_height_mm: float = 0.05,
    hatch_spacing_mm: float = 0.11,
    beam_offset_mm: float = 0.05,
    contour_count: int = 2,
    hatch_rotation_deg: float = 67.0,
    grid_step_mm: float | None = None,
    z_min_mm: float | None = None,
    z_max_mm: float | None = None,
    max_layers: int | None = None,
    output_cli_path: str | os.PathLike[str] | None = None,
    preview_svg_path: str | os.PathLike[str] | None = None,
    preview_layer_index: int | None = None,
) -> LpbfSliceResult:
    """Slice ``SparseField`` directly on Z build planes (zero STL) into ``.cli`` & ``.svg``."""
    if _slice_sparse_field_rs is None:
        raise RuntimeError(
            "polecat_core Stage 31 implicit slicer unavailable; rebuild via maturin develop."
        )
    stack = _slice_sparse_field_rs(
        field,
        float(layer_height_mm),
        float(hatch_spacing_mm),
        float(beam_offset_mm),
        int(contour_count),
        float(hatch_rotation_deg),
        grid_step_mm,
        z_min_mm,
        z_max_mm,
        max_layers,
    )

    cli_p: Path | None = None
    if output_cli_path is not None:
        cli_p = Path(output_cli_path)
        cli_p.parent.mkdir(parents=True, exist_ok=True)
        stack.export_cli(cli_p)

    layer_idx = (
        preview_layer_index if preview_layer_index is not None else max(0, stack.layer_count // 2)
    )
    svg_p: Path | None = None
    if preview_svg_path is not None and stack.layer_count > 0:
        svg_p = Path(preview_svg_path)
        svg_p.parent.mkdir(parents=True, exist_ok=True)
        stack.export_layer_svg(svg_p, layer_idx)

    return LpbfSliceResult(
        stack=stack,
        cli_path=cli_p,
        svg_preview_path=svg_p,
        preview_layer_index=layer_idx,
    )


def build_cam_overlay_bundle(
    spec_or_cad: MotorCADSpec | CADAssemblyResult,
    *,
    output_dir: str | os.PathLike[str],
    state: EngineState | None = None,
    dialect: GCodeDialect = "linuxcnc",
    layer_height_mm: float = 0.08,
    max_lpbf_layers: int = 18,
    voxel_size_mm: float = 0.90,
) -> CamOverlayBundle:
    """Build combined CNC lathe toolpaths + LPBF SDF slices for 3D overlay & export."""
    _ = state
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cnc_pack = compile_motor_cnc_turn_pack(
        spec_or_cad,
        output_dir=out_dir / "cnc_gcode",
        dialect=dialect,
    )

    if SparseField is None or SdfNode is None:
        raise RuntimeError("SparseField unavailable; rebuild polecat_core.")

    spec = spec_or_cad.spec if isinstance(spec_or_cad, CADAssemblyResult) else spec_or_cad
    z0 = spec.fwd_insert_length_m
    z_end = spec.fwd_insert_length_m + spec.chamber_length_m + spec.nozzle_insert_length_m
    z_mid = 0.5 * (z0 + z_end)
    z_len = max(0.06, z_end - z0)
    r_cham = max(0.014, spec.r_inner_m)
    r_throat = max(0.008, min(r_cham * 0.72, spec.r_throat_m))

    axial_z = [
        z0,
        z0 + 0.35 * z_len,
        z0 + 0.65 * z_len,
        z0 + 0.82 * z_len,
        z_end,
    ]
    r_in = [r_cham, r_cham, r_throat, 0.5 * (r_throat + r_cham), spec.r_exit_m]
    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        axial_z,
        r_in,
        n_channels=18,
        channel_width_m=0.0024,
        channel_height_m=0.0020,
        inner_liner_thickness_m=0.0018,
        outer_closeout_thickness_m=0.0020,
        helix_angle_deg=[16.0, 26.0, 34.0, 26.0, 16.0],
        inlet_manifold_width_m=0.005,
        inlet_manifold_height_m=0.0026,
        outlet_manifold_width_m=0.005,
        outlet_manifold_height_m=0.0026,
    )
    field = SparseField.from_sdf(jacket_sdf, voxel_size_mm=voxel_size_mm, padding_voxels=4.0)
    lpbf_res = slice_sdf_for_lpbf(
        field,
        layer_height_mm=layer_height_mm,
        hatch_spacing_mm=0.22,
        beam_offset_mm=0.05,
        contour_count=2,
        hatch_rotation_deg=67.0,
        z_min_mm=(z_mid - 0.35 * z_len) * 1e3,
        z_max_mm=(z_mid + 0.35 * z_len) * 1e3,
        max_layers=max_lpbf_layers,
        output_cli_path=out_dir / "lpbf_slices" / "regen_chamber.cli",
        preview_svg_path=out_dir / "lpbf_slices" / "layer_preview.svg",
    )

    return CamOverlayBundle(
        cnc_pack=cnc_pack,
        lpbf_result=lpbf_res,
        build_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def export_cam_slice_pack(
    bundle: CamOverlayBundle,
    *,
    output_dir: str | os.PathLike[str],
    zip_path: str | os.PathLike[str] | None = None,
) -> CamExportPack:
    """Export `.ngc` lathe G-codes, `.cli` slices, `.svg` preview, and manifest to a ZIP pack."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_zip = (
        Path(zip_path) if zip_path is not None else (out_dir / "polecat_cam_gcode_cli_pack.zip")
    )
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dialect": bundle.cnc_pack.dialect,
        "total_cycle_time_s": bundle.cnc_pack.total_cycle_time_s,
        "total_collision_count": bundle.cnc_pack.total_collision_count,
        "peak_cutting_force_n": bundle.cnc_pack.peak_cutting_force_n,
        "ngc_files": {k: v.name for k, v in bundle.cnc_pack.ngc_paths.items()},
        "lpbf_layer_height_mm": bundle.lpbf_result.stack.layer_height_mm,
        "lpbf_slice_count": bundle.lpbf_result.stack.layer_count,
        "cli_file": (
            bundle.lpbf_result.cli_path.name if bundle.lpbf_result.cli_path is not None else None
        ),
        "svg_preview": (
            bundle.lpbf_result.svg_preview_path.name
            if bundle.lpbf_result.svg_preview_path is not None
            else None
        ),
    }
    manifest_path = out_dir / "cam_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    files_to_zip: list[tuple[Path, str]] = [
        (manifest_path, "cam_manifest.json"),
        *((p, f"gcode/{p.name}") for p in bundle.cnc_pack.ngc_paths.values()),
    ]
    if bundle.lpbf_result.cli_path is not None:
        files_to_zip.append(
            (bundle.lpbf_result.cli_path, f"lpbf/{bundle.lpbf_result.cli_path.name}")
        )
    if bundle.lpbf_result.svg_preview_path is not None:
        files_to_zip.append(
            (
                bundle.lpbf_result.svg_preview_path,
                f"lpbf/{bundle.lpbf_result.svg_preview_path.name}",
            )
        )

    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_zip:
            if src.is_file():
                zf.write(src, arcname=arcname)

    return CamExportPack(
        output_dir=out_dir,
        zip_path=target_zip,
        manifest_path=manifest_path,
        file_count=len([src for src, _ in files_to_zip if src.is_file()]),
    )
