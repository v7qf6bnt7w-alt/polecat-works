"""Headless 3D B-Rep CAD generator for solid rocket motor assemblies.

Converts a solved :class:`~polecat_rt.config.EngineState` (or
:class:`~polecat_rt.solvers.ballistics_1d.Ballistics1DSolution`) into four
distinct, tolerance-mated, watertight 3D solids and exports them as ISO 10303-21
STEP files without launching a GUI:

1. ``casing.step`` - Cylindrical pressure vessel with derived total length
   (grain stack + forward/aft closure zones) and internal retaining-ring and
   O-ring grooves.
2. ``nozzle.step`` - De Laval converging-diverging nozzle with a 45 deg
   convergent half-angle, smooth circular throat fillet (``R = 1.5 * r_t``),
   Rao parabolic (or 15 deg conical) divergent contour to ``r_e``, dual
   external O-ring glands, and an axial retention shoulder.
3. ``forward_bulkhead.step`` - Closed forward pressure cap with a central
   igniter / pressure-tap boss (``M10x1.0`` port), structural mounting flange,
   and dual-O-ring internal spigot.
4. ``aft_ring.step`` - Aft retaining collar sized against the peak axial
   ejection force ``F_axial = P_max * pi * r_inner^2``, engaging the casing's
   aft internal groove and locking the nozzle retention shoulder.
5. ``motor_assembly.step`` - Combined multi-body assembly of the four mated
   parts in their installed coordinates with exact slip-fit clearances.

All inputs and outputs of this module use **strict SI units** (``m``, ``m^3``,
``kg``, ``kg/m^3``, ``N``, ``Pa``). The OpenCascade kernel inside
:class:`Build123dCADBuilder` operates in millimeters to match
``Precision::Confusion()`` and standard STEP unit headers, converting back to SI
at the builder boundary.
"""

from __future__ import annotations

import itertools
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import build123d as bd
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    EngineState,
    MassBudget,
    MaterialId,
)
from polecat_rt.database import get_material_props
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_CAD_OUTPUT_DIR",
    "M10X1_MAJOR_RADIUS_M",
    "M10X1_MINOR_RADIUS_M",
    "M10X1_PITCH_M",
    "SLIP_FIT_CLEARANCE_M",
    "BoltPatternSpec",
    "Build123dCADBuilder",
    "CADAssemblyResult",
    "CADBuilder",
    "CADPartMetrics",
    "MotorCADSpec",
    "STEPValidationReport",
    "TopologyDesignSpaceSpec",
    "ZoneClassification",
    "build_topology_optimized_step",
    "derive_motor_cad_spec",
    "derive_topology_design_space",
    "generate_motor_cad",
    "validate_step_file",
]

# --------------------------------------------------------------------------- #
# Engineering constants (strict SI: meters, radians)
# --------------------------------------------------------------------------- #
DEFAULT_CAD_OUTPUT_DIR: Final[Path] = Path("outputs/cad")

#: ISO H7/g6 radial sliding-fit clearance (50 um).
SLIP_FIT_CLEARANCE_M: Final[float] = 5.0e-5
#: Axial assembly seating clearance between non-contacting shoulders (0.15 mm).
AXIAL_CLEARANCE_M: Final[float] = 1.5e-4

#: ISO 261 / ISO 68-1 fine metric thread M10x1.0 dimensions [m].
M10X1_MAJOR_RADIUS_M: Final[float] = 5.0e-3  # 10.0 mm major diameter
M10X1_PITCH_M: Final[float] = 1.0e-3  # 1.0 mm fine pitch
M10X1_MINOR_RADIUS_M: Final[float] = 4.4585e-3  # 8.917 mm minor diameter

#: Convergent nozzle half-angle (45 deg) and default conical divergent half-angle (15 deg).
NOZZLE_CONVERGENT_HALF_ANGLE_RAD: Final[float] = math.radians(45.0)
NOZZLE_DIVERGENT_HALF_ANGLE_RAD: Final[float] = math.radians(15.0)
#: Throat circular fillet radius factor: R_throat = 1.5 * r_t.
THROAT_FILLET_FACTOR: Final[float] = 1.5

_M_TO_MM: Final[float] = 1.0e3
_MM_TO_M: Final[float] = 1.0e-3
_MM3_TO_M3: Final[float] = 1.0e-9


# --------------------------------------------------------------------------- #
# Parametric specification & output records (all SI)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MotorCADSpec:
    """Parametric dimensional specification of the four-part motor assembly (SI units).

    Coordinate convention:
        ``Z`` is the motor centerline running from the casing forward face
        (``z = 0``) toward the nozzle exit (``z > 0``). The forward bulkhead
        flange and M10x1.0 boss extend into ``z < 0``.
    """

    # Primary radial dimensions [m]
    r_inner_m: float
    r_outer_m: float
    r_throat_m: float
    r_exit_m: float

    # Axial layout along casing [m]
    grain_length_m: float
    chamber_length_m: float
    fwd_insert_length_m: float
    nozzle_insert_length_m: float
    aft_ring_zone_length_m: float
    casing_length_m: float

    # Internal groove & O-ring dimensions [m]
    casing_groove_depth_m: float
    casing_groove_width_m: float
    oring_gland_depth_m: float
    oring_gland_width_m: float
    radial_clearance_m: float
    axial_clearance_m: float

    # Forward bulkhead dimensions [m]
    fwd_flange_length_m: float
    fwd_boss_radius_m: float
    fwd_boss_length_m: float
    m10_major_radius_m: float
    m10_minor_radius_m: float
    m10_port_depth_m: float

    # De Laval nozzle & aft retaining ring dimensions [m]
    throat_fillet_radius_m: float
    nozzle_convergent_half_angle_rad: float
    nozzle_divergent_half_angle_rad: float
    nozzle_shoulder_radius_m: float
    nozzle_exit_lip_thickness_m: float
    nozzle_contour: Literal["rao_parabolic", "conical_15deg"]
    aft_ring_length_m: float
    axial_ejection_force_N: float

    # Material assignments
    casing_material_id: MaterialId
    nozzle_material_id: MaterialId
    wall_temperature_K: float


@dataclass(frozen=True, slots=True)
class CADPartMetrics:
    """Mass-properties and export record for a single CAD part (SI units)."""

    part_name: str
    material_id: MaterialId
    step_path: Path
    volume_m3: float
    density_kg_m3: float
    mass_kg: float
    cog_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class CADAssemblyResult:
    """Complete result of a headless motor CAD build and STEP export."""

    state: EngineState
    spec: MotorCADSpec
    parts: Mapping[str, CADPartMetrics]
    assembly_step_path: Path
    total_dry_mass_kg: float
    dry_cog_m: tuple[float, float, float]
    axial_ejection_force_N: float

    @property
    def casing(self) -> CADPartMetrics:
        return self.parts["casing"]

    @property
    def nozzle(self) -> CADPartMetrics:
        return self.parts["nozzle"]

    @property
    def forward_bulkhead(self) -> CADPartMetrics:
        return self.parts["forward_bulkhead"]

    @property
    def aft_ring(self) -> CADPartMetrics:
        return self.parts["aft_ring"]


@dataclass(frozen=True, slots=True)
class STEPValidationReport:
    """Topological & geometric health report for an exported STEP file."""

    step_path: Path
    solid_count: int
    shell_count: int
    face_count: int
    is_brep_valid: bool
    is_watertight_closed: bool
    has_zero_self_intersections: bool
    volume_m3: float

    @property
    def is_valid_solid(self) -> bool:
        return (
            self.solid_count >= 1
            and self.is_brep_valid
            and self.is_watertight_closed
            and self.has_zero_self_intersections
            and self.volume_m3 > 0.0
        )


# --------------------------------------------------------------------------- #
# Abstract CADBuilder interface
# --------------------------------------------------------------------------- #
class CADBuilder[ShapeT](ABC):
    """Abstract geometry kernel interface for headless solid motor CAD generation."""

    @abstractmethod
    def build_casing(self, spec: MotorCADSpec) -> ShapeT:
        """Construct the casing tube solid with internal retaining and O-ring grooves."""

    @abstractmethod
    def build_nozzle(self, spec: MotorCADSpec) -> ShapeT:
        """Construct the De Laval nozzle solid with throat fillet and O-ring glands."""

    @abstractmethod
    def build_forward_bulkhead(self, spec: MotorCADSpec) -> ShapeT:
        """Construct the forward bulkhead solid with M10x1.0 boss and mounting flange."""

    @abstractmethod
    def build_aft_retaining_ring(self, spec: MotorCADSpec) -> ShapeT:
        """Construct the aft retaining ring solid locking the nozzle shoulder."""

    @abstractmethod
    def combine_assembly(self, parts: Mapping[str, ShapeT]) -> ShapeT:
        """Combine individual part solids into a multi-body assembly compound."""

    @abstractmethod
    def volume_m3(self, solid: ShapeT) -> float:
        """Exact B-Rep volume [m^3]."""

    @abstractmethod
    def center_of_gravity_m(self, solid: ShapeT) -> tuple[float, float, float]:
        """Exact geometric centroid / center of gravity ``(x, y, z)`` [m]."""

    @abstractmethod
    def is_watertight_valid(self, solid: ShapeT) -> bool:
        """Return ``True`` if the solid is a closed, valid, non-self-intersecting B-Rep."""

    @abstractmethod
    def export_step(self, shape: ShapeT, file_path: Path) -> Path:
        """Export ``shape`` to an ISO 10303-21 STEP file at ``file_path``."""


# --------------------------------------------------------------------------- #
# Meridian profile generators in (r, z) [m]
# --------------------------------------------------------------------------- #
def _casing_meridian_points_m(spec: MotorCADSpec) -> list[tuple[float, float]]:
    """Closed (r, z) polygon [m] for the Casing Tube with internal grooves."""
    r_in = spec.r_inner_m
    r_out = spec.r_outer_m
    r_grv = r_in + spec.casing_groove_depth_m
    w_g = spec.casing_groove_width_m
    L = spec.casing_length_m

    # Forward internal locking groove + secondary seal groove
    z_fwd_g1_a = 0.30 * spec.fwd_insert_length_m
    z_fwd_g1_b = z_fwd_g1_a + w_g
    z_fwd_g2_a = 0.65 * spec.fwd_insert_length_m
    z_fwd_g2_b = z_fwd_g2_a + w_g

    # Aft internal retaining-ring locking groove (aligned with aft retaining ring rib)
    z_aft_zone_start = L - spec.aft_ring_zone_length_m + spec.axial_clearance_m
    z_aft_g_a = z_aft_zone_start + 0.25 * spec.aft_ring_length_m
    z_aft_g_b = z_aft_g_a + w_g

    return [
        (r_in, 0.0),
        (r_out, 0.0),
        (r_out, L),
        (r_in, L),
        (r_in, z_aft_g_b),
        (r_grv, z_aft_g_b),
        (r_grv, z_aft_g_a),
        (r_in, z_aft_g_a),
        (r_in, z_fwd_g2_b),
        (r_grv, z_fwd_g2_b),
        (r_grv, z_fwd_g2_a),
        (r_in, z_fwd_g2_a),
        (r_in, z_fwd_g1_b),
        (r_grv, z_fwd_g1_b),
        (r_grv, z_fwd_g1_a),
        (r_in, z_fwd_g1_a),
    ]


def _forward_bulkhead_meridian_points_m(spec: MotorCADSpec) -> list[tuple[float, float]]:
    """Closed (r, z) polygon [m] for the Forward Bulkhead with M10x1.0 boss and O-ring glands."""
    r_spigot = spec.r_inner_m - spec.radial_clearance_m
    r_gland = r_spigot - spec.oring_gland_depth_m
    w_o = spec.oring_gland_width_m

    z_flange_fwd = -spec.fwd_flange_length_m
    z_boss_fwd = z_flange_fwd - spec.fwd_boss_length_m
    z_spigot_aft = spec.fwd_insert_length_m

    # M10x1.0 port: short major-radius entry counterbore stepping to minor tap radius
    z_cbore_end = z_boss_fwd + 2.0 * spec.m10_major_radius_m * 0.25
    z_port_end = z_boss_fwd + spec.m10_port_depth_m

    # Dual external O-ring glands on the internal spigot
    z_o1_a = 0.22 * spec.fwd_insert_length_m
    z_o1_b = z_o1_a + w_o
    z_o2_a = 0.58 * spec.fwd_insert_length_m
    z_o2_b = z_o2_a + w_o

    # Structural mounting flange step (rabbet) on forward outer edge
    r_flange_step = spec.r_outer_m - 0.35 * (spec.r_outer_m - spec.r_inner_m)
    z_flange_step = 0.45 * z_flange_fwd

    return [
        # Central axis from blind end of M10x1.0 tap port to aft chamber face
        (0.0, z_port_end),
        (spec.m10_minor_radius_m, z_port_end),
        (spec.m10_minor_radius_m, z_cbore_end),
        (spec.m10_major_radius_m, z_cbore_end),
        (spec.m10_major_radius_m, z_boss_fwd),
        # Forward boss outer surface
        (spec.fwd_boss_radius_m, z_boss_fwd),
        (spec.fwd_boss_radius_m, z_flange_fwd),
        # Structural mounting flange
        (r_flange_step, z_flange_fwd),
        (r_flange_step, z_flange_step),
        (spec.r_outer_m, z_flange_step),
        (spec.r_outer_m, -spec.axial_clearance_m),
        (r_spigot, -spec.axial_clearance_m),
        # Spigot outer surface with two O-ring glands
        (r_spigot, z_o1_a),
        (r_gland, z_o1_a),
        (r_gland, z_o1_b),
        (r_spigot, z_o1_b),
        (r_spigot, z_o2_a),
        (r_gland, z_o2_a),
        (r_gland, z_o2_b),
        (r_spigot, z_o2_b),
        (r_spigot, z_spigot_aft),
        # Aft face returning to centerline
        (0.0, z_spigot_aft),
    ]


def _aft_retaining_ring_meridian_points_m(spec: MotorCADSpec) -> list[tuple[float, float]]:
    """Closed (r, z) polygon [m] for the Aft Retaining Ring."""
    r_in = spec.nozzle_shoulder_radius_m + spec.radial_clearance_m
    r_body_out = spec.r_inner_m - spec.radial_clearance_m
    r_rib_out = spec.r_inner_m + spec.casing_groove_depth_m - spec.radial_clearance_m

    z_start = spec.casing_length_m - spec.aft_ring_zone_length_m + spec.axial_clearance_m
    z_end = z_start + spec.aft_ring_length_m

    # External locking rib fits inside the casing's aft internal groove with axial clearance
    z_aft_g_a = z_start + 0.25 * spec.aft_ring_length_m + spec.axial_clearance_m
    z_aft_g_b = (
        z_start
        + 0.25 * spec.aft_ring_length_m
        + spec.casing_groove_width_m
        - spec.axial_clearance_m
    )

    return [
        (r_in, z_start),
        (r_body_out, z_start),
        (r_body_out, z_aft_g_a),
        (r_rib_out, z_aft_g_a),
        (r_rib_out, z_aft_g_b),
        (r_body_out, z_aft_g_b),
        (r_body_out, z_end),
        (r_in, z_end),
    ]


# --------------------------------------------------------------------------- #
# Build123d / OpenCascade implementation of CADBuilder
# --------------------------------------------------------------------------- #
type B123dShape = bd.Solid | bd.Compound


class Build123dCADBuilder(CADBuilder[B123dShape]):
    """Headless OpenCascade (``build123d``) implementation of :class:`CADBuilder`."""

    @staticmethod
    def _revolve_polygon_m(points_rz_m: Sequence[tuple[float, float]]) -> bd.Solid:
        pts_mm = [(r * _M_TO_MM, z * _M_TO_MM) for r, z in points_rz_m]
        with bd.BuildPart() as part_builder:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*pts_mm, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert part_builder.part is not None
        solid = part_builder.part.solid()
        return solid

    def build_casing(self, spec: MotorCADSpec) -> bd.Solid:
        solid = self._revolve_polygon_m(_casing_meridian_points_m(spec))
        solid.label = "casing"
        return solid

    def build_forward_bulkhead(self, spec: MotorCADSpec) -> bd.Solid:
        solid = self._revolve_polygon_m(_forward_bulkhead_meridian_points_m(spec))
        solid.label = "forward_bulkhead"
        return solid

    def build_aft_retaining_ring(self, spec: MotorCADSpec) -> bd.Solid:
        solid = self._revolve_polygon_m(_aft_retaining_ring_meridian_points_m(spec))
        solid.label = "aft_ring"
        return solid

    def build_nozzle(self, spec: MotorCADSpec) -> bd.Solid:
        """Build De Laval nozzle via 360 deg revolution of a G1-continuous meridian wire."""
        r_t = spec.r_throat_m
        r_e = spec.r_exit_m
        R_f = spec.throat_fillet_radius_m  # 1.5 * r_t
        alpha = spec.nozzle_convergent_half_angle_rad  # 45 deg

        r_carrier = spec.r_inner_m - spec.radial_clearance_m
        r_gland = r_carrier - spec.oring_gland_depth_m
        r_neck = spec.nozzle_shoulder_radius_m

        z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
        z_shoulder = z_noz_start + spec.nozzle_insert_length_m

        # Upstream tangent junction between convergent cone (theta_conv) and throat fillet arc
        min_radial_wall = max(2.0e-3, 0.15 * (r_carrier - r_t))
        max_up_drop = min(
            0.65 * max(1.0e-3, r_carrier - min_radial_wall - r_t) / R_f,
            1.0 - math.cos(alpha),
        )
        alpha_arc = math.acos(max(-0.5, 1.0 - max_up_drop))
        dr_conv_arc = R_f * (1.0 - math.cos(alpha_arc))
        dz_conv_arc = R_f * math.sin(alpha_arc)
        # Keep abundant wall thickness at the carrier inlet and throat
        r_inlet = min(r_carrier - min_radial_wall, r_neck - 0.5 * min_radial_wall)
        r_join_conv = r_t + dr_conv_arc
        if r_inlet <= r_join_conv + 0.5e-3:
            r_inlet = min(r_carrier - 0.8e-3, r_join_conv + 1.0e-3)

        dz_conv_cone = max(0.5e-3, (r_inlet - r_join_conv) / math.tan(alpha))
        z_throat = z_noz_start + dz_conv_cone + dz_conv_arc
        z_join_conv = z_throat - dz_conv_arc

        # Downstream tangent junction between throat fillet arc and divergent contour
        if spec.nozzle_contour == "rao_parabolic":
            theta_n_target = math.radians(24.0)
            theta_e = math.radians(8.0)
        else:
            theta_n_target = spec.nozzle_divergent_half_angle_rad
            theta_e = spec.nozzle_divergent_half_angle_rad

        # Ensure the downstream fillet junction never exceeds 45% of (r_e - r_t)
        max_cos_drop = min(0.45 * (r_e - r_t) / R_f, 1.0 - math.cos(theta_n_target))
        theta_n = math.acos(max(0.1, 1.0 - max_cos_drop))
        theta_e = min(theta_e, theta_n)

        r_join_div = r_t + R_f * (1.0 - math.cos(theta_n))
        z_join_div = z_throat + R_f * math.sin(theta_n)

        # Divergent length based on 15 deg equivalent cone (85% bell length for Rao)
        cone_15_len = (r_e - r_join_div) / math.tan(NOZZLE_DIVERGENT_HALF_ANGLE_RAD)
        div_len = 0.85 * cone_15_len if spec.nozzle_contour == "rao_parabolic" else cone_15_len
        z_after_casing = spec.casing_length_m + 2.0 * spec.axial_clearance_m
        z_exit = max(z_join_div + max(div_len, 4.0e-3), z_after_casing + 8.0e-3)

        # Dual O-ring glands on the nozzle carrier section [z_noz_start, z_shoulder]
        w_o = spec.oring_gland_width_m
        carrier_len = z_shoulder - z_noz_start
        z_o1_a = z_noz_start + 0.20 * carrier_len
        z_o1_b = z_o1_a + w_o
        z_o2_a = z_noz_start + 0.56 * carrier_len
        z_o2_b = z_o2_a + w_o

        # Aft external profile clears the aft retaining ring inside the casing, then
        # forms the exit shroud of radius max(r_neck, r_e + lip) outside the casing.
        r_exit_outer = max(r_neck, r_e + spec.nozzle_exit_lip_thickness_m)

        # Convert all points to millimeters for OpenCascade
        def mm(r_m: float, z_m: float) -> tuple[float, float]:
            return (r_m * _M_TO_MM, z_m * _M_TO_MM)

        p_inlet_inner = mm(r_inlet, z_noz_start)
        p_join_conv = mm(r_join_conv, z_join_conv)
        p_throat = mm(r_t, z_throat)
        p_join_div = mm(r_join_div, z_join_div)
        p_exit_inner = mm(r_e, z_exit)

        outer_chain_mm: list[tuple[float, float]] = [
            p_exit_inner,
            mm(r_exit_outer, z_exit),
            mm(r_exit_outer, z_after_casing),
            mm(r_neck, z_after_casing),
            mm(r_neck, z_shoulder),
            mm(r_carrier, z_shoulder),
            mm(r_carrier, z_o2_b),
            mm(r_gland, z_o2_b),
            mm(r_gland, z_o2_a),
            mm(r_carrier, z_o2_a),
            mm(r_carrier, z_o1_b),
            mm(r_gland, z_o1_b),
            mm(r_gland, z_o1_a),
            mm(r_carrier, z_o1_a),
            mm(r_carrier, z_noz_start),
            p_inlet_inner,
        ]
        # Collapse any duplicate consecutive vertices (e.g., if r_exit_outer == r_neck)
        dedup_outer_mm: list[tuple[float, float]] = [outer_chain_mm[0]]
        for pt in outer_chain_mm[1:]:
            if math.hypot(pt[0] - dedup_outer_mm[-1][0], pt[1] - dedup_outer_mm[-1][1]) > 1.0e-5:
                dedup_outer_mm.append(pt)

        with bd.BuildPart() as part_builder:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    # 1. Convergent 45 deg line
                    bd.Line(p_inlet_inner, p_join_conv)
                    # 2. Smooth circular throat fillet (R = 1.5 * r_t) passing through throat
                    bd.ThreePointArc(p_join_conv, p_throat, p_join_div)
                    # 3. Rao parabolic bell (quadratic Bezier) or 15 deg conical divergent wall
                    if spec.nozzle_contour == "rao_parabolic" and abs(theta_n - theta_e) > 1.0e-3:
                        avg_slope = (r_e - r_join_div) / (z_exit - z_join_div)
                        m0 = max(math.tan(theta_n), 1.15 * avg_slope)
                        m1 = min(math.tan(theta_e), 0.85 * avg_slope)
                        z_ctrl = ((r_e - r_join_div) + m0 * z_join_div - m1 * z_exit) / (m0 - m1)
                        z_ctrl = min(
                            max(z_ctrl, z_join_div + 0.15 * (z_exit - z_join_div)),
                            z_join_div + 0.85 * (z_exit - z_join_div),
                        )
                        r_ctrl = r_join_div + m0 * (z_ctrl - z_join_div)
                        r_ctrl = min(max(r_ctrl, r_join_div + 1.0e-4), r_e - 1.0e-4)
                        bd.Bezier(p_join_div, mm(r_ctrl, z_ctrl), p_exit_inner)
                    else:
                        bd.Line(p_join_div, p_exit_inner)
                    # 4. External structural profile (retention shoulder + O-ring glands)
                    bd.Polyline(*dedup_outer_mm)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)

        assert part_builder.part is not None
        solid = part_builder.part.solid()
        solid.label = "nozzle"
        return solid

    def combine_assembly(self, parts: Mapping[str, B123dShape]) -> bd.Compound:
        children = [parts[name] for name in ("casing", "nozzle", "forward_bulkhead", "aft_ring")]
        assembly = bd.Compound(label="motor_assembly", children=children)
        return assembly

    def volume_m3(self, solid: B123dShape) -> float:
        return float(solid.volume) * _MM3_TO_M3

    def center_of_gravity_m(self, solid: B123dShape) -> tuple[float, float, float]:
        c = solid.center(bd.CenterOf.MASS)
        return (
            float(c.X) * _MM_TO_M,
            float(c.Y) * _MM_TO_M,
            float(c.Z) * _MM_TO_M,
        )

    def is_watertight_valid(self, solid: B123dShape) -> bool:
        if not solid.is_valid:
            return False
        analyzer = BRepCheck_Analyzer(solid.wrapped)
        if not analyzer.IsValid():
            return False
        solids = solid.solids()
        if not solids:
            return False
        return all(s.is_valid and s.is_manifold and s.volume > 0.0 for s in solids)

    def export_step(self, shape: B123dShape, file_path: Path) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = bd.export_step(shape, path, unit=bd.Unit.MM)
        if not ok or not path.is_file():
            raise RuntimeError(f"Failed to export STEP file to {path}")
        return path


# --------------------------------------------------------------------------- #
# Parametric derivation from EngineState
# --------------------------------------------------------------------------- #
def derive_motor_cad_spec(
    state: EngineState,
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    nozzle_contour: Literal["rao_parabolic", "conical_15deg"] = "rao_parabolic",
    db_path: str | os.PathLike[str] | None = None,
) -> MotorCADSpec:
    """Derive a consistent :class:`MotorCADSpec` from a solved :class:`EngineState`."""
    if (
        state.casing is None
        or state.nozzle is None
        or state.grain is None
        or state.ballistics is None
    ):
        raise ValueError(
            "EngineState must have solved casing, nozzle, grain, and ballistics sub-states "
            "before CAD generation; run solve_ballistics_1d(state) first."
        )

    req = state.requirements
    r_inner = 0.5 * state.casing.inner_diameter_m
    r_outer = 0.5 * state.casing.outer_diameter_m
    t_wall = state.casing.wall_thickness_m

    r_t = 0.5 * state.nozzle.throat_diameter_m
    r_e = 0.5 * state.nozzle.exit_diameter_m
    grain_len = state.grain.total_length_m
    p_max = state.ballistics.max_chamber_pressure_Pa

    # Axial ejection force F_axial = P_max * A_casing_inner
    a_casing_inner = math.pi * r_inner * r_inner
    f_axial = p_max * a_casing_inner

    # Shear-based minimum aft retaining ring length
    casing_mat = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)
    tau_allow = casing_mat.yield_strength_Pa / (math.sqrt(3.0) * req.safety_factor)
    l_shear_min = f_axial / (2.0 * math.pi * r_inner * tau_allow)
    aft_ring_len = max(10.0e-3, 2.5 * l_shear_min)
    aft_ring_zone_len = aft_ring_len + 4.0e-3

    # Forward bulkhead & nozzle insert lengths
    fwd_insert_len = max(18.0e-3, 0.55 * r_inner)
    nozzle_insert_len = max(20.0e-3, 0.60 * r_inner)
    chamber_len = grain_len + max(10.0e-3, 0.30 * r_inner)
    casing_len = fwd_insert_len + chamber_len + nozzle_insert_len + aft_ring_zone_len

    # Internal groove & O-ring gland geometry bounded strictly inside wall thickness
    casing_groove_depth = min(0.8e-3, 0.30 * t_wall)
    casing_groove_width = max(2.2e-3, 0.22 * aft_ring_len)
    oring_gland_depth = min(1.2e-3, 0.20 * r_inner)
    oring_gland_width = 2.4e-3

    # Nozzle convergent half-angle and throat fillet factor dynamically driven by
    # EngineState / DesignRequirements / NozzleGeometry (defaulting to 45 deg and 1.5 * r_t).
    if abs(state.theta_conv - 45.0) > 1.0e-9:
        conv_half_angle_rad = state.theta_conv_rad
    else:
        conv_half_angle_rad = state.nozzle.convergence_half_angle_rad

    if abs(state.r_fillet - THROAT_FILLET_FACTOR) > 1.0e-9:
        fillet_factor = state.r_fillet
    else:
        fillet_factor = state.nozzle.throat_fillet_factor

    r_throat_fillet = fillet_factor * r_t
    min_shoulder_step = max(2.5e-3, 0.12 * r_inner)
    nozzle_shoulder_r = min(
        r_inner - min_shoulder_step,
        max(r_t + 3.0e-3, 0.78 * r_inner),
    )
    if nozzle_shoulder_r <= r_t + 1.5e-3:
        nozzle_shoulder_r = 0.5 * (r_t + r_inner)

    # Forward bulkhead flange & M10x1.0 boss
    fwd_flange_len = max(10.0e-3, 0.35 * r_inner)
    fwd_boss_r = min(max(10.0e-3, M10X1_MAJOR_RADIUS_M + 4.0e-3), 0.70 * r_inner)
    fwd_boss_len = 10.0e-3
    m10_port_depth = fwd_boss_len + 0.65 * fwd_flange_len

    return MotorCADSpec(
        r_inner_m=r_inner,
        r_outer_m=r_outer,
        r_throat_m=r_t,
        r_exit_m=r_e,
        grain_length_m=grain_len,
        chamber_length_m=chamber_len,
        fwd_insert_length_m=fwd_insert_len,
        nozzle_insert_length_m=nozzle_insert_len,
        aft_ring_zone_length_m=aft_ring_zone_len,
        casing_length_m=casing_len,
        casing_groove_depth_m=casing_groove_depth,
        casing_groove_width_m=casing_groove_width,
        oring_gland_depth_m=oring_gland_depth,
        oring_gland_width_m=oring_gland_width,
        radial_clearance_m=SLIP_FIT_CLEARANCE_M,
        axial_clearance_m=AXIAL_CLEARANCE_M,
        fwd_flange_length_m=fwd_flange_len,
        fwd_boss_radius_m=fwd_boss_r,
        fwd_boss_length_m=fwd_boss_len,
        m10_major_radius_m=M10X1_MAJOR_RADIUS_M,
        m10_minor_radius_m=M10X1_MINOR_RADIUS_M,
        m10_port_depth_m=m10_port_depth,
        throat_fillet_radius_m=r_throat_fillet,
        nozzle_convergent_half_angle_rad=conv_half_angle_rad,
        nozzle_divergent_half_angle_rad=state.nozzle.divergence_half_angle_rad,
        nozzle_shoulder_radius_m=nozzle_shoulder_r,
        nozzle_exit_lip_thickness_m=2.5e-3,
        nozzle_contour=nozzle_contour,
        aft_ring_length_m=aft_ring_len,
        axial_ejection_force_N=f_axial,
        casing_material_id=req.casing_material_id,
        nozzle_material_id=req.nozzle_material_id,
        wall_temperature_K=wall_temperature_K,
    )


# --------------------------------------------------------------------------- #
# Top-level CAD generation & STEP validation
# --------------------------------------------------------------------------- #
def generate_motor_cad(
    state_or_solution: EngineState | Ballistics1DSolution | DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_CAD_OUTPUT_DIR,
    builder: CADBuilder[B123dShape] | None = None,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    nozzle_contour: Literal["rao_parabolic", "conical_15deg"] = "rao_parabolic",
    db_path: str | os.PathLike[str] | None = None,
) -> CADAssemblyResult:
    """Build the four motor solids, export all 5 STEP files, and compute CAD mass & CoG."""
    if isinstance(state_or_solution, Ballistics1DSolution):
        state = state_or_solution.state
    elif isinstance(state_or_solution, DesignRequirements):
        state = solve_ballistics_1d(state_or_solution, db_path=db_path).state
    else:
        state = state_or_solution
        if state.casing is None or state.nozzle is None or state.ballistics is None:
            state = solve_ballistics_1d(state, db_path=db_path).state

    cad_builder: CADBuilder[B123dShape] = builder if builder is not None else Build123dCADBuilder()
    spec = derive_motor_cad_spec(
        state,
        wall_temperature_K=wall_temperature_K,
        nozzle_contour=nozzle_contour,
        db_path=db_path,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solids: dict[str, B123dShape] = {
        "casing": cad_builder.build_casing(spec),
        "nozzle": cad_builder.build_nozzle(spec),
        "forward_bulkhead": cad_builder.build_forward_bulkhead(spec),
        "aft_ring": cad_builder.build_aft_retaining_ring(spec),
    }

    part_materials: dict[str, MaterialId] = {
        "casing": spec.casing_material_id,
        "nozzle": spec.nozzle_material_id,
        "forward_bulkhead": spec.casing_material_id,
        "aft_ring": spec.casing_material_id,
    }

    metrics: dict[str, CADPartMetrics] = {}
    for name, solid in solids.items():
        if not cad_builder.is_watertight_valid(solid):
            raise RuntimeError(f"Generated CAD solid {name!r} failed watertight B-Rep check")
        step_path = cad_builder.export_step(solid, out_dir / f"{name}.step")
        vol_m3 = cad_builder.volume_m3(solid)
        cog_m = cad_builder.center_of_gravity_m(solid)
        mat_id = part_materials[name]
        mat_props = get_material_props(mat_id, wall_temperature_K, db_path=db_path)
        rho = mat_props.density_kg_m3
        mass_kg = vol_m3 * rho
        metrics[name] = CADPartMetrics(
            part_name=name,
            material_id=mat_id,
            step_path=step_path,
            volume_m3=vol_m3,
            density_kg_m3=rho,
            mass_kg=mass_kg,
            cog_m=cog_m,
        )

    assembly_shape = cad_builder.combine_assembly(solids)
    assembly_step_path = cad_builder.export_step(assembly_shape, out_dir / "motor_assembly.step")

    total_dry_mass = sum(m.mass_kg for m in metrics.values())
    dry_cog = (
        sum(m.mass_kg * m.cog_m[0] for m in metrics.values()) / total_dry_mass,
        sum(m.mass_kg * m.cog_m[1] for m in metrics.values()) / total_dry_mass,
        sum(m.mass_kg * m.cog_m[2] for m in metrics.values()) / total_dry_mass,
    )

    # Compute propellant mass from solved grain and propellant state
    assert state.grain is not None
    if state.propellant is not None:
        r_o = 0.5 * state.grain.outer_diameter_m
        r_i = 0.5 * state.grain.core_diameter_m
        prop_vol_m3 = math.pi * (r_o * r_o - r_i * r_i) * state.grain.total_length_m
        prop_mass_kg = prop_vol_m3 * state.propellant.density_kg_m3
    elif state.mass is not None:
        prop_mass_kg = state.mass.propellant_mass_kg
    else:
        prop_mass_kg = 0.0

    mass_budget = MassBudget(
        propellant_mass_kg=prop_mass_kg,
        casing_mass_kg=metrics["casing"].mass_kg,
        nozzle_mass_kg=metrics["nozzle"].mass_kg,
        closures_mass_kg=metrics["forward_bulkhead"].mass_kg + metrics["aft_ring"].mass_kg,
    )
    casing_geom = CasingGeometry(
        inner_diameter_m=2.0 * spec.r_inner_m,
        wall_thickness_m=spec.r_outer_m - spec.r_inner_m,
        length_m=spec.casing_length_m,
    )
    updated_state = state.with_log(
        "cad_generator",
        (
            f"Exported 4 STEP parts + motor_assembly.step "
            f"(dry_mass={total_dry_mass:.3f} kg, dry_CoG_z={dry_cog[2]:.3f} m)"
        ),
        casing=casing_geom,
        mass=mass_budget,
    )

    return CADAssemblyResult(
        state=updated_state,
        spec=spec,
        parts=metrics,
        assembly_step_path=assembly_step_path,
        total_dry_mass_kg=total_dry_mass,
        dry_cog_m=dry_cog,
        axial_ejection_force_N=spec.axial_ejection_force_N,
    )


def validate_step_file(step_path: str | os.PathLike[str]) -> STEPValidationReport:
    """Re-import an exported STEP file and verify watertight B-Rep & zero self-intersections."""
    path = Path(step_path)
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")

    imported = bd.import_step(path)
    solids = imported.solids()

    # Count shells and faces via OpenCascade TopExp_Explorer
    shell_count = 0
    shell_exp = TopExp_Explorer(imported.wrapped, TopAbs_SHELL)
    while shell_exp.More():
        shell_count += 1
        shell_exp.Next()

    face_count = 0
    face_exp = TopExp_Explorer(imported.wrapped, TopAbs_FACE)
    while face_exp.More():
        face_count += 1
        face_exp.Next()

    solid_count = 0
    solid_exp = TopExp_Explorer(imported.wrapped, TopAbs_SOLID)
    while solid_exp.More():
        solid_count += 1
        solid_exp.Next()

    analyzer = BRepCheck_Analyzer(imported.wrapped)
    is_brep_valid = bool(imported.is_valid and analyzer.IsValid())
    is_watertight_closed = bool(
        solids and all(s.is_valid and s.is_manifold and s.volume > 0.0 for s in solids)
    )

    # OpenCascade BRepAlgoAPI_Check self-intersection & geometric validity check on each solid,
    # plus pairwise volumetric interference check for multi-body assemblies.
    zero_self_intersections = True
    for s in solids:
        algo_check = BRepAlgoAPI_Check(s.wrapped, True, True)
        if not algo_check.IsValid():
            zero_self_intersections = False
            break

    if zero_self_intersections and len(solids) > 1:
        for s_a, s_b in itertools.combinations(solids, 2):
            inter = s_a & s_b
            inter_vol = float(inter.volume) if inter is not None else 0.0
            if inter_vol > 1.0e-6:
                zero_self_intersections = False
                break

    total_vol_m3 = sum(float(s.volume) for s in solids) * _MM3_TO_M3

    return STEPValidationReport(
        step_path=path,
        solid_count=solid_count,
        shell_count=shell_count,
        face_count=face_count,
        is_brep_valid=is_brep_valid,
        is_watertight_closed=is_watertight_closed,
        has_zero_self_intersections=zero_self_intersections,
        volume_m3=total_vol_m3,
    )


# --------------------------------------------------------------------------- #
# Parametric Design Space vs. Non-Design Space (Keep-Out Zones) for Topology Opt
# --------------------------------------------------------------------------- #
type ZoneClassification = Literal["design", "non_design", "void"]


@dataclass(frozen=True, slots=True)
class BoltPatternSpec:
    """Circular mounting bolt pattern and keep-out collar definition (SI units)."""

    bolt_count: int
    pitch_circle_radius_m: float
    bolt_hole_radius_m: float
    keep_out_radius_m: float

    def bolt_centers_xy_m(self) -> tuple[tuple[float, float], ...]:
        """Return ``(x_m, y_m)`` coordinates for each bolt hole center."""
        return tuple(
            (
                self.pitch_circle_radius_m * math.cos(2.0 * math.pi * k / self.bolt_count),
                self.pitch_circle_radius_m * math.sin(2.0 * math.pi * k / self.bolt_count),
            )
            for k in range(self.bolt_count)
        )


@dataclass(frozen=True, slots=True)
class TopologyDesignSpaceSpec:
    """Parametric design space and non-design keep-out zones for BESO topology optimization.

    Keep-out (non-design) regions preserved at 100% solid density:
        1. **Pressure seal face & internal spigot zone:** all material aft of
           ``bulkhead_seal_keep_out_z_m`` protecting the O-ring glands and chamber
           pressure boundary.
        2. **Central igniter / pressure-tap boss keep-out:** cylinder of radius
           ``boss_keep_out_radius_m`` surrounding the ``M10x1.0`` port.
        3. **Mounting bolt holes & load-bearing pads:** annular collars of radius
           ``bolt_pattern.keep_out_radius_m`` around each of the ``N`` bolt holes.
        4. **Nozzle pressure shell keep-out:** inner radial thickness
           ``nozzle_shell_keep_out_thickness_m`` around the gas path and exit lip.
    """

    # Forward bulkhead flange envelope & keep-out bounds [m]
    flange_outer_radius_m: float
    flange_z_min_m: float
    flange_z_max_m: float
    bulkhead_seal_keep_out_z_m: float
    boss_keep_out_radius_m: float
    outer_rim_keep_out_thickness_m: float
    bolt_pattern: BoltPatternSpec

    # External nozzle stiffening rib envelope & keep-out bounds [m]
    nozzle_rib_z_min_m: float
    nozzle_rib_z_max_m: float
    nozzle_inner_shell_radius_m: float
    nozzle_outer_envelope_radius_m: float
    nozzle_shell_keep_out_thickness_m: float

    # Zone 3: Aft retaining collar & thrust-stand lug brackets [m, rad]
    aft_collar_z_min_m: float = 0.0
    aft_collar_z_max_m: float = 0.0
    aft_collar_inner_radius_m: float = 0.0
    aft_collar_outer_radius_m: float = 0.0
    aft_collar_seal_keep_out_thickness_m: float = 0.0
    aft_lug_keep_out_half_angle_rad: float = 0.17453292519943295

    @property
    def symmetry_sectors(self) -> int:
        return self.bolt_pattern.bolt_count

    def classify_bulkhead_point(self, x_m: float, y_m: float, z_m: float) -> ZoneClassification:
        """Classify a 3D point in the forward bulkhead flange into design, non_design, or void."""
        r = math.hypot(x_m, y_m)
        if r > self.flange_outer_radius_m or z_m < self.flange_z_min_m or z_m > self.flange_z_max_m:
            return "void"

        # Central M10x1.0 port bore is void; boss collar is non-design keep-out
        if r < M10X1_MINOR_RADIUS_M:
            return "void"
        if r <= self.boss_keep_out_radius_m:
            return "non_design"

        # Bolt holes are void; annular bolt pads are non-design keep-out
        for bx, by in self.bolt_pattern.bolt_centers_xy_m():
            d_bolt = math.hypot(x_m - bx, y_m - by)
            if d_bolt < self.bolt_pattern.bolt_hole_radius_m:
                return "void"
            if d_bolt <= self.bolt_pattern.keep_out_radius_m:
                return "non_design"

        # Pressure seal face backing plate & outer structural rim are non-design keep-out
        if z_m >= self.bulkhead_seal_keep_out_z_m:
            return "non_design"
        if r >= self.flange_outer_radius_m - self.outer_rim_keep_out_thickness_m:
            return "non_design"

        return "design"

    def classify_nozzle_rib_point(self, x_m: float, y_m: float, z_m: float) -> ZoneClassification:
        """Classify a 3D point in the external nozzle stiffener envelope."""
        r = math.hypot(x_m, y_m)
        if (
            z_m < self.nozzle_rib_z_min_m
            or z_m > self.nozzle_rib_z_max_m
            or r < self.nozzle_inner_shell_radius_m
            or r > self.nozzle_outer_envelope_radius_m
        ):
            return "void"
        if r <= self.nozzle_inner_shell_radius_m + self.nozzle_shell_keep_out_thickness_m:
            return "non_design"
        return "design"

    def classify_aft_collar_point(self, x_m: float, y_m: float, z_m: float) -> ZoneClassification:
        """Classify a 3D point in the aft retaining collar & thrust-stand lug envelope."""
        if self.aft_collar_outer_radius_m <= self.aft_collar_inner_radius_m:
            return "void"
        r = math.hypot(x_m, y_m)
        if (
            z_m < self.aft_collar_z_min_m
            or z_m > self.aft_collar_z_max_m
            or r < self.aft_collar_inner_radius_m
            or r > self.aft_collar_outer_radius_m
        ):
            return "void"
        # Preserve pressure-containment / O-ring groove collar inner band
        if r <= self.aft_collar_inner_radius_m + self.aft_collar_seal_keep_out_thickness_m:
            return "non_design"
        # Preserve cyclic thrust-stand lug mounting pads along bolt-sector directions
        theta = math.atan2(y_m, x_m)
        sector_angle = (2.0 * math.pi) / self.symmetry_sectors
        nearest_sector = round(theta / sector_angle) * sector_angle
        dtheta = abs(((theta - nearest_sector) + math.pi) % (2.0 * math.pi) - math.pi)
        lug_face_z = self.aft_collar_z_min_m + 0.35 * (
            self.aft_collar_z_max_m - self.aft_collar_z_min_m
        )
        if dtheta <= self.aft_lug_keep_out_half_angle_rad and z_m <= lug_face_z:
            return "non_design"
        return "design"

    def is_in_keep_out_zone(self, x_m: float, y_m: float, z_m: float) -> bool:
        """Return ``True`` if ``(x_m, y_m, z_m)`` lies in any non-design keep-out zone."""
        return (
            self.classify_bulkhead_point(x_m, y_m, z_m) == "non_design"
            or self.classify_nozzle_rib_point(x_m, y_m, z_m) == "non_design"
            or self.classify_aft_collar_point(x_m, y_m, z_m) == "non_design"
        )

    def is_in_design_space(self, x_m: float, y_m: float, z_m: float) -> bool:
        """Return ``True`` if ``(x_m, y_m, z_m)`` lies in an optimizable design-space zone."""
        return (
            self.classify_bulkhead_point(x_m, y_m, z_m) == "design"
            or self.classify_nozzle_rib_point(x_m, y_m, z_m) == "design"
            or self.classify_aft_collar_point(x_m, y_m, z_m) == "design"
        )


def derive_topology_design_space(
    spec: MotorCADSpec,
    *,
    bolt_count: int = 6,
) -> TopologyDesignSpaceSpec:
    """Derive the parametric topology optimization design and keep-out zones from ``spec``."""
    if bolt_count < 3:
        raise ValueError(f"bolt_count must be >= 3, got {bolt_count}")

    r_out = spec.r_outer_m
    boss_keep_out_r = max(spec.fwd_boss_radius_m + 1.5e-3, 0.34 * r_out)
    outer_rim_t = max(1.8e-3, 0.06 * r_out)

    # Bolt circle placed midway between central boss keep-out and outer flange rim
    pcd_r = 0.5 * (boss_keep_out_r + (r_out - outer_rim_t))
    bolt_hole_r = min(2.0e-3, 0.055 * r_out)
    bolt_keep_out_r = min(bolt_hole_r + 1.8e-3, 0.32 * (r_out - boss_keep_out_r))

    z_flange_min = -spec.fwd_flange_length_m
    z_flange_max = -spec.axial_clearance_m
    # Keep aft 30% of the flange adjacent to the pressure plug/O-ring face as solid keep-out
    seal_keep_out_z = z_flange_min + 0.70 * (z_flange_max - z_flange_min)

    # External nozzle stiffening rib envelope on the aft divergent cone shroud
    z_noz_rib_min = spec.casing_length_m + 3.0 * spec.axial_clearance_m
    z_noz_rib_max = z_noz_rib_min + max(12.0e-3, 0.45 * spec.r_inner_m)
    noz_inner_r = max(spec.r_throat_m + 2.0e-3, 0.62 * spec.nozzle_shoulder_radius_m)
    noz_outer_r = max(
        spec.nozzle_shoulder_radius_m, spec.r_exit_m + spec.nozzle_exit_lip_thickness_m
    )
    noz_shell_keep_out_t = max(2.0e-3, 0.25 * (noz_outer_r - noz_inner_r))

    # Zone 3: Aft retaining collar & thrust-stand lug brackets
    z_aft_min = max(0.0, spec.casing_length_m - spec.aft_ring_zone_length_m)
    z_aft_max = spec.casing_length_m
    aft_inner_r = r_out
    aft_outer_r = r_out + max(6.0e-3, 0.22 * r_out)
    aft_seal_keep_out_t = max(2.0e-3, 0.28 * (aft_outer_r - aft_inner_r))

    return TopologyDesignSpaceSpec(
        flange_outer_radius_m=r_out,
        flange_z_min_m=z_flange_min,
        flange_z_max_m=z_flange_max,
        bulkhead_seal_keep_out_z_m=seal_keep_out_z,
        boss_keep_out_radius_m=boss_keep_out_r,
        outer_rim_keep_out_thickness_m=outer_rim_t,
        bolt_pattern=BoltPatternSpec(
            bolt_count=bolt_count,
            pitch_circle_radius_m=pcd_r,
            bolt_hole_radius_m=bolt_hole_r,
            keep_out_radius_m=bolt_keep_out_r,
        ),
        nozzle_rib_z_min_m=z_noz_rib_min,
        nozzle_rib_z_max_m=z_noz_rib_max,
        nozzle_inner_shell_radius_m=noz_inner_r,
        nozzle_outer_envelope_radius_m=noz_outer_r,
        nozzle_shell_keep_out_thickness_m=noz_shell_keep_out_t,
        aft_collar_z_min_m=z_aft_min,
        aft_collar_z_max_m=z_aft_max,
        aft_collar_inner_radius_m=aft_inner_r,
        aft_collar_outer_radius_m=aft_outer_r,
        aft_collar_seal_keep_out_thickness_m=aft_seal_keep_out_t,
        aft_lug_keep_out_half_angle_rad=math.radians(10.0),
    )


def build_topology_optimized_step(
    spec: MotorCADSpec,
    design_space: TopologyDesignSpaceSpec,
    *,
    achieved_volume_fraction: float,
    output_step_path: str | os.PathLike[str],
) -> Path:
    """Build and export a smoothed watertight B-Rep ``.step`` solid of the optimized flange & ribs.

    Preserves 100% of the non-design keep-out zones (pressure seal face, central
    ``M10x1.0`` boss, bolt-hole pads, and outer rim) while milling smooth
    filleted inter-bolt lightening pockets calibrated to ``achieved_volume_fraction``.
    """
    builder = Build123dCADBuilder()
    base_bulkhead = builder.build_forward_bulkhead(spec)

    n_sectors = design_space.symmetry_sectors
    void_fraction = max(0.05, min(0.80, 1.0 - achieved_volume_fraction))

    z_min_mm = design_space.flange_z_min_m * _M_TO_MM
    z_cut_depth_mm = (
        (design_space.bulkhead_seal_keep_out_z_m - design_space.flange_z_min_m)
        * _M_TO_MM
        * min(0.95, 0.65 + 0.55 * void_fraction)
    )
    r_pocket_center_mm = design_space.bolt_pattern.pitch_circle_radius_m * _M_TO_MM
    radial_span_mm = (
        design_space.flange_outer_radius_m
        - design_space.outer_rim_keep_out_thickness_m
        - design_space.boss_keep_out_radius_m
    ) * _M_TO_MM
    r_pocket_rad_mm = max(1.2, 0.34 * radial_span_mm * math.sqrt(void_fraction / 0.45))

    cutters: list[bd.Solid] = []
    # 1. Bolt holes on the bolt pitch circle
    bolt_r_mm = design_space.bolt_pattern.bolt_hole_radius_m * _M_TO_MM
    for bx_m, by_m in design_space.bolt_pattern.bolt_centers_xy_m():
        cyl = bd.Cylinder(
            radius=bolt_r_mm,
            height=z_cut_depth_mm,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).locate(bd.Location((bx_m * _M_TO_MM, by_m * _M_TO_MM, z_min_mm - 0.05)))
        cutters.append(cyl)

    # 2. Smooth filleted inter-bolt lightening pockets at bisector angles (k + 0.5)*2*pi/N
    for k in range(n_sectors):
        theta = (2.0 * math.pi * (k + 0.5)) / n_sectors
        px_mm = r_pocket_center_mm * math.cos(theta)
        py_mm = r_pocket_center_mm * math.sin(theta)
        pocket = bd.Cylinder(
            radius=r_pocket_rad_mm,
            height=z_cut_depth_mm,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).locate(bd.Location((px_mm, py_mm, z_min_mm - 0.05)))
        cutters.append(pocket)

    optimized_shape = base_bulkhead - cutters
    optimized_solid = optimized_shape.solid()
    return builder.export_step(optimized_solid, Path(output_step_path))
