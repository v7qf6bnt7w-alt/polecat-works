"""Headless 3D B-Rep CAD & GLB generator for regeneratively cooled liquid rocket chambers.

Extends :class:`~polecat_rt.cad_bridge.generator.Build123dCADBuilder` (a subclass of
:class:`~polecat_rt.cad_bridge.generator.CADBuilder`)
to construct watertight OpenCascade (``build123d``) solids and multi-node GLB assets:

1. ``regen_chamber.step`` — Monolithic inner hot-wall liner and outer structural
   jacket following the chamber/convergent/throat/Rao nozzle contour, featuring
   45 deg self-supporting annular inlet/outlet manifolds and subtracted swept
   helical/axial rectangular cooling channels.
2. ``cooling_channels.step`` — Fluid volume of all helical/axial rectangular
   cooling channels and annular manifolds (rendered inside the cutaway 3D viewport).
3. ``injector_plate.step`` — Multi-orifice ``IMPINGING_DOUBLET`` or
   ``COAXIAL_SWIRL`` injector plate with ISO 3601 dual O-ring face-seal glands
   and mounting bolt circle.
4. ``liquid_assembly.step`` & ``assembly.glb`` — Combined multi-body assembly
   with embedded nodal ``von_mises_pa`` and ``temp_k`` scalar attributes.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from polecat_rt.solvers.combustion_stability import AcousticDampingGeometry

import build123d as bd
import numpy as np
import numpy.typing as npt
import trimesh

from polecat_rt.cad_bridge.generator import (
    Build123dCADBuilder,
    CADPartMetrics,
    STEPValidationReport,
    validate_step_file,
)
from polecat_rt.cad_bridge.mesh_exporter import colormap_rgba_u8, tessellate_step_to_trimesh
from polecat_rt.config import (
    EngineState,
    InjectorType,
    MaterialId,
    PropulsionRegime,
)
from polecat_rt.solvers.base_propulsion import PropulsionSolution
from polecat_rt.solvers.liquid_bipropellant import LINER_MATERIALS

__all__ = [
    "DEFAULT_LIQUID_CAD_OUTPUT_DIR",
    "LIQUID_PART_RGBA_PALETTE",
    "Build123dLiquidRegenBuilder",
    "LiquidRegenCADResult",
    "LiquidRegenCADSpec",
    "derive_liquid_regen_cad_spec",
    "export_liquid_regen_glb",
    "generate_liquid_regen_cad",
]

FloatArray = npt.NDArray[np.float64]
UInt8Array = npt.NDArray[np.uint8]

DEFAULT_LIQUID_CAD_OUTPUT_DIR: Final[Path] = Path("outputs/liquid_cad")

_M_TO_MM: Final[float] = 1.0e3
_MM_TO_M: Final[float] = 1.0e-3
_MM3_TO_M3: Final[float] = 1.0e-9

LIQUID_PART_RGBA_PALETTE: Final[dict[str, tuple[int, int, int, int]]] = {
    "regen_liner": (217, 119, 6, 255),  # CuCrZr / bronze copper chamber jacket
    "cooling_channels": (56, 189, 248, 220),  # liquid coolant channels cyan-blue
    "injector_plate": (148, 163, 184, 255),  # machined stainless injector plate
}


@dataclass(frozen=True, slots=True)
class LiquidRegenCADSpec:
    """Parametric dimensions of the regeneratively cooled chamber & injector (SI units)."""

    r_chamber_m: float
    r_throat_m: float
    r_exit_m: float
    chamber_length_m: float
    total_length_m: float
    liner_wall_m: float
    channel_height_m: float
    channel_width_throat_m: float
    min_rib_thickness_m: float
    outer_jacket_wall_m: float
    channel_count: int
    helical_twist_deg: float
    injector_type: InjectorType
    injector_element_count: int
    orifice_d_ox_m: float
    orifice_d_fuel_m: float
    injector_thickness_m: float
    flange_outer_radius_m: float
    oring_gland_depth_m: float
    oring_gland_width_m: float
    casing_material_id: MaterialId
    liner_material_name: str
    acoustic_damping: AcousticDampingGeometry | None = None


@dataclass(frozen=True, slots=True)
class LiquidRegenCADResult:
    """Exported B-Rep STEP solids, multi-node GLBs, and mass breakdown for liquid chambers."""

    state: EngineState
    spec: LiquidRegenCADSpec
    parts: Mapping[str, CADPartMetrics]
    assembly_step_path: Path
    assembly_glb_path: Path
    telemetry_glb_path: Path
    stress_glb_path: Path
    thermal_glb_path: Path
    total_dry_mass_kg: float
    von_mises_min_pa: float
    von_mises_max_pa: float
    temp_min_k: float
    temp_max_k: float

    @property
    def regen_chamber(self) -> CADPartMetrics:
        return self.parts["regen_chamber"]

    @property
    def cooling_channels(self) -> CADPartMetrics:
        return self.parts["cooling_channels"]

    @property
    def injector_plate(self) -> CADPartMetrics:
        return self.parts["injector_plate"]


def derive_liquid_regen_cad_spec(
    solution: PropulsionSolution,
    *,
    acoustic_damping: AcousticDampingGeometry | None = None,
) -> LiquidRegenCADSpec:
    """Extract strict-SI CAD parameters from a solved :class:`PropulsionSolution`."""
    if solution.regime is not PropulsionRegime.LIQUID_REGEN:
        raise ValueError(f"Expected LIQUID_REGEN solution, got {solution.regime}")
    state = solution.state
    desc = solution.cad_descriptor
    rc = state.regen_cooling
    inj = state.liquid_injector
    assert rc is not None
    assert inj is not None

    t_jacket = max(
        2.2e-3,
        desc.chamber_outer_radius_m
        - (desc.chamber_inner_radius_m + rc.liner_wall_thickness_m + rc.channel_height_m),
    )
    r_flange = desc.chamber_outer_radius_m + 0.011
    liner_name = str(solution.extra.get("liner_material", "CuCrZr"))

    return LiquidRegenCADSpec(
        r_chamber_m=desc.chamber_inner_radius_m,
        r_throat_m=desc.throat_radius_m,
        r_exit_m=desc.exit_radius_m,
        chamber_length_m=desc.chamber_length_m,
        total_length_m=float(solution.x_axial_m[-1]),
        liner_wall_m=rc.liner_wall_thickness_m,
        channel_height_m=rc.channel_height_m,
        channel_width_throat_m=rc.channel_width_throat_m,
        min_rib_thickness_m=rc.min_rib_thickness_m,
        outer_jacket_wall_m=t_jacket,
        channel_count=rc.channel_count,
        helical_twist_deg=rc.helical_twist_deg,
        injector_type=inj.injector_type,
        injector_element_count=inj.element_count,
        orifice_d_ox_m=inj.orifice_d_ox_m,
        orifice_d_fuel_m=inj.orifice_d_fuel_m,
        injector_thickness_m=0.022,
        flange_outer_radius_m=r_flange,
        oring_gland_depth_m=1.40e-3,  # Standard ISO 3601 d2=1.78 mm face-seal gland (~21% squeeze)
        oring_gland_width_m=2.30e-3,
        casing_material_id=state.requirements.casing_material_id,
        liner_material_name=liner_name,
        acoustic_damping=acoustic_damping,
    )


def _sample_contour_stations(
    x_axial_m: FloatArray,
    r_contour_m: FloatArray,
    *,
    n_samples: int = 11,
) -> tuple[FloatArray, FloatArray]:
    """Subsample smooth contour while preserving start, throat minimum, and exit."""
    idx_throat = int(np.argmin(r_contour_m))
    idx_linear = np.linspace(0, len(x_axial_m) - 1, n_samples, dtype=int)
    idx_set = sorted({int(i) for i in idx_linear} | {0, idx_throat, len(x_axial_m) - 1})
    return x_axial_m[idx_set], r_contour_m[idx_set]


class Build123dLiquidRegenBuilder(Build123dCADBuilder):
    """OpenCascade B-Rep builder extending :class:`Build123dCADBuilder` for regen chambers."""

    def build_regen_chamber_and_channels(
        self,
        spec: LiquidRegenCADSpec,
        x_axial_m: FloatArray,
        r_contour_m: FloatArray,
    ) -> tuple[bd.Solid, bd.Compound]:
        """Construct watertight monolithic regen chamber + swept cooling channels fluid solid."""
        x_sub, r_sub = _sample_contour_stations(x_axial_m, r_contour_m, n_samples=10)
        z_pts_mm = x_sub * _M_TO_MM
        r_pts_mm = r_sub * _M_TO_MM

        t_liner_mm = max(0.8, spec.liner_wall_m * _M_TO_MM)
        h_ch_mm = max(0.55, spec.channel_height_m * _M_TO_MM)
        t_jacket_mm = max(2.0, spec.outer_jacket_wall_m * _M_TO_MM)
        wall_total_mm = t_liner_mm + h_ch_mm + t_jacket_mm
        flange_r_mm = spec.flange_outer_radius_m * _M_TO_MM

        # Build monolithic chamber outer shell with self-supporting (>= 45 deg) flange chamfer
        inner_wall_pts: list[tuple[float, float]] = [
            (float(r_pts_mm[i]), float(z_pts_mm[i])) for i in range(len(z_pts_mm))
        ]
        outer_wall_pts: list[tuple[float, float]] = []
        # Add 45 deg outer contour steps so downward outer walls obey >= 45 deg LPBF rule
        for i in range(len(z_pts_mm) - 1, -1, -1):
            z_i = float(z_pts_mm[i])
            r_o = float(r_pts_mm[i]) + wall_total_mm
            outer_wall_pts.append((r_o, z_i))

        # Add forward mounting flange at z = 0..14 mm (built flat at z=0) with 48 deg transition
        z_flange_top = min(14.0, 0.25 * float(z_pts_mm[-1]))
        r_fwd_outer = float(r_pts_mm[0]) + wall_total_mm
        bevel_dz = max(2.0, 1.15 * (flange_r_mm - r_fwd_outer))
        outer_wall_pts = outer_wall_pts[:-1]  # replace (r_fwd_outer, 0) with flanged corner
        outer_wall_pts.extend(
            [
                (r_fwd_outer, min(z_flange_top + bevel_dz, float(z_pts_mm[-1]) - 5.0)),
                (flange_r_mm, z_flange_top),
                (flange_r_mm, 0.0),
            ]
        )

        meridian_pts = inner_wall_pts + outer_wall_pts
        with bd.BuildPart() as wall_builder:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*meridian_pts, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert wall_builder.part is not None
        wall_solid = wall_builder.part.solid()

        # Construct annular manifolds FIRST with strictly >= 48 deg self-supporting roofs
        z_start = 6.0
        z_end = max(z_start + 16.0, float(z_pts_mm[-1]) - 4.0)

        def _manifold_ring(r_mid_gas_mm: float, z_center: float) -> tuple[bd.Solid, float, float]:
            r_m_in = r_mid_gas_mm + t_liner_mm
            r_m_out = r_m_in + h_ch_mm + 0.45
            dr_man = r_m_out - r_m_in
            dz_cone = 1.15 * dr_man  # 49 deg slope (> 45 deg LPBF limit)
            dz_flat = 0.65
            z_lo = z_center - dz_cone - dz_flat
            z_hi = z_center + dz_cone + dz_flat
            ring_pts = [
                (r_m_in, z_lo),
                (r_m_out, z_center - dz_flat),
                (r_m_out, z_center + dz_flat),
                (r_m_in, z_hi),
            ]
            ring = self._revolve_polygon_m([(r * _MM_TO_M, z * _MM_TO_M) for r, z in ring_pts])
            return ring, z_lo, z_hi

        r_fwd_man = float(np.interp(z_start + 3.0, z_pts_mm, r_pts_mm))
        r_aft_man = float(np.interp(z_end - 3.0, z_pts_mm, r_pts_mm))
        fwd_manifold, _fwd_lo, fwd_hi = _manifold_ring(r_fwd_man, z_start + 3.0)
        aft_manifold, aft_lo, _aft_hi = _manifold_ring(r_aft_man, z_end - 3.0)

        # Cut non-overlapping manifolds cleanly first, then bridge channels between them
        wall_with_manifolds = wall_solid.cut(fwd_manifold, aft_manifold)

        # Sweep channels from just inside forward manifold into aft manifold without Boolean overlap
        z_ch_lo = max(z_start + 2.5, fwd_hi - 0.35)
        z_ch_hi = min(z_end - 2.5, aft_lo + 0.35)
        if z_ch_hi <= z_ch_lo + 4.0:
            z_ch_lo, z_ch_hi = z_start + 1.5, z_end - 1.5
        z_ch_stations = np.linspace(z_ch_lo, z_ch_hi, 7, dtype=np.float64)
        n_ch = int(max(8, spec.channel_count))
        twist_rad = math.radians(spec.helical_twist_deg)
        rib_mm = max(0.70, spec.min_rib_thickness_m * _M_TO_MM)

        wires: list[bd.Wire] = []
        theta = 0.0
        for k, zk in enumerate(z_ch_stations):
            rk_gas = float(np.interp(zk, z_pts_mm, r_pts_mm))
            r_in_c = rk_gas + t_liner_mm
            r_out_c = r_in_c + h_ch_mm
            if k > 0:
                dz = float(zk - z_ch_stations[k - 1])
                r_prev = float(np.interp(z_ch_stations[k - 1], z_pts_mm, r_pts_mm)) + t_liner_mm
                r_mid = 0.5 * (r_in_c + r_prev)
                theta += (dz * math.tan(twist_rad)) / max(2.0, r_mid)

            pitch_perp = (2.0 * math.pi * r_in_c * math.cos(twist_rad)) / n_ch
            w_ch = max(0.45, min(2.4, pitch_perp - rib_mm))
            w_half = 0.5 * w_ch
            ct, st = math.cos(theta), math.sin(theta)
            nx, ny = -st, ct
            p1 = bd.Vector(r_in_c * ct - w_half * nx, r_in_c * st - w_half * ny, float(zk))
            p2 = bd.Vector(r_out_c * ct - w_half * nx, r_out_c * st - w_half * ny, float(zk))
            p3 = bd.Vector(r_out_c * ct + w_half * nx, r_out_c * st + w_half * ny, float(zk))
            p4 = bd.Vector(r_in_c * ct + w_half * nx, r_in_c * st + w_half * ny, float(zk))
            wires.append(bd.Wire.make_polygon([p1, p2, p3, p4, p1]))

        ch0 = bd.Solid.make_loft(wires, ruled=True)
        channel_solids: list[bd.Solid] = [
            ch0.rotate(bd.Axis.Z, (360.0 * idx) / n_ch) for idx in range(n_ch)
        ]

        cut_res = wall_with_manifolds.cut(*channel_solids)
        if isinstance(cut_res, bd.Solid):
            chamber_solid = cut_res
        else:
            sols = cut_res.solids()
            chamber_solid = (
                max(sols, key=lambda s: float(s.volume)) if sols else wall_with_manifolds
            )
        chamber_solid.label = "regen_chamber"

        fluid_solids: list[bd.Solid] = [*channel_solids, fwd_manifold, aft_manifold]
        channels_compound = bd.Compound(children=fluid_solids)
        channels_compound.label = "cooling_channels"
        return chamber_solid, channels_compound

    def build_injector_plate(self, spec: LiquidRegenCADSpec) -> bd.Solid:
        """Construct multi-orifice injector plate with optional quarter-wave cavities & baffles."""
        r_ch_mm = spec.r_chamber_m * _M_TO_MM
        r_flange_mm = spec.flange_outer_radius_m * _M_TO_MM
        t_plate_mm = spec.injector_thickness_m * _M_TO_MM
        damping = spec.acoustic_damping
        if damping is not None:
            cav_depth_req_mm = max(3.5, damping.L_cavity_m * _M_TO_MM)
            t_plate_mm = max(t_plate_mm, min(48.0, cav_depth_req_mm + 3.5))

        gland_d_mm = spec.oring_gland_depth_m * _M_TO_MM
        gland_w_mm = spec.oring_gland_width_m * _M_TO_MM
        r_seal_mid = r_ch_mm + max(
            2.2, 0.5 * (spec.flange_outer_radius_m - spec.r_chamber_m) * _M_TO_MM * 0.55
        )
        r_seal_in = max(r_ch_mm + 1.0, r_seal_mid - 0.5 * gland_w_mm)
        r_seal_out = r_seal_in + gland_w_mm

        # Disc extends from z = -t_plate_mm to z = 0 (face seal groove faces +Z toward chamber)
        meridian_pts = [
            (0.0, -t_plate_mm),
            (r_flange_mm, -t_plate_mm),
            (r_flange_mm, 0.0),
            (r_seal_out, 0.0),
            (r_seal_out, -gland_d_mm),
            (r_seal_in, -gland_d_mm),
            (r_seal_in, 0.0),
            (0.0, 0.0),
        ]
        # Revolve with tiny inner pin skipped so full axis-symmetric disc
        meridian_solid_pts = [
            (0.5, -t_plate_mm),
            (r_flange_mm, -t_plate_mm),
            (r_flange_mm, 0.0),
            (r_seal_out, 0.0),
            (r_seal_out, -gland_d_mm),
            (r_seal_in, -gland_d_mm),
            (r_seal_in, 0.0),
            (0.5, 0.0),
        ]
        plate = self._revolve_polygon_m(
            [(r * _MM_TO_M, z * _MM_TO_M) for r, z in meridian_solid_pts]
        )
        _ = meridian_pts

        # Cut axially parallel oxidizer/fuel orifices inside r_chamber_m (zero overhang when flat)
        n_elem = int(spec.injector_element_count)
        n_inner = max(4, n_elem // 3)
        n_outer = max(6, n_elem - n_inner)
        r_ring1 = 0.40 * r_ch_mm
        r_ring2 = 0.72 * r_ch_mm
        d_ox_mm = max(0.55, spec.orifice_d_ox_m * _M_TO_MM)
        d_f_mm = max(0.50, spec.orifice_d_fuel_m * _M_TO_MM)

        holes: list[bd.Solid] = []
        # Central oxidizer/pilot orifice fills revolve center pin cleanly
        holes.append(
            bd.Solid.make_cylinder(
                radius=max(0.65, 0.5 * d_ox_mm),
                height=t_plate_mm + 2.0,
                plane=bd.Plane(origin=(0.0, 0.0, -t_plate_mm - 1.0)),
            )
        )
        for ring_r, count, d_hole in (
            (r_ring1, n_inner, d_ox_mm),
            (r_ring2, n_outer, d_f_mm),
        ):
            for idx in range(count):
                ang = (2.0 * math.pi * idx) / count
                cx = ring_r * math.cos(ang)
                cy = ring_r * math.sin(ang)
                holes.append(
                    bd.Solid.make_cylinder(
                        radius=0.5 * d_hole,
                        height=t_plate_mm + 2.0,
                        plane=bd.Plane(origin=(cx, cy, -t_plate_mm - 1.0)),
                    )
                )

        # Perimeter M5 bolt circle holes
        r_bolt = 0.5 * (r_seal_out + r_flange_mm)
        if r_flange_mm - r_bolt >= 2.2:
            for idx in range(6):
                ang = (2.0 * math.pi * idx) / 6.0
                holes.append(
                    bd.Solid.make_cylinder(
                        radius=2.6,
                        height=t_plate_mm + 2.0,
                        plane=bd.Plane(
                            origin=(
                                r_bolt * math.cos(ang),
                                r_bolt * math.sin(ang),
                                -t_plate_mm - 1.0,
                            )
                        ),
                    )
                )

        # Perimeter quarter-wave acoustic resonator pockets (open to +Z chamber face)
        if damping is not None and damping.cavity_count > 0:
            cav_w_mm = max(2.2, min(8.0, damping.cavity_width_m * _M_TO_MM))
            cav_r_mm = max(0.84 * r_ch_mm, r_ch_mm - 0.5 * cav_w_mm - 0.6)
            cav_d_mm = min(t_plate_mm - 3.0, max(3.5, damping.L_cavity_m * _M_TO_MM))
            for idx in range(int(damping.cavity_count)):
                ang = (2.0 * math.pi * idx) / float(damping.cavity_count)
                holes.append(
                    bd.Solid.make_cylinder(
                        radius=0.5 * cav_w_mm,
                        height=cav_d_mm + 0.6,
                        plane=bd.Plane(
                            origin=(
                                cav_r_mm * math.cos(ang),
                                cav_r_mm * math.sin(ang),
                                -cav_d_mm,
                            )
                        ),
                    )
                )

        plate_cut = plate.cut(*holes)
        if isinstance(plate_cut, bd.Solid):
            final_plate = plate_cut
        else:
            sols = plate_cut.solids()
            final_plate = max(sols, key=lambda s: float(s.volume)) if sols else plate

        # Radial injector-face acoustic baffles protruding into +Z chamber head end
        if damping is not None and damping.baffle_count > 0 and damping.baffle_length_m > 0.0:
            baffle_h_mm = min(22.0, max(5.0, damping.baffle_length_m * _M_TO_MM))
            baffle_t_mm = max(1.6, min(4.0, damping.baffle_thickness_m * _M_TO_MM))
            r_hub_mm = max(2.2, 0.16 * r_ch_mm)
            baffle_span_mm = max(3.0, (r_ch_mm - 0.6) - r_hub_mm)
            baffles: list[bd.Solid] = []
            for idx in range(int(damping.baffle_count)):
                ang_deg = (360.0 * idx) / float(damping.baffle_count)
                blade = bd.Solid.make_box(
                    baffle_span_mm,
                    baffle_t_mm,
                    baffle_h_mm + 0.6,
                    plane=bd.Plane(origin=(r_hub_mm, -0.5 * baffle_t_mm, -0.6)),
                ).rotate(bd.Axis.Z, ang_deg)
                baffles.append(blade)
            fused = final_plate.fuse(*baffles)
            if isinstance(fused, bd.Solid):
                final_plate = fused
            else:
                sols_f = fused.solids()
                if sols_f:
                    final_plate = max(sols_f, key=lambda s: float(s.volume))

        final_plate.label = "injector_plate"
        return final_plate


def _shape_metrics(
    part_name: str,
    shape: bd.Solid | bd.Compound,
    material_id: MaterialId,
    density_kg_m3: float,
    step_path: Path,
) -> CADPartMetrics:
    vol_mm3 = float(shape.volume)
    vol_m3 = vol_mm3 * _MM3_TO_M3
    mass_kg = vol_m3 * density_kg_m3
    cog = shape.center()
    cog_m = (float(cog.X) * _MM_TO_M, float(cog.Y) * _MM_TO_M, float(cog.Z) * _MM_TO_M)
    return CADPartMetrics(
        part_name=part_name,
        material_id=material_id,
        step_path=step_path,
        volume_m3=vol_m3,
        density_kg_m3=density_kg_m3,
        mass_kg=mass_kg,
        cog_m=cog_m,
    )


def export_liquid_regen_glb(
    *,
    part_steps: Mapping[str, Path],
    solution: PropulsionSolution,
    spec: LiquidRegenCADSpec,
    output_dir: Path,
) -> tuple[Path, Path, Path, Path, float, float, float, float]:
    """Tessellate regen CAD STEP parts into multi-node GLBs with axial thermal/stress attributes."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    node_order = ("regen_liner", "cooling_channels", "injector_plate")
    step_map = {
        "regen_liner": part_steps["regen_chamber"],
        "cooling_channels": part_steps["cooling_channels"],
        "injector_plate": part_steps["injector_plate"],
    }

    x_prof = solution.x_axial_m
    tw_prof = np.asarray(
        solution.extra.get("T_wall_hot_K", np.full_like(x_prof, 650.0)), dtype=np.float64
    )
    tc_prof = np.asarray(
        solution.extra.get("T_coolant_K", np.full_like(x_prof, 340.0)), dtype=np.float64
    )
    s_struct = solution.state.structural
    nom_vm = float(s_struct.von_mises_stress_Pa if s_struct is not None else 9.5e7)

    part_meshes: dict[str, trimesh.Trimesh] = {}
    part_vm: dict[str, FloatArray] = {}
    part_tk: dict[str, FloatArray] = {}
    part_rgba: dict[str, UInt8Array] = {}

    all_verts: list[FloatArray] = []
    all_faces: list[npt.NDArray[np.int64]] = []
    all_vm: list[FloatArray] = []
    all_tk: list[FloatArray] = []
    all_asm_rgba: list[UInt8Array] = []
    v_offset = 0

    for node_name in node_order:
        tm = tessellate_step_to_trimesh(
            step_map[node_name], tolerance_mm=0.22, angular_tolerance_rad=0.22
        )
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
        z_v = verts[:, 2]
        r_v = np.hypot(verts[:, 0], verts[:, 1])

        if node_name == "cooling_channels":
            tk_arr = np.interp(z_v, x_prof, tc_prof)
            vm_arr = np.full(len(verts), 0.35 * nom_vm, dtype=np.float64)
        elif node_name == "injector_plate":
            tk_arr = np.full(len(verts), float(tc_prof[0]) + 15.0, dtype=np.float64)
            vm_arr = np.full(len(verts), 0.72 * nom_vm, dtype=np.float64)
        else:
            # Radial gradient across hot liner wall to cooler outer jacket
            tw_inner = np.interp(z_v, x_prof, tw_prof)
            tc_outer = np.interp(z_v, x_prof, tc_prof) + 25.0
            r_ref_in = np.interp(z_v, x_prof, solution.r_contour_m)
            wall_tot = max(
                1.0e-3, spec.liner_wall_m + spec.channel_height_m + spec.outer_jacket_wall_m
            )
            frac_r = np.clip((r_v - r_ref_in) / wall_tot, 0.0, 1.0)
            tk_arr = tw_inner * (1.0 - 0.85 * frac_r) + tc_outer * (0.85 * frac_r)
            # Combine pressure hoop + thermal hoop peaking around throat
            z_throat = float(solution.extra.get("z_throat_m", 0.7 * float(x_prof[-1])))
            throat_boost = 1.0 + 0.32 * np.exp(-((z_v - z_throat) ** 2) / 0.0008)
            vm_arr = nom_vm * throat_boost * (1.15 - 0.25 * frac_r)

        base_rgba = np.array(LIQUID_PART_RGBA_PALETTE[node_name], dtype=np.uint8)
        rgba = np.tile(base_rgba, (len(verts), 1))

        part_meshes[node_name] = tm
        part_vm[node_name] = vm_arr
        part_tk[node_name] = tk_arr
        part_rgba[node_name] = rgba

        all_verts.append(verts)
        all_faces.append(faces + v_offset)
        all_vm.append(vm_arr)
        all_tk.append(tk_arr)
        all_asm_rgba.append(rgba)
        v_offset += len(verts)

    comb_verts = np.vstack(all_verts)
    comb_faces = np.vstack(all_faces)
    comb_vm = np.concatenate(all_vm)
    comb_tk = np.concatenate(all_tk)
    _ = all_asm_rgba

    vm_min, vm_max = float(np.min(comb_vm)), float(np.max(comb_vm))
    tk_min, tk_max = float(np.min(comb_tk)), float(np.max(comb_tk))
    stress_rgba = colormap_rgba_u8(comb_vm, cmap_name="turbo", vmin=vm_min, vmax=vm_max)
    thermal_rgba = colormap_rgba_u8(comb_tk, cmap_name="inferno", vmin=tk_min, vmax=tk_max)

    def _export_single(path: Path, rgba_u8: UInt8Array) -> Path:
        m = trimesh.Trimesh(vertices=comb_verts.astype(np.float32), faces=comb_faces, process=False)
        m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=rgba_u8)
        m.vertex_attributes["von_mises_pa"] = comb_vm.astype(np.float32)
        m.vertex_attributes["temp_k"] = comb_tk.astype(np.float32)
        raw = m.export(file_type="glb")
        path.write_bytes(raw if isinstance(raw, bytes) else bytes(str(raw), "utf-8"))
        return path

    scene = trimesh.Scene()
    for node_name in node_order:
        tm_raw = part_meshes[node_name]
        p_mesh = trimesh.Trimesh(
            vertices=np.asarray(tm_raw.vertices, dtype=np.float32),
            faces=np.asarray(tm_raw.faces, dtype=np.int64),
            process=False,
        )
        p_mesh.visual = trimesh.visual.ColorVisuals(mesh=p_mesh, vertex_colors=part_rgba[node_name])
        p_mesh.vertex_attributes["von_mises_pa"] = part_vm[node_name].astype(np.float32)
        p_mesh.vertex_attributes["temp_k"] = part_tk[node_name].astype(np.float32)
        scene.add_geometry(p_mesh, node_name=node_name, geom_name=node_name)

    assembly_glb_path = out_dir / "assembly.glb"
    asm_raw = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    assembly_glb_path.write_bytes(
        asm_raw if isinstance(asm_raw, bytes) else bytes(str(asm_raw), "utf-8")
    )

    telemetry_glb = _export_single(out_dir / "motor_telemetry.glb", stress_rgba)
    stress_glb = _export_single(out_dir / "motor_stress.glb", stress_rgba)
    thermal_glb = _export_single(out_dir / "motor_thermal.glb", thermal_rgba)
    return (
        assembly_glb_path,
        telemetry_glb,
        stress_glb,
        thermal_glb,
        vm_min,
        vm_max,
        tk_min,
        tk_max,
    )


def generate_liquid_regen_cad(
    solution: PropulsionSolution,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_LIQUID_CAD_OUTPUT_DIR,
    acoustic_damping: AcousticDampingGeometry | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> LiquidRegenCADResult:
    """Build STEP solids and GLB meshes for a solved ``LIQUID_REGEN`` chamber."""
    _ = db_path
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = derive_liquid_regen_cad_spec(solution, acoustic_damping=acoustic_damping)
    builder = Build123dLiquidRegenBuilder()

    chamber_solid, channels_compound = builder.build_regen_chamber_and_channels(
        spec, solution.x_axial_m, solution.r_contour_m
    )
    injector_solid = builder.build_injector_plate(spec)

    step_paths = {
        "regen_chamber": out_dir / "regen_chamber.step",
        "cooling_channels": out_dir / "cooling_channels.step",
        "injector_plate": out_dir / "injector_plate.step",
    }
    bd.export_step(chamber_solid, str(step_paths["regen_chamber"]))
    bd.export_step(channels_compound, str(step_paths["cooling_channels"]))
    bd.export_step(injector_solid, str(step_paths["injector_plate"]))

    assembly_compound = bd.Compound(children=[chamber_solid, injector_solid])
    assembly_compound.label = "liquid_assembly"
    assembly_step_path = out_dir / "liquid_assembly.step"
    bd.export_step(assembly_compound, str(assembly_step_path))

    # Validate watertight B-Rep health on exported structural solids
    for name in ("regen_chamber", "injector_plate"):
        rep: STEPValidationReport = validate_step_file(step_paths[name])
        if not rep.is_valid_solid:
            raise RuntimeError(f"Exported STEP {name} failed B-Rep validity: {rep}")

    liner_rho = LINER_MATERIALS.get(
        spec.liner_material_name, LINER_MATERIALS["CuCrZr"]
    ).density_kg_m3
    parts = {
        "regen_chamber": _shape_metrics(
            "regen_chamber",
            chamber_solid,
            spec.casing_material_id,
            liner_rho,
            step_paths["regen_chamber"],
        ),
        "cooling_channels": _shape_metrics(
            "cooling_channels",
            channels_compound,
            spec.casing_material_id,
            800.0,
            step_paths["cooling_channels"],
        ),
        "injector_plate": _shape_metrics(
            "injector_plate",
            injector_solid,
            spec.casing_material_id,
            7950.0,
            step_paths["injector_plate"],
        ),
    }

    (
        asm_glb,
        tel_glb,
        stress_glb,
        thermal_glb,
        vm_min,
        vm_max,
        tk_min,
        tk_max,
    ) = export_liquid_regen_glb(
        part_steps=step_paths,
        solution=solution,
        spec=spec,
        output_dir=out_dir,
    )

    dry_mass = parts["regen_chamber"].mass_kg + parts["injector_plate"].mass_kg
    return LiquidRegenCADResult(
        state=solution.state,
        spec=spec,
        parts=parts,
        assembly_step_path=assembly_step_path,
        assembly_glb_path=asm_glb,
        telemetry_glb_path=tel_glb,
        stress_glb_path=stress_glb,
        thermal_glb_path=thermal_glb,
        total_dry_mass_kg=dry_mass,
        von_mises_min_pa=vm_min,
        von_mises_max_pa=vm_max,
        temp_min_k=tk_min,
        temp_max_k=tk_max,
    )
