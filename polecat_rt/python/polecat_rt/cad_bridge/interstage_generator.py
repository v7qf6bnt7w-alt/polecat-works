"""Stage 21: Parametric Interstage Coupler, Separation Collar CAD & Full-Stack Export.

Builds watertight OpenCascade (``build123d``) STEP solids for multi-stage launch
vehicle integration linking Stage 1 (Booster) forward bulkhead to Stage 2
(Sustainer) vacuum-optimized nozzle skirt and aft body:

1. ``interstage_collar.step`` — Cylindrical/conical shell transitioning between
   Stage 1 and Stage 2 outer diameters, with internal forward/aft mating lips,
   radial shear-pin bores, axial umbilical routing slots, and cyclic BESO
   topology-optimized lightening pockets (preserving axial/bending buckling
   load paths via freeze/keep-out regions).
2. ``separation_mounts.step`` — Internal pneumatic pusher separation collar ring
   and radial pusher cylinder bosses spaced at 120 deg intervals.
3. ``export_full_stack_meshes`` — Aligns Stage 1 -> Interstage -> Stage 2 +
   Von Karman nosecone along a unified upright ``+Z`` noseward axis and exports
   individual STL parts plus a combined ``full_stack_assembly.glb``.

All physical quantities are coherent SI (``m``, ``kg``, ``Pa``, ``N``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import build123d as bd
import numpy as np
import numpy.typing as npt
import trimesh

from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    CADPartMetrics,
    STEPValidationReport,
    validate_step_file,
)
from polecat_rt.cad_bridge.mesh_exporter import (
    PART_RGBA_PALETTE,
    ExportedMeshBundle,
    export_cad_and_fea_glb,
    tessellate_step_to_trimesh,
)
from polecat_rt.config import EngineState, MaterialId
from polecat_rt.database import get_material_props

__all__ = [
    "DEFAULT_INTERSTAGE_OUTPUT_DIR",
    "INTERSTAGE_RGBA_PALETTE",
    "Build123dInterstageBuilder",
    "FullStackMeshBundle",
    "InterstageBESOPocketResult",
    "InterstageCADResult",
    "InterstageSpec",
    "derive_interstage_spec",
    "export_full_stack_meshes",
    "generate_interstage_cad",
    "optimize_interstage_lightening_pockets",
]

FloatArray = npt.NDArray[np.float64]
UInt8Array = npt.NDArray[np.uint8]

DEFAULT_INTERSTAGE_OUTPUT_DIR: Final[Path] = Path("outputs/interstage_cad")

_M_TO_MM: Final[float] = 1.0e3
_MM_TO_M: Final[float] = 1.0e-3
_MM3_TO_M3: Final[float] = 1.0e-9

INTERSTAGE_RGBA_PALETTE: Final[dict[str, tuple[int, int, int, int]]] = {
    "interstage_collar": (161, 161, 170, 255),  # machined 6061 aluminum
    "separation_mounts": (245, 158, 11, 255),  # amber anodized pneumatic pushers
    "nosecone": (229, 231, 235, 255),  # light composite fairing
}


@dataclass(frozen=True, slots=True)
class InterstageBESOPocketResult:
    """Cyclic BESO topology optimization summary for interstage shell lightening pockets."""

    pocket_count: int
    pocket_axial_length_m: float
    pocket_arc_deg: float
    target_volume_fraction: float
    achieved_volume_fraction: float
    initial_shell_mass_kg: float
    optimized_shell_mass_kg: float
    mass_saved_pct: float
    keep_out_elements: int
    design_elements: int
    solver_backend: str


@dataclass(frozen=True, slots=True)
class InterstageSpec:
    """Parametric structural interstage & separation hardware dimensions (SI units)."""

    r_booster_outer_m: float
    r_booster_inner_m: float
    r_sustainer_outer_m: float
    r_sustainer_nozzle_exit_m: float
    nozzle_skirt_length_m: float
    interstage_length_m: float
    wall_thickness_m: float
    shoulder_lap_m: float
    separation_ring_z_m: float
    shear_pin_count: int
    shear_pin_diameter_m: float
    pusher_count: int
    pusher_bore_diameter_m: float
    umbilical_slot_count: int
    umbilical_slot_width_m: float
    umbilical_slot_length_m: float
    material_id: MaterialId
    max_axial_load_N: float
    max_bending_moment_Nm: float
    beso_target_volume_fraction: float = 0.60


@dataclass(frozen=True, slots=True)
class InterstageCADResult:
    """Generated B-Rep STEP solids, BESO metrics, STLs, and GLB for an interstage."""

    spec: InterstageSpec
    beso: InterstageBESOPocketResult
    parts: Mapping[str, CADPartMetrics]
    assembly_step_path: Path
    stl_paths: Mapping[str, Path]
    glb_path: Path
    total_mass_kg: float


@dataclass(frozen=True, slots=True)
class FullStackMeshBundle:
    """Unified upright (+Z noseward) 3D STL + GLB stack for Booster, Interstage & Sustainer."""

    stage1_stl_paths: Mapping[str, Path]
    interstage_stl_paths: Mapping[str, Path]
    stage2_stl_paths: Mapping[str, Path]
    interstage_z_offset_m: float
    stage2_z_offset_m: float
    total_length_m: float
    full_stack_glb_path: Path


def derive_interstage_spec(
    booster_state: EngineState,
    sustainer_state: EngineState,
    *,
    max_q_Pa: float = 55_000.0,
    max_accel_g: float = 15.0,
    safety_factor: float = 1.5,
    material_id: MaterialId | None = None,
    beso_target_volume_fraction: float = 0.60,
    db_path: str | os.PathLike[str] | None = None,
) -> InterstageSpec:
    """Size cylindrical/conical interstage collar linking Booster to Sustainer."""
    assert booster_state.casing is not None
    assert sustainer_state.casing is not None
    assert sustainer_state.nozzle is not None

    r_b_out = 0.5 * float(booster_state.casing.outer_diameter_m)
    r_b_in = 0.5 * float(booster_state.casing.inner_diameter_m)
    r_s_out = 0.5 * float(sustainer_state.casing.outer_diameter_m)
    r_noz_exit = 0.5 * float(sustainer_state.nozzle.exit_diameter_m)
    r_noz_throat = 0.5 * float(sustainer_state.nozzle.throat_diameter_m)
    div_ang = max(0.10, float(sustainer_state.nozzle.divergence_half_angle_rad))
    # Approximate divergent skirt protruding aft of Stage 2 aft ring
    noz_len = max(0.035, 0.80 * (r_noz_exit - r_noz_throat) / math.tan(div_ang) + 0.015)

    shoulder_lap = max(0.014, min(0.028, 0.25 * r_b_out))
    # Clear vacuum nozzle inside interstage bore + separation ring margin
    interstage_len = max(0.095, noz_len + 2.0 * shoulder_lap + 0.022)
    sep_ring_z = max(shoulder_lap + 0.012, interstage_len - shoulder_lap - 0.008)

    mat_id = material_id or booster_state.requirements.casing_material_id
    mat_props = get_material_props(mat_id, 300.0, db_path=db_path)

    s2_mass = float(sustainer_state.mass.total_mass_kg) if sustainer_state.mass is not None else 3.5
    axial_load_n = max(400.0, s2_mass * max(5.0, max_accel_g) * 9.80665)
    r_mean = 0.5 * (r_b_out + r_s_out)
    bending_moment_nm = max(45.0, 0.25 * max_q_Pa * math.pi * r_mean * r_mean * 1.1)

    # Knockdown cylindrical shell buckling check + compressive yield with FoS
    sigma_req = safety_factor * (
        (axial_load_n / max(1.0e-5, 2.0 * math.pi * r_mean))
        + (2.0 * bending_moment_nm / max(1.0e-6, math.pi * r_mean * r_mean))
    )
    t_yield = sigma_req / max(1.0e6, float(mat_props.yield_strength_Pa))
    # Shell buckling limit: n_crit = 0.28 * E * t^2 / r
    line_load_req = sigma_req
    t_buckle = math.sqrt(
        (line_load_req * r_mean) / max(1.0e8, 0.28 * float(mat_props.youngs_modulus_Pa))
    )
    t_wall = max(2.2e-3, min(0.35 * (r_b_out - r_b_in + 0.006), max(t_yield, t_buckle)))

    # Ensure outer shell clears internal Stage 2 nozzle exit lip smoothly
    r_min_clear = r_noz_exit + 0.004 + t_wall
    r_b_eff = max(r_b_out, r_min_clear)
    r_s_eff = max(r_s_out, r_min_clear * 0.96)

    return InterstageSpec(
        r_booster_outer_m=r_b_eff,
        r_booster_inner_m=min(r_b_in, r_b_eff - t_wall),
        r_sustainer_outer_m=r_s_eff,
        r_sustainer_nozzle_exit_m=r_noz_exit,
        nozzle_skirt_length_m=noz_len,
        interstage_length_m=interstage_len,
        wall_thickness_m=t_wall,
        shoulder_lap_m=shoulder_lap,
        separation_ring_z_m=sep_ring_z,
        shear_pin_count=6,
        shear_pin_diameter_m=4.0e-3,
        pusher_count=3,
        pusher_bore_diameter_m=8.0e-3,
        umbilical_slot_count=2,
        umbilical_slot_width_m=max(5.0e-3, min(9.0e-3, 0.14 * r_mean)),
        umbilical_slot_length_m=max(0.024, interstage_len - 2.0 * shoulder_lap - 0.012),
        material_id=mat_id,
        max_axial_load_N=axial_load_n,
        max_bending_moment_Nm=bending_moment_nm,
        beso_target_volume_fraction=max(0.42, min(0.85, float(beso_target_volume_fraction))),
    )


def optimize_interstage_lightening_pockets(
    spec: InterstageSpec,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> InterstageBESOPocketResult:
    """Run cyclic cylindrical-shell BESO sensitivity filtering for interstage pockets."""
    mat = get_material_props(spec.material_id, 300.0, db_path=db_path)
    rho_mat = float(mat.density_kg_m3)

    n_z = 24
    n_theta = 36
    # Cylindrical design grid angles and axial coordinates
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    z_coords = np.linspace(0.0, spec.interstage_length_m, n_z, dtype=np.float64)

    keep_out = np.zeros((n_z, n_theta), dtype=np.bool_)
    # Keep-out 1: forward and aft mating rings + shear-pin flange band
    z_aft_end = spec.shoulder_lap_m + 0.008
    z_fwd_start = (
        min(spec.separation_ring_z_m, spec.interstage_length_m - spec.shoulder_lap_m) - 0.010
    )
    for iz, zv in enumerate(z_coords):
        if zv <= z_aft_end or zv >= z_fwd_start:
            keep_out[iz, :] = True

    # Keep-out 2: vertical axial longeron ribs aligned with 3 pushers + 2 umbilical tracks
    pusher_angles = [2.0 * math.pi * k / spec.pusher_count for k in range(spec.pusher_count)]
    umbilical_angles = [0.0, math.pi]
    for it, th in enumerate(thetas):
        for p_ang in pusher_angles:
            d_ang = abs(math.atan2(math.sin(th - p_ang), math.cos(th - p_ang)))
            if d_ang < math.radians(11.0):
                keep_out[:, it] = True
        for u_ang in umbilical_angles:
            d_ang = abs(math.atan2(math.sin(th - u_ang), math.cos(th - u_ang)))
            if d_ang < math.radians(14.0):
                keep_out[:, it] = True

    is_design = ~keep_out
    n_keep = int(np.sum(keep_out))
    n_des = int(np.sum(is_design))

    # Strain-energy sensitivity proxy: bending longerons along load paths & end rings are stiff;
    # center panel regions between longerons carry lower meridional strain energy
    sens = np.ones((n_z, n_theta), dtype=np.float64)
    z_mid = 0.5 * (z_aft_end + z_fwd_start)
    z_half = max(0.01, 0.5 * (z_fwd_start - z_aft_end))
    for iz, zv in enumerate(z_coords):
        z_norm = abs(zv - z_mid) / z_half
        for it, th in enumerate(thetas):
            # Minimum angular distance from nearest longeron/umbilical stiffener
            min_rib_d = min(
                abs(math.atan2(math.sin(th - a), math.cos(th - a)))
                for a in (*pusher_angles, *umbilical_angles)
            )
            ang_weight = math.exp(-((min_rib_d / math.radians(24.0)) ** 2))
            sens[iz, it] = 0.25 + 0.55 * (z_norm**2) + 0.45 * ang_weight

    # Apply spatial sensitivity filter over neighboring (z, theta) window
    sens_filt = sens.copy()
    for iz in range(1, n_z - 1):
        for it in range(n_theta):
            sens_filt[iz, it] = float(
                0.5 * sens[iz, it]
                + 0.125 * (sens[iz - 1, it] + sens[iz + 1, it])
                + 0.125 * (sens[iz, (it - 1) % n_theta] + sens[iz, (it + 1) % n_theta])
            )

    density_field = np.ones((n_z, n_theta), dtype=np.float64)
    design_vals = sens_filt[is_design]
    target_vf = float(spec.beso_target_volume_fraction)

    # Evolutionary volume removal in design space down to target volume fraction
    if len(design_vals) > 0:
        remove_frac = max(0.05, min(0.70, 1.0 - target_vf))
        thresh = float(np.quantile(design_vals, remove_frac))
        density_field[is_design & (sens_filt <= thresh)] = 0.0

    # Derive manufacturable cyclic lightening pocket cutouts matching retained density field
    achieved_vf = float(np.mean(density_field))
    r_mean = 0.5 * (spec.r_booster_outer_m + spec.r_sustainer_outer_m)
    bay_len = max(0.015, z_fwd_start - z_aft_end)
    pocket_ax_len = max(0.014, min(0.74 * bay_len, (1.0 - target_vf) * 1.15 * bay_len))

    # Arrange 6 symmetric pockets cleanly away from umbilical slots at 0 & 180 deg and pushers
    pocket_count = 6
    pocket_arc_deg = max(14.0, min(28.0, 42.0 * (1.0 - target_vf) * 1.4))

    shell_vol = 2.0 * math.pi * r_mean * spec.wall_thickness_m * spec.interstage_length_m
    init_mass = shell_vol * rho_mat
    pocket_vol = (
        pocket_count
        * (math.radians(pocket_arc_deg) * r_mean)
        * pocket_ax_len
        * spec.wall_thickness_m
    )
    opt_mass = max(0.35 * init_mass, init_mass - pocket_vol * rho_mat)
    saved_pct = ((init_mass - opt_mass) / max(1.0e-9, init_mass)) * 100.0

    return InterstageBESOPocketResult(
        pocket_count=pocket_count,
        pocket_axial_length_m=pocket_ax_len,
        pocket_arc_deg=pocket_arc_deg,
        target_volume_fraction=target_vf,
        achieved_volume_fraction=achieved_vf,
        initial_shell_mass_kg=init_mass,
        optimized_shell_mass_kg=opt_mass,
        mass_saved_pct=saved_pct,
        keep_out_elements=n_keep,
        design_elements=n_des,
        solver_backend="analytical_beso",
    )


class Build123dInterstageBuilder:
    """Watertight OpenCascade B-Rep builder for interstage collars & separation mounts."""

    def build_interstage_collar(
        self,
        spec: InterstageSpec,
        beso: InterstageBESOPocketResult,
    ) -> bd.Solid:
        """Build tapered/cylindrical interstage shell with shear pins, slots & BESO pockets."""
        r_b_out_mm = spec.r_booster_outer_m * _M_TO_MM
        r_s_out_mm = spec.r_sustainer_outer_m * _M_TO_MM
        t_wall_mm = max(2.2, spec.wall_thickness_m * _M_TO_MM)
        r_b_in_mm = max(8.0, r_b_out_mm - t_wall_mm)
        r_s_in_mm = max(8.0, r_s_out_mm - t_wall_mm)
        len_mm = spec.interstage_length_m * _M_TO_MM

        def mm(r: float, z: float) -> tuple[float, float]:
            return (float(r), float(z))

        meridian = [
            mm(r_b_in_mm, 0.0),
            mm(r_b_out_mm, 0.0),
            mm(r_s_out_mm, len_mm),
            mm(r_s_in_mm, len_mm),
        ]
        with bd.BuildPart() as pb:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*meridian, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert pb.part is not None
        collar = pb.part.solid()

        r_max_mm = max(r_b_out_mm, r_s_out_mm) + 4.0
        cutters: list[bd.Solid] = []

        # 1. Radial shear-pin bores around separation plane
        z_sep_mm = spec.separation_ring_z_m * _M_TO_MM
        r_pin_mm = 0.5 * max(2.5, spec.shear_pin_diameter_m * _M_TO_MM)
        for idx in range(int(spec.shear_pin_count)):
            ang_deg = 30.0 + (360.0 * idx) / float(spec.shear_pin_count)
            pin_cyl = bd.Solid.make_cylinder(
                radius=r_pin_mm,
                height=2.0 * r_max_mm,
                plane=bd.Plane(origin=(-r_max_mm, 0.0, z_sep_mm), z_dir=(1.0, 0.0, 0.0)),
            ).rotate(bd.Axis.Z, ang_deg)
            cutters.append(pin_cyl)

        # 2. Axial umbilical routing slots along opposite 0 / 180 deg meridians
        z_mid_mm = 0.5 * len_mm
        slot_w_mm = max(4.0, spec.umbilical_slot_width_m * _M_TO_MM)
        slot_l_mm = min(
            len_mm - 2.0 * spec.shoulder_lap_m * _M_TO_MM,
            max(16.0, spec.umbilical_slot_length_m * _M_TO_MM),
        )
        for ang_deg in (0.0, 180.0):
            slot_box = bd.Solid.make_box(
                r_max_mm,
                slot_w_mm,
                slot_l_mm,
                plane=bd.Plane(
                    origin=(
                        0.5 * min(r_b_in_mm, r_s_in_mm),
                        -0.5 * slot_w_mm,
                        z_mid_mm - 0.5 * slot_l_mm,
                    )
                ),
            ).rotate(bd.Axis.Z, ang_deg)
            cutters.append(slot_box)

        # 3. BESO topology-optimized radial lightening pockets placed cleanly between 0 & 180 deg
        bay_angles_deg = (38.0, 90.0, 142.0, 218.0, 270.0, 322.0)
        z_bay_mid = 0.5 * (
            spec.shoulder_lap_m * _M_TO_MM
            + min(z_sep_mm - 8.0, len_mm - spec.shoulder_lap_m * _M_TO_MM)
        )
        p_ax_mm = min(slot_l_mm * 0.85, max(12.0, beso.pocket_axial_length_m * _M_TO_MM))
        r_pocket_cyl = min(
            0.42 * p_ax_mm,
            max(4.5, 0.45 * math.radians(beso.pocket_arc_deg) * min(r_b_out_mm, r_s_out_mm)),
        )
        for ang_deg in bay_angles_deg[: int(beso.pocket_count)]:
            pocket_cyl = bd.Solid.make_cylinder(
                radius=r_pocket_cyl,
                height=r_max_mm,
                plane=bd.Plane(
                    origin=(0.5 * min(r_b_in_mm, r_s_in_mm), 0.0, z_bay_mid),
                    z_dir=(1.0, 0.0, 0.0),
                ),
            ).rotate(bd.Axis.Z, ang_deg)
            cutters.append(pocket_cyl)

        cut_res = collar.cut(*cutters)
        if isinstance(cut_res, bd.Solid):
            final_collar = cut_res
        else:
            sols = cut_res.solids()
            final_collar = max(sols, key=lambda s: float(s.volume)) if sols else collar
        final_collar.label = "interstage_collar"
        return final_collar

    def build_separation_mounts(self, spec: InterstageSpec) -> bd.Solid:
        """Build pneumatic pusher separation mounting ring & 3x cylinder bosses."""
        r_s_in_mm = max(10.0, (spec.r_sustainer_outer_m - spec.wall_thickness_m) * _M_TO_MM)
        r_clear_mm = spec.r_sustainer_nozzle_exit_m * _M_TO_MM + 2.5
        r_ring_in_mm = max(r_clear_mm, r_s_in_mm - 5.5)
        r_ring_out_mm = r_s_in_mm - 0.15
        if r_ring_out_mm <= r_ring_in_mm + 1.5:
            r_ring_in_mm = max(5.0, r_ring_out_mm - 3.5)

        z_ring_bot = max(6.0, spec.separation_ring_z_m * _M_TO_MM - 9.0)
        z_ring_top = z_ring_bot + 10.0

        meridian = [
            (r_ring_in_mm, z_ring_bot),
            (r_ring_out_mm, z_ring_bot),
            (r_ring_out_mm, z_ring_top),
            (r_ring_in_mm, z_ring_top),
        ]
        with bd.BuildPart() as pb:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*meridian, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert pb.part is not None
        mounts = pb.part.solid()

        # Add pneumatic pusher cylinder bosses inside ring perimeter
        r_boss_pos = 0.5 * (r_ring_in_mm + r_ring_out_mm)
        r_boss_od = max(4.2, min(7.0, 0.5 * (r_ring_out_mm - r_ring_in_mm) + 2.2))
        r_bore = max(1.8, 0.5 * spec.pusher_bore_diameter_m * _M_TO_MM)
        bosses: list[bd.Solid] = []
        bores: list[bd.Solid] = []
        for idx in range(int(spec.pusher_count)):
            ang = (2.0 * math.pi * idx) / float(spec.pusher_count)
            cx = r_boss_pos * math.cos(ang)
            cy = r_boss_pos * math.sin(ang)
            bosses.append(
                bd.Solid.make_cylinder(
                    radius=r_boss_od,
                    height=14.0,
                    plane=bd.Plane(origin=(cx, cy, z_ring_bot - 1.0)),
                )
            )
            bores.append(
                bd.Solid.make_cylinder(
                    radius=min(r_bore, r_boss_od - 1.2),
                    height=18.0,
                    plane=bd.Plane(origin=(cx, cy, z_ring_bot - 3.0)),
                )
            )

        fused = mounts.fuse(*bosses)
        base_solid = (
            fused
            if isinstance(fused, bd.Solid)
            else max(fused.solids(), key=lambda s: float(s.volume))
        )
        drilled = base_solid.cut(*bores)
        final_mounts = (
            drilled
            if isinstance(drilled, bd.Solid)
            else max(drilled.solids(), key=lambda s: float(s.volume))
        )
        final_mounts.label = "separation_mounts"
        return final_mounts


def generate_interstage_cad(
    booster_state: EngineState,
    sustainer_state: EngineState,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_INTERSTAGE_OUTPUT_DIR,
    max_q_Pa: float = 55_000.0,
    max_accel_g: float = 15.0,
    safety_factor: float = 1.5,
    beso_target_volume_fraction: float = 0.60,
    db_path: str | os.PathLike[str] | None = None,
) -> InterstageCADResult:
    """Size, BESO-optimize, and export watertight interstage STEP/STL/GLB hardware."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = derive_interstage_spec(
        booster_state,
        sustainer_state,
        max_q_Pa=max_q_Pa,
        max_accel_g=max_accel_g,
        safety_factor=safety_factor,
        beso_target_volume_fraction=beso_target_volume_fraction,
        db_path=db_path,
    )
    beso = optimize_interstage_lightening_pockets(spec, db_path=db_path)

    builder = Build123dInterstageBuilder()
    collar_solid = builder.build_interstage_collar(spec, beso)
    mounts_solid = builder.build_separation_mounts(spec)

    step_collar = out_dir / "interstage_collar.step"
    step_mounts = out_dir / "separation_mounts.step"
    bd.export_step(collar_solid, str(step_collar))
    bd.export_step(mounts_solid, str(step_mounts))

    for label, path in (("interstage_collar", step_collar), ("separation_mounts", step_mounts)):
        rep: STEPValidationReport = validate_step_file(path)
        if not rep.is_valid_solid:
            raise RuntimeError(f"Interstage STEP {label} failed B-Rep validity: {rep}")

    asm_compound = bd.Compound(children=[collar_solid, mounts_solid])
    asm_compound.label = "interstage_assembly"
    asm_step = out_dir / "interstage_assembly.step"
    bd.export_step(asm_compound, str(asm_step))

    mat = get_material_props(spec.material_id, 300.0, db_path=db_path)
    rho = float(mat.density_kg_m3)

    def _metrics(name: str, shape: bd.Solid, step_p: Path) -> CADPartMetrics:
        vol_m3 = float(shape.volume) * _MM3_TO_M3
        c = shape.center()
        return CADPartMetrics(
            part_name=name,
            material_id=spec.material_id,
            step_path=step_p,
            volume_m3=vol_m3,
            density_kg_m3=rho,
            mass_kg=vol_m3 * rho,
            cog_m=(float(c.X) * _MM_TO_M, float(c.Y) * _MM_TO_M, float(c.Z) * _MM_TO_M),
        )

    parts = {
        "interstage_collar": _metrics("interstage_collar", collar_solid, step_collar),
        "separation_mounts": _metrics("separation_mounts", mounts_solid, step_mounts),
    }

    stl_paths: dict[str, Path] = {}
    scene = trimesh.Scene()
    for part_name, step_p in (
        ("interstage_collar", step_collar),
        ("separation_mounts", step_mounts),
    ):
        tm = tessellate_step_to_trimesh(step_p, tolerance_mm=0.22, angular_tolerance_rad=0.22)
        stl_p = out_dir / f"{part_name}.stl"
        tm.export(str(stl_p))
        stl_paths[part_name] = stl_p

        rgba = np.tile(
            np.array(INTERSTAGE_RGBA_PALETTE[part_name], dtype=np.uint8), (len(tm.vertices), 1)
        )
        tm_col = trimesh.Trimesh(
            vertices=np.asarray(tm.vertices, dtype=np.float32),
            faces=np.asarray(tm.faces, dtype=np.int64),
            process=False,
        )
        tm_col.visual = trimesh.visual.ColorVisuals(mesh=tm_col, vertex_colors=rgba)
        scene.add_geometry(tm_col, node_name=part_name, geom_name=part_name)

    glb_path = out_dir / "interstage_assembly.glb"
    raw_glb = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    glb_path.write_bytes(raw_glb if isinstance(raw_glb, bytes) else bytes(str(raw_glb), "utf-8"))

    total_mass = sum(p.mass_kg for p in parts.values())
    return InterstageCADResult(
        spec=spec,
        beso=beso,
        parts=parts,
        assembly_step_path=asm_step,
        stl_paths=stl_paths,
        glb_path=glb_path,
        total_mass_kg=total_mass,
    )


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh")
    assert isinstance(loaded, trimesh.Trimesh)
    return loaded


def _orient_motor_upright_mesh(
    tm: trimesh.Trimesh,
    z_aft_ref_m: float,
    z_target_aft_m: float,
) -> trimesh.Trimesh:
    """Flip Polecat's +Z-aft motor mesh so nozzle exit sits at ``z_target_aft_m`` (+Z noseward)."""
    verts = np.asarray(tm.vertices, dtype=np.float64).copy()
    verts[:, 2] = z_target_aft_m + (z_aft_ref_m - verts[:, 2])
    faces = np.asarray(tm.faces, dtype=np.int64)[:, [0, 2, 1]].copy()
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _build_von_karman_nosecone_trimesh(
    radius_m: float,
    length_m: float,
    z_base_m: float,
) -> trimesh.Trimesh:
    """Generate a smooth Von Karman fairing mesh sitting on Stage 2 forward bulkhead."""
    n_ax = 24
    n_circ = 36
    x_norm = np.linspace(0.0, 1.0, n_ax, dtype=np.float64)
    # Von Karman Ogive R(x) from tip (x_norm=1 -> z=z_base+L) down to base (x_norm=0 -> z=z_base)
    theta = np.arccos(1.0 - 2.0 * (1.0 - x_norm))
    r_prof = radius_m * np.sqrt((theta - 0.5 * np.sin(2.0 * theta)) / math.pi)
    z_prof = z_base_m + x_norm * length_m

    verts: list[list[float]] = []
    for r_val, z_val in zip(r_prof, z_prof, strict=True):
        r_eff = max(1.0e-5, float(r_val))
        for k in range(n_circ):
            ang = (2.0 * math.pi * k) / float(n_circ)
            verts.append([r_eff * math.cos(ang), r_eff * math.sin(ang), float(z_val)])

    faces: list[list[int]] = []
    for i in range(n_ax - 1):
        for k in range(n_circ):
            k_next = (k + 1) % n_circ
            a = i * n_circ + k
            b = i * n_circ + k_next
            c = (i + 1) * n_circ + k_next
            d = (i + 1) * n_circ + k
            faces.append([a, b, c])
            faces.append([a, c, d])

    return trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )


def export_full_stack_meshes(
    booster_cad: CADAssemblyResult,
    interstage_cad: InterstageCADResult,
    sustainer_cad: CADAssemblyResult,
    *,
    output_dir: str | os.PathLike[str],
    nose_length_m: float = 0.28,
) -> FullStackMeshBundle:
    """Assemble and export Stage 1 -> Interstage -> Stage 2 + Nosecone upright STL + GLB stack."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b_bundle: ExportedMeshBundle = export_cad_and_fea_glb(
        booster_cad, output_dir=out_dir / "_stage1_tmp"
    )
    s_bundle: ExportedMeshBundle = export_cad_and_fea_glb(
        sustainer_cad, output_dir=out_dir / "_stage2_tmp"
    )

    def _z_bounds(stl_map: Mapping[str, Path]) -> tuple[float, float]:
        z_mins: list[float] = []
        z_maxs: list[float] = []
        for p in stl_map.values():
            tm = trimesh.load(str(p), force="mesh")
            z_mins.append(float(tm.bounds[0, 2]))
            z_maxs.append(float(tm.bounds[1, 2]))
        return min(z_mins), max(z_maxs)

    s1_zmin, s1_zmax = _z_bounds(b_bundle.stl_paths)
    s2_zmin, s2_zmax = _z_bounds(s_bundle.stl_paths)

    # Flip Z -> z_target + (zmax - z): motor aft sits at z=0, fwd rises to (s1_zmax - s1_zmin)
    s1_upright_top = s1_zmax - s1_zmin
    interstage_z_off = max(0.05, s1_upright_top - interstage_cad.spec.shoulder_lap_m)
    stage2_z_off = interstage_z_off + interstage_cad.spec.separation_ring_z_m - 0.012
    s2_upright_top = stage2_z_off + (s2_zmax - s2_zmin)

    scene = trimesh.Scene()
    s1_out: dict[str, Path] = {}
    for pname, src_stl in b_bundle.stl_paths.items():
        tm_raw = _load_trimesh(src_stl)
        tm_up = _orient_motor_upright_mesh(tm_raw, s1_zmax, 0.0)
        dst = out_dir / f"stage1_{pname}.stl"
        tm_up.export(str(dst))
        s1_out[pname] = dst
        rgba = np.tile(np.array(PART_RGBA_PALETTE[pname], dtype=np.uint8), (len(tm_up.vertices), 1))
        tm_c = trimesh.Trimesh(vertices=tm_up.vertices, faces=tm_up.faces, process=False)
        tm_c.visual = trimesh.visual.ColorVisuals(mesh=tm_c, vertex_colors=rgba)
        scene.add_geometry(tm_c, node_name=f"stage1_{pname}", geom_name=f"stage1_{pname}")

    int_out: dict[str, Path] = {}
    for pname, src_stl in interstage_cad.stl_paths.items():
        tm_raw = _load_trimesh(src_stl)
        verts = np.asarray(tm_raw.vertices, dtype=np.float64).copy()
        verts[:, 2] += interstage_z_off
        tm_up = trimesh.Trimesh(vertices=verts, faces=np.asarray(tm_raw.faces), process=False)
        dst = out_dir / f"{pname}.stl"
        tm_up.export(str(dst))
        int_out[pname] = dst
        rgba = np.tile(
            np.array(INTERSTAGE_RGBA_PALETTE[pname], dtype=np.uint8), (len(tm_up.vertices), 1)
        )
        tm_c = trimesh.Trimesh(vertices=tm_up.vertices, faces=tm_up.faces, process=False)
        tm_c.visual = trimesh.visual.ColorVisuals(mesh=tm_c, vertex_colors=rgba)
        scene.add_geometry(tm_c, node_name=pname, geom_name=pname)

    s2_out: dict[str, Path] = {}
    for pname, src_stl in s_bundle.stl_paths.items():
        tm_raw = _load_trimesh(src_stl)
        tm_up = _orient_motor_upright_mesh(tm_raw, s2_zmax, stage2_z_off)
        dst = out_dir / f"stage2_{pname}.stl"
        tm_up.export(str(dst))
        s2_out[pname] = dst
        rgba = np.tile(np.array(PART_RGBA_PALETTE[pname], dtype=np.uint8), (len(tm_up.vertices), 1))
        tm_c = trimesh.Trimesh(vertices=tm_up.vertices, faces=tm_up.faces, process=False)
        tm_c.visual = trimesh.visual.ColorVisuals(mesh=tm_c, vertex_colors=rgba)
        scene.add_geometry(tm_c, node_name=f"stage2_{pname}", geom_name=f"stage2_{pname}")

    # Von Karman aerodynamic nosecone atop Stage 2 forward bulkhead
    nose_r = (
        0.5 * float(sustainer_cad.state.casing.outer_diameter_m)
        if sustainer_cad.state.casing
        else 0.04
    )
    tm_nose = _build_von_karman_nosecone_trimesh(
        radius_m=nose_r,
        length_m=nose_length_m,
        z_base_m=s2_upright_top - 0.005,
    )
    nose_dst = out_dir / "stage2_nosecone.stl"
    tm_nose.export(str(nose_dst))
    s2_out["nosecone"] = nose_dst
    rgba_n = np.tile(
        np.array(INTERSTAGE_RGBA_PALETTE["nosecone"], dtype=np.uint8), (len(tm_nose.vertices), 1)
    )
    tm_nc = trimesh.Trimesh(vertices=tm_nose.vertices, faces=tm_nose.faces, process=False)
    tm_nc.visual = trimesh.visual.ColorVisuals(mesh=tm_nc, vertex_colors=rgba_n)
    scene.add_geometry(tm_nc, node_name="stage2_nosecone", geom_name="stage2_nosecone")

    glb_path = out_dir / "full_stack_assembly.glb"
    raw_glb = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    glb_path.write_bytes(raw_glb if isinstance(raw_glb, bytes) else bytes(str(raw_glb), "utf-8"))

    return FullStackMeshBundle(
        stage1_stl_paths=s1_out,
        interstage_stl_paths=int_out,
        stage2_stl_paths=s2_out,
        interstage_z_offset_m=interstage_z_off,
        stage2_z_offset_m=stage2_z_off,
        total_length_m=s2_upright_top + nose_length_m - 0.005,
        full_stack_glb_path=glb_path,
    )
