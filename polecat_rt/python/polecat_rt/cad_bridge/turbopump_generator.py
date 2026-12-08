"""Headless 3D B-Rep CAD & GLB generator for centrifugal turbopump impeller and spiral volute.

Generates watertight OpenCascade (``build123d``) solids and multi-node GLB meshes:
1. ``impeller.step`` — Backward-curved logarithmic-spiral centrifugal impeller
   with ``Z`` blades, streamlined suction eye, and shaft mounting hub.
2. ``volute.step`` — 340 deg growing-area spiral volute scroll casing with
   cutwater tongue, impeller clearance cavity, suction cover plate, and tangential
   discharge diffuser nozzle.
3. ``turbopump_assembly.step`` & ``turbopump.glb`` — Combined assembly with nodes
   ``impeller`` and ``volute`` carrying embedded ``von_mises_pa`` and ``temp_k``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import build123d as bd
import numpy as np
import numpy.typing as npt
import trimesh

from polecat_rt.cad_bridge.generator import validate_step_file
from polecat_rt.cad_bridge.mesh_exporter import tessellate_step_to_trimesh
from polecat_rt.config import ImpellerStageSummary, TurbopumpResult

__all__ = [
    "DEFAULT_TURBOPUMP_CAD_DIR",
    "Build123dTurbopumpBuilder",
    "TurbopumpCADResult",
    "generate_turbopump_cad",
]

FloatArray = npt.NDArray[np.float64]

DEFAULT_TURBOPUMP_CAD_DIR: Final[Path] = Path("outputs/turbopump_cad")
_M_TO_MM: Final[float] = 1.0e3
_MM3_TO_M3: Final[float] = 1.0e-9


@dataclass(frozen=True, slots=True)
class TurbopumpCADResult:
    """Exported STEP solids and GLB mesh bundle for a centrifugal turbopump stage."""

    stage_name: str
    impeller_step_path: Path
    volute_step_path: Path
    assembly_step_path: Path
    turbopump_glb_path: Path
    impeller_mass_kg: float
    volute_mass_kg: float


class Build123dTurbopumpBuilder:
    """Parametric OpenCascade builder for centrifugal impeller and spiral volute casings."""

    @staticmethod
    def build_centrifugal_impeller(stage: ImpellerStageSummary) -> bd.Solid:
        """Build a backward-curved centrifugal impeller solid with hub & ``Z`` blades."""
        r2_mm = 0.5 * stage.tip_diameter_m * _M_TO_MM
        r1_mm = 0.5 * stage.inlet_eye_diameter_m * _M_TO_MM
        b2_mm = max(2.2, stage.exit_blade_width_m * _M_TO_MM)
        r_shaft_mm = max(3.5, 0.42 * r1_mm)
        z_blades = int(stage.blade_count)

        # Backplate hub & central nose cone (from z = 0 to z_top)
        t_hub = 3.0
        z_tip = t_hub + b2_mm
        z_eye = t_hub + 1.35 * b2_mm
        pts_hub = [
            (r_shaft_mm, 0.0),
            (r2_mm, 0.0),
            (r2_mm, t_hub),
            (r1_mm * 1.02, t_hub + 0.35 * b2_mm),
            (r_shaft_mm * 1.18, z_eye + 2.5),
            (r_shaft_mm, z_eye + 2.5),
        ]
        with bd.BuildPart() as hub_bp:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*pts_hub, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert hub_bp.part is not None
        hub_solid = hub_bp.part.solid()

        # Construct one backward-curved blade via radial station loft
        r_start = max(r_shaft_mm + 1.5, 0.88 * r1_mm)
        r_stations = np.linspace(r_start, r2_mm, 6, dtype=np.float64)
        beta_rad = math.radians(max(12.0, min(55.0, stage.blade_exit_angle_deg)))
        cot_beta = 1.0 / math.tan(beta_rad)
        t_blade_mm = max(1.4, 0.045 * r2_mm)

        wires: list[bd.Wire] = []
        for rk in r_stations:
            frac = float((rk - r_start) / max(1.0e-3, r2_mm - r_start))
            theta_c = -0.36 * cot_beta * math.log(max(1.0, float(rk) / r_start))
            d_theta = (0.5 * t_blade_mm) / max(3.0, float(rk))
            z_lo = t_hub - 0.35  # overlap slightly inside hub backplate for clean union
            z_hi = z_eye * (1.0 - frac) + z_tip * frac

            p1 = bd.Vector(
                float(rk) * math.cos(theta_c - d_theta),
                float(rk) * math.sin(theta_c - d_theta),
                z_lo,
            )
            p2 = bd.Vector(
                float(rk) * math.cos(theta_c + d_theta),
                float(rk) * math.sin(theta_c + d_theta),
                z_lo,
            )
            p3 = bd.Vector(
                float(rk) * math.cos(theta_c + d_theta),
                float(rk) * math.sin(theta_c + d_theta),
                z_hi,
            )
            p4 = bd.Vector(
                float(rk) * math.cos(theta_c - d_theta),
                float(rk) * math.sin(theta_c - d_theta),
                z_hi,
            )
            wires.append(bd.Wire.make_polygon([p1, p2, p3, p4, p1]))

        blade0 = bd.Solid.make_loft(wires, ruled=True)
        blades = [blade0.rotate(bd.Axis.Z, (360.0 * i) / z_blades) for i in range(z_blades)]
        fused = hub_solid.fuse(*blades)
        if isinstance(fused, bd.Solid):
            imp = fused
        else:
            sols = fused.solids()
            imp = max(sols, key=lambda s: float(s.volume)) if sols else hub_solid
        imp.label = "impeller"
        return imp

    @staticmethod
    def build_spiral_volute(stage: ImpellerStageSummary) -> bd.Solid:
        """Build a 340 deg growing-area spiral volute casing with discharge diffuser."""
        r2_mm = 0.5 * stage.tip_diameter_m * _M_TO_MM
        b2_mm = max(2.2, stage.exit_blade_width_m * _M_TO_MM)
        r_cav_mm = r2_mm + 1.8
        wall_mm = 3.2
        z_mid = 3.0 + 0.55 * b2_mm

        r_s_min = max(3.2, 0.38 * b2_mm + 1.8)
        r_s_max = max(r_s_min + 2.5, 0.24 * r2_mm + 2.5)

        def _scroll_loft(wall_extra_mm: float) -> bd.Solid:
            thetas = np.linspace(math.radians(18.0), math.radians(354.0), 11, dtype=np.float64)
            wires: list[bd.Wire] = []
            for th in thetas:
                frac = float((th - thetas[0]) / max(1.0e-4, thetas[-1] - thetas[0]))
                rs = (r_s_min + (r_s_max - r_s_min) * math.sqrt(frac)) + wall_extra_mm
                rc = r_cav_mm + 0.85 * (r_s_min + (r_s_max - r_s_min) * math.sqrt(frac))
                ct, st = math.cos(float(th)), math.sin(float(th))
                cx, cy = rc * ct, rc * st
                ring_pts: list[bd.Vector] = []
                for k in range(12):
                    phi = (2.0 * math.pi * k) / 12.0
                    rad_off = rs * math.cos(phi)
                    z_off = rs * math.sin(phi)
                    ring_pts.append(bd.Vector(cx + rad_off * ct, cy + rad_off * st, z_mid + z_off))
                ring_pts.append(ring_pts[0])
                wires.append(bd.Wire.make_polygon(ring_pts))
            return bd.Solid.make_loft(wires, ruled=True)

        scroll_outer = _scroll_loft(wall_mm)
        scroll_inner = _scroll_loft(0.0)

        # Structural rotor cavity disc housing the impeller inside the volute tongue
        h_housing = max(b2_mm + 8.5, 2.0 * (r_s_min + wall_mm))
        disc_outer = bd.Solid.make_cylinder(
            radius=r_cav_mm + r_s_min + wall_mm,
            height=h_housing,
            plane=bd.Plane(origin=(0.0, 0.0, z_mid - 0.5 * h_housing)),
        )
        cav_inner = bd.Solid.make_cylinder(
            radius=r_cav_mm,
            height=b2_mm + 2.8,
            plane=bd.Plane(origin=(0.0, 0.0, 2.6)),
        )
        eye_bore = bd.Solid.make_cylinder(
            radius=0.5 * stage.inlet_eye_diameter_m * _M_TO_MM + 0.8,
            height=h_housing + 4.0,
            plane=bd.Plane(origin=(0.0, 0.0, z_mid - 0.5 * h_housing - 2.0)),
        )

        # Tangential conical discharge diffuser exiting along +Y at theta = 354 deg
        rc_exit = r_cav_mm + 0.85 * r_s_max
        th_e = math.radians(354.0)
        ex_x = rc_exit * math.cos(th_e)
        ex_y = rc_exit * math.sin(th_e)
        len_diff = max(24.0, 2.4 * r_s_max)
        diff_outer = bd.Solid.make_cone(
            base_radius=r_s_max + wall_mm,
            top_radius=1.22 * r_s_max + wall_mm,
            height=len_diff,
            plane=bd.Plane(origin=(ex_x, ex_y, z_mid), z_dir=(0.0, 1.0, 0.0)),
        )
        diff_inner = bd.Solid.make_cone(
            base_radius=r_s_max,
            top_radius=1.22 * r_s_max,
            height=len_diff + 2.0,
            plane=bd.Plane(origin=(ex_x, ex_y - 1.0, z_mid), z_dir=(0.0, 1.0, 0.0)),
        )

        shell_union = disc_outer.fuse(scroll_outer, diff_outer)
        hollowed = shell_union.cut(scroll_inner, cav_inner, eye_bore, diff_inner)
        if isinstance(hollowed, bd.Solid):
            vol = hollowed
        else:
            sols = hollowed.solids()
            vol = max(sols, key=lambda s: float(s.volume)) if sols else hollowed.solid()
        vol.label = "volute"
        return vol


def generate_turbopump_cad(
    turbopump: TurbopumpResult,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_TURBOPUMP_CAD_DIR,
    stage: str = "oxidizer",
) -> TurbopumpCADResult:
    """Export parametric impeller & spiral volute STEP and multi-node GLB assets."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imp_stage = turbopump.oxidizer_impeller if stage == "oxidizer" else turbopump.fuel_impeller

    builder = Build123dTurbopumpBuilder()
    imp_solid = builder.build_centrifugal_impeller(imp_stage)
    vol_solid = builder.build_spiral_volute(imp_stage)

    imp_step = out_dir / "impeller.step"
    vol_step = out_dir / "volute.step"
    asm_step = out_dir / "turbopump_assembly.step"
    bd.export_step(imp_solid, str(imp_step))
    bd.export_step(vol_solid, str(vol_step))
    asm_comp = bd.Compound(children=[imp_solid, vol_solid])
    asm_comp.label = "turbopump_assembly"
    bd.export_step(asm_comp, str(asm_step))

    for p in (imp_step, vol_step):
        rep = validate_step_file(p)
        if not rep.is_valid_solid:
            raise RuntimeError(f"Turbopump CAD {p.name} failed B-Rep validity check: {rep}")

    # Tessellate to multi-node turbopump.glb (`impeller`, `volute`)
    scene = trimesh.Scene()
    palette = {
        "impeller": (245, 158, 11, 255),  # anodized gold-bronze titanium/Inconel rotor
        "volute": (148, 163, 184, 215),  # machined stainless/Inconel scroll housing
    }
    for name, spath, vm_nom, temp_nom in (
        ("impeller", imp_step, 1.45e8, 305.0 if stage == "fuel" else 135.0),
        ("volute", vol_step, 9.2e7, 320.0 if stage == "fuel" else 155.0),
    ):
        tm = tessellate_step_to_trimesh(spath, tolerance_mm=0.22, angular_tolerance_rad=0.22)
        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int64)
        mesh_obj = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        rgba = np.tile(np.array(palette[name], dtype=np.uint8), (len(verts), 1))
        mesh_obj.visual = trimesh.visual.ColorVisuals(mesh=mesh_obj, vertex_colors=rgba)
        r_v = np.hypot(verts[:, 0], verts[:, 1])
        r_norm = r_v / max(1.0e-3, float(np.max(r_v)))
        mesh_obj.vertex_attributes["von_mises_pa"] = (vm_nom * (0.75 + 0.45 * r_norm)).astype(
            np.float32
        )
        mesh_obj.vertex_attributes["temp_k"] = np.full(len(verts), temp_nom, dtype=np.float32)
        scene.add_geometry(mesh_obj, node_name=name, geom_name=name)

    glb_path = out_dir / "turbopump.glb"
    glb_raw = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    glb_path.write_bytes(glb_raw if isinstance(glb_raw, bytes) else bytes(str(glb_raw), "utf-8"))

    imp_mass = float(imp_solid.volume) * _MM3_TO_M3 * 8440.0
    vol_mass = float(vol_solid.volume) * _MM3_TO_M3 * 8000.0
    return TurbopumpCADResult(
        stage_name=stage,
        impeller_step_path=imp_step,
        volute_step_path=vol_step,
        assembly_step_path=asm_step,
        turbopump_glb_path=glb_path,
        impeller_mass_kg=imp_mass,
        volute_mass_kg=vol_mass,
    )
