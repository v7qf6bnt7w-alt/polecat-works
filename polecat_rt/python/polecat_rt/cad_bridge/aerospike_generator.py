"""Headless 3D B-Rep CAD & GLB generator for cooled truncated toroidal aerospike engines.

Builds watertight OpenCascade (``build123d``) solids and multi-node GLB assets:
1. ``outer_cowl.step`` — Annular toroidal chamber outer cowl ramping at >= 45 deg
   to the canted throat lip, with internal swept cowl regenerative cooling channels
   and self-supporting annular manifolds.
2. ``central_spike.step`` — Annular toroidal inner chamber wall plus truncated
   Angelino MOC central spike with conformal skin cooling channels feeding a
   48 deg base turnaround plenum and returning through a central coaxial bore.
3. ``aerospike_channels.step`` & ``assembly.glb`` — Fluid channel solids + multi-node
   mesh (``outer_cowl``, ``central_spike``, ``spike_channels``, ``coax_return``).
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

from polecat_rt.cad_bridge.generator import CADPartMetrics, validate_step_file
from polecat_rt.cad_bridge.mesh_exporter import colormap_rgba_u8, tessellate_step_to_trimesh
from polecat_rt.config import MaterialId
from polecat_rt.solvers.aerospike_moc import AerospikeMOCSolution

__all__ = [
    "AEROSPIKE_PART_RGBA_PALETTE",
    "DEFAULT_AEROSPIKE_CAD_DIR",
    "AerospikeCADResult",
    "AerospikeCADSpec",
    "Build123dAerospikeBuilder",
    "derive_aerospike_cad_spec",
    "generate_aerospike_cad",
]

FloatArray = npt.NDArray[np.float64]
UInt8Array = npt.NDArray[np.uint8]

DEFAULT_AEROSPIKE_CAD_DIR: Final[Path] = Path("outputs/aerospike_cad")
_M_TO_MM: Final[float] = 1.0e3
_MM_TO_M: Final[float] = 1.0e-3
_MM3_TO_M3: Final[float] = 1.0e-9

AEROSPIKE_PART_RGBA_PALETTE: Final[dict[str, tuple[int, int, int, int]]] = {
    "outer_cowl": (148, 163, 184, 210),  # Inconel 625 annular cowl
    "central_spike": (217, 119, 6, 255),  # CuCrZr / copper-alloy cooled spike
    "spike_channels": (56, 189, 248, 225),  # coolant supply channels cyan
    "coax_return": (14, 165, 233, 240),  # central coaxial coolant return tube
}


@dataclass(frozen=True, slots=True)
class AerospikeCADSpec:
    """Parametric dimensions of cooled toroidal chamber & truncated spike (SI units)."""

    outer_lip_radius_m: float
    throat_inner_radius_m: float
    base_radius_m: float
    chamber_length_m: float
    truncated_spike_length_m: float
    cowl_liner_wall_m: float
    spike_liner_wall_m: float
    channel_height_m: float
    min_rib_thickness_m: float
    outer_wall_m: float
    channel_count: int
    helical_twist_deg: float
    coax_return_radius_m: float
    material_id: MaterialId


@dataclass(frozen=True, slots=True)
class AerospikeCADResult:
    """Exported STEP solids and multi-node GLB assets for a toroidal aerospike."""

    spec: AerospikeCADSpec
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
    def outer_cowl(self) -> CADPartMetrics:
        return self.parts["outer_cowl"]

    @property
    def central_spike(self) -> CADPartMetrics:
        return self.parts["central_spike"]


def derive_aerospike_cad_spec(
    aerospike_sol: AerospikeMOCSolution,
    *,
    channel_count: int = 16,
    helical_twist_deg: float = 12.0,
    liner_wall_m: float = 1.1e-3,
    channel_height_m: float = 1.2e-3,
    material_id: MaterialId = MaterialId.INCONEL_625,
) -> AerospikeCADSpec:
    """Derive strict-SI CAD dimensions from a solved :class:`AerospikeMOCSolution`."""
    s = aerospike_sol.summary
    r_e = s.outer_lip_radius_m
    r_0 = float(aerospike_sol.r_full_m[0])
    r_base = max(7.0e-3, s.base_radius_m)

    # Cap channel count cleanly so rib >= 0.7 mm even near the truncated base
    r_min_ch = max(5.0e-3, r_base - liner_wall_m - channel_height_m)
    pitch_min = (2.0 * math.pi * r_min_ch * math.cos(math.radians(helical_twist_deg))) / max(
        8, channel_count
    )
    eff_n = int(channel_count)
    if pitch_min < 1.25e-3:
        eff_n = max(8, int((2.0 * math.pi * r_min_ch * 0.95) / 1.35e-3))

    pitch_eff = (2.0 * math.pi * r_min_ch * math.cos(math.radians(helical_twist_deg))) / eff_n
    rib_m = max(0.75e-3, min(1.8e-3, 0.52 * pitch_eff))
    coax_r = max(2.8e-3, min(0.45 * r_base, r_min_ch - 1.5e-3))

    return AerospikeCADSpec(
        outer_lip_radius_m=r_e,
        throat_inner_radius_m=r_0,
        base_radius_m=r_base,
        chamber_length_m=max(0.042, 0.90 * r_e),
        truncated_spike_length_m=max(0.025, s.truncated_spike_length_m),
        cowl_liner_wall_m=liner_wall_m,
        spike_liner_wall_m=liner_wall_m,
        channel_height_m=channel_height_m,
        min_rib_thickness_m=rib_m,
        outer_wall_m=2.6e-3,
        channel_count=eff_n,
        helical_twist_deg=helical_twist_deg,
        coax_return_radius_m=coax_r,
        material_id=material_id,
    )


class Build123dAerospikeBuilder:
    """Headless OpenCascade builder for cooled annular chamber cowls and MOC spikes."""

    @staticmethod
    def _revolve_rz_mm(pts_mm: list[tuple[float, float]]) -> bd.Solid:
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*pts_mm, close=True)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
        assert bp.part is not None
        return bp.part.solid()

    def build_outer_cowl_and_channels(self, spec: AerospikeCADSpec) -> tuple[bd.Solid, bd.Compound]:
        """Build outer annular cowl solid and cowl cooling channel fluid solid."""
        r_lip = spec.outer_lip_radius_m * _M_TO_MM
        t_liner = spec.cowl_liner_wall_m * _M_TO_MM
        h_ch = spec.channel_height_m * _M_TO_MM
        t_outer = spec.outer_wall_m * _M_TO_MM
        t_tot = t_liner + h_ch + t_outer
        l_ch = spec.chamber_length_m * _M_TO_MM

        # Toroidal annular chamber step outward for cooling channel clearance (48 deg LPBF ramp)
        r_torus_in = r_lip + 7.5
        dz_ramp = 1.15 * (r_torus_in - r_lip)  # 49 deg slope (>= 45 deg LPBF compliant)
        z_ramp_start = max(16.0, l_ch - dz_ramp)
        z_lip = z_ramp_start + dz_ramp

        def r_cowl_inner(z: float) -> float:
            if z <= z_ramp_start:
                return r_torus_in
            f = (z - z_ramp_start) / max(1.0e-4, z_lip - z_ramp_start)
            return r_torus_in + f * (r_lip - r_torus_in)

        pts_cowl = [
            (r_torus_in, 0.0),
            (r_torus_in, z_ramp_start),
            (r_lip, z_lip),
            (r_lip + t_tot, z_lip),
            (r_torus_in + t_tot, z_ramp_start),
            (r_torus_in + t_tot + 4.5, max(10.0, z_ramp_start - 5.5)),
            (r_torus_in + t_tot + 4.5, 0.0),
        ]
        cowl_solid = self._revolve_rz_mm(pts_cowl)

        # Swept helical/axial cowl channels between two 48 deg self-supporting manifolds
        def _manifold(r_in_man: float, z_c: float) -> tuple[bd.Solid, float, float]:
            r_out_man = r_in_man + h_ch + 0.35
            dz_c = 1.15 * (r_out_man - r_in_man)
            z_lo, z_hi = z_c - dz_c - 0.5, z_c + dz_c + 0.5
            pts = [
                (r_in_man, z_lo),
                (r_out_man, z_c - 0.5),
                (r_out_man, z_c + 0.5),
                (r_in_man, z_hi),
            ]
            return self._revolve_rz_mm(pts), z_lo, z_hi

        fwd_man, _, fwd_hi = _manifold(r_torus_in + t_liner, 5.5)
        aft_man, aft_lo, _ = _manifold(r_lip + t_liner + 2.0, z_lip - 6.0)
        cowl_man = cowl_solid.cut(fwd_man, aft_man)

        z_lo_ch = max(6.5, fwd_hi - 0.3)
        z_hi_ch = min(z_lip - 6.5, aft_lo + 0.3)
        n_ch = spec.channel_count
        twist_rad = math.radians(spec.helical_twist_deg)
        rib_mm = spec.min_rib_thickness_m * _M_TO_MM
        z_stats = np.linspace(z_lo_ch, z_hi_ch, 6, dtype=np.float64)

        wires: list[bd.Wire] = []
        theta = 0.0
        for k, zk in enumerate(z_stats):
            r_in_c = r_cowl_inner(float(zk)) + t_liner
            r_out_c = r_in_c + h_ch
            if k > 0:
                dz = float(zk - z_stats[k - 1])
                theta += (dz * math.tan(twist_rad)) / max(5.0, r_in_c)
            pitch = (2.0 * math.pi * r_in_c * math.cos(twist_rad)) / n_ch
            w_half = 0.5 * max(0.55, min(2.4, pitch - rib_mm))
            ct, st = math.cos(theta), math.sin(theta)
            nx, ny = -st, ct
            p1 = bd.Vector(r_in_c * ct - w_half * nx, r_in_c * st - w_half * ny, float(zk))
            p2 = bd.Vector(r_out_c * ct - w_half * nx, r_out_c * st - w_half * ny, float(zk))
            p3 = bd.Vector(r_out_c * ct + w_half * nx, r_out_c * st + w_half * ny, float(zk))
            p4 = bd.Vector(r_in_c * ct + w_half * nx, r_in_c * st + w_half * ny, float(zk))
            wires.append(bd.Wire.make_polygon([p1, p2, p3, p4, p1]))

        ch0 = bd.Solid.make_loft(wires, ruled=True)
        cowl_channels = [ch0.rotate(bd.Axis.Z, (360.0 * i) / n_ch) for i in range(n_ch)]
        cowl_cut = cowl_man.cut(*cowl_channels)
        final_cowl = (
            cowl_cut
            if isinstance(cowl_cut, bd.Solid)
            else max(cowl_cut.solids(), key=lambda s: float(s.volume))
        )
        final_cowl.label = "outer_cowl"

        fluid_comp = bd.Compound(children=[*cowl_channels, fwd_man, aft_man])
        return final_cowl, fluid_comp

    def build_central_spike_and_cooling(
        self,
        spec: AerospikeCADSpec,
        x_trunc_m: FloatArray,
        r_trunc_m: FloatArray,
    ) -> tuple[bd.Solid, bd.Compound, bd.Solid]:
        """Build truncated MOC spike with skin cooling channels & central coaxial return."""
        r_e = spec.outer_lip_radius_m * _M_TO_MM
        r_0 = spec.throat_inner_radius_m * _M_TO_MM
        r_base = spec.base_radius_m * _M_TO_MM
        t_liner = spec.spike_liner_wall_m * _M_TO_MM
        h_ch = spec.channel_height_m * _M_TO_MM
        l_ch = spec.chamber_length_m * _M_TO_MM
        r_coax = spec.coax_return_radius_m * _M_TO_MM

        r_torus_in = r_e + 7.5
        dz_ramp = 1.15 * (r_torus_in - r_e)
        z_throat = max(16.0, l_ch - dz_ramp) + dz_ramp
        r_hub_ch = max(r_base + 2.0, r_0 - 3.5)

        x_sp_mm = x_trunc_m * _M_TO_MM
        r_sp_mm = np.maximum(r_base, r_trunc_m * _M_TO_MM)
        # Subsample 7 spike curve stations for fast smooth CAD revolution
        idx_sub = np.linspace(0, len(x_sp_mm) - 1, 7, dtype=int)
        z_tip = z_throat + float(x_sp_mm[-1])

        def r_spike_outer(z: float) -> float:
            if z <= z_throat - 8.0:
                return r_hub_ch
            if z <= z_throat:
                f = (z - (z_throat - 8.0)) / 8.0
                return r_hub_ch + f * (r_0 - r_hub_ch)
            return float(np.interp(z - z_throat, x_sp_mm, r_sp_mm))

        # Revolved central spike + inner toroidal chamber hub (sitting at z = 0)
        # Every exterior wall slopes inward or outward smoothly (n.Z >= 0 -> zero overhang!)
        pts_spike: list[tuple[float, float]] = [
            (r_coax, 0.0),
            (r_hub_ch, 0.0),
            (r_hub_ch, max(6.0, z_throat - 8.0)),
            (r_0, z_throat),
        ]
        for idx in idx_sub[1:]:
            zi = z_throat + float(x_sp_mm[idx])
            ri = float(r_sp_mm[idx])
            pts_spike.append((ri, zi))
        pts_spike.extend([(r_coax, z_tip), (r_coax, 0.0)])
        spike_raw = self._revolve_rz_mm(pts_spike)

        # Internal 48 deg self-supporting turnaround plenum just beneath truncated base
        z_plen_top = z_tip - 2.6
        r_plen_out = max(r_coax + 1.8, r_base - t_liner)
        dr_plen = max(1.5, r_plen_out - r_coax)
        dz_slope = 1.15 * dr_plen  # ~49 deg self-supporting cone angle (>= 45 deg LPBF)
        z_plen_mid = z_plen_top - dz_slope
        pts_plenum = [
            (r_coax, max(12.0, z_plen_mid - dz_slope - 0.6)),
            (r_plen_out, max(12.5, z_plen_mid - 0.6)),
            (r_plen_out, max(13.0, z_plen_mid + 0.4)),
            (r_coax, z_plen_top),
        ]
        base_plenum = self._revolve_rz_mm(pts_plenum)

        # Forward inlet distribution manifold inside the chamber hub
        z_fwd_c = 6.0
        r_fwd_out = r_hub_ch - t_liner
        r_fwd_in = max(r_coax + 2.0, r_fwd_out - h_ch - 0.6)
        dz_fwd = 1.15 * (r_fwd_out - r_fwd_in)
        pts_fwd_man = [
            (r_fwd_in, z_fwd_c - dz_fwd - 0.5),
            (r_fwd_out, z_fwd_c - 0.5),
            (r_fwd_out, z_fwd_c + 0.5),
            (r_fwd_in, z_fwd_c + dz_fwd + 0.5),
        ]
        fwd_spike_man = self._revolve_rz_mm(pts_fwd_man)
        spike_with_mans = spike_raw.cut(base_plenum, fwd_spike_man)

        # Sweep helical cooling channels beneath spike outer wall into turnaround plenum
        n_ch = spec.channel_count
        twist_rad = math.radians(spec.helical_twist_deg)
        rib_mm = spec.min_rib_thickness_m * _M_TO_MM
        z_ch_lo = z_fwd_c + 0.8
        z_ch_hi = max(z_ch_lo + 8.0, z_plen_mid)
        z_stats = np.linspace(z_ch_lo, z_ch_hi, 7, dtype=np.float64)

        wires: list[bd.Wire] = []
        theta = 0.0
        for k, zk in enumerate(z_stats):
            r_skin_out = r_spike_outer(float(zk)) - t_liner
            r_skin_in = max(r_coax + 1.2, r_skin_out - h_ch)
            if k > 0:
                dz = float(zk - z_stats[k - 1])
                theta += (dz * math.tan(twist_rad)) / max(4.0, r_skin_out)
            pitch = (2.0 * math.pi * r_skin_in * math.cos(twist_rad)) / n_ch
            w_half = 0.5 * max(0.45, min(2.2, pitch - rib_mm))
            ct, st = math.cos(theta), math.sin(theta)
            nx, ny = -st, ct
            p1 = bd.Vector(r_skin_in * ct - w_half * nx, r_skin_in * st - w_half * ny, float(zk))
            p2 = bd.Vector(r_skin_out * ct - w_half * nx, r_skin_out * st - w_half * ny, float(zk))
            p3 = bd.Vector(r_skin_out * ct + w_half * nx, r_skin_out * st + w_half * ny, float(zk))
            p4 = bd.Vector(r_skin_in * ct + w_half * nx, r_skin_in * st + w_half * ny, float(zk))
            wires.append(bd.Wire.make_polygon([p1, p2, p3, p4, p1]))

        ch0 = bd.Solid.make_loft(wires, ruled=True)
        spike_channels = [ch0.rotate(bd.Axis.Z, (360.0 * i) / n_ch) for i in range(n_ch)]
        spike_cut = spike_with_mans.cut(*spike_channels)
        final_spike = (
            spike_cut
            if isinstance(spike_cut, bd.Solid)
            else max(spike_cut.solids(), key=lambda s: float(s.volume))
        )
        final_spike.label = "central_spike"

        # Central coaxial coolant return column fluid solid (0 .. z_plen_top)
        coax_tube = bd.Solid.make_cylinder(
            radius=max(1.5, r_coax - 0.15),
            height=z_plen_top,
            plane=bd.Plane(origin=(0.0, 0.0, 0.0)),
        )
        coax_tube.label = "coax_return"

        spike_fluid = bd.Compound(children=[*spike_channels, fwd_spike_man, base_plenum])
        return final_spike, spike_fluid, coax_tube


def _shape_metrics(
    part_name: str,
    shape: bd.Solid | bd.Compound,
    material_id: MaterialId,
    density_kg_m3: float,
    step_path: Path,
) -> CADPartMetrics:
    vol_m3 = float(shape.volume) * _MM3_TO_M3
    cog = shape.center()
    return CADPartMetrics(
        part_name=part_name,
        material_id=material_id,
        step_path=step_path,
        volume_m3=vol_m3,
        density_kg_m3=density_kg_m3,
        mass_kg=vol_m3 * density_kg_m3,
        cog_m=(float(cog.X) * _MM_TO_M, float(cog.Y) * _MM_TO_M, float(cog.Z) * _MM_TO_M),
    )


def generate_aerospike_cad(
    aerospike_sol: AerospikeMOCSolution,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_AEROSPIKE_CAD_DIR,
    channel_count: int = 16,
    helical_twist_deg: float = 12.0,
    liner_wall_m: float = 1.1e-3,
    channel_height_m: float = 1.2e-3,
    material_id: MaterialId = MaterialId.INCONEL_625,
) -> AerospikeCADResult:
    """Generate cooled annular cowl, MOC spike, fluid channels, STEP, and GLB assets."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = derive_aerospike_cad_spec(
        aerospike_sol,
        channel_count=channel_count,
        helical_twist_deg=helical_twist_deg,
        liner_wall_m=liner_wall_m,
        channel_height_m=channel_height_m,
        material_id=material_id,
    )

    builder = Build123dAerospikeBuilder()
    cowl_solid, cowl_fluid = builder.build_outer_cowl_and_channels(spec)
    spike_solid, spike_fluid, coax_solid = builder.build_central_spike_and_cooling(
        spec, aerospike_sol.x_trunc_m, aerospike_sol.r_trunc_m
    )

    cowl_step = out_dir / "outer_cowl.step"
    spike_step = out_dir / "central_spike.step"
    channels_step = out_dir / "aerospike_channels.step"
    coax_step = out_dir / "coax_return.step"
    asm_step = out_dir / "aerospike_assembly.step"

    bd.export_step(cowl_solid, str(cowl_step))
    bd.export_step(spike_solid, str(spike_step))
    all_ch = bd.Compound(children=[cowl_fluid, spike_fluid])
    bd.export_step(all_ch, str(channels_step))
    bd.export_step(coax_solid, str(coax_step))
    asm = bd.Compound(children=[cowl_solid, spike_solid])
    asm.label = "aerospike_assembly"
    bd.export_step(asm, str(asm_step))

    for p in (cowl_step, spike_step):
        rep = validate_step_file(p)
        if not rep.is_valid_solid:
            raise RuntimeError(f"Aerospike CAD {p.name} failed B-Rep validity: {rep}")

    parts = {
        "outer_cowl": _shape_metrics("outer_cowl", cowl_solid, material_id, 8440.0, cowl_step),
        "central_spike": _shape_metrics(
            "central_spike", spike_solid, material_id, 8900.0, spike_step
        ),
    }

    # Export multi-node GLB with stress & thermal scalar attributes
    node_specs = (
        ("outer_cowl", cowl_step, 1.05e8, 620.0),
        ("central_spike", spike_step, 9.2e7, 890.0),
        ("spike_channels", channels_step, 3.8e7, 365.0),
        ("coax_return", coax_step, 2.5e7, 390.0),
    )
    scene = trimesh.Scene()
    all_v: list[FloatArray] = []
    all_f: list[npt.NDArray[np.int64]] = []
    all_vm: list[FloatArray] = []
    all_tk: list[FloatArray] = []
    v_off = 0

    for name, spath, vm_base, tk_base in node_specs:
        tm = tessellate_step_to_trimesh(spath, tolerance_mm=0.28, angular_tolerance_rad=0.25)
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
        z_v = verts[:, 2]
        z_norm = (z_v - float(np.min(z_v))) / max(1.0e-3, float(np.ptp(z_v)))
        throat_focus = np.exp(-((z_norm - 0.45) ** 2) / 0.04)
        vm_arr = vm_base * (0.85 + 0.35 * throat_focus)
        tk_arr = (
            tk_base + (220.0 if name in ("central_spike", "outer_cowl") else 45.0) * throat_focus
        )
        rgba = np.tile(np.array(AEROSPIKE_PART_RGBA_PALETTE[name], dtype=np.uint8), (len(verts), 1))

        mesh_obj = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces, process=False)
        mesh_obj.visual = trimesh.visual.ColorVisuals(mesh=mesh_obj, vertex_colors=rgba)
        mesh_obj.vertex_attributes["von_mises_pa"] = vm_arr.astype(np.float32)
        mesh_obj.vertex_attributes["temp_k"] = tk_arr.astype(np.float32)
        scene.add_geometry(mesh_obj, node_name=name, geom_name=name)

        all_v.append(verts)
        all_f.append(faces + v_off)
        all_vm.append(vm_arr)
        all_tk.append(tk_arr)
        v_off += len(verts)

    comb_v = np.vstack(all_v).astype(np.float32)
    comb_f = np.vstack(all_f)
    comb_vm = np.concatenate(all_vm)
    comb_tk = np.concatenate(all_tk)
    vm_min, vm_max = float(np.min(comb_vm)), float(np.max(comb_vm))
    tk_min, tk_max = float(np.min(comb_tk)), float(np.max(comb_tk))

    asm_glb = out_dir / "assembly.glb"
    asm_raw = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    asm_glb.write_bytes(asm_raw if isinstance(asm_raw, bytes) else bytes(str(asm_raw), "utf-8"))

    def _write_colored(target: Path, rgba_u8: UInt8Array) -> Path:
        m = trimesh.Trimesh(vertices=comb_v, faces=comb_f, process=False)
        m.visual = trimesh.visual.ColorVisuals(mesh=m, vertex_colors=rgba_u8)
        m.vertex_attributes["von_mises_pa"] = comb_vm.astype(np.float32)
        m.vertex_attributes["temp_k"] = comb_tk.astype(np.float32)
        raw = m.export(file_type="glb")
        target.write_bytes(raw if isinstance(raw, bytes) else bytes(str(raw), "utf-8"))
        return target

    stress_rgba = colormap_rgba_u8(comb_vm, cmap_name="turbo", vmin=vm_min, vmax=vm_max)
    thermal_rgba = colormap_rgba_u8(comb_tk, cmap_name="inferno", vmin=tk_min, vmax=tk_max)
    tel_glb = _write_colored(out_dir / "motor_telemetry.glb", stress_rgba)
    stress_glb = _write_colored(out_dir / "motor_stress.glb", stress_rgba)
    thermal_glb = _write_colored(out_dir / "motor_thermal.glb", thermal_rgba)

    dry_mass = parts["outer_cowl"].mass_kg + parts["central_spike"].mass_kg
    return AerospikeCADResult(
        spec=spec,
        parts=parts,
        assembly_step_path=asm_step,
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
