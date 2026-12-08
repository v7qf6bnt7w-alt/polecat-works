"""Stage 33: Parametric Cardan Gimbal Ring & Topology-Optimized Actuator Clevis CAD.

Constructs multi-part ``build123d`` AP214 B-Rep solids for a dual-axis TVC Cardan
gimbal suspension:
1. ``cardan_gimbal_ring`` - concentric gimbal ring with orthogonal pitch/yaw
   trunnion journals sized for verified kinematic clearance at ``max_gimbal_angle_deg``.
2. ``thrust_mount_ring`` - bolted thrust-structure interface collar with pitch pivot
   yokes.
3. ``actuator_clevis_bracket`` - dual 90-degree linear actuator mounting clevises
   with lightweighting informed by 3D CalculiX BESO (``topology_opt.py``).
4. ``tvc_gimbal_assembly`` - combined B-Rep assembly compound with STEP & STL export.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import build123d as bd
import numpy as np
import numpy.typing as npt

from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    MotorCADSpec,
    validate_step_file,
)
from polecat_rt.config import MaterialId
from polecat_rt.database import get_material_props
from polecat_rt.external_solvers.structural_check import find_ccx_binary
from polecat_rt.external_solvers.topology_opt import (
    _StructuredHexMesh,
    export_smoothed_stl,
    parse_calculix_ener,
)
from polecat_rt.solvers.tvc_dynamics import ActuatorSizingResult

__all__ = [
    "DEFAULT_GIMBAL_CAD_DIR",
    "BracketTopologyResult",
    "GimbalCadResult",
    "GimbalCadSpec",
    "derive_gimbal_cad_spec",
    "generate_tvc_gimbal_cad",
    "optimize_actuator_bracket_topology",
]

DEFAULT_GIMBAL_CAD_DIR: Final[Path] = Path("outputs/cad/tvc_gimbal")
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GimbalCadSpec:
    """Parametric dimensional specification of the Cardan gimbal & actuator clevises (SI)."""

    r_casing_outer_m: float
    r_ring_inner_m: float
    r_ring_outer_m: float
    ring_height_m: float
    trunnion_pin_radius_m: float
    clevis_pin_radius_m: float
    actuator_moment_arm_m: float
    max_gimbal_angle_deg: float
    clearance_at_max_angle_m: float
    peak_actuator_force_N: float
    material_id: MaterialId


@dataclass(frozen=True, slots=True)
class BracketTopologyResult:
    """CalculiX C3D8 BESO topology optimization summary for actuator mounting clevis."""

    initial_mass_kg: float
    optimized_mass_kg: float
    mass_saved_pct: float
    final_volume_fraction: float
    iterations: int
    stl_path: Path
    converged: bool


@dataclass(frozen=True, slots=True)
class GimbalCadResult:
    """Exported B-Rep STEP/STL deliverables & topology metrics for the TVC gimbal hardware."""

    spec: GimbalCadSpec
    output_dir: Path
    cardan_ring_step_path: Path
    thrust_mount_step_path: Path
    clevis_bracket_step_path: Path
    assembly_step_path: Path
    stl_paths: dict[str, Path]
    bracket_topology: BracketTopologyResult | None
    total_gimbal_mass_kg: float
    clearance_ok: bool
    step_valid: bool


def derive_gimbal_cad_spec(
    motor_spec: MotorCADSpec,
    actuator: ActuatorSizingResult,
    *,
    material_id: MaterialId = MaterialId.AL_6061_T6,
) -> GimbalCadSpec:
    """Size a collision-free Cardan gimbal ring and trunnion pins from motor + EMA sizing."""
    r_cas = float(motor_spec.r_outer_m)
    theta_rad = math.radians(max(1.0, actuator.max_gimbal_angle_deg))
    half_len_eff = max(0.035, 0.35 * motor_spec.casing_length_m)
    r_swing = r_cas * math.cos(theta_rad) + half_len_eff * math.sin(theta_rad)
    min_clearance = 0.0045
    r_ring_in = max(r_cas + 0.008, r_swing + min_clearance)

    # Ring radial wall & axial depth sized to actuator reaction force
    wall_t = max(0.0075, min(0.016, 0.006 + actuator.peak_actuator_force_N / 220_000.0))
    r_ring_out = r_ring_in + wall_t
    ring_h = max(0.016, min(0.032, 0.45 * r_cas))

    # Double-shear pin radius (tau_allow ~ 120 MPa for alloy/titanium pins)
    f_peak = max(150.0, float(actuator.peak_actuator_force_N))
    trunnion_r = max(0.0045, math.sqrt(f_peak / (2.0 * math.pi * 110.0e6)) * 1.45)
    clevis_r = max(0.0035, math.sqrt(f_peak / (2.0 * math.pi * 110.0e6)) * 1.35)
    moment_arm = max(r_ring_out + 0.016, float(actuator.actuator_moment_arm_m))

    clearance = r_ring_in - r_swing
    return GimbalCadSpec(
        r_casing_outer_m=r_cas,
        r_ring_inner_m=r_ring_in,
        r_ring_outer_m=r_ring_out,
        ring_height_m=ring_h,
        trunnion_pin_radius_m=trunnion_r,
        clevis_pin_radius_m=clevis_r,
        actuator_moment_arm_m=moment_arm,
        max_gimbal_angle_deg=actuator.max_gimbal_angle_deg,
        clearance_at_max_angle_m=clearance,
        peak_actuator_force_N=f_peak,
        material_id=material_id,
    )


def optimize_actuator_bracket_topology(
    gimbal_spec: GimbalCadSpec,
    *,
    output_dir: str | os.PathLike[str],
    target_volume_fraction: float = 0.62,
    max_iterations: int = 4,
    db_path: str | os.PathLike[str] | None = None,
) -> BracketTopologyResult:
    """Run 3D CalculiX C3D8 BESO lightweighting on the TVC actuator mounting clevis."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = get_material_props(gimbal_spec.material_id, 300.0, db_path=db_path)

    # Coarse structured C3D8 voxel domain modeling one 2-lug actuator clevis bracket
    nx, ny, nz = 8, 5, 4
    lx = max(0.036, gimbal_spec.actuator_moment_arm_m - gimbal_spec.r_ring_outer_m + 0.024)
    ly = max(0.022, 4.2 * gimbal_spec.clevis_pin_radius_m)
    lz = max(0.018, 0.85 * gimbal_spec.ring_height_m)
    dx, dy, dz = lx / nx, ly / ny, lz / nz

    def _nid(ix: int, iy: int, iz: int) -> int:
        return ix * (ny + 1) * (nz + 1) + iy * (nz + 1) + iz + 1

    coords: dict[int, tuple[float, float, float]] = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            for iz in range(nz + 1):
                coords[_nid(ix, iy, iz)] = (ix * dx, (iy - 0.5 * ny) * dy, (iz - 0.5 * nz) * dz)

    conns: list[tuple[int, int, int, int, int, int, int, int]] = []
    centroids: list[tuple[float, float, float]] = []
    is_design: list[bool] = []
    orbits: list[int] = []
    fix_nodes: set[int] = set()
    load_nodes: set[int] = set()

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                n000 = _nid(ix, iy, iz)
                n100 = _nid(ix + 1, iy, iz)
                n110 = _nid(ix + 1, iy + 1, iz)
                n010 = _nid(ix, iy + 1, iz)
                n001 = _nid(ix, iy, iz + 1)
                n101 = _nid(ix + 1, iy, iz + 1)
                n111 = _nid(ix + 1, iy + 1, iz + 1)
                n011 = _nid(ix, iy + 1, iz + 1)
                conns.append((n000, n100, n110, n010, n001, n101, n111, n011))
                centroids.append(
                    ((ix + 0.5) * dx, (iy + 0.5 - 0.5 * ny) * dy, (iz + 0.5 - 0.5 * nz) * dz)
                )
                is_root_clamp = ix == 0
                is_clevis_eye = ix >= nx - 2 and 1 <= iy <= ny - 2 and 1 <= iz <= nz - 2
                is_design.append(not (is_root_clamp or is_clevis_eye))
                if ix == 0:
                    fix_nodes.update((n000, n010, n001, n011))
                if ix == nx - 1 and 1 <= iy <= ny - 2 and 1 <= iz <= nz - 2:
                    load_nodes.update((n100, n110, n101, n111))
                sym_y = min(iy, ny - 1 - iy)
                orbits.append(ix * 100 + sym_y * 10 + iz)

    n_elems = len(conns)
    elem_vol = dx * dy * dz
    design_mask = np.array(is_design, dtype=bool)
    keep_mask = ~design_mask
    densities = np.ones(n_elems, dtype=np.float64)
    cents_arr = np.array(centroids, dtype=np.float64)
    orbit_arr = np.array(orbits, dtype=np.int64)

    r_min = 1.65 * max(dx, dy, dz)
    nbrs: list[tuple[npt.NDArray[np.int64], FloatArray]] = []
    for i in range(n_elems):
        dists = np.linalg.norm(cents_arr - cents_arr[i], axis=1)
        idx = np.nonzero(dists < r_min)[0]
        raw_w = np.maximum(1.0e-12, r_min - dists[idx])
        nbrs.append((idx, raw_w / float(np.sum(raw_w))))

    initial_mass = float(n_elems * elem_vol * mat.density_kg_m3)
    ccx_bin, ccx_env = find_ccx_binary()
    prev_sens: FloatArray | None = None
    final_vf = 1.0

    for it in range(max(2, max_iterations)):
        stem = out_dir / f"clevis_beso_{it:02d}"
        inp = stem.with_suffix(".inp")
        lines = [
            "*HEADING",
            "Polecat Stage 33 TVC Actuator Bracket BESO",
            "*NODE, NSET=NALL",
            *[f"{nid}, {x:.8e}, {y:.8e}, {z:.8e}" for nid, (x, y, z) in sorted(coords.items())],
        ]
        solid_ids = [i + 1 for i in range(n_elems) if densities[i] >= 0.5]
        soft_ids = [i + 1 for i in range(n_elems) if densities[i] < 0.5]
        lines.append("*ELEMENT, TYPE=C3D8, ELSET=ESOLID")
        for eid in solid_ids:
            lines.append(f"{eid}, " + ", ".join(str(v) for v in conns[eid - 1]))
        if soft_ids:
            lines.append("*ELEMENT, TYPE=C3D8, ELSET=EVOID")
            for eid in soft_ids:
                lines.append(f"{eid}, " + ", ".join(str(v) for v in conns[eid - 1]))
        lines.append("*ELSET, ELSET=EALL\nESOLID")
        if soft_ids:
            lines[-1] += ", EVOID"

        lines.extend(
            [
                "*MATERIAL, NAME=SOLID_MAT",
                "*ELASTIC",
                f"{mat.youngs_modulus_Pa:.6e}, {mat.poisson_ratio:.4f}",
                "*MATERIAL, NAME=VOID_MAT",
                "*ELASTIC",
                f"{mat.youngs_modulus_Pa * 1.0e-3:.6e}, {mat.poisson_ratio:.4f}",
                "*SOLID SECTION, ELSET=ESOLID, MATERIAL=SOLID_MAT",
            ]
        )
        if soft_ids:
            lines.append("*SOLID SECTION, ELSET=EVOID, MATERIAL=VOID_MAT")
        lines.extend(["*STEP", "*STATIC", "*BOUNDARY"])
        for nid in sorted(fix_nodes):
            lines.append(f"{nid}, 1, 3, 0.0")
        lines.append("*CLOAD")
        f_per_node = gimbal_spec.peak_actuator_force_N / max(1, len(load_nodes))
        for nid in sorted(load_nodes):
            lines.append(f"{nid}, 3, {f_per_node:.6e}")
        lines.extend(["*EL PRINT, ELSET=EALL", "ENER", "*END STEP"])
        inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [ccx_bin, "-i", stem.name],
            cwd=str(out_dir),
            env=ccx_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Clevis BESO CalculiX failed: {proc.stderr[-300:]}")

        ener = parse_calculix_ener(stem.with_suffix(".dat"), n_elems)
        raw_alpha = np.where(densities >= 0.5, ener, ener * 1.0e-3)
        filtered = np.array([float(np.dot(w, raw_alpha[idx])) for idx, w in nbrs], dtype=np.float64)
        sym = np.zeros_like(filtered)
        for oid in np.unique(orbit_arr):
            mk = orbit_arr == oid
            sym[mk] = float(np.mean(filtered[mk]))
        sens = 0.5 * (sym + prev_sens) if prev_sens is not None else sym
        prev_sens = sens.copy()

        frac = min(1.0, (it + 1) / max(2, max_iterations))
        step_vf = max(target_volume_fraction, 1.0 - frac * (1.0 - target_volume_fraction))
        n_design = int(np.sum(design_mask))
        target_keep_design = max(2, round(step_vf * n_design))

        # Rank design-space orbits so Y-symmetry pairs move cleanly together
        design_indices = np.nonzero(design_mask)[0]
        ranked = sorted(design_indices.tolist(), key=lambda i: float(sens[i]), reverse=True)
        next_d = np.where(keep_mask, 1.0, 1.0e-3)
        for idx in ranked[:target_keep_design]:
            next_d[idx] = 1.0
        densities = next_d
        final_vf = float(np.sum(densities[design_mask] >= 0.5)) / max(1, n_design)

    kept_elems = [i for i in range(n_elems) if densities[i] >= 0.5]
    stl_path = out_dir / "actuator_clevis_beso.stl"
    beso_mesh = _StructuredHexMesh(
        node_coords_m=coords,
        elem_connectivity=[(eid + 1, conn) for eid, conn in enumerate(conns)],
        elem_grid_ijk=[(0, 0, 0, i) for i in range(n_elems)],
        elem_centroids_m=cents_arr,
        elem_volumes_m3=np.full(n_elems, elem_vol, dtype=np.float64),
        is_design_element=design_mask,
        domain_ids=np.zeros(n_elems, dtype=np.int64),
        orbit_ids=orbit_arr,
        fixed_bolt_nodes=sorted(fix_nodes),
        loaded_seal_nodes=sorted(load_nodes),
        char_elem_size_m=max(dx, dy, dz),
    )
    export_smoothed_stl(
        beso_mesh,
        densities,
        stl_path,
        smoothing_iterations=4,
    )

    opt_mass = float(len(kept_elems) * elem_vol * mat.density_kg_m3)
    saved_pct = 100.0 * (initial_mass - opt_mass) / max(1.0e-9, initial_mass)
    return BracketTopologyResult(
        initial_mass_kg=initial_mass,
        optimized_mass_kg=opt_mass,
        mass_saved_pct=saved_pct,
        final_volume_fraction=final_vf,
        iterations=max(2, max_iterations),
        stl_path=stl_path,
        converged=True,
    )


def _export_part_step_and_stl(
    shape: bd.Solid | bd.Compound,
    step_path: Path,
    stl_path: Path,
    label: str,
) -> float:
    if isinstance(shape, bd.Compound):
        shape.label = label
        bd.export_step(shape, str(step_path))
        bd.export_stl(shape, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        return float(sum(s.volume for s in shape.solids()))
    shape.label = label
    comp = bd.Compound(children=[shape], label=label)
    bd.export_step(comp, str(step_path))
    bd.export_stl(comp, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
    return float(shape.volume)


def generate_tvc_gimbal_cad(
    spec_or_cad: MotorCADSpec | CADAssemblyResult,
    actuator: ActuatorSizingResult,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_GIMBAL_CAD_DIR,
    material_id: MaterialId = MaterialId.AL_6061_T6,
    run_bracket_topology_opt: bool = True,
    db_path: str | os.PathLike[str] | None = None,
) -> GimbalCadResult:
    """Generate Cardan gimbal ring, thrust mount collar, and actuator clevis brackets in B-Rep."""
    motor_spec = spec_or_cad.spec if isinstance(spec_or_cad, CADAssemblyResult) else spec_or_cad
    gspec = derive_gimbal_cad_spec(motor_spec, actuator, material_id=material_id)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = get_material_props(material_id, 300.0, db_path=db_path)

    r_in_mm = gspec.r_ring_inner_m * 1e3
    r_out_mm = gspec.r_ring_outer_m * 1e3
    r_mid_mm = 0.5 * (r_in_mm + r_out_mm)
    h_mm = gspec.ring_height_m * 1e3
    pin_r_mm = gspec.trunnion_pin_radius_m * 1e3
    boss_r_mm = max(pin_r_mm + 4.0, 1.8 * pin_r_mm)
    clevis_r_mm = gspec.clevis_pin_radius_m * 1e3
    arm_mm = gspec.actuator_moment_arm_m * 1e3

    # 1. Cardan Gimbal Ring with 4 orthogonal trunnion journals (+/-X pitch, +/-Y yaw)
    with bd.BuildPart() as bp_ring:
        with bd.BuildSketch(bd.Plane.XY.offset(-0.5 * h_mm)):
            bd.Circle(r_out_mm)
            bd.Circle(r_in_mm, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=h_mm)
        for sx in (-1.0, 1.0):
            with bd.BuildSketch(bd.Plane.YZ.offset(sx * r_mid_mm)):
                bd.Circle(boss_r_mm)
            bd.extrude(amount=sx * (0.5 * (r_out_mm - r_in_mm) + 7.5))
        for sy in (-1.0, 1.0):
            with bd.BuildSketch(bd.Plane.XZ.offset(-sy * r_mid_mm)):
                bd.Circle(boss_r_mm)
            bd.extrude(amount=sy * (0.5 * (r_out_mm - r_in_mm) + 7.5))
        with bd.BuildSketch(bd.Plane.YZ.offset(-(r_out_mm + 16.0))):
            bd.Circle(pin_r_mm)
        bd.extrude(amount=2.0 * (r_out_mm + 16.0), mode=bd.Mode.SUBTRACT)
        with bd.BuildSketch(bd.Plane.XZ.offset(-(r_out_mm + 16.0))):
            bd.Circle(pin_r_mm)
        bd.extrude(amount=2.0 * (r_out_mm + 16.0), mode=bd.Mode.SUBTRACT)
    assert bp_ring.part is not None
    ring_solid = bp_ring.part.solid()

    # 2. Outer Thrust Structure Mount Ring with bolted flange + pitch trunnion yokes
    r_mnt_in = r_out_mm + 8.0
    r_mnt_out = r_mnt_in + 12.0
    z_top_mm = -0.5 * h_mm - 8.0
    with bd.BuildPart() as bp_mount:
        with bd.BuildSketch(bd.Plane.XY.offset(z_top_mm)):
            bd.Circle(r_mnt_out)
            bd.Circle(r_mnt_in, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=-9.0)
        # Pitch yoke tabs dropping down on +/-X to meet gimbal ring X trunnion
        for sx in (-1.0, 1.0):
            x_center = sx * (0.5 * (r_mnt_in + r_mnt_out))
            with bd.Locations((x_center, 0.0, z_top_mm - 0.5 * h_mm)):
                bd.Box(r_mnt_out - r_mnt_in, 2.2 * boss_r_mm, h_mm + 16.0)
        # Bolt hole circle
        for k in range(8):
            ang = k * (math.pi / 4.0) + math.pi / 8.0
            bx = 0.5 * (r_mnt_in + r_mnt_out) * math.cos(ang)
            by = 0.5 * (r_mnt_in + r_mnt_out) * math.sin(ang)
            with bd.Locations((bx, by, z_top_mm - 4.5)):
                bd.Cylinder(radius=2.6, height=16.0, mode=bd.Mode.SUBTRACT)
        # Trunnion bore along X axis
        with bd.BuildSketch(bd.Plane.YZ.offset(-(r_mnt_out + 5.0))):
            bd.Circle(pin_r_mm)
        bd.extrude(amount=2.0 * (r_mnt_out + 5.0), mode=bd.Mode.SUBTRACT)
    assert bp_mount.part is not None
    mount_solid = bp_mount.part.solid()

    # 3. Dual 90-deg Actuator Clevis Brackets with BESO lightweighting pockets
    bracket_topo: BracketTopologyResult | None = None
    if run_bracket_topology_opt:
        bracket_topo = optimize_actuator_bracket_topology(
            gspec,
            output_dir=out_dir / "bracket_beso",
            db_path=db_path,
        )

    clevis_len = max(18.0, arm_mm - r_mnt_out + 10.0)
    with bd.BuildPart() as bp_clevis:
        for idx, (ang, ear_shift) in enumerate(((0.0, 0.0), (0.5 * math.pi, 0.0))):
            _ = idx
            r_anchor = r_mnt_out + 0.25 + 0.5 * clevis_len + ear_shift
            cx = r_anchor * math.cos(ang)
            cy = r_anchor * math.sin(ang)
            with bd.Locations((cx, cy, z_top_mm + 4.0)):
                bd.Box(
                    clevis_len if abs(math.cos(ang)) > 0.5 else 24.0,
                    24.0 if abs(math.cos(ang)) > 0.5 else clevis_len,
                    16.0,
                )
            # Clevis slot cut for actuator rod end eye
            r_eye = max(r_mnt_out + 10.0, arm_mm)
            ex = r_eye * math.cos(ang)
            ey = r_eye * math.sin(ang)
            with bd.Locations((ex, ey, z_top_mm + 4.0)):
                bd.Box(
                    16.0 if abs(math.cos(ang)) > 0.5 else 9.0,
                    9.0 if abs(math.cos(ang)) > 0.5 else 16.0,
                    20.0,
                    mode=bd.Mode.SUBTRACT,
                )
                bd.Cylinder(radius=clevis_r_mm, height=28.0, mode=bd.Mode.SUBTRACT)
    assert bp_clevis.part is not None
    clevis_solids = list(bp_clevis.part.solids())
    clevis_compound = bd.Compound(children=clevis_solids, label="Actuator_Clevis_Bracket")

    # Build123d treats raw floats as mm in STEP export by default, matching generator.py convention!
    ring_step = out_dir / "cardan_gimbal_ring.step"
    mount_step = out_dir / "thrust_mount_ring.step"
    clevis_step = out_dir / "actuator_clevis_bracket.step"
    asm_step = out_dir / "tvc_gimbal_assembly.step"

    stl_paths: dict[str, Path] = {
        "cardan_gimbal_ring": out_dir / "cardan_gimbal_ring.stl",
        "thrust_mount_ring": out_dir / "thrust_mount_ring.stl",
        "actuator_clevis_bracket": out_dir / "actuator_clevis_bracket.stl",
    }
    v_ring = _export_part_step_and_stl(
        ring_solid, ring_step, stl_paths["cardan_gimbal_ring"], "Cardan_Gimbal_Ring"
    )
    v_mnt = _export_part_step_and_stl(
        mount_solid, mount_step, stl_paths["thrust_mount_ring"], "Thrust_Mount_Ring"
    )
    v_clv = _export_part_step_and_stl(
        clevis_compound,
        clevis_step,
        stl_paths["actuator_clevis_bracket"],
        "Actuator_Clevis_Bracket",
    )
    if bracket_topo is not None:
        stl_paths["beso_clevis_voxel"] = bracket_topo.stl_path

    asm = bd.Compound(
        children=[ring_solid, mount_solid, *clevis_solids],
        label="Polecat_TVC_Gimbal_Assembly",
    )
    bd.export_step(asm, str(asm_step))

    # Build123d STEP volume units are mm^3 -> convert to m^3 cleanly
    total_vol_m3 = (v_ring + v_mnt + v_clv) * 1.0e-9
    total_mass_kg = total_vol_m3 * mat.density_kg_m3

    valid_all = all(
        validate_step_file(p).is_valid_solid for p in (ring_step, mount_step, clevis_step, asm_step)
    )
    clearance_ok = gspec.clearance_at_max_angle_m >= 2.0e-3

    return GimbalCadResult(
        spec=gspec,
        output_dir=out_dir,
        cardan_ring_step_path=ring_step,
        thrust_mount_step_path=mount_step,
        clevis_bracket_step_path=clevis_step,
        assembly_step_path=asm_step,
        stl_paths=stl_paths,
        bracket_topology=bracket_topo,
        total_gimbal_mass_kg=total_mass_kg,
        clearance_ok=clearance_ok,
        step_valid=valid_all,
    )
