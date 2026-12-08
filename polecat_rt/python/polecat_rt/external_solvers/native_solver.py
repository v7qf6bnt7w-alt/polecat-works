"""Stage 32: Native Rust Octree Cut-Voxel Finite Cell FEA Solver & CalculiX C3D10 Validator.

Provides a mesh-failure-proof 3D steady/transient heat conduction and coupled
thermo-elastic linear-elasticity solver operating directly on ``SparseField`` SDFs
via parallel Jacobi/block-Jacobi PCG in ``polecat_core``.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, cast

import gmsh

from polecat_rt.config import MaterialId
from polecat_rt.database import get_material_props, get_orthotropic_tensor
from polecat_rt.external_solvers.structural_check import (
    _von_mises_3d,
    find_ccx_binary,
    parse_calculix_diagnostics,
)
from polecat_rt.geom_sdf import SdfNode, SparseField, SparseFieldProtocol

__all__ = [
    "FEA_KERNEL_AVAILABLE",
    "CrossValidationBenchmarkResult",
    "FeaEngine",
    "FixMode",
    "NativeVoxelFemProtocol",
    "NativeVoxelFemResult",
    "VoxelFemSolution",
    "cross_validate_against_calculix",
    "solve_native_voxel_fem",
]

type FixMode = Literal["clamped_z_min", "clamped_both_ends", "axial_roller_both_ends"]


class FeaEngine(StrEnum):
    """Selectable 3D finite-element solver engine in the Polecat Works GUI & API."""

    NATIVE_RUST_VOXEL_FEM = "NATIVE_RUST_VOXEL_FEM"
    CALCULIX_TET10 = "CALCULIX_TET10"


class NativeVoxelFemProtocol(Protocol):
    """Typed protocol matching ``polecat_core.VoxelFemSolution``."""

    @property
    def cell_count(self) -> int: ...
    @property
    def full_cell_count(self) -> int: ...
    @property
    def cut_cell_count(self) -> int: ...
    @property
    def node_count(self) -> int: ...
    @property
    def free_dof_count(self) -> int: ...
    @property
    def hanging_node_count(self) -> int: ...
    @property
    def surface_tri_count(self) -> int: ...
    @property
    def base_cell_size_mm(self) -> float: ...
    @property
    def fine_cell_size_mm(self) -> float: ...
    @property
    def solid_volume_m3(self) -> float: ...
    @property
    def min_temp_k(self) -> float: ...
    @property
    def max_temp_k(self) -> float: ...
    @property
    def temp_history_k(self) -> list[tuple[float, float]]: ...
    @property
    def s_vm_max_pa(self) -> float: ...
    @property
    def s_vm_p99_pa(self) -> float: ...
    @property
    def max_displacement_m(self) -> float: ...
    @property
    def max_radial_deflection_m(self) -> float: ...
    @property
    def thermal_pcg_iters(self) -> int: ...
    @property
    def structural_pcg_iters(self) -> int: ...
    @property
    def thermal_converged(self) -> bool: ...
    @property
    def structural_converged(self) -> bool: ...
    @property
    def mesh_elapsed_ms(self) -> float: ...
    @property
    def thermal_elapsed_ms(self) -> float: ...
    @property
    def structural_elapsed_ms(self) -> float: ...
    @property
    def total_elapsed_ms(self) -> float: ...
    @property
    def nodal_temp_k(self) -> list[float]: ...
    @property
    def nodal_s_vm_pa(self) -> list[float]: ...
    @property
    def nodal_disp_m(self) -> list[list[float]]: ...
    def to_vtk(self) -> str: ...
    def export_vtk(self, path: str | Path) -> int: ...


try:
    import polecat_rt_core as _polecat_rt_core

    VoxelFemSolution: type[NativeVoxelFemProtocol] | None = _polecat_rt_core.VoxelFemSolution
    _rust_solve_voxel_fem = _polecat_rt_core.solve_native_voxel_fem
    FEA_KERNEL_AVAILABLE: bool = True
except ImportError:
    VoxelFemSolution = None
    _rust_solve_voxel_fem = None
    FEA_KERNEL_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class NativeVoxelFemResult:
    """High-level SI engineering summary from the Rust cut-voxel Finite Cell FEA solver."""

    material_id: MaterialId
    cell_count: int
    full_cell_count: int
    cut_cell_count: int
    node_count: int
    free_dof_count: int
    hanging_node_count: int
    solid_volume_m3: float
    min_temp_K: float
    max_temp_K: float
    temp_history_K: tuple[tuple[float, float], ...]
    S_vm_max_Pa: float
    S_vm_p99_Pa: float
    max_displacement_m: float
    max_radial_deflection_m: float
    allowable_stress_Pa: float
    margin_of_safety: float
    thermal_pcg_iters: int
    structural_pcg_iters: int
    thermal_converged: bool
    structural_converged: bool
    elapsed_ms: float
    vtk_path: Path | None
    raw_solution: NativeVoxelFemProtocol


@dataclass(frozen=True, slots=True)
class CrossValidationBenchmarkResult:
    """Comparison of ``NATIVE_RUST_VOXEL_FEM`` vs ``CALCULIX_TET10`` on a benchmark part."""

    benchmark: Literal["thick_cylinder", "nozzle"]
    material_id: MaterialId
    native_S_vm_max_Pa: float
    calculix_S_vm_max_Pa: float
    stress_rel_diff_pct: float
    native_max_temp_K: float
    calculix_max_temp_K: float
    temp_rel_diff_pct: float
    native_max_disp_m: float
    calculix_max_disp_m: float
    disp_rel_diff_pct: float
    within_3pct: bool
    native_elapsed_ms: float
    calculix_elapsed_ms: float
    calculix_tet10_elements: int
    native_cells: int


def solve_native_voxel_fem(
    field: SparseFieldProtocol,
    *,
    material_id: MaterialId = MaterialId.AL_6061_T6,
    reference_temp_K: float = 293.15,
    initial_temp_K: float = 293.15,
    solve_thermal: bool = True,
    couple_thermal_strain: bool = True,
    transient_duration_s: float = 0.0,
    transient_steps: int = 0,
    base_cell_size_mm: float | None = None,
    octree_levels: int = 1,
    sub_voxel_div: int = 3,
    hot_wall_htc_W_m2K: float = 3500.0,
    hot_wall_temp_K: float = 600.0,
    coolant_htc_W_m2K: float = 12000.0,
    coolant_temp_K: float = 320.0,
    coolant_pressure_Pa: float = 0.0,
    ambient_htc_W_m2K: float = 25.0,
    ambient_temp_K: float = 293.15,
    chamber_pressure_Pa: float = 5.0e6,
    material_temp_K: float | None = None,
    insulate_axial_ends: bool = True,
    apply_pressure_to_axial_caps: bool = False,
    hot_wall_r_max_zr_mm: Sequence[tuple[float, float]] = (),
    outer_wall_r_min_zr_mm: Sequence[tuple[float, float]] = (),
    hot_htc_z_W_m2K: Sequence[tuple[float, float]] = (),
    hot_temp_z_K: Sequence[tuple[float, float]] = (),
    pressure_z_Pa: Sequence[tuple[float, float]] = (),
    fix_mode: FixMode = "clamped_z_min",
    pcg_tol: float = 1.0e-7,
    max_pcg_iters: int = 4000,
    output_vtk_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
    orthotropic_stiffness: Sequence[float] | None = None,
) -> NativeVoxelFemResult:
    """Solve 3D thermal conduction & thermo-elastic stress directly on a ``SparseField``."""
    if not FEA_KERNEL_AVAILABLE or _rust_solve_voxel_fem is None:
        raise RuntimeError(
            "Native Rust Voxel FEM kernel unavailable; rebuild polecat_rt_core with maturin."
        )

    eval_temp_k = (
        float(material_temp_K)
        if material_temp_K is not None
        else 0.5 * (hot_wall_temp_K + ambient_temp_K)
    )
    mat = get_material_props(material_id, eval_temp_k, db_path=db_path)
    ortho_tuple = (
        tuple(float(v) for v in orthotropic_stiffness)
        if orthotropic_stiffness is not None
        else get_orthotropic_tensor(material_id, eval_temp_k, db_path=db_path)
    )
    if ortho_tuple is not None and len(ortho_tuple) != 9:
        raise ValueError("orthotropic_stiffness must contain 9 floats (E_r,E_t,E_z,nu..,G..)")

    raw_obj = _rust_solve_voxel_fem(
        field,
        youngs_modulus_pa=mat.youngs_modulus_Pa,
        poisson_ratio=mat.poisson_ratio,
        thermal_conductivity_w_mk=mat.thermal_conductivity_W_mK,
        specific_heat_j_kgk=mat.specific_heat_J_kgK,
        density_kg_m3=mat.density_kg_m3,
        thermal_expansion_per_k=mat.thermal_expansion_per_K,
        reference_temp_k=reference_temp_K,
        initial_temp_k=initial_temp_K,
        solve_thermal=solve_thermal,
        couple_thermal_strain=couple_thermal_strain,
        transient_duration_s=transient_duration_s,
        transient_steps=transient_steps,
        base_cell_size_mm=base_cell_size_mm,
        octree_levels=octree_levels,
        sub_voxel_div=sub_voxel_div,
        hot_wall_htc_w_m2k=hot_wall_htc_W_m2K,
        hot_wall_temp_k=hot_wall_temp_K,
        coolant_htc_w_m2k=coolant_htc_W_m2K,
        coolant_temp_k=coolant_temp_K,
        coolant_pressure_pa=coolant_pressure_Pa,
        ambient_htc_w_m2k=ambient_htc_W_m2K,
        ambient_temp_k=ambient_temp_K,
        chamber_pressure_pa=chamber_pressure_Pa,
        insulate_axial_ends=insulate_axial_ends,
        apply_pressure_to_axial_caps=apply_pressure_to_axial_caps,
        hot_wall_r_max_zr_mm=[(float(z), float(r)) for z, r in hot_wall_r_max_zr_mm],
        outer_wall_r_min_zr_mm=[(float(z), float(r)) for z, r in outer_wall_r_min_zr_mm],
        hot_htc_z_w_m2k=[(float(z), float(h)) for z, h in hot_htc_z_W_m2K],
        hot_temp_z_k=[(float(z), float(t)) for z, t in hot_temp_z_K],
        pressure_z_pa=[(float(z), float(p)) for z, p in pressure_z_Pa],
        fix_mode=fix_mode,
        pcg_tol=pcg_tol,
        max_pcg_iters=max_pcg_iters,
        orthotropic_stiffness=list(ortho_tuple) if ortho_tuple is not None else None,
    )
    sol = cast(NativeVoxelFemProtocol, raw_obj)

    vtk_p: Path | None = None
    if output_vtk_path is not None:
        vtk_p = Path(output_vtk_path)
        vtk_p.parent.mkdir(parents=True, exist_ok=True)
        sol.export_vtk(vtk_p)

    peak_temp = max(reference_temp_K, min(sol.max_temp_k, eval_temp_k))
    mat_hot = get_material_props(
        material_id,
        peak_temp if material_temp_K is None else float(material_temp_K),
        db_path=db_path,
    )
    allow_pa = mat_hot.yield_strength_Pa
    margin = (allow_pa - sol.s_vm_max_pa) / max(1.0, sol.s_vm_max_pa)

    return NativeVoxelFemResult(
        material_id=material_id,
        cell_count=sol.cell_count,
        full_cell_count=sol.full_cell_count,
        cut_cell_count=sol.cut_cell_count,
        node_count=sol.node_count,
        free_dof_count=sol.free_dof_count,
        hanging_node_count=sol.hanging_node_count,
        solid_volume_m3=sol.solid_volume_m3,
        min_temp_K=sol.min_temp_k,
        max_temp_K=sol.max_temp_k,
        temp_history_K=tuple((float(t), float(v)) for t, v in sol.temp_history_k),
        S_vm_max_Pa=sol.s_vm_max_pa,
        S_vm_p99_Pa=sol.s_vm_p99_pa,
        max_displacement_m=sol.max_displacement_m,
        max_radial_deflection_m=sol.max_radial_deflection_m,
        allowable_stress_Pa=allow_pa,
        margin_of_safety=margin,
        thermal_pcg_iters=sol.thermal_pcg_iters,
        structural_pcg_iters=sol.structural_pcg_iters,
        thermal_converged=sol.thermal_converged,
        structural_converged=sol.structural_converged,
        elapsed_ms=sol.total_elapsed_ms,
        vtk_path=vtk_p,
        raw_solution=sol,
    )


def _tet_signed_vol6(
    nodes: dict[int, tuple[float, float, float]],
    c4: Sequence[int],
) -> float:
    x0, y0, z0 = nodes[c4[0]]
    x1, y1, z1 = nodes[c4[1]]
    x2, y2, z2 = nodes[c4[2]]
    x3, y3, z3 = nodes[c4[3]]
    ax, ay, az = x1 - x0, y1 - y0, z1 - z0
    bx, by, bz = x2 - x0, y2 - y0, z2 - z0
    cx, cy, cz = x3 - x0, y3 - y0, z3 - z0
    return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)


def _fix_c3d10_ccx_order(
    nodes: dict[int, tuple[float, float, float]],
    conn10: Sequence[int],
) -> list[int]:
    """Ensure positive Jacobian and swap Gmsh 8<->9 for CalculiX C3D10 ordering."""
    n = [int(v) for v in conn10]
    if _tet_signed_vol6(nodes, n[:4]) < 0.0:
        # Swap corners 1 and 2 + corresponding mid-edge nodes (4<->6, 8<->9)
        n[1], n[2] = n[2], n[1]
        n[4], n[6] = n[6], n[4]
        n[8], n[9] = n[9], n[8]
    # Gmsh C3D10 nodes 8,9 correspond to edge (2,3),(0,3) vs CalculiX edge (0,3),(1,3) -> swap 8<->9
    n[8], n[9] = n[9], n[8]
    return n


def _parse_ccx_frd_fields(frd_path: Path) -> tuple[float, float]:
    """Return ``(max_temp_K, max_node_vm_Pa)`` from a CalculiX ``.frd`` file."""
    max_t = 293.15
    max_vm = 0.0
    if not frd_path.is_file():
        return max_t, max_vm

    block = ""
    for raw in frd_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "NDTEMP" in raw:
            block = "T"
            continue
        if "STRESS" in raw and raw.startswith(" -4"):
            block = "S"
            continue
        if raw.startswith(" -3"):
            block = ""
            continue
        if raw.startswith(" -1"):
            if block == "T":
                val = raw[13:25].strip()
                if val:
                    max_t = max(max_t, float(val))
            elif block == "S" and len(raw) >= 85:
                vals = [float(raw[13 + 12 * k : 25 + 12 * k]) for k in range(6)]
                vm = _von_mises_3d(vals[0], vals[1], vals[2], vals[3], vals[5], vals[4])
                max_vm = max(max_vm, vm)
    return max_t, max_vm


def cross_validate_against_calculix(
    benchmark: Literal["thick_cylinder", "nozzle"],
    *,
    output_dir: str | os.PathLike[str],
    material_id: MaterialId = MaterialId.AL_6061_T6,
    chamber_pressure_Pa: float = 10.0e6,
    hot_wall_htc_W_m2K: float = 3000.0,
    hot_wall_temp_K: float = 1000.0,
    ambient_htc_W_m2K: float = 500.0,
    ambient_temp_K: float = 300.0,
    couple_thermal_strain: bool = False,
    db_path: str | os.PathLike[str] | None = None,
) -> CrossValidationBenchmarkResult:
    """Cross-validate native Rust voxel FEM against live CalculiX ``C3D10`` (<3% target)."""
    if SparseField is None or SdfNode is None:
        raise RuntimeError("SparseField unavailable; rebuild polecat_core.")

    work_dir = Path(output_dir) / benchmark
    work_dir.mkdir(parents=True, exist_ok=True)
    mat = get_material_props(material_id, 0.5 * (hot_wall_temp_K + ambient_temp_K), db_path=db_path)

    # 1. Build identical benchmark solid in both SDF and Gmsh OCC
    r_i = 0.020
    r_o = 0.036
    z_lo = -0.040
    z_hi = 0.040
    r_throat = 0.012
    r_exit = 0.024
    noz_pts_z: list[float] = []
    noz_pts_r: list[float] = []

    if benchmark == "thick_cylinder":
        sdf_node = SdfNode.cylinder(r_o, z_hi - z_lo).subtract(
            SdfNode.cylinder(r_i, (z_hi - z_lo) + 0.02)
        )
        field = SparseField.from_sdf(sdf_node, voxel_size_mm=0.50, padding_voxels=3.0)
        fix_mode: FixMode = "axial_roller_both_ends"
        base_cell_mm = 2.8
    else:
        # Smooth converging-diverging nozzle wall (`wall_t = 12 mm` radial, axial [-0.040, +0.040])
        n_prof = 17
        wall_t = 0.012
        noz_pts_z = [z_lo + (z_hi - z_lo) * (k / (n_prof - 1)) for k in range(n_prof)]
        noz_pts_r = []
        for zp in noz_pts_z:
            if zp <= 0.0:
                u = (zp - z_lo) / (0.0 - z_lo)
                noz_pts_r.append(r_i - (r_i - r_throat) * (0.5 - 0.5 * math.cos(math.pi * u)))
            else:
                u = zp / z_hi
                noz_pts_r.append(
                    r_throat + (r_exit - r_throat) * (0.5 - 0.5 * math.cos(math.pi * u))
                )
        outer_sdf = SdfNode.revolved_profile(
            noz_pts_z,
            [r + wall_t for r in noz_pts_r],
            wall_thickness_m=None,
            interpolation="linear",
        )
        inner_z = [z_lo - 0.01, *noz_pts_z, z_hi + 0.01]
        inner_r = [noz_pts_r[0], *noz_pts_r, noz_pts_r[-1]]
        inner_sdf = SdfNode.revolved_profile(
            inner_z,
            inner_r,
            wall_thickness_m=None,
            interpolation="linear",
        )
        sdf_node = outer_sdf.subtract(inner_sdf)
        field = SparseField.from_sdf(sdf_node, voxel_size_mm=0.50, padding_voxels=3.0)
        fix_mode = "axial_roller_both_ends"
        base_cell_mm = 2.6

    eval_temp = 0.5 * (hot_wall_temp_K + ambient_temp_K)
    native_res = solve_native_voxel_fem(
        field,
        material_id=material_id,
        couple_thermal_strain=couple_thermal_strain,
        base_cell_size_mm=base_cell_mm,
        octree_levels=1,
        sub_voxel_div=3,
        hot_wall_htc_W_m2K=hot_wall_htc_W_m2K,
        hot_wall_temp_K=hot_wall_temp_K,
        ambient_htc_W_m2K=ambient_htc_W_m2K,
        ambient_temp_K=ambient_temp_K,
        chamber_pressure_Pa=chamber_pressure_Pa,
        material_temp_K=eval_temp,
        insulate_axial_ends=True,
        apply_pressure_to_axial_caps=False,
        fix_mode=fix_mode,
        output_vtk_path=work_dir / "native_voxel_fem.vtk",
        db_path=db_path,
    )

    # 2. Build matching Gmsh OCC quadratic C3D10 mesh & exact *DLOAD/*FILM CalculiX deck
    t_ccx0 = time.perf_counter()
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(f"polecat_xval_{benchmark}")

        if benchmark == "thick_cylinder":
            out_cyl = gmsh.model.occ.addCylinder(0.0, 0.0, z_lo, 0.0, 0.0, z_hi - z_lo, r_o)
            in_cyl = gmsh.model.occ.addCylinder(
                0.0, 0.0, z_lo - 0.005, 0.0, 0.0, (z_hi - z_lo) + 0.010, r_i
            )
            gmsh.model.occ.cut([(3, out_cyl)], [(3, in_cyl)])
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.0032)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.0040)
        else:
            wall_t = 0.012
            p_in = [
                gmsh.model.occ.addPoint(r, 0.0, z)
                for z, r in zip(noz_pts_z, noz_pts_r, strict=True)
            ]
            p_out = [
                gmsh.model.occ.addPoint(r + wall_t, 0.0, z)
                for z, r in zip(reversed(noz_pts_z), reversed(noz_pts_r), strict=True)
            ]
            pts = p_in + p_out
            lines = [
                gmsh.model.occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))
            ]
            wire = gmsh.model.occ.addCurveLoop(lines)
            face = gmsh.model.occ.addPlaneSurface([wire])
            gmsh.model.occ.revolve([(2, face)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0 * math.pi)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.0032)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.0040)

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)

        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        nodes: dict[int, tuple[float, float, float]] = {
            int(ntags[i]): (
                float(ncoords[3 * i]),
                float(ncoords[3 * i + 1]),
                float(ncoords[3 * i + 2]),
            )
            for i in range(len(ntags))
        }

        etypes, etags, enodes = gmsh.model.mesh.getElements(3)
        tet_tags: list[int] = []
        tet_conn_raw: list[int] = []
        for etype, et_arr, en_arr in zip(etypes, etags, enodes, strict=True):
            if int(etype) == 11:
                tet_tags = [int(t) for t in et_arr]
                tet_conn_raw = [int(n) for n in en_arr]
                break
        if not tet_tags:
            raise RuntimeError(f"Expected quadratic tets (type 11), got {etypes}")

        # Classify boundary surfaces (Dim 2) for exact *DLOAD and *FILM face selection
        inner_tris: set[frozenset[int]] = set()
        outer_tris: set[frozenset[int]] = set()
        for dim, tag in gmsh.model.getEntities(2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
            if abs(zmax - zmin) < 1.0e-5 and (
                abs(zmin - z_lo) < 5.0e-4 or abs(zmin - z_hi) < 5.0e-4
            ):
                continue
            r_box_max = max(abs(xmin), abs(xmax), abs(ymin), abs(ymax))
            if benchmark == "thick_cylinder":
                is_inner = r_box_max <= r_i + 1.0e-3
                is_outer = r_box_max >= r_o - 1.0e-3
            else:
                z_mid = 0.5 * (zmin + zmax)
                # Interpolate inner contour radius at z_mid
                idx = min(
                    range(len(noz_pts_z) - 1),
                    key=lambda k: abs(0.5 * (noz_pts_z[k] + noz_pts_z[k + 1]) - z_mid),
                )
                r_in_mid = 0.5 * (noz_pts_r[idx] + noz_pts_r[idx + 1])
                stypes, _, snodes = gmsh.model.mesh.getElements(2, tag)
                for stype, sn_arr in zip(stypes, snodes, strict=True):
                    stride = 6 if int(stype) == 9 else 3
                    for j in range(0, len(sn_arr), stride):
                        tri_c = frozenset(int(sn_arr[j + c]) for c in range(3))
                        cx = sum(nodes[n][0] for n in tri_c) / 3.0
                        cy = sum(nodes[n][1] for n in tri_c) / 3.0
                        r_tri = math.hypot(cx, cy)
                        if r_tri <= r_in_mid + 4.0e-3:
                            inner_tris.add(tri_c)
                        else:
                            outer_tris.add(tri_c)
                continue

            stypes, _, snodes = gmsh.model.mesh.getElements(2, tag)
            for stype, sn_arr in zip(stypes, snodes, strict=True):
                stride = 6 if int(stype) == 9 else 3
                for j in range(0, len(sn_arr), stride):
                    tri_c = frozenset(int(sn_arr[j + c]) for c in range(3))
                    if is_inner:
                        inner_tris.add(tri_c)
                    elif is_outer:
                        outer_tris.add(tri_c)
    finally:
        gmsh.finalize()

    fixed_tets: list[tuple[int, list[int]]] = []
    inner_faces: list[tuple[int, int]] = []
    outer_faces: list[tuple[int, int]] = []
    face_corners = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))

    for idx, _eid in enumerate(tet_tags):
        new_eid = idx + 1
        c10 = _fix_c3d10_ccx_order(nodes, tet_conn_raw[10 * idx : 10 * idx + 10])
        fixed_tets.append((new_eid, c10))
        for f_idx, (a, b, c) in enumerate(face_corners, start=1):
            tri_key = frozenset((c10[a], c10[b], c10[c]))
            if tri_key in inner_tris:
                inner_faces.append((new_eid, f_idx))
            elif tri_key in outer_tris:
                outer_faces.append((new_eid, f_idx))

    job_name = f"ccx_{benchmark}"
    inp_path = work_dir / f"{job_name}.inp"
    lines = ["*HEADING", f"Polecat Stage 32 XVal {benchmark}", "*NODE, NSET=NALL"]
    for nid, (x, y, z) in sorted(nodes.items()):
        lines.append(f"{nid}, {x:.8e}, {y:.8e}, {z:.8e}")

    lines.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    for eid, c10 in fixed_tets:
        lines.append(f"{eid}, " + ", ".join(str(v) for v in c10))

    lines.extend(
        [
            "*MATERIAL, NAME=POLECAT_MAT",
            "*ELASTIC",
            f"{mat.youngs_modulus_Pa:.6e}, {mat.poisson_ratio:.4f}",
            "*CONDUCTIVITY",
            f"{mat.thermal_conductivity_W_mK:.4f}",
            "*SPECIFIC HEAT",
            f"{mat.specific_heat_J_kgK:.2f}",
            "*DENSITY",
            f"{mat.density_kg_m3:.2f}",
        ]
    )
    if couple_thermal_strain:
        lines.extend(["*EXPANSION, ZERO=293.15", f"{mat.thermal_expansion_per_K:.6e}"])
    lines.extend(
        [
            "*SOLID SECTION, ELSET=EALL, MATERIAL=POLECAT_MAT",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            "NALL, 293.15",
            "*STEP",
            "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE",
            "1.0, 1.0",
            "*BOUNDARY",
        ]
    )

    if fix_mode == "axial_roller_both_ends":
        z_ends = sorted(
            nid for nid, (_, _, z) in nodes.items() if abs(z - z_lo) < 3e-4 or abs(z - z_hi) < 3e-4
        )
        pin_x = sorted(nid for nid, (x, y, _) in nodes.items() if abs(x) < 3e-4 and abs(y) > 0.01)
        pin_y = sorted(nid for nid, (x, y, _) in nodes.items() if abs(y) < 3e-4 and abs(x) > 0.01)
        for nid in z_ends:
            lines.append(f"{nid}, 3, 3, 0.0")
        for nid in pin_x:
            lines.append(f"{nid}, 1, 1, 0.0")
        for nid in pin_y:
            lines.append(f"{nid}, 2, 2, 0.0")
    else:
        fix_z = sorted(nid for nid, (_, _, z) in nodes.items() if z <= z_lo + 4.0e-4)
        for nid in fix_z:
            lines.append(f"{nid}, 1, 3, 0.0")

    if inner_faces:
        lines.append("*DLOAD")
        for eid, fidx in inner_faces:
            lines.append(f"{eid}, P{fidx}, {chamber_pressure_Pa:.6e}")

    lines.append("*FILM")
    for eid, fidx in inner_faces:
        lines.append(f"{eid}, F{fidx}, {hot_wall_temp_K:.2f}, {hot_wall_htc_W_m2K:.2f}")
    for eid, fidx in outer_faces:
        lines.append(f"{eid}, F{fidx}, {ambient_temp_K:.2f}, {ambient_htc_W_m2K:.2f}")

    lines.extend(
        [
            "*NODE FILE",
            "U, NT",
            "*EL FILE",
            "S",
            "*NODE PRINT, NSET=NALL",
            "U",
            "*EL PRINT, ELSET=EALL",
            "S",
            "*END STEP",
        ]
    )
    inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ccx_bin, env = find_ccx_binary()
    proc = subprocess.run(
        [ccx_bin, "-i", job_name],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CalculiX ccx failed (rc={proc.returncode}): {proc.stdout[-400:]} {proc.stderr[-400:]}"
        )

    dat_path = work_dir / f"{job_name}.dat"
    frd_path = work_dir / f"{job_name}.frd"
    vm_dat, _, u_max_ccx, _ = parse_calculix_diagnostics(dat_path, nodes, frd_path=frd_path)
    ccx_temp_max, vm_frd = _parse_ccx_frd_fields(frd_path)
    ccx_vm_max = vm_frd if vm_frd > 0.0 else vm_dat
    ccx_elapsed_ms = (time.perf_counter() - t_ccx0) * 1000.0

    stress_diff_pct = 100.0 * abs(native_res.S_vm_max_Pa - ccx_vm_max) / max(1.0, ccx_vm_max)
    temp_diff_pct = 100.0 * abs(native_res.max_temp_K - ccx_temp_max) / max(1.0, ccx_temp_max)
    disp_diff_pct = 100.0 * abs(native_res.max_displacement_m - u_max_ccx) / max(1.0e-12, u_max_ccx)
    within_3 = stress_diff_pct < 3.0 and temp_diff_pct < 3.0 and disp_diff_pct < 3.0

    return CrossValidationBenchmarkResult(
        benchmark=benchmark,
        material_id=material_id,
        native_S_vm_max_Pa=native_res.S_vm_max_Pa,
        calculix_S_vm_max_Pa=ccx_vm_max,
        stress_rel_diff_pct=stress_diff_pct,
        native_max_temp_K=native_res.max_temp_K,
        calculix_max_temp_K=ccx_temp_max,
        temp_rel_diff_pct=temp_diff_pct,
        native_max_disp_m=native_res.max_displacement_m,
        calculix_max_disp_m=u_max_ccx,
        disp_rel_diff_pct=disp_diff_pct,
        within_3pct=within_3,
        native_elapsed_ms=native_res.elapsed_ms,
        calculix_elapsed_ms=ccx_elapsed_ms,
        calculix_tet10_elements=len(fixed_tets),
        native_cells=native_res.cell_count,
    )
