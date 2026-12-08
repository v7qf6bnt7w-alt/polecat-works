"""Stage 30: Hybrid B-Rep + Custom Rust SDF Compiler & Gmsh/CalculiX Volumetric Bridge.

Unifies:
1. Rust SDF organic/thermal engine hardware (regenerative cooling jacket + manifolds,
   TPMS porous injector core, lattice gimbal stiffener frame) with parallel narrow-band DFM.
2. Precision ``build123d`` AP214 B-Rep CNC interfaces (bolted flange, AS568 O-ring gland,
   ISO metric threaded coolant port boss).
3. Direct Dual-Contouring watertight ``.stl`` -> ``Gmsh`` tetrahedral volume mesh ->
   ``CalculiX`` coupled thermal-structural FEA execution.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import zipfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Final

import build123d as bd
import gmsh

from polecat_rt.cad_bridge.generator import CADAssemblyResult, generate_motor_cad
from polecat_rt.cad_bridge.voxel_kernel import (
    TpmsKind,
    build_gimbal_truss_lattice,
    build_regen_cooling_jacket_sdf,
    build_tpms_injector_core_sdf,
)
from polecat_rt.config import EngineState, MaterialId
from polecat_rt.database import get_material_props
from polecat_rt.external_solvers.native_solver import (
    FeaEngine,
    NativeVoxelFemResult,
    solve_native_voxel_fem,
)
from polecat_rt.external_solvers.structural_check import find_ccx_binary, parse_calculix_diagnostics
from polecat_rt.geom_sdf import (
    ExtractedMeshProtocol,
    SdfDfmReportProtocol,
    SdfNode,
    SparseField,
    build_revolved_nozzle_sdf,
)

__all__ = [
    "CncInterfaceBrepResult",
    "GeometryKernel",
    "HybridCompilationResult",
    "HybridManufacturingBundle",
    "SdfCalculixFeaResult",
    "build_cnc_interface_brep_parts",
    "compile_hybrid_engine",
    "export_hybrid_manufacturing_bundle",
    "run_sdf_gmsh_calculix_fea",
]

_M_TO_MM: Final[float] = 1.0e3


class GeometryKernel(StrEnum):
    """Selectable geometry compilation kernel in the Polecat Works GUI & API."""

    HYBRID_POLECAT_SDF_BREP = "HYBRID_POLECAT_SDF_BREP"
    PURE_POLECAT_SDF = "PURE_POLECAT_SDF"
    CLASSIC_BREP = "CLASSIC_BREP"


@dataclass(frozen=True, slots=True)
class CncInterfaceBrepResult:
    """Precision ``build123d`` AP214 B-Rep CNC interface solids."""

    flange_step_path: Path
    oring_gland_step_path: Path
    threaded_port_step_path: Path
    assembly_step_path: Path
    part_count: int


@dataclass(frozen=True, slots=True)
class SdfCalculixFeaResult:
    """Results of direct Dual-Contouring STL -> Gmsh C3D4 -> CalculiX thermo-structural FEA."""

    inp_path: Path
    dat_path: Path
    frd_path: Path
    tet_node_count: int
    tet_element_count: int
    S_vm_max_Pa: float
    max_radial_deflection_m: float
    max_displacement_m: float
    max_temp_K: float
    allowable_stress_Pa: float
    margin_of_safety: float
    converged: bool
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class HybridCompilationResult:
    """Unified outputs of Stage 30 compilation across Hybrid, Pure SDF, or Classic B-Rep."""

    kernel: GeometryKernel
    output_dir: Path
    sdf_stl_paths: dict[str, Path] = field(default_factory=dict)
    overhang_glb_paths: dict[str, Path] = field(default_factory=dict)
    step_paths: dict[str, Path] = field(default_factory=dict)
    dfm_reports: dict[str, dict[str, object]] = field(default_factory=dict)
    primary_mesh: ExtractedMeshProtocol | None = None
    primary_dfm: SdfDfmReportProtocol | None = None
    fea_result: SdfCalculixFeaResult | None = None
    native_fea_result: NativeVoxelFemResult | None = None
    classic_cad: CADAssemblyResult | None = None
    dfm_passed: bool = True
    compile_elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class HybridManufacturingBundle:
    """Packaged `.zip` manufacturing release containing SDF STL/GLB, AP214 STEP & reports."""

    bundle_dir: Path
    zip_path: Path
    manifest_path: Path
    file_count: int


def _export_step_solid(shape: bd.Solid, path: Path, label: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = bd.Compound(children=[shape], label=label)
    bd.export_step(comp, str(path))
    return path


def build_cnc_interface_brep_parts(
    *,
    output_dir: str | os.PathLike[str],
    r_inner_m: float = 0.026,
    r_outer_m: float = 0.0324,
    z_flange_m: float = -0.070,
) -> CncInterfaceBrepResult:
    """Generate precision CNC AP214 ``.step`` interfaces via ``build123d``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r_in_mm = r_inner_m * _M_TO_MM
    r_out_mm = r_outer_m * _M_TO_MM
    r_flange_mm = r_out_mm + 14.0
    flange_h_mm = 10.0
    z_flange_mm = z_flange_m * _M_TO_MM

    # 1. Bolted Mounting Flange with 8x M5 bolt pattern + rabbet register
    bolt_r_mm = 0.5 * (r_out_mm + r_flange_mm)
    with bd.BuildPart() as bp_flange:
        with bd.BuildSketch(bd.Plane.XY.offset(z_flange_mm - flange_h_mm)):
            bd.Circle(r_flange_mm)
            bd.Circle(r_in_mm, mode=bd.Mode.SUBTRACT)
            for idx in range(8):
                ang = math.radians(idx * 45.0)
                with bd.Locations((bolt_r_mm * math.cos(ang), bolt_r_mm * math.sin(ang))):
                    bd.Circle(2.75, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=flange_h_mm)
    assert bp_flange.part is not None
    flange_solid = bp_flange.part.solid()
    flange_solid.label = "CNC_Mounting_Flange"

    # 2. AS568 O-Ring Face Seal Retainer Gland Ring (2.62 mm groove cross-section)
    gland_mid_mm = r_in_mm + 4.0
    with bd.BuildPart() as bp_gland:
        with bd.BuildSketch(bd.Plane.XY.offset(z_flange_mm)):
            bd.Circle(r_out_mm + 2.0)
            bd.Circle(r_in_mm, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=6.0)
        with bd.BuildSketch(bd.Plane.XY.offset(z_flange_mm + 4.1)):
            bd.Circle(gland_mid_mm + 1.8)
            bd.Circle(gland_mid_mm - 1.8, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=1.9, mode=bd.Mode.SUBTRACT)
    assert bp_gland.part is not None
    gland_solid = bp_gland.part.solid()
    gland_solid.label = "CNC_AS568_ORing_Gland"

    # 3. ISO Metric M12x1.25 Coolant Manifold Boss (tap minor bore + hex flats)
    with bd.BuildPart() as bp_port:
        with bd.BuildSketch(bd.Plane.XY.offset(z_flange_mm + 12.0)):
            bd.RegularPolygon(radius=11.0, side_count=6)
            bd.Circle(5.375, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=14.0)
    assert bp_port.part is not None
    port_solid = bp_port.part.solid().translate((r_out_mm + 12.0, 0.0, 0.0))
    port_solid.label = "CNC_ISO_M12_Coolant_Port"

    flange_path = _export_step_solid(
        flange_solid, out_dir / "cnc_mounting_flange.step", "CNC_Mounting_Flange"
    )
    gland_path = _export_step_solid(
        gland_solid, out_dir / "cnc_oring_gland.step", "CNC_AS568_ORing_Gland"
    )
    port_path = _export_step_solid(
        port_solid, out_dir / "cnc_iso_threaded_port.step", "CNC_ISO_M12_Coolant_Port"
    )

    asm_path = out_dir / "cnc_interfaces_assembly.step"
    asm_comp = bd.Compound(
        children=[flange_solid, gland_solid, port_solid],
        label="Polecat_CNC_Interfaces",
    )
    bd.export_step(asm_comp, str(asm_path))

    return CncInterfaceBrepResult(
        flange_step_path=flange_path,
        oring_gland_step_path=gland_path,
        threaded_port_step_path=port_path,
        assembly_step_path=asm_path,
        part_count=3,
    )


def _tet_vol6(
    nodes: dict[int, tuple[float, float, float]],
    conn: list[int],
) -> float:
    x0, y0, z0 = nodes[conn[0]]
    x1, y1, z1 = nodes[conn[1]]
    x2, y2, z2 = nodes[conn[2]]
    x3, y3, z3 = nodes[conn[3]]
    ax, ay, az = x1 - x0, y1 - y0, z1 - z0
    bx, by, bz = x2 - x0, y2 - y0, z2 - z0
    cx, cy, cz = x3 - x0, y3 - y0, z3 - z0
    return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)


def _parse_frd_max_temp_k(frd_path: Path) -> float:
    if not frd_path.is_file():
        return 293.15
    max_t = 293.15
    in_nt = False
    for raw in frd_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "NDTEMP" in raw or " 100CL" in raw:
            in_nt = "NDTEMP" in raw
            continue
        if in_nt and raw.startswith(" -3"):
            in_nt = False
            continue
        if in_nt and raw.startswith(" -1"):
            val_str = raw[13:25].strip()
            if val_str:
                max_t = max(max_t, float(val_str))
    return max_t


def run_sdf_gmsh_calculix_fea(
    *,
    stl_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    r_inner_m: float = 0.022,
    r_outer_m: float = 0.028,
    z_min_m: float = -0.040,
    z_max_m: float = 0.040,
    chamber_pressure_Pa: float = 5.0e6,
    inner_wall_temp_K: float = 680.0,
    outer_wall_temp_K: float = 340.0,
    material_id: MaterialId = MaterialId.INCONEL_625,
    db_path: str | os.PathLike[str] | None = None,
) -> SdfCalculixFeaResult:
    """Pipe a watertight Dual-Contouring ``.stl`` into ``Gmsh`` -> ``CalculiX`` coupled FEA."""
    t0 = time.perf_counter()
    stl_file = Path(stl_path)
    if not stl_file.is_file():
        raise FileNotFoundError(f"Watertight SDF STL not found: {stl_file}")

    work_dir = Path(output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    job_name = "sdf_thermo_struct"
    inp_path = work_dir / f"{job_name}.inp"

    mat_props = get_material_props(
        material_id,
        0.5 * (inner_wall_temp_K + outer_wall_temp_K),
        db_path=db_path,
    )

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("polecat_sdf_fea")
        gmsh.merge(str(stl_file))
        surfaces = gmsh.model.getEntities(2)
        if not surfaces:
            raise RuntimeError("Gmsh failed to import STL boundary surface")
        sl = gmsh.model.geo.addSurfaceLoop([tag for _, tag in surfaces])
        gmsh.model.geo.addVolume([sl])
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.model.mesh.generate(3)

        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        etypes, etags, enodes = gmsh.model.mesh.getElements(3)
        if not etags:
            raise RuntimeError("Gmsh failed to tetrahedralize Dual Contouring STL")

        # Locate linear 4-node tetrahedron block (type == 4)
        tet_tags: list[int] = []
        tet_conn: list[int] = []
        for etype, et_arr, en_arr in zip(etypes, etags, enodes, strict=True):
            if int(etype) == 4:
                tet_tags = [int(t) for t in et_arr]
                tet_conn = [int(n) for n in en_arr]
                break
        if not tet_tags:
            raise RuntimeError(f"Expected C3D4 elements (type 4), got types={etypes}")

        nodes: dict[int, tuple[float, float, float]] = {
            int(ntags[i]): (
                float(ncoords[3 * i]),
                float(ncoords[3 * i + 1]),
                float(ncoords[3 * i + 2]),
            )
            for i in range(len(ntags))
        }
    finally:
        gmsh.finalize()

    wall_t = max(1.0e-3, r_outer_m - r_inner_m)
    tol_r = min(0.8e-3, 0.25 * wall_t)
    z_fix_cut = z_min_m + min(2.0e-3, 0.08 * (z_max_m - z_min_m))

    fix_nodes = sorted(nid for nid, (_, _, z) in nodes.items() if z <= z_fix_cut)
    if len(fix_nodes) < 6:
        sorted_z = sorted(nodes.items(), key=lambda kv: kv[1][2])
        fix_nodes = [nid for nid, _ in sorted_z[: max(6, len(sorted_z) // 20)]]

    inner_nodes = sorted(
        nid for nid, (x, y, _) in nodes.items() if math.hypot(x, y) <= r_inner_m + tol_r
    )
    outer_nodes = sorted(
        nid for nid, (x, y, _) in nodes.items() if math.hypot(x, y) >= r_outer_m - tol_r
    )

    lines = ["*HEADING", "Polecat Rust SDF Coupled Thermo-Structural FEA", "*NODE, NSET=NALL"]
    for nid, (x, y, z) in sorted(nodes.items()):
        lines.append(f"{nid}, {x:.8e}, {y:.8e}, {z:.8e}")

    lines.append("*ELEMENT, TYPE=C3D4, ELSET=EALL")
    valid_tet_count = 0
    for idx, _eid in enumerate(tet_tags):
        c = tet_conn[4 * idx : 4 * idx + 4]
        v6 = _tet_vol6(nodes, c)
        if abs(v6) <= 1.0e-18:
            continue
        if v6 < 0.0:
            c = [c[0], c[2], c[1], c[3]]
        valid_tet_count += 1
        lines.append(f"{valid_tet_count}, {c[0]}, {c[1]}, {c[2]}, {c[3]}")

    def _emit_nset(name: str, ids: list[int]) -> None:
        lines.append(f"*NSET, NSET={name}")
        for i in range(0, len(ids), 16):
            lines.append(", ".join(str(n) for n in ids[i : i + 16]))

    _emit_nset("NFIX", fix_nodes)
    _emit_nset("NINNER", inner_nodes)
    _emit_nset("NOUTER", outer_nodes)

    lines.extend(
        [
            "*MATERIAL, NAME=POLECAT_MAT",
            "*ELASTIC",
            f"{mat_props.youngs_modulus_Pa:.6e}, {mat_props.poisson_ratio:.4f}",
            "*EXPANSION, ZERO=293.15",
            f"{mat_props.thermal_expansion_per_K:.6e}",
            "*CONDUCTIVITY",
            f"{mat_props.thermal_conductivity_W_mK:.4f}",
            "*SPECIFIC HEAT",
            f"{mat_props.specific_heat_J_kgK:.2f}",
            "*DENSITY",
            f"{mat_props.density_kg_m3:.2f}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=POLECAT_MAT",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            "NALL, 293.15",
            "*STEP",
            "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE",
            "1.0, 1.0",
            "*BOUNDARY",
            "NFIX, 1, 3, 0.0",
            f"NINNER, 11, 11, {inner_wall_temp_K:.2f}",
            f"NOUTER, 11, 11, {outer_wall_temp_K:.2f}",
            "*CLOAD",
        ]
    )

    area_in = 2.0 * math.pi * r_inner_m * max(1.0e-3, z_max_m - z_min_m)
    f_per_node = chamber_pressure_Pa * area_in / max(1, len(inner_nodes))
    for nid in inner_nodes:
        x, y, _ = nodes[nid]
        rad = max(1.0e-6, math.hypot(x, y))
        lines.append(f"{nid}, 1, {f_per_node * x / rad:.6e}")
        lines.append(f"{nid}, 2, {f_per_node * y / rad:.6e}")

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
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CalculiX ccx failed (rc={proc.returncode}): {proc.stdout[-400:]} {proc.stderr[-400:]}"
        )

    dat_path = work_dir / f"{job_name}.dat"
    frd_path = work_dir / f"{job_name}.frd"
    vm_max, dr_max, u_max, _ = parse_calculix_diagnostics(dat_path, nodes, frd_path=frd_path)
    max_temp = _parse_frd_max_temp_k(frd_path)
    allow_pa = mat_props.yield_strength_Pa
    margin = (allow_pa - vm_max) / max(1.0, vm_max)

    return SdfCalculixFeaResult(
        inp_path=inp_path,
        dat_path=dat_path,
        frd_path=frd_path,
        tet_node_count=len(nodes),
        tet_element_count=valid_tet_count,
        S_vm_max_Pa=vm_max,
        max_radial_deflection_m=dr_max,
        max_displacement_m=u_max,
        max_temp_K=max_temp,
        allowable_stress_Pa=allow_pa,
        margin_of_safety=margin,
        converged=True,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _export_sdf_part(
    node: object,
    *,
    name: str,
    out_dir: Path,
    voxel_size_mm: float,
    max_overhang_angle_deg: float,
    min_wall_mm: float,
    build_dir: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[Path, Path, ExtractedMeshProtocol, SdfDfmReportProtocol]:
    assert SparseField is not None
    field = SparseField.from_sdf(node, voxel_size_mm=voxel_size_mm, padding_voxels=4.0)  # type: ignore[arg-type]
    dfm = field.analyze_dfm(
        build_dir=build_dir,
        max_overhang_angle_deg=max_overhang_angle_deg,
        min_wall_mm=min_wall_mm,
    )
    mesh = field.extract_mesh()
    stl_path = out_dir / f"{name}.stl"
    glb_path = out_dir / f"{name}_overhang.glb"
    mesh.export_stl(stl_path)
    mesh.export_overhang_glb(
        glb_path,
        build_dir=build_dir,
        max_overhang_angle_deg=max_overhang_angle_deg,
    )
    return stl_path, glb_path, mesh, dfm


def _build_drained_regen_chamber_sdf(
    *,
    n_channels: int,
    cutaway_270: bool = False,
) -> object:
    if SdfNode is None:
        raise RuntimeError("SdfNode is unavailable; rebuild polecat_core.")
    axial_z = [-0.055, -0.030, -0.010, 0.010, 0.035, 0.060]
    r_inner = [0.024, 0.024, 0.022, 0.015, 0.021, 0.026]
    ch_w = [0.0028, 0.0028, 0.0024, 0.0020, 0.0026, 0.0030]
    ch_h = [0.0024, 0.0024, 0.0022, 0.0020, 0.0022, 0.0024]
    helix_deg = [18.0, 26.0, 32.0, 36.0, 26.0, 16.0]

    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        axial_z,
        r_inner,
        n_channels=n_channels,
        channel_width_m=ch_w,
        channel_height_m=ch_h,
        inner_liner_thickness_m=0.0020,
        outer_closeout_thickness_m=0.0024,
        helix_angle_deg=helix_deg,
        inlet_manifold_width_m=0.007,
        inlet_manifold_height_m=0.0030,
        outlet_manifold_width_m=0.007,
        outlet_manifold_height_m=0.0030,
        manifold_blend_m=0.0007,
        channel_fillet_m=0.00025,
    )

    # Drill opposing radial inlet & outlet drain ports into manifolds so powder drains cleanly
    port_in = (
        SdfNode.cylinder(0.0032, 0.014)
        .rotate_xyz(0.0, 0.5 * math.pi, 0.0)
        .translate(0.029, 0.0, -0.0515)
    )
    port_out = (
        SdfNode.cylinder(0.0032, 0.014)
        .rotate_xyz(0.0, 0.5 * math.pi, 0.0)
        .translate(-0.031, 0.0, 0.0565)
    )
    jacket_sdf = jacket_sdf.subtract(port_in).subtract(port_out)
    if cutaway_270:
        cut_box = SdfNode.box_primitive(0.10, 0.10, 0.20).translate(0.05, 0.05, 0.0)
        jacket_sdf = jacket_sdf.subtract(cut_box)
    return jacket_sdf


def compile_hybrid_engine(
    *,
    kernel: GeometryKernel = GeometryKernel.HYBRID_POLECAT_SDF_BREP,
    fea_engine: FeaEngine = FeaEngine.CALCULIX_TET10,
    output_dir: str | os.PathLike[str] = "outputs/hybrid_compiler",
    voxel_size_mm: float = 0.90,
    n_channels: int = 24,
    tpms_type: TpmsKind = "gyroid",
    min_wall_mm: float = 0.70,
    max_overhang_angle_deg: float = 45.0,
    run_calculix_fea: bool = True,
    chamber_pressure_Pa: float = 5.0e6,
    material_id: MaterialId = MaterialId.INCONEL_625,
    state: EngineState | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> HybridCompilationResult:
    """Compile complete engine hardware under Hybrid SDF+B-Rep, Pure SDF, or Classic B-Rep."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stl_paths: dict[str, Path] = {}
    glb_paths: dict[str, Path] = {}
    step_paths: dict[str, Path] = {}
    dfm_reports: dict[str, dict[str, object]] = {}
    primary_mesh: ExtractedMeshProtocol | None = None
    primary_dfm: SdfDfmReportProtocol | None = None
    fea_result: SdfCalculixFeaResult | None = None
    native_fea_result: NativeVoxelFemResult | None = None
    classic_cad: CADAssemblyResult | None = None

    if kernel == GeometryKernel.CLASSIC_BREP:
        if state is None:
            brep = build_cnc_interface_brep_parts(output_dir=out_dir / "brep_parts")
            step_paths["mounting_flange"] = brep.flange_step_path
            step_paths["oring_gland"] = brep.oring_gland_step_path
            step_paths["iso_threaded_port"] = brep.threaded_port_step_path
            step_paths["interfaces_assembly"] = brep.assembly_step_path
        else:
            classic_cad = generate_motor_cad(
                state,
                output_dir=out_dir / "classic_cad",
                db_path=db_path,
            )
            step_paths["casing"] = classic_cad.casing.step_path
            step_paths["nozzle"] = classic_cad.nozzle.step_path
            step_paths["forward_bulkhead"] = classic_cad.forward_bulkhead.step_path
            step_paths["aft_ring"] = classic_cad.aft_ring.step_path
            step_paths["assembly"] = classic_cad.assembly_step_path

        return HybridCompilationResult(
            kernel=kernel,
            output_dir=out_dir,
            step_paths=step_paths,
            classic_cad=classic_cad,
            dfm_passed=True,
            compile_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    assert SdfNode is not None
    assert SparseField is not None
    sdf_dir = out_dir / "sdf_parts"
    sdf_dir.mkdir(parents=True, exist_ok=True)

    # 1. Regeneratively cooled chamber/nozzle (SDF)
    regen_sdf = _build_drained_regen_chamber_sdf(n_channels=n_channels, cutaway_270=False)
    r_stl, r_glb, r_mesh, r_dfm = _export_sdf_part(
        regen_sdf,
        name="regen_chamber_jacket",
        out_dir=sdf_dir,
        voxel_size_mm=voxel_size_mm,
        max_overhang_angle_deg=max_overhang_angle_deg,
        min_wall_mm=min_wall_mm,
    )
    stl_paths["regen_chamber_jacket"] = r_stl
    glb_paths["regen_chamber_jacket"] = r_glb
    dfm_reports["regen_chamber_jacket"] = r_dfm.to_dict()
    primary_mesh = r_mesh
    primary_dfm = r_dfm

    # 2. TPMS porous injector face core (SDF)
    tpms_field = build_tpms_injector_core_sdf(
        radius_m=0.0235,
        height_m=0.018,
        z_center_m=-0.044,
        tpms_type=tpms_type,
        cell_size_mm=7.5,
        base_thickness_mm=1.2,
        radial_grad_mm=0.6,
        axial_grad_mm=0.4,
        skin_thickness_mm=1.6,
    )
    t_stl, t_glb, _, t_dfm = _export_sdf_part(
        tpms_field.as_sdf(),
        name="tpms_injector_core",
        out_dir=sdf_dir,
        voxel_size_mm=voxel_size_mm,
        max_overhang_angle_deg=max_overhang_angle_deg,
        min_wall_mm=min_wall_mm,
    )
    stl_paths["tpms_injector_core"] = t_stl
    glb_paths["tpms_injector_core"] = t_glb
    dfm_reports["tpms_injector_core"] = t_dfm.to_dict()

    # 3. Tapered lattice gimbal stiffener frame (SDF)
    lattice_field = build_gimbal_truss_lattice(
        z_rings_m=(-0.056, -0.016, 0.024),
        ring_radii_m=(0.035, 0.035, 0.036),
        n_bays=8,
        node_radius_m=0.0026,
        strut_root_radius_m=0.0020,
        strut_tip_radius_m=0.0015,
        blend_radius_m=0.0012,
    )
    l_stl, l_glb, _, l_dfm = _export_sdf_part(
        lattice_field.as_sdf(),
        name="gimbal_lattice_cage",
        out_dir=sdf_dir,
        voxel_size_mm=max(voxel_size_mm, 0.90),
        max_overhang_angle_deg=max_overhang_angle_deg,
        min_wall_mm=min_wall_mm,
    )
    stl_paths["gimbal_lattice_cage"] = l_stl
    glb_paths["gimbal_lattice_cage"] = l_glb
    dfm_reports["gimbal_lattice_cage"] = l_dfm.to_dict()

    # 4. Precision mounting interfaces: B-Rep AP214 STEP in Hybrid mode, or SDF Flange in Pure SDF
    if kernel == GeometryKernel.HYBRID_POLECAT_SDF_BREP:
        brep = build_cnc_interface_brep_parts(
            output_dir=out_dir / "cnc_brep_interfaces",
            r_inner_m=0.024,
            r_outer_m=0.0308,
            z_flange_m=-0.055,
        )
        step_paths["cnc_mounting_flange"] = brep.flange_step_path
        step_paths["cnc_oring_gland"] = brep.oring_gland_step_path
        step_paths["cnc_iso_threaded_port"] = brep.threaded_port_step_path
        step_paths["cnc_interfaces_assembly"] = brep.assembly_step_path
    else:
        flange_sdf = build_revolved_nozzle_sdf(
            [-0.065, -0.055],
            [0.044, 0.044],
            wall_thickness_m=None,
            interpolation="linear",
        ).subtract(SdfNode.cylinder(0.024, 0.020).translate(0.0, 0.0, -0.060))
        f_stl, f_glb, _, f_dfm = _export_sdf_part(
            flange_sdf,
            name="pure_sdf_mounting_flange",
            out_dir=sdf_dir,
            voxel_size_mm=max(voxel_size_mm, 1.0),
            max_overhang_angle_deg=max_overhang_angle_deg,
            min_wall_mm=min_wall_mm,
        )
        stl_paths["pure_sdf_mounting_flange"] = f_stl
        glb_paths["pure_sdf_mounting_flange"] = f_glb
        dfm_reports["pure_sdf_mounting_flange"] = f_dfm.to_dict()

    # 5. Volumetric FEA (Native Rust Cut-Voxel FEM or Gmsh + CalculiX C3D4/C3D10)
    if run_calculix_fea:
        fea_stl_path = sdf_dir / "fea_chamber_shell.stl"
        r_fea_in = 0.022
        r_fea_out = 0.028
        z_fea_len = 0.080
        fea_sdf = SdfNode.cylinder(r_fea_out, z_fea_len).subtract(
            SdfNode.cylinder(r_fea_in, z_fea_len + 0.020)
        )
        fea_field = SparseField.from_sdf(fea_sdf, voxel_size_mm=1.2, padding_voxels=3.0)
        if fea_engine == FeaEngine.NATIVE_RUST_VOXEL_FEM:
            native_fea_result = solve_native_voxel_fem(
                fea_field,
                material_id=material_id,
                chamber_pressure_Pa=chamber_pressure_Pa,
                hot_wall_temp_K=680.0,
                ambient_temp_K=340.0,
                fix_mode="clamped_z_min",
                output_vtk_path=out_dir / "fea_native" / "voxel_fem.vtk",
                db_path=db_path,
            )
        else:
            fea_mesh = fea_field.extract_mesh()
            fea_mesh.export_stl(fea_stl_path)
            fea_result = run_sdf_gmsh_calculix_fea(
                stl_path=fea_stl_path,
                output_dir=out_dir / "fea_calculix",
                r_inner_m=r_fea_in,
                r_outer_m=r_fea_out,
                z_min_m=-0.5 * z_fea_len,
                z_max_m=0.5 * z_fea_len,
                chamber_pressure_Pa=chamber_pressure_Pa,
                material_id=material_id,
                db_path=db_path,
            )

    dfm_ok = (
        not bool(r_dfm.has_trapped_powder) and r_dfm.p01_wall_thickness_mm >= min_wall_mm * 0.85
    )

    return HybridCompilationResult(
        kernel=kernel,
        output_dir=out_dir,
        sdf_stl_paths=stl_paths,
        overhang_glb_paths=glb_paths,
        step_paths=step_paths,
        dfm_reports=dfm_reports,
        primary_mesh=primary_mesh,
        primary_dfm=primary_dfm,
        fea_result=fea_result,
        native_fea_result=native_fea_result,
        classic_cad=classic_cad,
        dfm_passed=dfm_ok,
        compile_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def export_hybrid_manufacturing_bundle(
    result: HybridCompilationResult,
    *,
    zip_path: str | os.PathLike[str] | None = None,
) -> HybridManufacturingBundle:
    """Package Hybrid/SDF STLs, overhang GLBs, CNC STEP interfaces, DFM & FEA reports to ZIP."""
    bundle_dir = result.output_dir
    bundle_dir.mkdir(parents=True, exist_ok=True)
    target_zip = (
        Path(zip_path) if zip_path is not None else (bundle_dir / "polecat_hybrid_bundle.zip")
    )
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    dfm_json = bundle_dir / "sdf_dfm_report.json"
    dfm_json.write_text(json.dumps(result.dfm_reports, indent=2), encoding="utf-8")

    manifest: dict[str, object] = {
        "kernel": result.kernel.value,
        "dfm_passed": result.dfm_passed,
        "compile_elapsed_ms": result.compile_elapsed_ms,
        "sdf_stl_parts": {k: v.name for k, v in result.sdf_stl_paths.items()},
        "overhang_glb_parts": {k: v.name for k, v in result.overhang_glb_paths.items()},
        "cnc_step_parts": {k: v.name for k, v in result.step_paths.items()},
        "fea_summary": (
            {
                "tet_node_count": result.fea_result.tet_node_count,
                "tet_element_count": result.fea_result.tet_element_count,
                "S_vm_max_Pa": result.fea_result.S_vm_max_Pa,
                "max_radial_deflection_m": result.fea_result.max_radial_deflection_m,
                "max_temp_K": result.fea_result.max_temp_K,
                "margin_of_safety": result.fea_result.margin_of_safety,
            }
            if result.fea_result is not None
            else None
        ),
    }
    manifest_path = bundle_dir / "hybrid_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    packaged: list[Path] = [
        manifest_path,
        dfm_json,
        *result.sdf_stl_paths.values(),
        *result.overhang_glb_paths.values(),
        *result.step_paths.values(),
    ]
    if result.fea_result is not None and result.fea_result.inp_path.is_file():
        packaged.append(result.fea_result.inp_path)

    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_p in packaged:
            if file_p.is_file():
                zf.write(file_p, arcname=file_p.relative_to(bundle_dir))

    return HybridManufacturingBundle(
        bundle_dir=bundle_dir,
        zip_path=target_zip,
        manifest_path=manifest_path,
        file_count=len([p for p in packaged if p.is_file()]),
    )
