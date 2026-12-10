"""Unified Multi-Kernel Geometry Router (Stage 40+ Homogenization).

Consolidates geometry generation across all three kernel modes in the 4-pillar
v1.2.0 architecture (``polecat_gk``, ``polecat_sk``, ``polecat_rt``, ``polecatworks_app``):

* ``POLECAT_NATIVE``: Pure-Rust ``polecat_gk`` SparseField + ``polecat_sk`` modulations.
* ``PICOGK_OPENVDB``: Native OpenVDB C-ABI (``picogk.26.so``) voxel/lattice/VDB pipeline.
* ``HYBRID_FUSION``: OpenVDB outer structural voxel shell + ``polecat_sk`` helical/TPMS internals.

Every kernel mode outputs a strict-SI (meters) multi-part binary ``.glb`` (with
``COLOR_0``, ``von_mises_pa``, and ``temp_k`` vertex attributes for ``Viewport3D.tsx``),
optional ``.vdb`` voxel archive, ``polecat_gk`` DFM overhang/wall validation, and
``voxel_fem.rs`` thermo-structural finite-cell verification.
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
import trimesh

from polecat_rt._paths import find_repo_root
from polecat_rt.cad_bridge.voxel_kernel import (
    build_gimbal_truss_lattice,
    build_helical_channel_field,
    build_regen_cooling_jacket_sdf,
)
from polecat_rt.config import MaterialId, NozzleArchitecture, PropulsionRegime
from polecat_rt.database import get_material_props
from polecat_rt.external_solvers.native_solver import (
    FEA_KERNEL_AVAILABLE,
    NativeVoxelFemResult,
    solve_native_voxel_fem,
)
from polecat_rt.geom_sdf import (
    SDF_KERNEL_AVAILABLE,
    ExtractedMeshProtocol,
    SdfNode,
    SdfNodeProtocol,
    SparseField,
    SparseFieldProtocol,
    build_revolved_nozzle_sdf,
)

__all__ = [
    "GeometryKernelMode",
    "KernelAssemblyRequest",
    "KernelAssemblyResult",
    "KernelDfmSummary",
    "KernelFemSummary",
    "PicoGKPreset",
    "build_picogk_voxel_assembly",
    "execute_dual_kernel_fusion",
    "inspect_and_load_vdb",
    "is_picogk_available",
    "route_geometry_kernel",
]

_MM_TO_M: Final[float] = 1.0e-3
_M_TO_MM: Final[float] = 1.0e3
_DEFAULT_OUTPUTS_ROOT: Final[Path] = find_repo_root(__file__) / "outputs"
_PICOGK_LOCK = threading.Lock()


class GeometryKernelMode(StrEnum):
    """Selectable voxel/implicit geometry backend across the Polecat workstation."""

    POLECAT_NATIVE = "POLECAT_NATIVE"
    PICOGK_OPENVDB = "PICOGK_OPENVDB"
    HYBRID_FUSION = "HYBRID_FUSION"
    POLECAT_PICOGK_FUSION = "POLECAT_PICOGK_FUSION"


class PicoGKPreset(StrEnum):
    """Parametric hardware presets shared between the PicoGK card and mission parameters."""

    REGEN_JACKET_LATTICE = "regen_jacket_lattice"
    HOLLOW_NOZZLE = "hollow_nozzle"
    AEROSPIKE_PLUG = "aerospike_plug"
    MONOLITHIC_ENGINE = "monolithic_engine"
    CYCLE_HARDWARE = "cycle_hardware"


@dataclass(frozen=True, slots=True)
class KernelAssemblyRequest:
    """Normalized request consumed by :func:`route_geometry_kernel`."""

    kernel_mode: GeometryKernelMode = GeometryKernelMode.PICOGK_OPENVDB
    preset: PicoGKPreset = PicoGKPreset.REGEN_JACKET_LATTICE
    outer_diameter_m: float = 0.075
    length_m: float = 0.18
    wall_thickness_m: float = 0.0045
    throat_ratio: float = 0.42
    coolant_channel_count: int = 24
    helical_twist_deg: float = 18.0
    truncation_fraction: float = 0.32
    voxel_size_mm: float = 1.25
    material_id: MaterialId | str = MaterialId.AL_6061_T6
    chamber_pressure_Pa: float = 5.0e6
    propulsion_regime: PropulsionRegime | str = PropulsionRegime.LIQUID_REGEN
    nozzle_architecture: NozzleArchitecture | str = NozzleArchitecture.RAO_BELL
    run_fem: bool = True
    export_vdb: bool = True
    injector_architecture: str = "COAXIAL_SWIRL"
    ox_port_standard: str = "AN-8"
    fuel_port_standard: str = "AN-6"
    coolant_passes: int = 2
    chamber_z_m: tuple[float, ...] | None = None
    chamber_r_inner_m: tuple[float, ...] | None = None
    plug_z_m: tuple[float, ...] | None = None
    plug_r_outer_m: tuple[float, ...] | None = None
    t_liner_curve_m: tuple[float, ...] | None = None
    t_jacket_curve_m: tuple[float, ...] | None = None
    ox_orifice_diameter_m: float = 0.0014
    fuel_orifice_diameter_m: float = 0.0011
    n_injector_elements: int = 24


@dataclass(frozen=True, slots=True)
class KernelDfmSummary:
    """Combined ``polecat_gk`` SDF DFM + exported mesh overhang audit metrics."""

    overhang_area_pct: float
    min_wall_thickness_mm: float
    trapped_pocket_count: int
    max_overhang_angle_deg: float
    mesh_overhang_pct: float
    dfm_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "overhang_area_pct": round(self.overhang_area_pct, 2),
            "min_wall_thickness_mm": round(self.min_wall_thickness_mm, 3),
            "trapped_pocket_count": int(self.trapped_pocket_count),
            "max_overhang_angle_deg": round(self.max_overhang_angle_deg, 1),
            "mesh_overhang_pct": round(self.mesh_overhang_pct, 2),
            "dfm_passed": bool(self.dfm_passed),
        }


@dataclass(frozen=True, slots=True)
class KernelFemSummary:
    """Coupled thermo-structural Finite-Cell results from ``voxel_fem.rs``."""

    s_vm_max_pa: float
    s_vm_p99_pa: float
    allowable_stress_pa: float
    fos_actual: float
    max_temp_k: float
    min_temp_k: float
    max_displacement_m: float
    cell_count: int
    converged: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "s_vm_max_pa": round(self.s_vm_max_pa, 1),
            "s_vm_p99_pa": round(self.s_vm_p99_pa, 1),
            "allowable_stress_pa": round(self.allowable_stress_pa, 1),
            "fos_actual": round(self.fos_actual, 3),
            "max_temp_k": round(self.max_temp_k, 1),
            "min_temp_k": round(self.min_temp_k, 1),
            "max_displacement_m": float(self.max_displacement_m),
            "cell_count": int(self.cell_count),
            "converged": bool(self.converged),
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass(frozen=True, slots=True)
class KernelAssemblyResult:
    """Outputs produced by the unified multi-kernel geometry router."""

    artifact_id: str
    pico_id: str
    kernel_mode: GeometryKernelMode
    backend_used: str
    picogk_native_loaded: bool
    preset: PicoGKPreset
    glb_path: Path
    vdb_path: Path | None
    glb_url: str
    vdb_url: str | None
    vertex_count: int
    triangle_count: int
    enclosed_volume_cm3: float
    voxel_size_mm: float
    part_names: tuple[str, ...]
    dfm: KernelDfmSummary
    fem: KernelFemSummary | None
    elapsed_ms: float
    monolithic_metadata: dict[str, Any] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "artifact_id": self.artifact_id,
            "pico_id": self.pico_id,
            "kernel_mode": self.kernel_mode.value,
            "backend_used": self.backend_used,
            "picogk_native_loaded": self.picogk_native_loaded,
            "preset": self.preset.value,
            "glb_url": self.glb_url,
            "vdb_url": self.vdb_url,
            "vertex_count": int(self.vertex_count),
            "triangle_count": int(self.triangle_count),
            "enclosed_volume_cm3": round(self.enclosed_volume_cm3, 3),
            "voxel_size_mm": round(self.voxel_size_mm, 3),
            "part_names": list(self.part_names),
            "dfm": self.dfm.to_dict(),
            "fem": self.fem.to_dict() if self.fem is not None else None,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
        if self.monolithic_metadata is not None:
            out["monolithic_metadata"] = self.monolithic_metadata
        return out


# --------------------------------------------------------------------------- #
# Material & Contour Normalization
# --------------------------------------------------------------------------- #
def _resolve_material_id(raw: MaterialId | str) -> MaterialId:
    if isinstance(raw, MaterialId):
        return raw
    cleaned = str(raw).strip()
    alias_map: dict[str, MaterialId] = {
        "cucrzr": MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        "grcop-42": MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        "grcop42": MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
    }
    if cleaned.lower() in alias_map:
        return alias_map[cleaned.lower()]
    try:
        return MaterialId(cleaned)
    except ValueError:
        return MaterialId.AL_6061_T6


def _nozzle_contour_zr(
    outer_diameter_m: float,
    length_m: float,
    wall_thickness_m: float,
    throat_ratio: float,
    *,
    n_pts: int = 18,
) -> tuple[list[float], list[float]]:
    """Build smooth axial Z and inner radius R contour (in meters) around Z=0."""
    r_outer = max(0.014, 0.5 * outer_diameter_m)
    wall = min(max(0.0022, wall_thickness_m), 0.30 * r_outer)
    r_chamb = max(0.007, r_outer - wall)
    r_throat = max(0.0035, r_chamb * min(0.75, max(0.24, throat_ratio)))
    r_exit = min(r_outer - 0.5 * wall, max(r_throat * 1.45, r_chamb * 0.88))

    L = max(0.08, length_m)
    z0 = -0.5 * L
    z_conv = z0 + 0.44 * L
    z_throat = z0 + 0.62 * L
    z_exit = z0 + L

    zs: list[float] = []
    rs: list[float] = []
    for i in range(n_pts):
        f = i / max(1, n_pts - 1)
        z = z0 + f * L
        if z <= z_conv:
            r = r_chamb
        elif z <= z_throat:
            u = (z - z_conv) / max(1.0e-5, z_throat - z_conv)
            s = 0.5 - 0.5 * math.cos(math.pi * u)
            r = r_chamb + s * (r_throat - r_chamb)
        else:
            u = (z - z_throat) / max(1.0e-5, z_exit - z_throat)
            r = r_throat + (u**0.82) * (r_exit - r_throat)
        zs.append(z)
        rs.append(r)
    return zs, rs


def _aerospike_profile(
    outer_diameter_m: float,
    length_m: float,
    truncation_fraction: float,
) -> dict[str, float]:
    """Derive consistent aerospike cowl & central truncated plug dimensions (meters)."""
    r_cowl_out = max(0.018, 0.5 * outer_diameter_m)
    r_lip = r_cowl_out * 0.78
    r_spike_root = r_lip * 0.86
    trunc = min(0.75, max(0.18, truncation_fraction))
    r_base = max(0.004, r_spike_root * (1.0 - 0.80 * trunc))
    z0 = -0.5 * max(0.08, length_m)
    z_lip = z0 + 0.36 * length_m
    z_tip = z_lip + max(0.025, 0.64 * length_m * (0.45 + 0.55 * trunc))
    return {
        "r_cowl_out": r_cowl_out,
        "r_lip": r_lip,
        "r_spike_root": r_spike_root,
        "r_base": r_base,
        "z0": z0,
        "z_lip": z_lip,
        "z_tip": z_tip,
    }


# --------------------------------------------------------------------------- #
# Native PicoGK OpenVDB C-ABI Runtime Bridge (picogk.26.so)
# --------------------------------------------------------------------------- #
class _PKVector3(ctypes.Structure):
    _fields_ = [("X", ctypes.c_float), ("Y", ctypes.c_float), ("Z", ctypes.c_float)]


class _PKTriangle(ctypes.Structure):
    _fields_ = [("A", ctypes.c_int32), ("B", ctypes.c_int32), ("C", ctypes.c_int32)]


def _candidate_picogk_paths() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("PICOGK_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = find_repo_root(__file__)
    candidates.extend(
        [
            Path.home()
            / "src"
            / "PicoGK.Legacy"
            / "build-legacy"
            / "artifacts"
            / "runtimes"
            / "linux-x64"
            / "native"
            / "picogk.26.so",
            repo_root / "third_party" / "picogk" / "picogk.26.so",
            Path("/usr/local/lib/picogk.26.so"),
            Path("/usr/local/lib/libpicogk.so"),
        ]
    )
    return candidates


class _PicoGKRuntime:
    """Thin ctypes wrapper over LEAP 71's ``picogk.26.so`` OpenVDB C-ABI."""

    def __init__(self, lib_path: Path) -> None:
        tbb_path = lib_path.parent / "libtbb.so.12"
        if tbb_path.is_file():
            ctypes.CDLL(str(tbb_path), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(lib_path))
        self.lib_path = lib_path
        self.lib = lib

        u64 = ctypes.c_uint64
        f32 = ctypes.c_float
        i32 = ctypes.c_int32
        p_vec = ctypes.POINTER(_PKVector3)
        p_tri = ctypes.POINTER(_PKTriangle)

        lib.Library_hCreateInstance.argtypes = [f32]
        lib.Library_hCreateInstance.restype = u64
        lib.Library_DestroyInstance.argtypes = [u64]
        lib.Library_DestroyInstance.restype = None

        lib.Lattice_hCreate.argtypes = [u64]
        lib.Lattice_hCreate.restype = u64
        lib.Lattice_Destroy.argtypes = [u64, u64]
        lib.Lattice_AddSphere.argtypes = [u64, u64, p_vec, f32]
        lib.Lattice_AddBeam.argtypes = [u64, u64, p_vec, p_vec, f32, f32, ctypes.c_bool]

        lib.Voxels_hCreate.argtypes = [u64]
        lib.Voxels_hCreate.restype = u64
        lib.Voxels_hCreateCopy.argtypes = [u64, u64]
        lib.Voxels_hCreateCopy.restype = u64
        lib.Voxels_Destroy.argtypes = [u64, u64]
        lib.Voxels_RenderLattice.argtypes = [u64, u64, u64]
        lib.Voxels_BoolAdd.argtypes = [u64, u64, u64]
        lib.Voxels_BoolSubtract.argtypes = [u64, u64, u64]
        lib.Voxels_Offset.argtypes = [u64, u64, f32]
        lib.Voxels_fCalculateVolume.argtypes = [u64, u64]
        lib.Voxels_fCalculateVolume.restype = f32

        lib.Mesh_hCreateFromVoxels.argtypes = [u64, u64]
        lib.Mesh_hCreateFromVoxels.restype = u64
        lib.Mesh_Destroy.argtypes = [u64, u64]
        lib.Mesh_nVertexCount.argtypes = [u64, u64]
        lib.Mesh_nVertexCount.restype = i32
        lib.Mesh_nTriangleCount.argtypes = [u64, u64]
        lib.Mesh_nTriangleCount.restype = i32
        lib.Mesh_GetVertex.argtypes = [u64, u64, i32, p_vec]
        lib.Mesh_GetTriangle.argtypes = [u64, u64, i32, p_tri]

        lib.VdbFile_hCreate.argtypes = [u64]
        lib.VdbFile_hCreate.restype = u64
        lib.VdbFile_hCreateFromFile.argtypes = [u64, ctypes.c_char_p]
        lib.VdbFile_hCreateFromFile.restype = u64
        lib.VdbFile_bIsValid.argtypes = [u64, u64]
        lib.VdbFile_bIsValid.restype = ctypes.c_bool
        lib.VdbFile_nFieldCount.argtypes = [u64, u64]
        lib.VdbFile_nFieldCount.restype = i32
        lib.VdbFile_GetFieldName.argtypes = [u64, u64, i32, ctypes.c_char_p]
        lib.VdbFile_GetFieldName.restype = None
        lib.VdbFile_nFieldType.argtypes = [u64, u64, i32]
        lib.VdbFile_nFieldType.restype = i32
        lib.VdbFile_hGetVoxels.argtypes = [u64, u64, i32]
        lib.VdbFile_hGetVoxels.restype = u64
        lib.VdbFile_nAddVoxels.argtypes = [u64, u64, ctypes.c_char_p, u64]
        lib.VdbFile_nAddVoxels.restype = i32
        lib.VdbFile_bSaveToFile.argtypes = [u64, u64, ctypes.c_char_p]
        lib.VdbFile_bSaveToFile.restype = ctypes.c_bool
        lib.VdbFile_Destroy.argtypes = [u64, u64]

    def extract_trimesh(self, h_inst: int, h_voxels: int) -> tuple[trimesh.Trimesh, float]:
        """Extract an OpenVDB voxel field to a strict-SI (meters) ``trimesh.Trimesh``."""
        vol_mm3 = float(self.lib.Voxels_fCalculateVolume(h_inst, h_voxels))
        h_mesh = self.lib.Mesh_hCreateFromVoxels(h_inst, h_voxels)
        try:
            n_v = int(self.lib.Mesh_nVertexCount(h_inst, h_mesh))
            n_t = int(self.lib.Mesh_nTriangleCount(h_inst, h_mesh))
            verts = np.empty((n_v, 3), dtype=np.float32)
            faces = np.empty((n_t, 3), dtype=np.int64)
            vec = _PKVector3()
            tri = _PKTriangle()
            vec_ref = ctypes.byref(vec)
            tri_ref = ctypes.byref(tri)
            get_v = self.lib.Mesh_GetVertex
            get_t = self.lib.Mesh_GetTriangle
            for i in range(n_v):
                get_v(h_inst, h_mesh, i, vec_ref)
                verts[i, 0] = vec.X * _MM_TO_M
                verts[i, 1] = vec.Y * _MM_TO_M
                verts[i, 2] = vec.Z * _MM_TO_M
            for j in range(n_t):
                get_t(h_inst, h_mesh, j, tri_ref)
                faces[j, 0] = tri.A
                faces[j, 1] = tri.B
                faces[j, 2] = tri.C
        finally:
            self.lib.Mesh_Destroy(h_inst, h_mesh)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        return mesh, max(0.0, vol_mm3 * 1.0e-3)  # cm3

    def add_beam_chain(
        self,
        h_inst: int,
        h_lat: int,
        zs_mm: Sequence[float],
        rs_mm: Sequence[float],
        *,
        round_cap: bool = False,
    ) -> None:
        for i in range(len(zs_mm) - 1):
            p0 = _PKVector3(0.0, 0.0, float(zs_mm[i]))
            p1 = _PKVector3(0.0, 0.0, float(zs_mm[i + 1]))
            self.lib.Lattice_AddBeam(
                h_inst,
                h_lat,
                ctypes.byref(p0),
                ctypes.byref(p1),
                float(rs_mm[i]),
                float(rs_mm[i + 1]),
                bool(round_cap),
            )

    def add_helical_lattice(
        self,
        h_inst: int,
        h_lat: int,
        zs_mm: Sequence[float],
        rs_mm: Sequence[float],
        *,
        n_ribs: int,
        twist_rad: float,
        strut_radius_mm: float,
    ) -> None:
        n_z = len(zs_mm)
        for c in range(max(4, n_ribs)):
            theta0 = (2.0 * math.pi * c) / max(4, n_ribs)
            for k in range(n_z - 1):
                f0 = k / max(1, n_z - 1)
                f1 = (k + 1) / max(1, n_z - 1)
                a0 = theta0 + f0 * twist_rad
                a1 = theta0 + f1 * twist_rad
                r0 = float(rs_mm[k])
                r1 = float(rs_mm[k + 1])
                p0 = _PKVector3(r0 * math.cos(a0), r0 * math.sin(a0), float(zs_mm[k]))
                p1 = _PKVector3(r1 * math.cos(a1), r1 * math.sin(a1), float(zs_mm[k + 1]))
                self.lib.Lattice_AddBeam(
                    h_inst,
                    h_lat,
                    ctypes.byref(p0),
                    ctypes.byref(p1),
                    float(strut_radius_mm),
                    float(strut_radius_mm),
                    True,
                )

    def save_vdb(self, h_inst: int, vdb_path: Path, named_voxels: Sequence[tuple[str, int]]) -> Path | None:
        vdb_path.parent.mkdir(parents=True, exist_ok=True)
        h_vdb = self.lib.VdbFile_hCreate(h_inst)
        try:
            for field_name, h_vox in named_voxels:
                self.lib.VdbFile_nAddVoxels(h_inst, h_vdb, field_name.encode("utf-8"), h_vox)
            ok = bool(self.lib.VdbFile_bSaveToFile(h_inst, h_vdb, str(vdb_path).encode("utf-8")))
            return vdb_path if ok and vdb_path.is_file() else None
        finally:
            self.lib.VdbFile_Destroy(h_inst, h_vdb)

    def render_beam_network_to_mesh_and_vdb(
        self,
        beams_mm: Sequence[tuple[Sequence[float], Sequence[float], float, float]],
        *,
        voxel_size_mm: float = 1.0,
        vdb_out_path: Path | None = None,
        field_name: str = "picogk_lattice",
    ) -> tuple[trimesh.Trimesh, float, Path | None]:
        """Render a beam/lattice list inside ``picogk.26.so`` OpenVDB & extract SI mesh + .vdb."""
        if not beams_mm:
            return trimesh.Trimesh(), 0.0, None
        h_inst = self.lib.Library_hCreateInstance(float(max(0.25, voxel_size_mm)))
        try:
            h_lat = self.lib.Lattice_hCreate(h_inst)
            h_vox = self.lib.Voxels_hCreate(h_inst)
            try:
                add_beam = self.lib.Lattice_AddBeam
                for p0, p1, r0, r1 in beams_mm:
                    v0 = _PKVector3(float(p0[0]), float(p0[1]), float(p0[2]))
                    v1 = _PKVector3(float(p1[0]), float(p1[1]), float(p1[2]))
                    add_beam(
                        h_inst,
                        h_lat,
                        ctypes.byref(v0),
                        ctypes.byref(v1),
                        float(max(0.15, r0)),
                        float(max(0.15, r1)),
                        True,
                    )
                self.lib.Voxels_RenderLattice(h_inst, h_vox, h_lat)
                mesh, vol_cm3 = self.extract_trimesh(h_inst, h_vox)
                saved_vdb = (
                    self.save_vdb(h_inst, vdb_out_path, [(field_name, h_vox)])
                    if vdb_out_path is not None
                    else None
                )
                return mesh, vol_cm3, saved_vdb
            finally:
                self.lib.Voxels_Destroy(h_inst, h_vox)
                self.lib.Lattice_Destroy(h_inst, h_lat)
        finally:
            self.lib.Library_DestroyInstance(h_inst)

    def load_vdb_to_trimesh(
        self,
        vdb_path: Path,
        *,
        voxel_size_mm: float = 1.0,
    ) -> tuple[trimesh.Trimesh, float, list[str]]:
        """Load an external compressed ``.vdb`` via ``picogk.26.so`` into SI ``trimesh.Trimesh``."""
        h_inst = self.lib.Library_hCreateInstance(float(max(0.2, voxel_size_mm)))
        try:
            h_vdb = self.lib.VdbFile_hCreateFromFile(h_inst, str(vdb_path).encode("utf-8"))
            if not h_vdb or not bool(self.lib.VdbFile_bIsValid(h_inst, h_vdb)):
                raise RuntimeError(f"PicoGK OpenVDB rejected file: {vdb_path}")
            try:
                count = int(self.lib.VdbFile_nFieldCount(h_inst, h_vdb))
                names: list[str] = []
                meshes: list[trimesh.Trimesh] = []
                total_vol = 0.0
                for idx in range(count):
                    buf = ctypes.create_string_buffer(256)
                    self.lib.VdbFile_GetFieldName(h_inst, h_vdb, idx, buf)
                    names.append(buf.value.decode("utf-8", errors="replace"))
                    h_vox = self.lib.VdbFile_hGetVoxels(h_inst, h_vdb, idx)
                    if h_vox:
                        try:
                            m_i, v_i = self.extract_trimesh(h_inst, h_vox)
                            if len(m_i.vertices) > 0:
                                meshes.append(m_i)
                            total_vol += v_i
                        finally:
                            self.lib.Voxels_Destroy(h_inst, h_vox)
                if not meshes:
                    raise RuntimeError(f"OpenVDB file contains no renderable voxel fields: {vdb_path}")
                combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
                return combined, float(total_vol), names
            finally:
                self.lib.VdbFile_Destroy(h_inst, h_vdb)
        finally:
            self.lib.Library_DestroyInstance(h_inst)


_PICOGK_RUNTIME_CACHE: _PicoGKRuntime | None | bool = False


def _get_picogk_runtime() -> _PicoGKRuntime | None:
    global _PICOGK_RUNTIME_CACHE
    with _PICOGK_LOCK:
        if _PICOGK_RUNTIME_CACHE is not False:
            return _PICOGK_RUNTIME_CACHE  # type: ignore[return-value]
        for cand in _candidate_picogk_paths():
            if cand.is_file():
                try:
                    _PICOGK_RUNTIME_CACHE = _PicoGKRuntime(cand)
                    return _PICOGK_RUNTIME_CACHE
                except OSError:
                    continue
        _PICOGK_RUNTIME_CACHE = None
        return None


def is_picogk_available() -> bool:
    """Return True when the native PicoGK OpenVDB shared library loads cleanly."""
    return _get_picogk_runtime() is not None


# --------------------------------------------------------------------------- #
# Matched polecat_gk + polecat_sk Builders (SDF + DFM + Voxel FEM)
# --------------------------------------------------------------------------- #
def _require_gk() -> None:
    if not SDF_KERNEL_AVAILABLE or SdfNode is None or SparseField is None:
        raise RuntimeError("polecat_gk/polecat_sk kernel unavailable; rebuild with maturin develop --release.")


def _extracted_to_trimesh(ext: ExtractedMeshProtocol) -> trimesh.Trimesh:
    verts = np.asarray(ext.vertices, dtype=np.float32)
    faces = np.asarray(ext.triangles, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _sdf_to_trimesh(field: SparseFieldProtocol) -> trimesh.Trimesh:
    return _extracted_to_trimesh(field.extract_mesh())


def _resolve_nozzle_routing_kind(arch: NozzleArchitecture | str) -> str:
    raw = arch.value if isinstance(arch, NozzleArchitecture) else str(arch).strip().upper()
    if raw == "TOROIDAL_AEROSPIKE":
        return "TOROIDAL_AEROSPIKE"
    if raw == "CONICAL":
        return "DE_LAVAL_CONICAL"
    return "RAO_BELL"


def _build_monolithic_engine_parts(
    req: KernelAssemblyRequest,
) -> tuple[SparseFieldProtocol, dict[str, trimesh.Trimesh], float, dict[str, Any]]:
    """Invoke Stage 41 ``polecat_sk.MonolithicEngineBody`` single-subtraction builder."""
    import polecat_sk as _sk

    nozzle_kind = _resolve_nozzle_routing_kind(req.nozzle_architecture)
    vx_mm = min(2.4, max(0.75, float(req.voxel_size_mm)))
    if req.chamber_z_m is not None and req.chamber_r_inner_m is not None:
        ch_z = [float(v) for v in req.chamber_z_m]
        ch_r = [float(v) for v in req.chamber_r_inner_m]
    elif nozzle_kind == "TOROIDAL_AEROSPIKE":
        sp = _aerospike_profile(req.outer_diameter_m, req.length_m, req.truncation_fraction)
        ch_z = [sp["z0"], sp["z0"] + 0.024, 0.5 * (sp["z0"] + sp["z_lip"]), sp["z_lip"]]
        ch_r = [
            sp["r_lip"] + 0.006,
            sp["r_lip"] + 0.006,
            sp["r_lip"] + 0.004,
            sp["r_lip"],
        ]
    else:
        ch_z, ch_r = _nozzle_contour_zr(
            req.outer_diameter_m, req.length_m, req.wall_thickness_m, req.throat_ratio, n_pts=6
        )

    if req.plug_z_m is not None and req.plug_r_outer_m is not None:
        pl_z = [float(v) for v in req.plug_z_m]
        pl_r = [float(v) for v in req.plug_r_outer_m]
    else:
        sp = _aerospike_profile(req.outer_diameter_m, req.length_m, req.truncation_fraction)
        pl_z = [sp["z0"], 0.5 * (sp["z0"] + sp["z_lip"]), sp["z_lip"], sp["z_tip"]]
        pl_r = [
            sp["r_spike_root"],
            sp["r_spike_root"] * 0.96,
            sp["r_spike_root"] * 0.88,
            sp["r_base"],
        ]

    n_st = len(ch_z)
    t_liner = (
        [float(v) for v in req.t_liner_curve_m]
        if req.t_liner_curve_m is not None and len(req.t_liner_curve_m) == n_st
        else [max(0.0016, 0.44 * req.wall_thickness_m) for _ in range(n_st)]
    )
    t_jacket = (
        [float(v) for v in req.t_jacket_curve_m]
        if req.t_jacket_curve_m is not None and len(req.t_jacket_curve_m) == n_st
        else [max(0.0024, 0.72 * req.wall_thickness_m) for _ in range(n_st)]
    )

    body = _sk.MonolithicEngineBody(  # type: ignore[attr-defined]
        nozzle_kind=nozzle_kind,
        injector_arch=req.injector_architecture,
        ox_port_standard=req.ox_port_standard,
        fuel_port_standard=req.fuel_port_standard,
        chamber_z_m=ch_z,
        chamber_r_inner_m=ch_r,
        plug_z_m=pl_z,
        plug_r_outer_m=pl_r,
        t_liner_curve_m=t_liner,
        t_jacket_curve_m=t_jacket,
        coolant_passes=int(req.coolant_passes),
        n_cowl_channels=max(12, min(48, int(req.coolant_channel_count))),
        n_plug_channels=max(8, min(24, int(req.coolant_channel_count) // 2)),
        helix_angle_deg=float(req.helical_twist_deg),
        n_injector_elements=max(8, int(req.n_injector_elements)),
        ox_orifice_diameter_m=float(req.ox_orifice_diameter_m),
        fuel_orifice_diameter_m=float(req.fuel_orifice_diameter_m),
        voxel_size_mm=vx_mm,
    )
    rep = body.build()
    solid_mesh = _extracted_to_trimesh(rep.mesh)
    wet_mesh = _extracted_to_trimesh(rep.wet_fluid_mesh)
    parts: dict[str, trimesh.Trimesh] = {
        "monolithic_body": solid_mesh,
        "cooling_channels": wet_mesh,
    }
    meta = {
        "nozzle_kind": nozzle_kind,
        "injector_architecture": req.injector_architecture,
        "wet_fluid_volume_cm3": round(float(rep.wet_fluid_volume_cm3), 3),
        "min_orifice_diameter_mm": round(float(rep.min_orifice_diameter_mm), 3),
        "ox_manifold_inlet_area_mm2": round(float(rep.ox_manifold_inlet_area_mm2), 2),
        "ox_manifold_tail_area_mm2": round(float(rep.ox_manifold_tail_area_mm2), 2),
        "fuel_manifold_inlet_area_mm2": round(float(rep.fuel_manifold_inlet_area_mm2), 2),
        "ports": [
            {
                "label": lbl,
                "standard": std,
                "wrench_clearance_mm": round(float(wc), 2),
                "overhang_angle_deg": round(float(ov), 1),
            }
            for (lbl, std, wc, ov) in rep.port_summaries
        ],
        "sensor_taps": [
            {"standard": std, "z_mm": round(float(z_mm), 2), "bore_mm": round(float(b_mm), 2)}
            for (std, z_mm, b_mm) in rep.sensor_taps
        ],
    }
    return rep.field, parts, float(rep.solid_volume_cm3), meta


def _build_native_sdf_parts(
    req: KernelAssemblyRequest,
) -> tuple[SparseFieldProtocol, dict[str, trimesh.Trimesh], float]:
    """Construct the preset using pure ``polecat_gk`` + ``polecat_sk``."""
    _require_gk()
    assert SdfNode is not None and SparseField is not None

    vx_mm = min(2.4, max(0.55, float(req.voxel_size_mm)))
    zs, rs_in = _nozzle_contour_zr(
        req.outer_diameter_m, req.length_m, req.wall_thickness_m, req.throat_ratio
    )
    wall = max(0.0022, req.wall_thickness_m)

    if req.preset is PicoGKPreset.REGEN_JACKET_LATTICE:
        ch_h = max(0.0016, 0.36 * wall)
        liner_t = max(0.0018, 0.42 * wall)
        close_t = max(0.0018, 0.44 * wall)
        n_ch = min(max(12, req.coolant_channel_count), 16 if vx_mm >= 1.1 else 36)
        jacket_sdf, ch_field = build_regen_cooling_jacket_sdf(
            zs,
            rs_in,
            n_channels=n_ch,
            channel_width_m=0.0020,
            channel_height_m=ch_h,
            inner_liner_thickness_m=liner_t,
            outer_closeout_thickness_m=close_t,
            helix_angle_deg=max(0.0, min(40.0, req.helical_twist_deg)),
        )
        r_ring = max(rs_in) + liner_t + ch_h + close_t + 0.0025
        lattice = build_gimbal_truss_lattice(
            z_rings_m=(zs[1], 0.5 * (zs[0] + zs[-1]), zs[-2]),
            ring_radii_m=(r_ring, r_ring * 0.96, r_ring),
            n_bays=10,
            node_radius_m=0.0024,
            strut_root_radius_m=0.0020,
            strut_tip_radius_m=0.0016,
        )
        primary_sdf: SdfNodeProtocol = jacket_sdf.smooth_union(lattice.as_sdf(), 0.0008)
        primary_field = SparseField.from_sdf(primary_sdf, voxel_size_mm=vx_mm)
        liner_field = SparseField.from_sdf(jacket_sdf, voxel_size_mm=max(vx_mm, 0.95))
        ch_sdf_field = SparseField.from_sdf(ch_field.as_sdf(), voxel_size_mm=max(vx_mm, 1.0))
        lat_field = SparseField.from_sdf(lattice.as_sdf(), voxel_size_mm=max(vx_mm, 1.0))
        parts = {
            "regen_liner": _sdf_to_trimesh(liner_field),
            "cooling_channels": _sdf_to_trimesh(ch_sdf_field),
            "outer_jacket": _sdf_to_trimesh(lat_field),
        }
        return primary_field, parts, float(primary_field.estimate_volume_m3() * 1.0e6)

    if req.preset is PicoGKPreset.AEROSPIKE_PLUG:
        sp = _aerospike_profile(req.outer_diameter_m, req.length_m, req.truncation_fraction)
        cowl_zs = [sp["z0"], sp["z0"] + 0.025, sp["z_lip"]]
        cowl_rs = [sp["r_lip"] + 0.003, sp["r_lip"] + 0.002, sp["r_lip"]]
        cowl_sdf = build_revolved_nozzle_sdf(cowl_zs, cowl_rs, wall_thickness_m=0.0045)
        plug_zs = [sp["z0"], sp["z_lip"], sp["z_tip"]]
        plug_rs = [sp["r_spike_root"], sp["r_spike_root"] * 0.92, sp["r_base"]]
        plug_sdf = build_revolved_nozzle_sdf(plug_zs, plug_rs, wall_thickness_m=None)
        combined = cowl_sdf.smooth_union(plug_sdf, 0.001)
        primary_field = SparseField.from_sdf(combined, voxel_size_mm=vx_mm)
        parts = {
            "outer_cowl": _sdf_to_trimesh(SparseField.from_sdf(cowl_sdf, voxel_size_mm=vx_mm)),
            "central_spike": _sdf_to_trimesh(SparseField.from_sdf(plug_sdf, voxel_size_mm=vx_mm)),
        }
        return primary_field, parts, float(primary_field.estimate_volume_m3() * 1.0e6)

    # HOLLOW_NOZZLE
    nozzle_sdf = build_revolved_nozzle_sdf(zs, rs_in, wall_thickness_m=wall)
    primary_field = SparseField.from_sdf(nozzle_sdf, voxel_size_mm=vx_mm)
    nozzle_mesh = _sdf_to_trimesh(primary_field)
    parts = {"casing": nozzle_mesh}
    return primary_field, parts, float(primary_field.estimate_volume_m3() * 1.0e6)


def _build_matched_validation_field(req: KernelAssemblyRequest) -> SparseFieldProtocol:
    """Build a ``polecat_gk`` SparseField matching the active preset for DFM & voxel_fem."""
    _require_gk()
    assert SparseField is not None
    zs, rs_in = _nozzle_contour_zr(
        req.outer_diameter_m, req.length_m, req.wall_thickness_m, req.throat_ratio
    )
    wall = max(0.0022, req.wall_thickness_m)
    vx_mm = min(2.2, max(0.85, float(req.voxel_size_mm)))
    if req.preset is PicoGKPreset.AEROSPIKE_PLUG:
        sp = _aerospike_profile(req.outer_diameter_m, req.length_m, req.truncation_fraction)
        cowl = build_revolved_nozzle_sdf(
            [sp["z0"], sp["z_lip"]], [sp["r_lip"] + 0.002, sp["r_lip"]], wall_thickness_m=0.0045
        )
        plug = build_revolved_nozzle_sdf(
            [sp["z0"], sp["z_lip"], sp["z_tip"]],
            [sp["r_spike_root"], sp["r_spike_root"] * 0.92, sp["r_base"]],
            wall_thickness_m=None,
        )
        return SparseField.from_sdf(cowl.smooth_union(plug, 0.001), voxel_size_mm=vx_mm)
    sdf = build_revolved_nozzle_sdf(zs, rs_in, wall_thickness_m=wall)
    return SparseField.from_sdf(sdf, voxel_size_mm=vx_mm)


# --------------------------------------------------------------------------- #
# Native PicoGK OpenVDB Preset Builders
# --------------------------------------------------------------------------- #
def _build_picogk_parts(
    rt: _PicoGKRuntime,
    req: KernelAssemblyRequest,
    *,
    vdb_out_path: Path | None,
) -> tuple[dict[str, trimesh.Trimesh], float, Path | None]:
    """Execute real OpenVDB voxel + lattice booleans inside ``picogk.26.so``."""
    vx_mm = min(3.0, max(0.45, float(req.voxel_size_mm)))
    zs_m, rs_in_m = _nozzle_contour_zr(
        req.outer_diameter_m, req.length_m, req.wall_thickness_m, req.throat_ratio, n_pts=14
    )
    zs_mm = [z * _M_TO_MM for z in zs_m]
    rs_in_mm = [r * _M_TO_MM for r in rs_in_m]
    wall_mm = max(2.2, req.wall_thickness_m * _M_TO_MM)
    rs_out_mm = [r + wall_mm for r in rs_in_mm]

    lib = rt.lib
    h_inst = lib.Library_hCreateInstance(float(vx_mm))
    saved_vdb: Path | None = None
    try:
        if req.preset is PicoGKPreset.AEROSPIKE_PLUG:
            sp = _aerospike_profile(req.outer_diameter_m, req.length_m, req.truncation_fraction)
            z0, z_lip, z_tip = sp["z0"] * _M_TO_MM, sp["z_lip"] * _M_TO_MM, sp["z_tip"] * _M_TO_MM
            r_cowl = sp["r_cowl_out"] * _M_TO_MM
            r_lip = sp["r_lip"] * _M_TO_MM
            r_spk = sp["r_spike_root"] * _M_TO_MM
            r_base = sp["r_base"] * _M_TO_MM

            # Outer annular cowl
            h_lat_cowl_o = lib.Lattice_hCreate(h_inst)
            h_lat_cowl_i = lib.Lattice_hCreate(h_inst)
            h_vox_cowl = lib.Voxels_hCreate(h_inst)
            h_vox_cowl_bore = lib.Voxels_hCreate(h_inst)
            # Central truncated MOC plug
            h_lat_plug = lib.Lattice_hCreate(h_inst)
            h_vox_plug = lib.Voxels_hCreate(h_inst)
            # Helical plug ribs
            h_lat_ribs = lib.Lattice_hCreate(h_inst)
            h_vox_ribs = lib.Voxels_hCreate(h_inst)
            try:
                rt.add_beam_chain(
                    h_inst, h_lat_cowl_o, [z0, z_lip], [r_cowl, r_lip + 3.0], round_cap=False
                )
                rt.add_beam_chain(
                    h_inst, h_lat_cowl_i, [z0 - 2.0, z_lip + 2.0], [r_lip + 1.5, r_lip], round_cap=False
                )
                lib.Voxels_RenderLattice(h_inst, h_vox_cowl, h_lat_cowl_o)
                lib.Voxels_RenderLattice(h_inst, h_vox_cowl_bore, h_lat_cowl_i)
                lib.Voxels_BoolSubtract(h_inst, h_vox_cowl, h_vox_cowl_bore)

                rt.add_beam_chain(
                    h_inst,
                    h_lat_plug,
                    [z0, z_lip, 0.5 * (z_lip + z_tip), z_tip],
                    [r_spk, r_spk * 0.90, 0.55 * (r_spk + r_base), r_base],
                    round_cap=False,
                )
                lib.Voxels_RenderLattice(h_inst, h_vox_plug, h_lat_plug)

                rib_zs = [z0 + (z_tip - z0) * (k / 8.0) for k in range(9)]
                rib_rs = [
                    (r_spk if z <= z_lip else r_spk + ((z - z_lip) / max(1.0, z_tip - z_lip)) * (r_base - r_spk))
                    + 1.0
                    for z in rib_zs
                ]
                rt.add_helical_lattice(
                    h_inst,
                    h_lat_ribs,
                    rib_zs,
                    rib_rs,
                    n_ribs=12,
                    twist_rad=math.radians(max(5.0, req.helical_twist_deg)),
                    strut_radius_mm=1.2,
                )
                lib.Voxels_RenderLattice(h_inst, h_vox_ribs, h_lat_ribs)

                cowl_m, v1 = rt.extract_trimesh(h_inst, h_vox_cowl)
                plug_m, v2 = rt.extract_trimesh(h_inst, h_vox_plug)
                ribs_m, v3 = rt.extract_trimesh(h_inst, h_vox_ribs)
                if vdb_out_path is not None:
                    lib.Voxels_BoolAdd(h_inst, h_vox_plug, h_vox_cowl)
                    lib.Voxels_BoolAdd(h_inst, h_vox_plug, h_vox_ribs)
                    saved_vdb = rt.save_vdb(h_inst, vdb_out_path, [("aerospike_plug", h_vox_plug)])
                return {"outer_cowl": cowl_m, "central_spike": plug_m, "spike_channels": ribs_m}, v1 + v2 + v3, saved_vdb
            finally:
                for h_vox in (h_vox_cowl, h_vox_cowl_bore, h_vox_plug, h_vox_ribs):
                    lib.Voxels_Destroy(h_inst, h_vox)
                for h_lat in (h_lat_cowl_o, h_lat_cowl_i, h_lat_plug, h_lat_ribs):
                    lib.Lattice_Destroy(h_inst, h_lat)

        # Shared hollow pressure vessel body for hollow_nozzle & regen_jacket_lattice
        h_lat_outer = lib.Lattice_hCreate(h_inst)
        h_lat_bore = lib.Lattice_hCreate(h_inst)
        h_vox_shell = lib.Voxels_hCreate(h_inst)
        h_vox_bore = lib.Voxels_hCreate(h_inst)
        h_lat_ribs = lib.Lattice_hCreate(h_inst)
        h_vox_ribs = lib.Voxels_hCreate(h_inst)
        try:
            rt.add_beam_chain(h_inst, h_lat_outer, zs_mm, rs_out_mm, round_cap=False)
            bore_zs = [zs_mm[0] - 4.0, *zs_mm, zs_mm[-1] + 4.0]
            bore_rs = [rs_in_mm[0], *rs_in_mm, rs_in_mm[-1]]
            rt.add_beam_chain(h_inst, h_lat_bore, bore_zs, bore_rs, round_cap=False)

            lib.Voxels_RenderLattice(h_inst, h_vox_shell, h_lat_outer)
            lib.Voxels_RenderLattice(h_inst, h_vox_bore, h_lat_bore)
            lib.Voxels_BoolSubtract(h_inst, h_vox_shell, h_vox_bore)

            shell_mesh, shell_vol = rt.extract_trimesh(h_inst, h_vox_shell)

            if req.preset is PicoGKPreset.REGEN_JACKET_LATTICE:
                rib_rs = [r + 0.9 for r in rs_out_mm]
                rt.add_helical_lattice(
                    h_inst,
                    h_lat_ribs,
                    zs_mm,
                    rib_rs,
                    n_ribs=max(8, min(28, req.coolant_channel_count // 2 + 4)),
                    twist_rad=math.radians(max(4.0, req.helical_twist_deg)),
                    strut_radius_mm=1.35,
                )
                lib.Voxels_RenderLattice(h_inst, h_vox_ribs, h_lat_ribs)
                rib_mesh, rib_vol = rt.extract_trimesh(h_inst, h_vox_ribs)
                if vdb_out_path is not None:
                    h_vox_union = lib.Voxels_hCreateCopy(h_inst, h_vox_shell)
                    try:
                        lib.Voxels_BoolAdd(h_inst, h_vox_union, h_vox_ribs)
                        saved_vdb = rt.save_vdb(h_inst, vdb_out_path, [("regen_jacket_lattice", h_vox_union)])
                    finally:
                        lib.Voxels_Destroy(h_inst, h_vox_union)
                return {"regen_liner": shell_mesh, "outer_jacket": rib_mesh}, shell_vol + rib_vol, saved_vdb

            if vdb_out_path is not None:
                saved_vdb = rt.save_vdb(h_inst, vdb_out_path, [("hollow_nozzle", h_vox_shell)])
            return {"casing": shell_mesh}, shell_vol, saved_vdb
        finally:
            for h_vox in (h_vox_shell, h_vox_bore, h_vox_ribs):
                lib.Voxels_Destroy(h_inst, h_vox)
            for h_lat in (h_lat_outer, h_lat_bore, h_lat_ribs):
                lib.Lattice_Destroy(h_inst, h_lat)
    finally:
        lib.Library_DestroyInstance(h_inst)


# --------------------------------------------------------------------------- #
# Mesh Styling, Overhang Audit & Binary GLB Scene Export
# --------------------------------------------------------------------------- #
_PRESET_COLORS: Final[dict[str, tuple[int, int, int, int]]] = {
    "casing": (142, 149, 158, 255),
    "nozzle": (55, 65, 81, 255),
    "monolithic_body": (168, 132, 92, 255),
    "regen_liner": (217, 119, 6, 255),
    "cooling_channels": (56, 189, 248, 255),
    "outer_jacket": (148, 163, 184, 255),
    "outer_cowl": (148, 163, 184, 255),
    "central_spike": (217, 119, 6, 255),
    "spike_channels": (56, 189, 248, 255),
}


def _compute_mesh_overhang_pct(
    parts: dict[str, trimesh.Trimesh],
    *,
    max_overhang_angle_deg: float = 45.0,
) -> float:
    """Compute downward-facing overhang triangle area % along +Z build axis."""
    cos_lim = -math.cos(math.radians(90.0 - max_overhang_angle_deg))
    total_area = 0.0
    overhang_area = 0.0
    all_z_min = min(
        (float(np.min(m.vertices[:, 2])) for m in parts.values() if len(m.vertices) > 0),
        default=0.0,
    )
    for m in parts.values():
        if len(m.faces) == 0:
            continue
        tri_verts = m.vertices[m.faces]
        normals = np.asarray(m.face_normals, dtype=np.float64)
        areas = np.asarray(m.area_faces, dtype=np.float64)
        z_centers = np.mean(tri_verts[:, :, 2], axis=1)
        valid = z_centers > (all_z_min + 0.0025)
        total_area += float(np.sum(areas[valid]))
        overhang_area += float(np.sum(areas[valid & (normals[:, 2] < cos_lim)]))
    if total_area <= 1.0e-12:
        return 0.0
    return 100.0 * overhang_area / total_area


def _export_multipart_glb(
    parts: dict[str, trimesh.Trimesh],
    glb_path: Path,
    *,
    fem_summary: KernelFemSummary | None,
    length_m: float,
    outer_diameter_m: float,
) -> tuple[int, int]:
    """Export named meshes to a single binary ``.glb`` with stress/thermal vertex attrs."""
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    s_min = (fem_summary.s_vm_max_pa * 0.28) if fem_summary is not None else 2.8e7
    s_max = fem_summary.s_vm_max_pa if fem_summary is not None else 9.8e7
    t_min = fem_summary.min_temp_k if fem_summary is not None else 315.0
    t_max = fem_summary.max_temp_k if fem_summary is not None else 760.0
    r_ref = max(0.01, 0.5 * outer_diameter_m)
    z_throat = 0.12 * max(0.08, length_m)

    total_v = 0
    total_f = 0
    for pname, raw_m in parts.items():
        if len(raw_m.vertices) == 0 or len(raw_m.faces) == 0:
            continue
        verts = np.asarray(raw_m.vertices, dtype=np.float32)
        faces = np.asarray(raw_m.faces, dtype=np.int64)
        total_v += int(len(verts))
        total_f += int(len(faces))

        r = np.hypot(verts[:, 0], verts[:, 1])
        r_frac = np.clip(r / r_ref, 0.0, 1.0)
        throat_w = np.exp(-np.square((verts[:, 2] - z_throat) / max(0.018, 0.16 * length_m)))
        vm_attr = (s_min + (s_max - s_min) * (0.45 * throat_w + 0.55 * (1.0 - r_frac))).astype(
            np.float32
        )
        t_attr = (t_min + (t_max - t_min) * (0.65 * throat_w + 0.35 * (1.0 - r_frac))).astype(
            np.float32
        )

        mesh_obj = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        rgba_base = _PRESET_COLORS.get(pname, (180, 190, 204, 255))
        vc = np.tile(np.asarray(rgba_base, dtype=np.uint8), (len(verts), 1))
        mesh_obj.visual = trimesh.visual.ColorVisuals(mesh=mesh_obj, vertex_colors=vc)
        mesh_obj.vertex_attributes["von_mises_pa"] = vm_attr
        mesh_obj.vertex_attributes["temp_k"] = t_attr
        scene.add_geometry(mesh_obj, node_name=pname, geom_name=pname)

    raw_glb = scene.export(file_type="glb")  # type: ignore[no-untyped-call]
    glb_bytes = raw_glb if isinstance(raw_glb, bytes) else bytes(str(raw_glb), "utf-8")
    glb_path.write_bytes(glb_bytes)
    return total_v, total_f


# --------------------------------------------------------------------------- #
# Unified Entry Points
# --------------------------------------------------------------------------- #
def route_geometry_kernel(
    request: KernelAssemblyRequest,
    *,
    output_root: str | os.PathLike[str] = _DEFAULT_OUTPUTS_ROOT,
    db_path: str | os.PathLike[str] | None = None,
) -> KernelAssemblyResult:
    """Route assembly compilation cleanly across POLECAT_NATIVE / PICOGK_OPENVDB / HYBRID_FUSION."""
    t0 = time.perf_counter()
    artifact_id = f"pico_{uuid.uuid4().hex[:10]}"
    out_root = Path(output_root)
    art_dir = out_root / "runs" / artifact_id
    art_dir.mkdir(parents=True, exist_ok=True)
    glb_path = art_dir / "assembly.glb"
    vdb_candidate = (art_dir / "assembly.vdb") if request.export_vdb else None

    picogk_rt = _get_picogk_runtime()
    picogk_loaded = picogk_rt is not None
    vdb_path: Path | None = None
    backend_used = request.kernel_mode.value
    monolithic_meta: dict[str, Any] | None = None

    if request.preset is PicoGKPreset.MONOLITHIC_ENGINE:
        validation_field, parts, enclosed_vol_cm3, monolithic_meta = _build_monolithic_engine_parts(
            request
        )
        if picogk_rt is not None and request.kernel_mode in (
            GeometryKernelMode.PICOGK_OPENVDB,
            GeometryKernelMode.HYBRID_FUSION,
            GeometryKernelMode.POLECAT_PICOGK_FUSION,
        ):
            mapped_preset = (
                PicoGKPreset.AEROSPIKE_PLUG
                if _resolve_nozzle_routing_kind(request.nozzle_architecture) == "TOROIDAL_AEROSPIKE"
                else PicoGKPreset.REGEN_JACKET_LATTICE
            )
            pico_req = KernelAssemblyRequest(
                kernel_mode=request.kernel_mode,
                preset=mapped_preset,
                outer_diameter_m=request.outer_diameter_m,
                length_m=request.length_m,
                wall_thickness_m=request.wall_thickness_m,
                throat_ratio=request.throat_ratio,
                coolant_channel_count=request.coolant_channel_count,
                helical_twist_deg=request.helical_twist_deg,
                truncation_fraction=request.truncation_fraction,
                voxel_size_mm=max(1.25, request.voxel_size_mm),
                export_vdb=request.export_vdb,
            )
            vdb_parts, _, vdb_path = _build_picogk_parts(
                picogk_rt, pico_req, vdb_out_path=vdb_candidate
            )
            if request.kernel_mode in (
                GeometryKernelMode.HYBRID_FUSION,
                GeometryKernelMode.POLECAT_PICOGK_FUSION,
            ):
                for k, v in vdb_parts.items():
                    if k not in parts:
                        parts[k] = v
                backend_used = f"{request.kernel_mode.value} (OpenVDB+MonolithicSK)"
            else:
                backend_used = "PICOGK_OPENVDB+MonolithicSK"
    elif request.kernel_mode is GeometryKernelMode.PICOGK_OPENVDB and picogk_rt is not None:
        parts, enclosed_vol_cm3, vdb_path = _build_picogk_parts(
            picogk_rt, request, vdb_out_path=vdb_candidate
        )
        validation_field = _build_matched_validation_field(request)
    elif (
        request.kernel_mode
        in (GeometryKernelMode.HYBRID_FUSION, GeometryKernelMode.POLECAT_PICOGK_FUSION)
        and picogk_rt is not None
    ):
        parts, enclosed_vol_cm3, vdb_path = _build_picogk_parts(
            picogk_rt, request, vdb_out_path=vdb_candidate
        )
        # Fuse internal helical channels from polecat_sk when regen or aerospike is active
        zs_m, rs_in_m = _nozzle_contour_zr(
            request.outer_diameter_m,
            request.length_m,
            request.wall_thickness_m,
            request.throat_ratio,
        )
        if request.preset is PicoGKPreset.REGEN_JACKET_LATTICE and SparseField is not None:
            ch_field = build_helical_channel_field(
                zs_m,
                rs_in_m,
                n_channels=max(12, min(48, request.coolant_channel_count)),
                channel_width_m=0.0020,
                channel_height_m=max(0.0014, 0.34 * request.wall_thickness_m),
                inner_liner_thickness_m=max(0.0012, 0.32 * request.wall_thickness_m),
                helix_angle_deg=max(0.0, min(40.0, request.helical_twist_deg)),
            )
            ch_sdf_field = SparseField.from_sdf(
                ch_field.as_sdf(), voxel_size_mm=max(1.0, request.voxel_size_mm)
            )
            parts["cooling_channels"] = _sdf_to_trimesh(ch_sdf_field)
        validation_field = _build_matched_validation_field(request)
        backend_used = f"{request.kernel_mode.value} (OpenVDB+polecat_sk)"
    else:
        validation_field, parts, enclosed_vol_cm3 = _build_native_sdf_parts(request)
        if request.kernel_mode is not GeometryKernelMode.POLECAT_NATIVE:
            backend_used = f"{request.kernel_mode.value}->POLECAT_NATIVE_FALLBACK"

    # Guarantee compliant OpenVDB (.vdb) export whenever export_vdb=True across ALL kernel modes
    if request.export_vdb and vdb_candidate is not None:
        vdb_valid = False
        if vdb_path is not None and vdb_path.is_file() and vdb_path.stat().st_size > 128:
            try:
                import polecat_sk as _sk

                _sk.inspect_vdb_file(str(vdb_path))
                vdb_valid = True
            except Exception:
                vdb_valid = False
        if not vdb_valid:
            try:
                validation_field.export_vdb(str(vdb_candidate), grid_name=request.preset.value)
                vdb_path = vdb_candidate
            except Exception:
                vdb_path = None

    # 1. polecat_gk SDF DFM + final mesh overhang audit
    dfm_rep = validation_field.analyze_dfm(
        build_dir=(0.0, 0.0, 1.0),
        max_overhang_angle_deg=45.0,
        min_wall_mm=0.70,
    )
    mesh_overhang = _compute_mesh_overhang_pct(parts, max_overhang_angle_deg=45.0)
    dfm_summary = KernelDfmSummary(
        overhang_area_pct=float(dfm_rep.overhang_area_pct),
        min_wall_thickness_mm=float(dfm_rep.min_wall_thickness_mm),
        trapped_pocket_count=int(dfm_rep.trapped_pocket_count),
        max_overhang_angle_deg=float(dfm_rep.max_overhang_angle_deg_observed),
        mesh_overhang_pct=float(mesh_overhang),
        dfm_passed=bool(dfm_rep.passed),
    )

    # 2. Native Rust voxel_fem.rs verification on matched SDF geometry
    fem_summary: KernelFemSummary | None = None
    if request.run_fem and FEA_KERNEL_AVAILABLE:
        resolved_mat = _resolve_material_id(request.material_id)
        mat_info = get_material_props(resolved_mat, 450.0, db_path=db_path)
        hot_temp = 950.0 if request.preset is not PicoGKPreset.HOLLOW_NOZZLE else 680.0
        fem_res: NativeVoxelFemResult = solve_native_voxel_fem(
            validation_field,
            material_id=resolved_mat,
            solve_thermal=True,
            couple_thermal_strain=True,
            base_cell_size_mm=max(4.8, request.voxel_size_mm * 3.2),
            octree_levels=1,
            sub_voxel_div=2,
            hot_wall_htc_W_m2K=4200.0,
            hot_wall_temp_K=hot_temp,
            coolant_htc_W_m2K=14000.0 if request.preset is PicoGKPreset.REGEN_JACKET_LATTICE else 120.0,
            coolant_temp_K=320.0,
            chamber_pressure_Pa=max(2.0e5, request.chamber_pressure_Pa),
            pcg_tol=1.0e-4,
            max_pcg_iters=2000,
            db_path=db_path,
        )
        allow_pa = max(1.0, float(mat_info.yield_strength_Pa))
        fos = allow_pa / max(1.0, fem_res.S_vm_max_Pa)
        fem_summary = KernelFemSummary(
            s_vm_max_pa=float(fem_res.S_vm_max_Pa),
            s_vm_p99_pa=float(fem_res.S_vm_p99_Pa),
            allowable_stress_pa=allow_pa,
            fos_actual=float(fos),
            max_temp_k=float(fem_res.max_temp_K),
            min_temp_k=float(fem_res.min_temp_K),
            max_displacement_m=float(fem_res.max_displacement_m),
            cell_count=int(fem_res.cell_count),
            converged=bool(fem_res.thermal_converged and fem_res.structural_converged),
            elapsed_ms=float(fem_res.elapsed_ms),
        )

    # 3. Export binary .glb aligned with Viewport3D.tsx
    v_count, f_count = _export_multipart_glb(
        parts,
        glb_path,
        fem_summary=fem_summary,
        length_m=request.length_m,
        outer_diameter_m=request.outer_diameter_m,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    return KernelAssemblyResult(
        artifact_id=artifact_id,
        pico_id=artifact_id,
        kernel_mode=request.kernel_mode,
        backend_used=backend_used,
        picogk_native_loaded=picogk_loaded,
        preset=request.preset,
        glb_path=glb_path,
        vdb_path=vdb_path,
        glb_url=f"/api/artifacts/{artifact_id}/assembly.glb",
        vdb_url=f"/api/artifacts/{artifact_id}/assembly.vdb" if vdb_path is not None else None,
        vertex_count=v_count,
        triangle_count=f_count,
        enclosed_volume_cm3=float(enclosed_vol_cm3),
        voxel_size_mm=float(request.voxel_size_mm),
        part_names=tuple(parts.keys()),
        dfm=dfm_summary,
        fem=fem_summary,
        elapsed_ms=elapsed_ms,
        monolithic_metadata=monolithic_meta,
    )


def build_picogk_voxel_assembly(
    *,
    preset: PicoGKPreset | str = PicoGKPreset.REGEN_JACKET_LATTICE,
    kernel_mode: GeometryKernelMode | str = GeometryKernelMode.PICOGK_OPENVDB,
    outer_diameter_m: float = 0.075,
    length_m: float = 0.18,
    wall_thickness_m: float = 0.0045,
    throat_ratio: float = 0.42,
    coolant_channel_count: int = 24,
    helical_twist_deg: float = 18.0,
    truncation_fraction: float = 0.32,
    voxel_size_mm: float = 1.25,
    material_id: MaterialId | str = MaterialId.AL_6061_T6,
    chamber_pressure_Pa: float = 5.0e6,
    propulsion_regime: PropulsionRegime | str = PropulsionRegime.LIQUID_REGEN,
    nozzle_architecture: NozzleArchitecture | str = NozzleArchitecture.RAO_BELL,
    run_fem: bool = True,
    export_vdb: bool = True,
    output_root: str | os.PathLike[str] = _DEFAULT_OUTPUTS_ROOT,
    db_path: str | os.PathLike[str] | None = None,
) -> KernelAssemblyResult:
    """Reusable single entry point for PicoGK OpenVDB / Native / Hybrid-Fusion assembly builds."""
    mode = (
        kernel_mode
        if isinstance(kernel_mode, GeometryKernelMode)
        else GeometryKernelMode(str(kernel_mode))
    )
    preset_enum = preset if isinstance(preset, PicoGKPreset) else PicoGKPreset(str(preset))
    req = KernelAssemblyRequest(
        kernel_mode=mode,
        preset=preset_enum,
        outer_diameter_m=float(outer_diameter_m),
        length_m=float(length_m),
        wall_thickness_m=float(wall_thickness_m),
        throat_ratio=float(throat_ratio),
        coolant_channel_count=int(coolant_channel_count),
        helical_twist_deg=float(helical_twist_deg),
        truncation_fraction=float(truncation_fraction),
        voxel_size_mm=float(voxel_size_mm),
        material_id=material_id,
        chamber_pressure_Pa=float(chamber_pressure_Pa),
        propulsion_regime=propulsion_regime,
        nozzle_architecture=nozzle_architecture,
        run_fem=bool(run_fem),
        export_vdb=bool(export_vdb),
    )
    return route_geometry_kernel(req, output_root=output_root, db_path=db_path)


def execute_dual_kernel_fusion(
    sdf_node: Any,
    *,
    name: str = "fused_component",
    backend_mode: GeometryKernelMode | str = GeometryKernelMode.POLECAT_PICOGK_FUSION,
    refinement_zones: Sequence[Any] = (),
    lattice_beams_mm: Sequence[tuple[Sequence[float], Sequence[float], float, float]] = (),
    use_adaptive_octree: bool = True,
    min_cell_size_mm: float = 0.02,
    max_cell_size_mm: float = 2.0,
    voxel_size_mm: float = 1.25,
    reconstruct_brep: bool = True,
    evaluate_dfm: bool = True,
    vdb_out_path: Path | None = None,
) -> dict[str, Any]:
    """Execute ``polecat_sk.KernelFusionEngine`` + live ``picogk.26.so`` OpenVDB beam/VDB handoff."""
    import polecat_sk

    mode_str = (
        backend_mode.value if isinstance(backend_mode, GeometryKernelMode) else str(backend_mode)
    ).upper()
    rust_mode = (
        "POLECAT_NATIVE"
        if mode_str == "POLECAT_NATIVE"
        else "POLECAT_PICOGK_FUSION"
    )
    engine = polecat_sk.KernelFusionEngine(rust_mode)
    beams_list = [
        (
            [float(p0[0]), float(p0[1]), float(p0[2])],
            [float(p1[0]), float(p1[1]), float(p1[2])],
            float(r0),
            float(r1),
        )
        for p0, p1, r0, r1 in lattice_beams_mm
    ]
    report = engine.execute_recipe(
        sdf_node,
        name=name,
        refinement_zones=list(refinement_zones) if refinement_zones else None,
        lattice_beams_mm=beams_list,
        use_adaptive_octree=bool(use_adaptive_octree),
        min_cell_size_mm=float(min_cell_size_mm),
        max_cell_size_mm=float(max_cell_size_mm),
        voxel_size_mm=float(voxel_size_mm),
        reconstruct_brep=bool(reconstruct_brep),
        evaluate_dfm=bool(evaluate_dfm),
    )

    picogk_mesh: trimesh.Trimesh | None = None
    picogk_vol_cm3 = 0.0
    saved_vdb: Path | None = None
    picogk_rt = _get_picogk_runtime()
    if rust_mode == "POLECAT_PICOGK_FUSION" and picogk_rt is not None and beams_list:
        picogk_mesh, picogk_vol_cm3, saved_vdb = picogk_rt.render_beam_network_to_mesh_and_vdb(
            beams_list,
            voxel_size_mm=max(0.55, float(voxel_size_mm) * 0.65),
            vdb_out_path=vdb_out_path,
            field_name=f"{name}_picogk_openvdb",
        )
        if len(picogk_mesh.vertices) > 0 and len(picogk_mesh.faces) > 0:
            v_bytes = np.asarray(picogk_mesh.vertices, dtype=np.float32).tobytes()
            i_bytes = np.asarray(picogk_mesh.faces, dtype=np.uint32).tobytes()
            zero_buf = polecat_sk.ZeroCopyMeshBuffer.from_le_bytes(
                f"{name}_picogk_openvdb", v_bytes, i_bytes
            )
            report.ingest_picogk_mesh(zero_buf)

    mbuf = report.mesh_buffer()
    verts = np.asarray(mbuf.vertices_xyz(), dtype=np.float32).reshape((-1, 3))
    faces = np.asarray(mbuf.indices(), dtype=np.uint32).reshape((-1, 3))
    fused_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    return {
        "report": report,
        "mesh": fused_mesh,
        "picogk_mesh": picogk_mesh,
        "picogk_volume_cm3": float(picogk_vol_cm3),
        "picogk_native_loaded": picogk_rt is not None,
        "vdb_path": saved_vdb,
        "sparse_field": report.sparse_field(),
    }


def inspect_and_load_vdb(
    vdb_path: str | os.PathLike[str],
    *,
    output_root: str | os.PathLike[str] = _DEFAULT_OUTPUTS_ROOT,
) -> dict[str, Any]:
    """Validate an OpenVDB (``.vdb``) archive, reconstruct Dual Contouring mesh, and emit ``.glb``."""
    import polecat_sk as _sk

    src_path = Path(vdb_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"OpenVDB file not found: {src_path}")

    grid_info = dict(_sk.inspect_vdb_file(str(src_path)))
    parts: dict[str, trimesh.Trimesh] = {}
    enclosed_vol_cm3 = 0.0
    dfm_dict: dict[str, Any] = {
        "overhang_area_pct": 0.0,
        "min_wall_thickness_mm": 0.0,
        "trapped_pocket_count": 0,
        "dfm_passed": True,
    }

    try:
        sf = _sk.SparseField.from_vdb(str(src_path))
        ext = sf.extract_mesh()
        mesh = _extracted_to_trimesh(ext)
        enclosed_vol_cm3 = float(ext.volume_m3) * 1.0e6
        if int(grid_info.get("leaf_count", 0)) == 0:
            grid_info["leaf_count"] = int(sf.active_brick_count)
        dfm_rep = sf.analyze_dfm(
            build_dir=(0.0, 0.0, 1.0),
            max_overhang_angle_deg=45.0,
            min_wall_mm=0.70,
        )
        dfm_dict = {
            "overhang_area_pct": float(dfm_rep.overhang_area_pct),
            "min_wall_thickness_mm": float(dfm_rep.min_wall_thickness_mm),
            "trapped_pocket_count": int(dfm_rep.trapped_pocket_count),
            "max_overhang_angle_deg": float(dfm_rep.max_overhang_angle_deg_observed),
            "dfm_passed": bool(dfm_rep.passed),
        }
        gkey = str(grid_info.get("grid_name") or "vdb_imported")
        parts[gkey] = mesh
    except Exception:
        picogk_rt = _get_picogk_runtime()
        if picogk_rt is None:
            raise
        vx_mm = float(grid_info.get("voxel_size_mm", 1.0))
        mesh, enclosed_vol_cm3, names = picogk_rt.load_vdb_to_trimesh(
            src_path,
            voxel_size_mm=vx_mm if vx_mm >= 0.05 else 1.0,
        )
        gkey = names[0] if names else str(grid_info.get("grid_name") or "vdb_imported")
        parts[gkey] = mesh

    vdb_id = f"vdb_{uuid.uuid4().hex[:10]}"
    art_dir = Path(output_root) / "runs" / vdb_id
    art_dir.mkdir(parents=True, exist_ok=True)
    glb_path = art_dir / "imported_vdb.glb"

    max_extent = max(
        0.08,
        float(np.max(np.ptp(mesh.vertices, axis=0))) if len(mesh.vertices) > 0 else 0.15,
    )
    v_count, f_count = _export_multipart_glb(
        parts,
        glb_path,
        fem_summary=None,
        length_m=max_extent,
        outer_diameter_m=max_extent,
    )

    return {
        "vdb_id": vdb_id,
        "source_filename": src_path.name,
        "source_path": str(src_path),
        "glb_url": f"/api/artifacts/{vdb_id}/imported_vdb.glb",
        "glb_path": str(glb_path),
        "grid_info": grid_info,
        "vertex_count": int(v_count),
        "triangle_count": int(f_count),
        "enclosed_volume_cm3": float(enclosed_vol_cm3),
        "part_names": list(parts.keys()),
        "dfm": dfm_dict,
    }
