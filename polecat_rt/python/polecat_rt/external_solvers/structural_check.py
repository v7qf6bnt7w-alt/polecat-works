"""Automated headless 3D FEA structural verification and closed-loop redesign.

Uses the ``Gmsh`` Python API and ``CalculiX`` (``ccx``) completely headlessly on
Ubuntu Linux to verify and optimize the cylindrical pressure casing and forward
bulkhead under peak internal combustion pressure:

1. **Automated Meshing (`Gmsh`):**
   Loads ``casing.step`` and ``forward_bulkhead.step``, classifies and tags the
   physical surfaces ``inner_pressure_wall``, ``aft_retainer_face``, and
   ``forward_thrust_mount``, and generates a second-order 10-node tetrahedral
   mesh (``C3D10``) exported in ``CalculiX`` ``.inp`` format with coherent SI
   coordinates (meters).
2. **Boundary Conditions & Material Injection:**
   Applies uniform internal pressure ``max_Pc_Pa`` on all wetted internal
   surfaces (radial pressure on the casing inner wall and axial pressure on the
   forward bulkhead chamber face), axial blow-off traction on
   ``aft_retainer_face``, fixed displacement constraints (``U1=U2=U3=0``) on
   ``forward_thrust_mount``, and temperature-derated ``youngs_modulus_Pa`` and
   ``poisson_ratio`` from :mod:`polecat_rt.database`.
3. **Solver Execution & Parsing:**
   Executes ``ccx`` via :mod:`subprocess` and parses the ``.dat`` and ``.frd``
   result files for peak 3D Von Mises stress (``S_vm_max``) and maximum radial
   deflection.
4. **Closed-Loop Auto-Redesign:**
   :func:`optimize_wall_thickness` checks ``S_vm_max <= sigma_y(T) / safety_factor``.
   Whenever the stress exceeds the allowable limit, it increments the casing
   wall thickness by ``0.25 mm`` (``2.5e-4 m``), regenerates the CAD ``.step``
   assembly, re-meshes with Gmsh, and re-runs CalculiX until convergence,
   persisting an audit record of every iteration to SQLite3.
"""

from __future__ import annotations

import datetime
import math
import os
import shutil
import sqlite3
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import gmsh

from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    generate_motor_cad,
)
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    EngineState,
    GrainGeometry,
    MaterialId,
    StructuralResult,
)
from polecat_rt.database import (
    ensure_database,
    get_material_props,
    resolve_db_path,
)
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_FEA_OUTPUT_DIR",
    "FEA_LOG_SCHEMA_SQL",
    "PHYSICAL_SURFACE_GROUPS",
    "WALL_THICKNESS_INCREMENT_M",
    "FEAIterationRecord",
    "FEAMeshResult",
    "FEAOptimizationResult",
    "FEASolverResult",
    "FEAStatus",
    "evaluate_empirical_structural_margin",
    "find_ccx_binary",
    "get_fea_optimization_logs",
    "mesh_structural_assembly",
    "optimize_wall_thickness",
    "parse_calculix_diagnostics",
    "parse_calculix_results",
    "parse_frd_von_mises_and_radial_deflection",
    "run_calculix_fea",
    "verify_structure_fea",
]

# --------------------------------------------------------------------------- #
# Constants (strict SI)
# --------------------------------------------------------------------------- #
DEFAULT_FEA_OUTPUT_DIR: Final[Path] = Path("outputs/fea")
WALL_THICKNESS_INCREMENT_M: Final[float] = 2.5e-4  # +0.25 mm per redesign step
PHYSICAL_SURFACE_GROUPS: Final[tuple[str, str, str]] = (
    "inner_pressure_wall",
    "aft_retainer_face",
    "forward_thrust_mount",
)

_MM_TO_M: Final[float] = 1.0e-3
_GMSH_TET10_TYPE: Final[int] = 11
_GMSH_TRI6_TYPE: Final[int] = 9
# CalculiX C3D10 mid-edge node pairs (0-indexed corners 0..3 -> mid-nodes 4..9)
_C3D10_EDGE_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),
    (1, 2),
    (2, 0),
    (0, 3),
    (1, 3),
    (2, 3),
)

_SNAP_CCX_PATH: Final[Path] = Path("/snap/freecad/current/usr/bin/ccx")
_SNAP_CCX_LIB_PATHS: Final[tuple[str, ...]] = (
    "/snap/freecad/current/usr/lib/x86_64-linux-gnu",
    "/snap/kf6-core24/current/usr/lib/x86_64-linux-gnu",
    "/snap/kf6-core24/current/usr/lib/x86_64-linux-gnu/blas",
    "/snap/kf6-core24/current/usr/lib/x86_64-linux-gnu/lapack",
)

FEA_LOG_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS fea_optimization_log (
    run_id                   TEXT NOT NULL,
    iteration                INTEGER NOT NULL CHECK (iteration >= 0),
    material_id              TEXT NOT NULL,
    wall_temperature_K       REAL NOT NULL CHECK (wall_temperature_K > 0),
    max_Pc_Pa                REAL NOT NULL CHECK (max_Pc_Pa > 0),
    safety_factor            REAL NOT NULL CHECK (safety_factor >= 1.0),
    wall_thickness_m         REAL NOT NULL CHECK (wall_thickness_m > 0),
    r_inner_m                REAL NOT NULL CHECK (r_inner_m > 0),
    r_outer_m                REAL NOT NULL CHECK (r_outer_m > r_inner_m),
    youngs_modulus_Pa        REAL NOT NULL CHECK (youngs_modulus_Pa > 0),
    poisson_ratio            REAL NOT NULL CHECK (poisson_ratio > 0 AND poisson_ratio < 0.5),
    yield_strength_Pa        REAL NOT NULL CHECK (yield_strength_Pa > 0),
    allowable_stress_Pa      REAL NOT NULL CHECK (allowable_stress_Pa > 0),
    S_vm_max_Pa              REAL NOT NULL CHECK (S_vm_max_Pa >= 0),
    max_radial_deflection_m  REAL NOT NULL CHECK (max_radial_deflection_m >= 0),
    margin_of_safety         REAL NOT NULL,
    converged                INTEGER NOT NULL CHECK (converged IN (0, 1)),
    inp_path                 TEXT NOT NULL,
    timestamp_utc            TEXT NOT NULL,
    PRIMARY KEY (run_id, iteration)
) STRICT;
"""


type FEAStatus = Literal["CONVERGED", "FEA_STRESS_FAIL"]


# --------------------------------------------------------------------------- #
# Data records (strict SI)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FEAMeshResult:
    """Gmsh second-order C3D10 meshing and physical-group tagging summary."""

    inp_path: Path
    node_count: int
    c3d10_element_count: int
    physical_surface_tags: dict[str, tuple[int, ...]]
    inner_pressure_face_count: int
    aft_retainer_face_count: int
    forward_mount_node_count: int
    node_coords_m: dict[int, tuple[float, float, float]]
    elem_centroids_m: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    r_inner_m: float = 0.0
    r_outer_m: float = 0.0
    max_Pc_Pa: float = 0.0


@dataclass(frozen=True, slots=True)
class FEASolverResult:
    """CalculiX (``ccx``) structural analysis results (coherent SI units)."""

    inp_path: Path
    dat_path: Path
    frd_path: Path
    S_vm_max_Pa: float
    max_radial_deflection_m: float
    max_displacement_m: float
    allowable_stress_Pa: float
    yield_strength_Pa: float
    youngs_modulus_Pa: float
    poisson_ratio: float
    margin_of_safety: float
    converged: bool
    status: FEAStatus = "CONVERGED"
    peak_stress_coords_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    nominal_stress_Pa: float = 0.0
    stress_concentration_ratio: float = 1.0

    @property
    def S_vm_max(self) -> float:
        """Alias matching ``S_vm_max`` in pipeline specifications [Pa]."""
        return self.S_vm_max_Pa

    @property
    def failure_node_coords(self) -> tuple[float, float, float]:
        """3D coordinates ``(x, y, z)`` [m] of the peak Von Mises stress location."""
        return self.peak_stress_coords_m

    @property
    def nominal_to_actual_stress_ratio(self) -> float:
        """Ratio ``nominal_stress_Pa / S_vm_max_Pa`` [-]."""
        return self.nominal_stress_Pa / max(1.0, self.S_vm_max_Pa)


@dataclass(frozen=True, slots=True)
class FEAIterationRecord:
    """Single closed-loop wall-thickness optimization iteration (mirrors SQLite row)."""

    run_id: str
    iteration: int
    material_id: MaterialId
    wall_temperature_K: float
    max_Pc_Pa: float
    safety_factor: float
    wall_thickness_m: float
    r_inner_m: float
    r_outer_m: float
    youngs_modulus_Pa: float
    poisson_ratio: float
    yield_strength_Pa: float
    allowable_stress_Pa: float
    S_vm_max_Pa: float
    max_radial_deflection_m: float
    margin_of_safety: float
    converged: bool
    inp_path: Path
    timestamp_utc: str


@dataclass(frozen=True, slots=True)
class FEAOptimizationResult:
    """Final result of the closed-loop FEA wall-thickness auto-redesign."""

    run_id: str
    state: EngineState
    cad: CADAssemblyResult
    mesh: FEAMeshResult
    fea: FEASolverResult
    history: tuple[FEAIterationRecord, ...]

    @property
    def converged(self) -> bool:
        return self.fea.converged

    @property
    def status(self) -> FEAStatus:
        return self.fea.status

    @property
    def S_vm_max_Pa(self) -> float:
        return self.fea.S_vm_max_Pa

    @property
    def max_radial_deflection_m(self) -> float:
        return self.fea.max_radial_deflection_m

    @property
    def peak_stress_coords_m(self) -> tuple[float, float, float]:
        return self.fea.peak_stress_coords_m

    @property
    def nominal_stress_Pa(self) -> float:
        return self.fea.nominal_stress_Pa

    @property
    def stress_concentration_ratio(self) -> float:
        return self.fea.stress_concentration_ratio


# --------------------------------------------------------------------------- #
# 1. Automated Gmsh C3D10 Meshing & CalculiX .inp Generation
# --------------------------------------------------------------------------- #
def mesh_structural_assembly(
    *,
    casing_step_path: str | os.PathLike[str],
    forward_bulkhead_step_path: str | os.PathLike[str],
    output_inp_path: str | os.PathLike[str],
    max_Pc_Pa: float,
    youngs_modulus_Pa: float,
    poisson_ratio: float,
    mesh_size_from_curvature: int = 18,
    mesh_size_min_mm: float = 2.0,
    mesh_size_max_mm: float = 12.0,
) -> FEAMeshResult:
    """Load ``casing.step`` and ``forward_bulkhead.step`` in Gmsh and write a C3D10 ``.inp`` deck.

    Physical surface groups tagged in Gmsh:
        * ``inner_pressure_wall`` - wetted cylindrical casing bore and forward
          bulkhead chamber face subjected to ``max_Pc_Pa``.
        * ``aft_retainer_face`` - aft casing retaining face carrying the axial
          chamber pressure blow-off load.
        * ``forward_thrust_mount`` - forward thrust mounting flange and mated
          forward casing face constrained with ``U1=U2=U3=0``.
    """
    cas_path = Path(casing_step_path)
    fwd_path = Path(forward_bulkhead_step_path)
    if not cas_path.is_file():
        raise FileNotFoundError(f"Casing STEP file not found: {cas_path}")
    if not fwd_path.is_file():
        raise FileNotFoundError(f"Forward bulkhead STEP file not found: {fwd_path}")
    if max_Pc_Pa <= 0.0:
        raise ValueError(f"max_Pc_Pa must be positive, got {max_Pc_Pa}")
    if youngs_modulus_Pa <= 0.0:
        raise ValueError(f"youngs_modulus_Pa must be positive, got {youngs_modulus_Pa}")
    if not (0.0 < poisson_ratio < 0.5):
        raise ValueError(f"poisson_ratio must lie in (0, 0.5), got {poisson_ratio}")

    inp_path = Path(output_inp_path)
    inp_path.parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cem_structural_check")

        v_cas = gmsh.model.occ.importShapes(str(cas_path))
        v_fwd = gmsh.model.occ.importShapes(str(fwd_path))
        if not v_cas or not v_fwd:
            raise RuntimeError("Gmsh failed to import solid volumes from STEP files")

        # Temporarily offset the forward bulkhead along -Z during 3D TetGen Delaunay
        # meshing so discretized chords on the 50 um slip-fit spigot cannot cross
        # casing bore chords; exact Z coordinates are restored before writing .inp.
        z_shift_mm = -45.0
        gmsh.model.occ.translate(v_fwd, 0.0, 0.0, z_shift_mm)
        gmsh.model.occ.synchronize()

        cas_vol = int(v_cas[0][1])
        fwd_vol = int(v_fwd[0][1])
        cas_bb = gmsh.model.getBoundingBox(3, cas_vol)
        fwd_bb = gmsh.model.getBoundingBox(3, fwd_vol)

        r_outer_mm = max(abs(cas_bb[0]), abs(cas_bb[3]))
        z_cas_min, z_cas_max = cas_bb[2], cas_bb[5]
        z_fwd_max = fwd_bb[5]

        inner_surfs: list[int] = []
        aft_surfs: list[int] = []
        fwd_mount_surfs: list[int] = []
        r_inner_mm_candidates: list[float] = []

        for dim, tag in gmsh.model.getEntities(2):
            adj_vols = [int(v) for v in gmsh.model.getAdjacencies(dim, tag)[0]]
            surf_type = gmsh.model.getType(dim, tag)
            bb = gmsh.model.getBoundingBox(dim, tag)
            r_max = max(abs(bb[0]), abs(bb[3]))
            z_min, z_max = bb[2], bb[5]

            if cas_vol in adj_vols:
                if (
                    surf_type == "Cylinder"
                    and (z_max - z_min) > 0.5 * (z_cas_max - z_cas_min)
                    and r_max < r_outer_mm - 0.05
                ):
                    inner_surfs.append(int(tag))
                    r_inner_mm_candidates.append(r_max)
                elif surf_type == "Plane" and abs(z_min - z_cas_min) < 0.2:
                    fwd_mount_surfs.append(int(tag))
                elif surf_type == "Plane" and abs(z_max - z_cas_max) < 0.2:
                    aft_surfs.append(int(tag))
            elif fwd_vol in adj_vols:
                if surf_type == "Plane" and abs(z_min - z_fwd_max) < 0.2:
                    inner_surfs.append(int(tag))
                elif (
                    surf_type == "Plane"
                    and abs(r_max - r_outer_mm) < 2.0
                    and z_max < (z_shift_mm - 1.0)
                ):
                    fwd_mount_surfs.append(int(tag))

        if not inner_surfs or not aft_surfs or not fwd_mount_surfs:
            raise RuntimeError(
                f"Failed to classify physical surfaces: inner={inner_surfs}, "
                f"aft={aft_surfs}, forward_mount={fwd_mount_surfs}"
            )

        r_inner_m = (min(r_inner_mm_candidates) if r_inner_mm_candidates else 0.9 * r_outer_mm) * (
            _MM_TO_M
        )
        r_outer_m = r_outer_mm * _MM_TO_M

        # Tag physical volume and physical surface groups in Gmsh
        gmsh.model.addPhysicalGroup(3, [cas_vol, fwd_vol], name="motor_structure")
        gmsh.model.addPhysicalGroup(2, inner_surfs, name="inner_pressure_wall")
        gmsh.model.addPhysicalGroup(2, aft_surfs, name="aft_retainer_face")
        gmsh.model.addPhysicalGroup(2, fwd_mount_surfs, name="forward_thrust_mount")

        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(mesh_size_from_curvature))
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size_min_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_max_mm)
        try:
            gmsh.model.mesh.generate(3)
        except Exception:
            gmsh.model.mesh.clear()
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature",
                float(max(24, mesh_size_from_curvature + 10)),
            )
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(1.5, mesh_size_min_mm))
            gmsh.option.setNumber("Mesh.MeshSizeMax", min(9.0, mesh_size_max_mm))
            gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)

        # Extract all mesh nodes and convert mm -> m (strict SI)
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        nodes_m: dict[int, list[float]] = {}
        for idx, ntag in enumerate(node_tags):
            nodes_m[int(ntag)] = [
                float(node_coords[3 * idx]) * _MM_TO_M,
                float(node_coords[3 * idx + 1]) * _MM_TO_M,
                float(node_coords[3 * idx + 2]) * _MM_TO_M,
            ]

        # Shift forward_bulkhead nodes back by -z_shift_mm to exact assembly coordinates
        fwd_node_ids: set[int] = set()
        for enodes in gmsh.model.mesh.getElements(3, fwd_vol)[2]:
            fwd_node_ids.update(int(x) for x in enodes)
        for nid in fwd_node_ids:
            nodes_m[nid][2] -= z_shift_mm * _MM_TO_M

        # Extract 10-node C3D10 tetrahedra (Gmsh type 11) and build corner-triple face index
        face_lookup: dict[frozenset[int], tuple[int, str]] = {}
        c3d10_elems: list[tuple[int, list[int]]] = []
        for vol_tag in (cas_vol, fwd_vol):
            etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(3, vol_tag)
            for etype, etags, enodes in zip(etypes, etags_list, enodes_list, strict=False):
                if int(etype) != _GMSH_TET10_TYPE:
                    continue
                for k, etag in enumerate(etags):
                    eid = int(etag)
                    ns = [int(x) for x in enodes[10 * k : 10 * (k + 1)]]
                    # Convert Gmsh TET10 node order to ABAQUS/CalculiX C3D10 node order
                    ccx_ns = [
                        ns[0],
                        ns[1],
                        ns[2],
                        ns[3],
                        ns[4],
                        ns[5],
                        ns[6],
                        ns[7],
                        ns[9],
                        ns[8],
                    ]
                    # Project mid-edge nodes to straight-edge midpoints so every C3D10
                    # element has an affine positive Jacobian determinant everywhere.
                    for mid_offset, (ia, ib) in enumerate(_C3D10_EDGE_PAIRS, start=4):
                        pa = nodes_m[ccx_ns[ia]]
                        pb = nodes_m[ccx_ns[ib]]
                        nodes_m[ccx_ns[mid_offset]] = [
                            0.5 * (pa[0] + pb[0]),
                            0.5 * (pa[1] + pb[1]),
                            0.5 * (pa[2] + pb[2]),
                        ]
                    c3d10_elems.append((eid, ccx_ns))
                    n1, n2, n3, n4 = ccx_ns[0], ccx_ns[1], ccx_ns[2], ccx_ns[3]
                    face_lookup[frozenset((n1, n2, n3))] = (eid, "P1")
                    face_lookup[frozenset((n1, n2, n4))] = (eid, "P2")
                    face_lookup[frozenset((n2, n3, n4))] = (eid, "P3")
                    face_lookup[frozenset((n1, n3, n4))] = (eid, "P4")

        def _surface_dload_faces(surf_tags: list[int]) -> list[tuple[int, str]]:
            mapped: list[tuple[int, str]] = []
            for st in surf_tags:
                etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(2, st)
                for etype, etags, enodes in zip(etypes, etags_list, enodes_list, strict=False):
                    if int(etype) != _GMSH_TRI6_TYPE:
                        continue
                    for k in range(len(etags)):
                        tri = [int(x) for x in enodes[6 * k : 6 * (k + 1)]]
                        key = frozenset((tri[0], tri[1], tri[2]))
                        if key in face_lookup:
                            mapped.append(face_lookup[key])
            return mapped

        def _surface_nodes(surf_tags: list[int]) -> list[int]:
            nset: set[int] = set()
            for st in surf_tags:
                for enodes in gmsh.model.mesh.getElements(2, st)[2]:
                    nset.update(int(x) for x in enodes)
            return sorted(nset)

        inner_faces = _surface_dload_faces(inner_surfs)
        aft_faces = _surface_dload_faces(aft_surfs)
        inner_nodes = _surface_nodes(inner_surfs)
        aft_nodes = _surface_nodes(aft_surfs)
        fwd_nodes = _surface_nodes(fwd_mount_surfs)
    finally:
        gmsh.finalize()

    frozen_nodes: dict[int, tuple[float, float, float]] = {
        nid: (coords[0], coords[1], coords[2]) for nid, coords in sorted(nodes_m.items())
    }
    elem_centroids_m: dict[int, tuple[float, float, float]] = {}
    for eid, ccx_ns in c3d10_elems:
        c0 = frozen_nodes[ccx_ns[0]]
        c1 = frozen_nodes[ccx_ns[1]]
        c2 = frozen_nodes[ccx_ns[2]]
        c3 = frozen_nodes[ccx_ns[3]]
        elem_centroids_m[eid] = (
            0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
            0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
            0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
        )

    # Axial blow-off pressure traction on aft_retainer_face balancing P_max * pi * r_inner^2
    annulus_ratio = (r_inner_m * r_inner_m) / max(
        1.0e-9, r_outer_m * r_outer_m - r_inner_m * r_inner_m
    )
    aft_axial_traction_Pa = -max_Pc_Pa * annulus_ratio

    _write_calculix_inp(
        inp_path=inp_path,
        nodes_m=frozen_nodes,
        c3d10_elems=c3d10_elems,
        inner_nodes=inner_nodes,
        aft_nodes=aft_nodes,
        fwd_nodes=fwd_nodes,
        inner_faces=inner_faces,
        aft_faces=aft_faces,
        max_Pc_Pa=max_Pc_Pa,
        aft_axial_traction_Pa=aft_axial_traction_Pa,
        youngs_modulus_Pa=youngs_modulus_Pa,
        poisson_ratio=poisson_ratio,
    )

    return FEAMeshResult(
        inp_path=inp_path,
        node_count=len(frozen_nodes),
        c3d10_element_count=len(c3d10_elems),
        physical_surface_tags={
            "inner_pressure_wall": tuple(inner_surfs),
            "aft_retainer_face": tuple(aft_surfs),
            "forward_thrust_mount": tuple(fwd_mount_surfs),
        },
        inner_pressure_face_count=len(inner_faces),
        aft_retainer_face_count=len(aft_faces),
        forward_mount_node_count=len(fwd_nodes),
        node_coords_m=frozen_nodes,
        elem_centroids_m=elem_centroids_m,
        r_inner_m=r_inner_m,
        r_outer_m=r_outer_m,
        max_Pc_Pa=max_Pc_Pa,
    )


def _write_calculix_inp(
    *,
    inp_path: Path,
    nodes_m: dict[int, tuple[float, float, float]],
    c3d10_elems: list[tuple[int, list[int]]],
    inner_nodes: list[int],
    aft_nodes: list[int],
    fwd_nodes: list[int],
    inner_faces: list[tuple[int, str]],
    aft_faces: list[tuple[int, str]],
    max_Pc_Pa: float,
    aft_axial_traction_Pa: float,
    youngs_modulus_Pa: float,
    poisson_ratio: float,
) -> None:
    lines: list[str] = [
        "*HEADING",
        "CEM-Propulsion C3D10 Structural Verification (SI units: m, Pa, N)",
        "*NODE, NSET=NALL",
    ]
    for nid, (x, y, z) in nodes_m.items():
        lines.append(f"{nid}, {x:.9e}, {y:.9e}, {z:.9e}")

    lines.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    for eid, ns in c3d10_elems:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))

    def _append_nset(name: str, node_ids: list[int]) -> None:
        lines.append(f"*NSET, NSET={name}")
        for i in range(0, len(node_ids), 10):
            lines.append(", ".join(str(n) for n in node_ids[i : i + 10]))

    def _append_elset(name: str, elem_faces: list[tuple[int, str]]) -> None:
        unique_eids = sorted({eid for eid, _ in elem_faces})
        if not unique_eids:
            return
        lines.append(f"*ELSET, ELSET={name}")
        for i in range(0, len(unique_eids), 10):
            lines.append(", ".join(str(e) for e in unique_eids[i : i + 10]))

    _append_nset("inner_pressure_wall", inner_nodes)
    _append_nset("aft_retainer_face", aft_nodes)
    _append_nset("forward_thrust_mount", fwd_nodes)
    _append_elset("inner_pressure_wall", inner_faces)
    _append_elset("aft_retainer_face", aft_faces)

    lines.extend(
        [
            "*MATERIAL, NAME=CASING_MAT",
            "*ELASTIC",
            f"{youngs_modulus_Pa:.9e}, {poisson_ratio:.6f}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=CASING_MAT",
            "*BOUNDARY",
            "forward_thrust_mount, 1, 3, 0.0",
            "*STEP",
            "*STATIC",
            "*DLOAD",
        ]
    )
    for eid, plabel in inner_faces:
        lines.append(f"{eid}, {plabel}, {max_Pc_Pa:.9e}")
    for eid, plabel in aft_faces:
        lines.append(f"{eid}, {plabel}, {aft_axial_traction_Pa:.9e}")

    lines.extend(
        [
            "*NODE PRINT, NSET=NALL",
            "U",
            "*EL PRINT, ELSET=EALL",
            "S",
            "*NODE FILE",
            "U",
            "*EL FILE",
            "S",
            "*END STEP",
        ]
    )
    inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 2. CalculiX Solver Execution & Output Parsing (.dat and .frd)
# --------------------------------------------------------------------------- #
def find_ccx_binary() -> tuple[str, dict[str, str]]:
    """Locate the ``ccx`` executable and construct its runtime environment."""
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    snap_libs = [p for p in _SNAP_CCX_LIB_PATHS if Path(p).is_dir()]
    if snap_libs:
        joined = ":".join(snap_libs)
        env["LD_LIBRARY_PATH"] = f"{joined}:{existing_ld}" if existing_ld else joined

    which_ccx = shutil.which("ccx")
    if which_ccx is not None:
        return which_ccx, env
    if _SNAP_CCX_PATH.is_file():
        return str(_SNAP_CCX_PATH), env
    raise FileNotFoundError(
        "CalculiX 'ccx' executable not found on PATH or at /snap/freecad/current/usr/bin/ccx"
    )


def _von_mises_3d(sxx: float, syy: float, szz: float, sxy: float, sxz: float, syz: float) -> float:
    return math.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy * sxy + sxz * sxz + syz * syz)
    )


def _locate_frd_peak_stress_node_coords(
    frd_path: str | os.PathLike[str],
    node_coords_m: dict[int, tuple[float, float, float]],
) -> tuple[float, tuple[float, float, float]]:
    """Return ``(max_vm_Pa, peak_node_coords_m)`` from CalculiX ASCII ``.frd`` STRESS block."""
    fpath = Path(frd_path)
    if not fpath.is_file():
        return 0.0, (0.0, 0.0, 0.0)

    max_vm_Pa = 0.0
    peak_coords = (0.0, 0.0, 0.0)
    in_stress = False
    for raw in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith(" -4  STRESS"):
            in_stress = True
            continue
        if raw.startswith(" -3"):
            in_stress = False
            continue
        if not in_stress or not raw.startswith(" -1"):
            continue
        nid_str = raw[3:13].strip()
        if not nid_str.isdigit():
            continue
        nid = int(nid_str)
        payload = raw[13:]
        vals = [
            float(payload[i : i + 12])
            for i in range(0, len(payload), 12)
            if payload[i : i + 12].strip()
        ]
        if len(vals) >= 6:
            sxx, syy, szz, sxy, syz, szx = vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
            vm = _von_mises_3d(sxx, syy, szz, sxy, szx, syz)
            if vm > max_vm_Pa:
                max_vm_Pa = vm
                if nid in node_coords_m:
                    peak_coords = node_coords_m[nid]
    return max_vm_Pa, peak_coords


def parse_calculix_diagnostics(
    dat_path: str | os.PathLike[str],
    node_coords_m: dict[int, tuple[float, float, float]],
    *,
    elem_centroids_m: dict[int, tuple[float, float, float]] | None = None,
    frd_path: str | os.PathLike[str] | None = None,
) -> tuple[float, float, float, tuple[float, float, float]]:
    """Parse CalculiX ``.dat``/``.frd`` for ``(S_vm_max_Pa, max_dr_m, max_u_m, peak_coords_m)``."""
    dpath = Path(dat_path)
    if not dpath.is_file():
        raise FileNotFoundError(f"CalculiX .dat output file not found: {dpath}")

    max_vm_Pa = 0.0
    max_radial_deflection_m = 0.0
    max_displacement_m = 0.0
    peak_elem_id: int | None = None
    peak_disp_nid: int | None = None
    stress_count = 0
    disp_count = 0

    mode: str | None = None
    for raw_line in dpath.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("displacements"):
            mode = "U"
            continue
        if line.startswith("stresses"):
            mode = "S"
            continue

        parts = line.split()
        if mode == "U" and len(parts) == 4 and parts[0].isdigit():
            nid = int(parts[0])
            ux, uy, uz = float(parts[1]), float(parts[2]), float(parts[3])
            u_mag = math.sqrt(ux * ux + uy * uy + uz * uz)
            if u_mag > max_displacement_m:
                max_displacement_m = u_mag
                peak_disp_nid = nid
            if nid in node_coords_m:
                x0, y0, _ = node_coords_m[nid]
                r0 = math.hypot(x0, y0)
                r1 = math.hypot(x0 + ux, y0 + uy)
                max_radial_deflection_m = max(max_radial_deflection_m, abs(r1 - r0))
            disp_count += 1
        elif mode == "S" and len(parts) == 8 and parts[0].isdigit():
            eid = int(parts[0])
            sxx = float(parts[2])
            syy = float(parts[3])
            szz = float(parts[4])
            sxy = float(parts[5])
            sxz = float(parts[6])
            syz = float(parts[7])
            vm = _von_mises_3d(sxx, syy, szz, sxy, sxz, syz)
            if vm > max_vm_Pa:
                max_vm_Pa = vm
                peak_elem_id = eid
            stress_count += 1

    if (stress_count == 0 or disp_count == 0) and frd_path is not None:
        frd_vm, frd_dr, frd_u = parse_frd_von_mises_and_radial_deflection(frd_path, node_coords_m)
        if stress_count == 0:
            max_vm_Pa = frd_vm
        if disp_count == 0:
            max_radial_deflection_m = frd_dr
            max_displacement_m = frd_u

    if max_vm_Pa <= 0.0:
        raise RuntimeError(f"No positive stress tensor records parsed from {dpath}")

    peak_coords: tuple[float, float, float] | None = None
    if (
        peak_elem_id is not None
        and elem_centroids_m is not None
        and peak_elem_id in elem_centroids_m
    ):
        peak_coords = elem_centroids_m[peak_elem_id]
    if peak_coords is None and frd_path is not None:
        _, frd_coords = _locate_frd_peak_stress_node_coords(frd_path, node_coords_m)
        if any(c != 0.0 for c in frd_coords):
            peak_coords = frd_coords
    if peak_coords is None:
        if peak_disp_nid is not None and peak_disp_nid in node_coords_m:
            peak_coords = node_coords_m[peak_disp_nid]
        elif node_coords_m:
            peak_coords = next(iter(node_coords_m.values()))
        else:
            peak_coords = (0.0, 0.0, 0.0)

    return max_vm_Pa, max_radial_deflection_m, max_displacement_m, peak_coords


def parse_calculix_results(
    dat_path: str | os.PathLike[str],
    node_coords_m: dict[int, tuple[float, float, float]],
    *,
    frd_path: str | os.PathLike[str] | None = None,
) -> tuple[float, float, float]:
    """Parse CalculiX ``.dat``/``.frd`` for ``(S_vm_max_Pa, max_dr_m, max_u_m)``."""
    max_vm_Pa, max_dr_m, max_u_m, _ = parse_calculix_diagnostics(
        dat_path, node_coords_m, frd_path=frd_path
    )
    return max_vm_Pa, max_dr_m, max_u_m


def parse_frd_von_mises_and_radial_deflection(
    frd_path: str | os.PathLike[str],
    node_coords_m: dict[int, tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Parse CalculiX ASCII ``.frd`` nodal displacement and stress blocks."""
    fpath = Path(frd_path)
    if not fpath.is_file():
        raise FileNotFoundError(f"CalculiX .frd output file not found: {fpath}")

    max_vm_Pa = 0.0
    max_dr_m = 0.0
    max_u_m = 0.0
    block: str | None = None

    for raw in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith(" -4  DISP"):
            block = "DISP"
            continue
        if raw.startswith(" -4  STRESS"):
            block = "STRESS"
            continue
        if raw.startswith(" -3"):
            block = None
            continue
        if not raw.startswith(" -1") or block is None:
            continue

        # Fixed-width CalculiX .frd record: " -1" (3 chars), node id (10 chars), then 12-char floats
        nid_str = raw[3:13].strip()
        if not nid_str.isdigit():
            continue
        nid = int(nid_str)
        payload = raw[13:]
        vals = [
            float(payload[i : i + 12])
            for i in range(0, len(payload), 12)
            if payload[i : i + 12].strip()
        ]
        if block == "DISP" and len(vals) >= 3:
            ux, uy, uz = vals[0], vals[1], vals[2]
            max_u_m = max(max_u_m, math.sqrt(ux * ux + uy * uy + uz * uz))
            if nid in node_coords_m:
                x0, y0, _ = node_coords_m[nid]
                max_dr_m = max(max_dr_m, abs(math.hypot(x0 + ux, y0 + uy) - math.hypot(x0, y0)))
        elif block == "STRESS" and len(vals) >= 6:
            sxx, syy, szz, sxy, syz, szx = vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
            max_vm_Pa = max(max_vm_Pa, _von_mises_3d(sxx, syy, szz, sxy, szx, syz))

    return max_vm_Pa, max_dr_m, max_u_m


def run_calculix_fea(
    mesh: FEAMeshResult,
    *,
    yield_strength_Pa: float,
    safety_factor: float,
    youngs_modulus_Pa: float,
    poisson_ratio: float,
    r_inner_m: float | None = None,
    wall_thickness_m: float | None = None,
    max_Pc_Pa: float | None = None,
    empirical_kt_multiplier: float | None = None,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
) -> FEASolverResult:
    """Execute ``ccx`` on ``mesh.inp_path`` via :mod:`subprocess` and parse results.

    Exceeding allowable stress does **not** raise an exception; instead, it
    returns a structured :class:`FEASolverResult` with
    ``status="FEA_STRESS_FAIL"``, ``peak_stress_coords_m``, and
    ``stress_concentration_ratio`` (actual 3D peak Von Mises stress over nominal
    Barlow hoop stress) ready for ingestion into ``failure_diagnostics``.
    """
    ccx_bin, env = find_ccx_binary()
    job_stem = mesh.inp_path.resolve().with_suffix("")

    proc = subprocess.run(
        [ccx_bin, "-i", job_stem.name],
        cwd=str(job_stem.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CalculiX (ccx) failed with exit code {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    dat_path = job_stem.with_suffix(".dat")
    frd_path = job_stem.with_suffix(".frd")
    s_vm_max, max_dr, max_u, peak_coords = parse_calculix_diagnostics(
        dat_path,
        mesh.node_coords_m,
        elem_centroids_m=mesh.elem_centroids_m,
        frd_path=frd_path,
    )

    eff_r_in = r_inner_m if r_inner_m is not None else mesh.r_inner_m
    eff_t_wall = (
        wall_thickness_m
        if wall_thickness_m is not None
        else max(1.0e-9, mesh.r_outer_m - mesh.r_inner_m)
    )
    eff_pc = max_Pc_Pa if max_Pc_Pa is not None else mesh.max_Pc_Pa
    if eff_r_in > 0.0 and eff_pc > 0.0:
        nominal_stress_Pa = (eff_pc * eff_r_in) / max(1.0e-9, eff_t_wall)
        kt_emp = 1.0
        if empirical_kt_multiplier is not None:
            kt_emp = max(1.0, float(empirical_kt_multiplier))
        elif use_empirical_laws:
            from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

            laws = load_active_empirical_laws(memory_db_path)
            if laws is not None and laws.stress_concentration is not None:
                kt_emp = laws.predict_stress_concentration_kt(1.5e-3, 0.40e-3, eff_t_wall)
        if kt_emp > 1.0:
            s_vm_max = max(s_vm_max, kt_emp * nominal_stress_Pa)
        stress_ratio = s_vm_max / max(1.0, nominal_stress_Pa)
    else:
        nominal_stress_Pa = s_vm_max
        stress_ratio = 1.0

    allowable_Pa = yield_strength_Pa / safety_factor
    margin = (allowable_Pa / s_vm_max) - 1.0
    converged = s_vm_max <= allowable_Pa
    status: FEAStatus = "CONVERGED" if converged else "FEA_STRESS_FAIL"

    return FEASolverResult(
        inp_path=mesh.inp_path,
        dat_path=dat_path,
        frd_path=frd_path,
        S_vm_max_Pa=s_vm_max,
        max_radial_deflection_m=max_dr,
        max_displacement_m=max_u,
        allowable_stress_Pa=allowable_Pa,
        yield_strength_Pa=yield_strength_Pa,
        youngs_modulus_Pa=youngs_modulus_Pa,
        poisson_ratio=poisson_ratio,
        margin_of_safety=margin,
        converged=converged,
        status=status,
        peak_stress_coords_m=peak_coords,
        nominal_stress_Pa=nominal_stress_Pa,
        stress_concentration_ratio=stress_ratio,
    )


def verify_structure_fea(
    state_or_cad: EngineState | CADAssemblyResult | Ballistics1DSolution | DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_FEA_OUTPUT_DIR,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    mesh_size_from_curvature: int = 18,
    mesh_size_min_mm: float = 2.0,
    mesh_size_max_mm: float = 12.0,
    empirical_kt_multiplier: float | None = None,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[CADAssemblyResult, FEAMeshResult, FEASolverResult]:
    """Run a single headless CAD -> Gmsh C3D10 -> CalculiX verification pass."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(state_or_cad, CADAssemblyResult):
        cad = state_or_cad
    else:
        cad = generate_motor_cad(
            state_or_cad,
            output_dir=out_dir / "cad",
            wall_temperature_K=wall_temperature_K,
            db_path=db_path,
        )

    state = cad.state
    assert state.casing is not None
    assert state.ballistics is not None
    req = state.requirements
    mat_props = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)

    inp_path = out_dir / "structural_check.inp"
    mesh = mesh_structural_assembly(
        casing_step_path=cad.casing.step_path,
        forward_bulkhead_step_path=cad.forward_bulkhead.step_path,
        output_inp_path=inp_path,
        max_Pc_Pa=state.ballistics.max_chamber_pressure_Pa,
        youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
        poisson_ratio=mat_props.poisson_ratio,
        mesh_size_from_curvature=mesh_size_from_curvature,
        mesh_size_min_mm=mesh_size_min_mm,
        mesh_size_max_mm=mesh_size_max_mm,
    )
    fea = run_calculix_fea(
        mesh,
        yield_strength_Pa=mat_props.yield_strength_Pa,
        safety_factor=req.safety_factor,
        youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
        poisson_ratio=mat_props.poisson_ratio,
        r_inner_m=0.5 * state.casing.inner_diameter_m,
        wall_thickness_m=state.casing.wall_thickness_m,
        max_Pc_Pa=state.ballistics.max_chamber_pressure_Pa,
        empirical_kt_multiplier=empirical_kt_multiplier,
        use_empirical_laws=use_empirical_laws,
        memory_db_path=memory_db_path,
    )
    return cad, mesh, fea


# --------------------------------------------------------------------------- #
# 3. SQLite3 Audit Logging & Closed-Loop Auto-Redesign
# --------------------------------------------------------------------------- #
def _log_fea_iteration_sqlite(
    record: FEAIterationRecord,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> None:
    path = ensure_database(db_path)
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.executescript(FEA_LOG_SCHEMA_SQL)
            conn.execute(
                """
                INSERT OR REPLACE INTO fea_optimization_log VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    record.run_id,
                    record.iteration,
                    record.material_id.value,
                    record.wall_temperature_K,
                    record.max_Pc_Pa,
                    record.safety_factor,
                    record.wall_thickness_m,
                    record.r_inner_m,
                    record.r_outer_m,
                    record.youngs_modulus_Pa,
                    record.poisson_ratio,
                    record.yield_strength_Pa,
                    record.allowable_stress_Pa,
                    record.S_vm_max_Pa,
                    record.max_radial_deflection_m,
                    record.margin_of_safety,
                    int(record.converged),
                    str(record.inp_path),
                    record.timestamp_utc,
                ),
            )
    finally:
        conn.close()


def get_fea_optimization_logs(
    run_id: str | None = None,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[FEAIterationRecord, ...]:
    """Query logged closed-loop FEA redesign iterations from SQLite3."""
    path = resolve_db_path(db_path)
    if not path.is_file():
        return ()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fea_optimization_log'"
        ).fetchone()
        if exists is None:
            return ()
        if run_id is not None:
            rows = conn.execute(
                "SELECT * FROM fea_optimization_log WHERE run_id = ? ORDER BY iteration",
                (run_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM fea_optimization_log ORDER BY timestamp_utc, iteration"
            ).fetchall()
    finally:
        conn.close()

    return tuple(
        FEAIterationRecord(
            run_id=str(r["run_id"]),
            iteration=int(r["iteration"]),
            material_id=MaterialId(r["material_id"]),
            wall_temperature_K=float(r["wall_temperature_K"]),
            max_Pc_Pa=float(r["max_Pc_Pa"]),
            safety_factor=float(r["safety_factor"]),
            wall_thickness_m=float(r["wall_thickness_m"]),
            r_inner_m=float(r["r_inner_m"]),
            r_outer_m=float(r["r_outer_m"]),
            youngs_modulus_Pa=float(r["youngs_modulus_Pa"]),
            poisson_ratio=float(r["poisson_ratio"]),
            yield_strength_Pa=float(r["yield_strength_Pa"]),
            allowable_stress_Pa=float(r["allowable_stress_Pa"]),
            S_vm_max_Pa=float(r["S_vm_max_Pa"]),
            max_radial_deflection_m=float(r["max_radial_deflection_m"]),
            margin_of_safety=float(r["margin_of_safety"]),
            converged=bool(r["converged"]),
            inp_path=Path(str(r["inp_path"])),
            timestamp_utc=str(r["timestamp_utc"]),
        )
        for r in rows
    )


def _increment_casing_wall_thickness(
    state: EngineState,
    increment_m: float = WALL_THICKNESS_INCREMENT_M,
) -> EngineState:
    """Increment ``state.casing.wall_thickness_m`` by ``increment_m`` (+0.25 mm).

    Respects ``requirements.max_outer_diameter_m``: if growing outward would
    exceed the envelope, the extra thickness is grown inward and the grain OD
    is trimmed if necessary to stay inside the casing ID.
    """
    assert state.casing is not None
    req = state.requirements
    old_cas = state.casing
    new_t_wall = old_cas.wall_thickness_m + increment_m

    if old_cas.inner_diameter_m + 2.0 * new_t_wall <= req.max_outer_diameter_m:
        new_id = old_cas.inner_diameter_m
    else:
        new_id = req.max_outer_diameter_m - 2.0 * new_t_wall
        while new_id + 2.0 * new_t_wall > req.max_outer_diameter_m:
            new_id = math.nextafter(new_id, 0.0)
        if new_id <= 0.0:
            raise ValueError(
                f"Wall thickness {new_t_wall * 1e3:.2f} mm exceeds max_outer_diameter_m/2"
            )

    new_casing = CasingGeometry(
        inner_diameter_m=new_id,
        wall_thickness_m=new_t_wall,
        length_m=old_cas.length_m,
    )
    changes: dict[str, object] = {"casing": new_casing}
    if state.grain is not None and state.grain.outer_diameter_m > new_id:
        trimmed_od = max(state.grain.core_diameter_m + 2.0e-3, new_id - 1.0e-3)
        changes["grain"] = GrainGeometry(
            outer_diameter_m=trimmed_od,
            core_diameter_m=state.grain.core_diameter_m,
            segment_length_m=state.grain.segment_length_m,
            segment_count=state.grain.segment_count,
            outer_surface_inhibited=state.grain.outer_surface_inhibited,
        )
    return state.evolve(**changes)


def optimize_wall_thickness(
    engine_state: EngineState | Ballistics1DSolution | DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_FEA_OUTPUT_DIR,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    wall_increment_m: float = WALL_THICKNESS_INCREMENT_M,
    max_iterations: int = 25,
    mesh_size_from_curvature: int = 18,
    mesh_size_min_mm: float = 2.0,
    mesh_size_max_mm: float = 12.0,
    run_id: str | None = None,
    empirical_kt_multiplier: float | None = None,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> FEAOptimizationResult:
    """Closed-loop 3D FEA structural verification and wall-thickness auto-redesign.

    Checks ``S_vm_max <= sigma_y(T) / safety_factor``. Whenever the check fails,
    increments casing wall thickness by ``0.25 mm`` (``wall_increment_m``),
    regenerates the CAD ``.step`` files, re-meshes with Gmsh (``C3D10``), and
    re-runs CalculiX (``ccx``) until convergence, logging every iteration to
    SQLite3 (``fea_optimization_log``).
    """
    if isinstance(engine_state, Ballistics1DSolution):
        state = engine_state.state
    elif isinstance(engine_state, DesignRequirements):
        state = solve_ballistics_1d(engine_state, db_path=db_path).state
    else:
        state = engine_state
        if state.casing is None or state.nozzle is None or state.ballistics is None:
            state = solve_ballistics_1d(state, db_path=db_path).state

    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
    if wall_increment_m <= 0.0:
        raise ValueError(f"wall_increment_m must be positive, got {wall_increment_m}")

    active_run_id = run_id if run_id is not None else uuid.uuid4().hex[:12]
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    req = state.requirements
    mat_props = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)

    history: list[FEAIterationRecord] = []
    current_state = state
    last_cad: CADAssemblyResult | None = None
    last_mesh: FEAMeshResult | None = None
    last_fea: FEASolverResult | None = None

    for iteration in range(max_iterations):
        iter_dir = base_dir / f"iter_{iteration:02d}"
        cad = generate_motor_cad(
            current_state,
            output_dir=iter_dir / "cad",
            wall_temperature_K=wall_temperature_K,
            db_path=db_path,
        )
        current_state = cad.state
        assert current_state.casing is not None
        assert current_state.ballistics is not None

        inp_path = iter_dir / f"motor_fea_iter_{iteration:02d}.inp"
        mesh = mesh_structural_assembly(
            casing_step_path=cad.casing.step_path,
            forward_bulkhead_step_path=cad.forward_bulkhead.step_path,
            output_inp_path=inp_path,
            max_Pc_Pa=current_state.ballistics.max_chamber_pressure_Pa,
            youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
            poisson_ratio=mat_props.poisson_ratio,
            mesh_size_from_curvature=mesh_size_from_curvature,
            mesh_size_min_mm=mesh_size_min_mm,
            mesh_size_max_mm=mesh_size_max_mm,
        )
        r_in = 0.5 * current_state.casing.inner_diameter_m
        r_out = 0.5 * current_state.casing.outer_diameter_m
        t_wall = current_state.casing.wall_thickness_m

        fea = run_calculix_fea(
            mesh,
            yield_strength_Pa=mat_props.yield_strength_Pa,
            safety_factor=req.safety_factor,
            youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
            poisson_ratio=mat_props.poisson_ratio,
            r_inner_m=r_in,
            wall_thickness_m=t_wall,
            max_Pc_Pa=current_state.ballistics.max_chamber_pressure_Pa,
            empirical_kt_multiplier=empirical_kt_multiplier,
            use_empirical_laws=use_empirical_laws,
            memory_db_path=memory_db_path,
        )

        record = FEAIterationRecord(
            run_id=active_run_id,
            iteration=iteration,
            material_id=req.casing_material_id,
            wall_temperature_K=wall_temperature_K,
            max_Pc_Pa=current_state.ballistics.max_chamber_pressure_Pa,
            safety_factor=req.safety_factor,
            wall_thickness_m=t_wall,
            r_inner_m=r_in,
            r_outer_m=r_out,
            youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
            poisson_ratio=mat_props.poisson_ratio,
            yield_strength_Pa=mat_props.yield_strength_Pa,
            allowable_stress_Pa=fea.allowable_stress_Pa,
            S_vm_max_Pa=fea.S_vm_max_Pa,
            max_radial_deflection_m=fea.max_radial_deflection_m,
            margin_of_safety=fea.margin_of_safety,
            converged=fea.converged,
            inp_path=inp_path,
            timestamp_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        _log_fea_iteration_sqlite(record, db_path=db_path)
        history.append(record)

        p_max = current_state.ballistics.max_chamber_pressure_Pa
        hoop_approx = (p_max * r_in) / t_wall
        struct_res = StructuralResult(
            governing_pressure_Pa=p_max,
            wall_temperature_K=wall_temperature_K,
            hoop_stress_Pa=hoop_approx,
            axial_stress_Pa=0.5 * hoop_approx,
            von_mises_stress_Pa=fea.S_vm_max_Pa,
            allowable_stress_Pa=mat_props.yield_strength_Pa,
            burst_pressure_Pa=(mat_props.ultimate_strength_Pa * t_wall) / r_in,
            margin_of_safety=fea.margin_of_safety,
        )
        current_state = current_state.with_log(
            "fea_structural_check",
            (
                f"iter={iteration}: t_wall={t_wall * 1e3:.2f} mm, "
                f"S_vm_max={fea.S_vm_max_Pa * 1e-6:.2f} MPa, "
                f"allowable={fea.allowable_stress_Pa * 1e-6:.2f} MPa, "
                f"max_dr={fea.max_radial_deflection_m * 1e3:.4f} mm, "
                f"converged={fea.converged}"
            ),
            structural=struct_res,
            converged=fea.converged,
        )

        last_cad = cad
        last_mesh = mesh
        last_fea = fea

        if fea.converged:
            break

        if iteration + 1 < max_iterations:
            try:
                current_state = _increment_casing_wall_thickness(current_state, wall_increment_m)
            except ValueError:
                # Envelope cannot accommodate additional wall thickness; return structured failure.
                break

    assert last_cad is not None
    assert last_mesh is not None
    assert last_fea is not None

    return FEAOptimizationResult(
        run_id=active_run_id,
        state=current_state,
        cad=last_cad,
        mesh=last_mesh,
        fea=last_fea,
        history=tuple(history),
    )


def evaluate_empirical_structural_margin(
    engine_state: EngineState | Ballistics1DSolution | DesignRequirements,
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    groove_depth_m: float = 1.5e-3,
    groove_fillet_m: float = 0.40e-3,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, float]:
    """Evaluate analytical casing margin including active Stage 24 symbolic ``K_t`` law."""
    if isinstance(engine_state, Ballistics1DSolution):
        state = engine_state.state
    elif isinstance(engine_state, DesignRequirements):
        state = solve_ballistics_1d(
            engine_state,
            use_empirical_laws=use_empirical_laws,
            memory_db_path=memory_db_path,
            db_path=db_path,
        ).state
    else:
        state = engine_state
        if state.casing is None or state.ballistics is None:
            state = solve_ballistics_1d(
                state,
                use_empirical_laws=use_empirical_laws,
                memory_db_path=memory_db_path,
                db_path=db_path,
            ).state

    assert state.casing is not None
    assert state.ballistics is not None
    req = state.requirements
    mat_props = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)

    r_in = 0.5 * state.casing.inner_diameter_m
    t_wall = state.casing.wall_thickness_m
    p_max = state.ballistics.max_chamber_pressure_Pa
    nominal_hoop = (p_max * r_in) / max(1.0e-9, t_wall)

    kt_emp = 1.0
    if use_empirical_laws:
        from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

        laws = load_active_empirical_laws(memory_db_path)
        if laws is not None and laws.stress_concentration is not None:
            kt_emp = laws.predict_stress_concentration_kt(groove_depth_m, groove_fillet_m, t_wall)

    s_vm_eff = kt_emp * nominal_hoop
    allowable = mat_props.yield_strength_Pa / req.safety_factor
    margin = (allowable / max(1.0, s_vm_eff)) - 1.0
    return {
        "nominal_hoop_stress_Pa": float(nominal_hoop),
        "stress_concentration_kt": float(kt_emp),
        "effective_stress_Pa": float(s_vm_eff),
        "allowable_stress_Pa": float(allowable),
        "margin_of_safety": float(margin),
    }
