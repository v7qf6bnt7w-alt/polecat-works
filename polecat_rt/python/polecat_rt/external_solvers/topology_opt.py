"""Bi-directional Evolutionary Structural Optimization (BESO) on top of CalculiX.

Optimizes non-pressure-boundary structural features—specifically the forward
thrust bulkhead mounting flange and external nozzle stiffening ribs—to achieve
a target design-space volume fraction of ``0.55`` (45% mass reduction of the
design space) while preserving stiffness under peak thrust load:

1. **Parametric Design vs. Non-Design Keep-Out Zones:**
   Uses :class:`~polecat_rt.cad_bridge.generator.TopologyDesignSpaceSpec` from
   :mod:`polecat_rt.cad_bridge.generator` to freeze keep-out elements around the
   pressure seal face, central ``M10x1.0`` boss, mounting bolt pads, and inner
   nozzle pressure shell at ``rho = 1.0``.
2. **CalculiX (`ccx`) BESO Loop with Spatial Cone Filter & Symmetry:**
   At each iteration, writes a ``C3D8`` CalculiX deck with ``*EL PRINT``
   requesting element strain energy density (``ENER``), executes ``ccx``,
   filters sensitivities over radius ``r_min`` to prevent checkerboard
   artifacts, enforces cyclic + sector-mirror symmetry across all bolt sectors,
   removes low-strain elements, and re-adds high-strain void neighbor elements.
3. **Smoothed ``.stl`` & ``.step`` Export + ``EngineState`` Audit:**
   Extracts the boundary surface mesh of the converged density field, applies
   volume-preserving Taubin/Laplacian vertex smoothing to export a watertight
   ``.stl`` mesh alongside a B-Rep ``.step`` solid, and records initial vs.
   optimized mass and peak compliance in :attr:`EngineState.topology`.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from polecat_rt.cad_bridge.generator import (
    M10X1_MINOR_RADIUS_M,
    TopologyDesignSpaceSpec,
    build_topology_optimized_step,
    derive_motor_cad_spec,
    derive_topology_design_space,
    generate_motor_cad,
)
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    MassBudget,
    TopologyOptimizationResult,
)
from polecat_rt.database import get_material_props
from polecat_rt.external_solvers.structural_check import find_ccx_binary
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_TARGET_VOLUME_FRACTION",
    "DEFAULT_TOPOLOGY_OUTPUT_DIR",
    "BESOIterationMetrics",
    "BESOTopologySolution",
    "ZoneTopologySummary",
    "export_smoothed_stl",
    "parse_calculix_ener",
    "run_topology_optimization",
]

DEFAULT_TOPOLOGY_OUTPUT_DIR: Final[Path] = Path("outputs/fea/topology")
DEFAULT_TARGET_VOLUME_FRACTION: Final[float] = 0.55  # 45% mass reduction of design space
_SOFT_STIFFNESS_RATIO: Final[float] = 1.0e-3

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


# --------------------------------------------------------------------------- #
# Data records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class BESOIterationMetrics:
    """Per-iteration diagnostics of the CalculiX BESO solver loop (SI units)."""

    iteration: int
    design_volume_fraction: float
    design_mass_kg: float
    total_component_mass_kg: float
    total_strain_energy_J: float
    compliance_J: float
    max_ener_J_m3: float
    removed_elements: int
    added_elements: int


@dataclass(frozen=True, slots=True)
class ZoneTopologySummary:
    """Mass and element retention breakdown for a single structural BESO zone (SI units)."""

    zone_name: str
    initial_mass_kg: float
    optimized_mass_kg: float
    mass_saved_pct: float
    keep_out_elements: int
    design_elements: int


@dataclass(frozen=True, slots=True)
class BESOTopologySolution:
    """Complete result of the CalculiX BESO topology optimization pipeline."""

    state: EngineState
    design_space: TopologyDesignSpaceSpec
    history: tuple[BESOIterationMetrics, ...]
    element_densities: FloatArray
    is_design_element: BoolArray
    element_centroids_m: FloatArray
    element_volumes_m3: FloatArray
    orbit_ids: npt.NDArray[np.int64]
    stl_path: Path
    step_path: Path
    initial_design_mass_kg: float
    optimized_design_mass_kg: float
    initial_component_mass_kg: float
    optimized_component_mass_kg: float
    initial_compliance_J: float
    peak_compliance_J: float
    final_compliance_J: float
    achieved_volume_fraction: float
    filter_radius_m: float
    zone_summaries: tuple[ZoneTopologySummary, ...] = ()


# --------------------------------------------------------------------------- #
# Structured cylindrical C3D8 mesh generation for bulkhead, ribs & aft collar
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _StructuredHexMesh:
    """Structured cylindrical C3D8 grid with exact cyclic symmetry."""

    node_coords_m: dict[int, tuple[float, float, float]]
    elem_connectivity: list[tuple[int, tuple[int, int, int, int, int, int, int, int]]]
    elem_grid_ijk: list[tuple[int, int, int, int]]  # (domain_id, ir, itheta, iz)
    elem_centroids_m: FloatArray
    elem_volumes_m3: FloatArray
    is_design_element: BoolArray
    domain_ids: npt.NDArray[np.int64]
    orbit_ids: npt.NDArray[np.int64]
    fixed_bolt_nodes: list[int]
    loaded_seal_nodes: list[int]
    char_elem_size_m: float


def _build_structured_beso_mesh(
    design_space: TopologyDesignSpaceSpec,
    *,
    n_radial_flange: int = 8,
    n_theta_per_sector: int = 8,
    n_axial_flange: int = 4,
    n_radial_nozzle: int = 4,
    n_axial_nozzle: int = 3,
    n_radial_aft: int = 4,
    n_axial_aft: int = 3,
) -> _StructuredHexMesh:
    """Build a structured C3D8 mesh of the bulkhead flange, nozzle ribs, and aft collar."""
    n_sectors = design_space.symmetry_sectors
    n_theta = n_sectors * n_theta_per_sector
    dtheta = (2.0 * math.pi) / n_theta

    node_coords_m: dict[int, tuple[float, float, float]] = {}
    elem_connectivity: list[tuple[int, tuple[int, int, int, int, int, int, int, int]]] = []
    elem_grid_ijk: list[tuple[int, int, int, int]] = []
    centroids_list: list[tuple[float, float, float]] = []
    volumes_list: list[float] = []
    is_design_list: list[bool] = []
    domain_list: list[int] = []
    orbit_list: list[int] = []

    fixed_bolt_nodes: set[int] = set()
    loaded_seal_nodes: set[int] = set()

    next_nid = 1
    next_eid = 1
    next_orbit_base = 0

    def _add_cylindrical_block(
        domain_id: int,
        r_min: float,
        r_max: float,
        z_min: float,
        z_max: float,
        nr: int,
        nz: int,
    ) -> float:
        nonlocal next_nid, next_eid, next_orbit_base
        r_edges = np.linspace(r_min, r_max, nr + 1)
        z_edges = np.linspace(z_min, z_max, nz + 1)

        # Node ID grid: (nr + 1, n_theta, nz + 1) with periodic wrap in theta
        nid_grid = np.zeros((nr + 1, n_theta, nz + 1), dtype=np.int64)
        for ir in range(nr + 1):
            r = float(r_edges[ir])
            for it in range(n_theta):
                theta = it * dtheta
                x = r * math.cos(theta)
                y = r * math.sin(theta)
                for iz in range(nz + 1):
                    z = float(z_edges[iz])
                    nid = next_nid
                    next_nid += 1
                    nid_grid[ir, it, iz] = nid
                    node_coords_m[nid] = (x, y, z)

                    if domain_id == 0:
                        # Constrain bolt-pad nodes on forward flange face
                        if iz == 0:
                            for bx, by in design_space.bolt_pattern.bolt_centers_xy_m():
                                if (
                                    math.hypot(x - bx, y - by)
                                    <= design_space.bolt_pattern.keep_out_radius_m * 1.15
                                ):
                                    fixed_bolt_nodes.add(nid)
                                    break
                        # Apply peak thrust reaction on aft pressure-seal face
                        if iz == nz and r <= design_space.boss_keep_out_radius_m * 1.35:
                            loaded_seal_nodes.add(nid)
                    else:
                        # Nozzle stiffener: constrain forward root ring, load inner shell radially
                        if iz == 0 and ir == 0:
                            fixed_bolt_nodes.add(nid)
                        if ir == 0 and iz == nz:
                            loaded_seal_nodes.add(nid)

        half_sector = 0.5 * n_theta_per_sector
        for ir in range(nr):
            r0 = float(r_edges[ir])
            r1 = float(r_edges[ir + 1])
            rc = 0.5 * (r0 + r1)
            for iz in range(nz):
                z0 = float(z_edges[iz])
                z1 = float(z_edges[iz + 1])
                zc = 0.5 * (z0 + z1)
                vol = 0.5 * (r1 * r1 - r0 * r0) * dtheta * (z1 - z0)
                for it in range(n_theta):
                    it_next = (it + 1) % n_theta
                    theta_c = (it + 0.5) * dtheta
                    xc = rc * math.cos(theta_c)
                    yc = rc * math.sin(theta_c)

                    # Cyclic + mirror symmetry orbit index within sector
                    local_it = it % n_theta_per_sector
                    folded_it = min(local_it, n_theta_per_sector - 1 - local_it)
                    orbit_id = next_orbit_base + (ir * nz + iz) * (int(half_sector) + 1) + folded_it

                    # Classify by folded symmetric representative so zone boundaries are symmetric
                    sym_theta = (folded_it + 0.5) * dtheta
                    sym_x = rc * math.cos(sym_theta)
                    sym_y = rc * math.sin(sym_theta)
                    if domain_id == 0:
                        zone = design_space.classify_bulkhead_point(sym_x, sym_y, zc)
                    elif domain_id == 1:
                        zone = design_space.classify_nozzle_rib_point(sym_x, sym_y, zc)
                    else:
                        zone = design_space.classify_aft_collar_point(sym_x, sym_y, zc)

                    is_design = zone == "design"

                    # Standard right-handed C3D8 hex ordering (bottom z0 CCW, top z1 CCW)
                    n000 = int(nid_grid[ir, it, iz])
                    n100 = int(nid_grid[ir + 1, it, iz])
                    n110 = int(nid_grid[ir + 1, it_next, iz])
                    n010 = int(nid_grid[ir, it_next, iz])
                    n001 = int(nid_grid[ir, it, iz + 1])
                    n101 = int(nid_grid[ir + 1, it, iz + 1])
                    n111 = int(nid_grid[ir + 1, it_next, iz + 1])
                    n011 = int(nid_grid[ir, it_next, iz + 1])

                    eid = next_eid
                    next_eid += 1
                    elem_connectivity.append(
                        (eid, (n000, n100, n110, n010, n001, n101, n111, n011))
                    )
                    elem_grid_ijk.append((domain_id, ir, it, iz))
                    centroids_list.append((xc, yc, zc))
                    volumes_list.append(vol)
                    is_design_list.append(is_design)
                    domain_list.append(domain_id)
                    orbit_list.append(orbit_id)

        next_orbit_base += nr * nz * (int(half_sector) + 1) + 10
        dr = (r_max - r_min) / nr
        dz = (z_max - z_min) / nz
        dt_arc = 0.5 * (r_min + r_max) * dtheta
        return max(dr, dz, dt_arc)

    h_flange = _add_cylindrical_block(
        domain_id=0,
        r_min=M10X1_MINOR_RADIUS_M,
        r_max=design_space.flange_outer_radius_m,
        z_min=design_space.flange_z_min_m,
        z_max=design_space.flange_z_max_m,
        nr=n_radial_flange,
        nz=n_axial_flange,
    )
    h_nozzle = _add_cylindrical_block(
        domain_id=1,
        r_min=design_space.nozzle_inner_shell_radius_m,
        r_max=design_space.nozzle_outer_envelope_radius_m,
        z_min=design_space.nozzle_rib_z_min_m,
        z_max=design_space.nozzle_rib_z_max_m,
        nr=n_radial_nozzle,
        nz=n_axial_nozzle,
    )
    h_aft = 0.0
    if design_space.aft_collar_outer_radius_m > design_space.aft_collar_inner_radius_m:
        h_aft = _add_cylindrical_block(
            domain_id=2,
            r_min=design_space.aft_collar_inner_radius_m,
            r_max=design_space.aft_collar_outer_radius_m,
            z_min=design_space.aft_collar_z_min_m,
            z_max=design_space.aft_collar_z_max_m,
            nr=n_radial_aft,
            nz=n_axial_aft,
        )

    return _StructuredHexMesh(
        node_coords_m=node_coords_m,
        elem_connectivity=elem_connectivity,
        elem_grid_ijk=elem_grid_ijk,
        elem_centroids_m=np.asarray(centroids_list, dtype=np.float64),
        elem_volumes_m3=np.asarray(volumes_list, dtype=np.float64),
        is_design_element=np.asarray(is_design_list, dtype=np.bool_),
        domain_ids=np.asarray(domain_list, dtype=np.int64),
        orbit_ids=np.asarray(orbit_list, dtype=np.int64),
        fixed_bolt_nodes=sorted(fixed_bolt_nodes),
        loaded_seal_nodes=sorted(loaded_seal_nodes),
        char_elem_size_m=max(h_flange, h_nozzle, h_aft),
    )


# --------------------------------------------------------------------------- #
# CalculiX ENER deck writer, solver invoker, and ENER parser
# --------------------------------------------------------------------------- #
def _write_beso_inp(
    *,
    inp_path: Path,
    mesh: _StructuredHexMesh,
    densities: FloatArray,
    youngs_modulus_Pa: float,
    poisson_ratio: float,
    total_axial_load_N: float,
) -> None:
    solid_eids: list[int] = []
    soft_eids: list[int] = []
    for idx, (eid, _) in enumerate(mesh.elem_connectivity):
        if densities[idx] >= 0.5:
            solid_eids.append(eid)
        else:
            soft_eids.append(eid)

    lines: list[str] = [
        "*HEADING",
        "CEM-Propulsion BESO Topology Optimization Step (SI units: m, Pa, N)",
        "*NODE, NSET=NALL",
    ]
    for nid, (x, y, z) in sorted(mesh.node_coords_m.items()):
        lines.append(f"{nid}, {x:.9e}, {y:.9e}, {z:.9e}")

    lines.append("*ELEMENT, TYPE=C3D8, ELSET=EALL")
    for eid, ns in mesh.elem_connectivity:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))

    def _write_id_set(header: str, ids: list[int]) -> None:
        if not ids:
            return
        lines.append(header)
        for i in range(0, len(ids), 10):
            lines.append(", ".join(str(v) for v in ids[i : i + 10]))

    _write_id_set("*ELSET, ELSET=ESOLID", solid_eids)
    _write_id_set("*ELSET, ELSET=ESOFT", soft_eids)
    _write_id_set("*NSET, NSET=NFIXED", mesh.fixed_bolt_nodes)

    e_soft = max(1.0e5, (_SOFT_STIFFNESS_RATIO**3) * youngs_modulus_Pa)
    lines.extend(
        [
            "*MATERIAL, NAME=MAT_SOLID",
            "*ELASTIC",
            f"{youngs_modulus_Pa:.9e}, {poisson_ratio:.6f}",
            "*SOLID SECTION, ELSET=ESOLID, MATERIAL=MAT_SOLID",
        ]
    )
    if soft_eids:
        lines.extend(
            [
                "*MATERIAL, NAME=MAT_SOFT",
                "*ELASTIC",
                f"{e_soft:.9e}, {poisson_ratio:.6f}",
                "*SOLID SECTION, ELSET=ESOFT, MATERIAL=MAT_SOFT",
            ]
        )

    nodal_load_N = -total_axial_load_N / max(1, len(mesh.loaded_seal_nodes))
    lines.extend(
        [
            "*BOUNDARY",
            "NFIXED, 1, 3, 0.0",
            "*STEP",
            "*STATIC",
            "*CLOAD",
        ]
    )
    for nid in mesh.loaded_seal_nodes:
        lines.append(f"{nid}, 3, {nodal_load_N:.9e}")

    lines.extend(
        [
            "*EL PRINT, ELSET=EALL",
            "ENER",
            "*END STEP",
        ]
    )
    inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_calculix_ener(dat_path: str | os.PathLike[str], num_elements: int) -> FloatArray:
    """Parse element mean strain energy density ``ENER`` [J/m^3] from a CalculiX ``.dat`` file."""
    dpath = Path(dat_path)
    if not dpath.is_file():
        raise FileNotFoundError(f"CalculiX .dat file not found: {dpath}")

    energy_sums = np.zeros(num_elements, dtype=np.float64)
    energy_counts = np.zeros(num_elements, dtype=np.int64)
    in_ener = False

    for raw in dpath.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("internal energy density"):
            in_ener = True
            continue
        if not in_ener:
            continue
        parts = line.split()
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            eid = int(parts[0])
            val = max(0.0, float(parts[2]))
            if 1 <= eid <= num_elements:
                energy_sums[eid - 1] += val
                energy_counts[eid - 1] += 1

    if int(np.sum(energy_counts)) == 0:
        raise RuntimeError(f"No ENER records parsed from {dpath}")

    mask = energy_counts > 0
    mean_ener = np.zeros(num_elements, dtype=np.float64)
    mean_ener[mask] = energy_sums[mask] / energy_counts[mask]
    return mean_ener


# --------------------------------------------------------------------------- #
# Spatial cone filter & BESO update
# --------------------------------------------------------------------------- #
def _build_spatial_filter_weights(
    centroids_m: FloatArray,
    filter_radius_m: float,
) -> list[tuple[npt.NDArray[np.int64], FloatArray]]:
    """Precompute linear cone filter neighbor indices and normalized weights for ``r_min``."""
    n_elems = centroids_m.shape[0]
    neighbors: list[tuple[npt.NDArray[np.int64], FloatArray]] = []
    for i in range(n_elems):
        diff = centroids_m - centroids_m[i]
        dists = np.linalg.norm(diff, axis=1)
        idx = np.nonzero(dists < filter_radius_m)[0]
        if idx.size == 0:
            idx = np.array([i], dtype=np.int64)
            w = np.array([1.0], dtype=np.float64)
        else:
            raw_w = np.maximum(1.0e-12, filter_radius_m - dists[idx])
            w = raw_w / float(np.sum(raw_w))
        neighbors.append((idx, w))
    return neighbors


def _filter_and_symmetrize_sensitivities(
    ener_J_m3: FloatArray,
    densities: FloatArray,
    neighbors: list[tuple[npt.NDArray[np.int64], FloatArray]],
    orbit_ids: npt.NDArray[np.int64],
) -> FloatArray:
    """Apply BESO sensitivity scaling, spatial cone filter ``r_min``, and orbit symmetry."""
    # Scale soft-element raw ENER so high-strain neighbors receive smooth positive sensitivity
    raw_alpha = np.where(densities >= 0.5, ener_J_m3, ener_J_m3 * _SOFT_STIFFNESS_RATIO)

    filtered = np.zeros_like(raw_alpha)
    for i, (nbr_idx, weights) in enumerate(neighbors):
        filtered[i] = float(np.dot(weights, raw_alpha[nbr_idx]))

    # Enforce exact cyclic + sector-mirror symmetry across each orbit
    sym_alpha = np.zeros_like(filtered)
    for oid in np.unique(orbit_ids):
        mask = orbit_ids == oid
        sym_alpha[mask] = float(np.mean(filtered[mask]))
    return sym_alpha


def _beso_bidirectional_update(
    *,
    sensitivities: FloatArray,
    current_densities: FloatArray,
    is_design_element: BoolArray,
    elem_volumes_m3: FloatArray,
    orbit_ids: npt.NDArray[np.int64],
    neighbors: list[tuple[npt.NDArray[np.int64], FloatArray]],
    target_step_vf: float,
    max_addition_ratio: float,
) -> tuple[FloatArray, int, int]:
    """Perform a bi-directional (removal + neighbor addition) BESO density update."""
    new_densities = current_densities.copy()
    new_densities[~is_design_element] = 1.0

    design_orbits = np.unique(orbit_ids[is_design_element])
    orbit_sens = np.zeros(design_orbits.size, dtype=np.float64)
    orbit_vols = np.zeros(design_orbits.size, dtype=np.float64)
    orbit_currently_solid = np.zeros(design_orbits.size, dtype=np.bool_)
    orbit_is_neighbor_of_solid = np.zeros(design_orbits.size, dtype=np.bool_)

    solid_mask = current_densities >= 0.5
    is_solid_neighbor = np.zeros(current_densities.size, dtype=np.bool_)
    for i, (nbr_idx, _) in enumerate(neighbors):
        if np.any(solid_mask[nbr_idx]):
            is_solid_neighbor[i] = True

    for k, oid in enumerate(design_orbits):
        omask = (orbit_ids == oid) & is_design_element
        orbit_sens[k] = float(np.mean(sensitivities[omask]))
        orbit_vols[k] = float(np.sum(elem_volumes_m3[omask]))
        orbit_currently_solid[k] = bool(np.all(current_densities[omask] >= 0.5))
        orbit_is_neighbor_of_solid[k] = bool(np.any(is_solid_neighbor[omask]))

    total_design_vol = float(np.sum(orbit_vols))
    target_solid_vol = target_step_vf * total_design_vol

    # Candidate void orbits eligible for bi-directional re-addition must neighbor solid elements
    void_candidates = np.nonzero((~orbit_currently_solid) & orbit_is_neighbor_of_solid)[0]
    if void_candidates.size > 0:
        void_order = void_candidates[np.argsort(orbit_sens[void_candidates])[::-1]]
    else:
        void_order = np.array([], dtype=np.int64)

    # Sort all eligible orbits (currently solid + high-strain void neighbors) by sensitivity
    eligible = np.nonzero(orbit_currently_solid | orbit_is_neighbor_of_solid)[0]
    ranked = eligible[np.argsort(orbit_sens[eligible])[::-1]]

    keep_orbit_set: set[int] = set()
    accum_vol = 0.0
    added_vol = 0.0
    max_add_vol = max_addition_ratio * total_design_vol

    for idx in ranked:
        if accum_vol >= target_solid_vol:
            break
        ov = float(orbit_vols[idx])
        if not orbit_currently_solid[idx]:
            if added_vol + ov > max_add_vol and len(keep_orbit_set) > 0:
                continue
            added_vol += ov
        keep_orbit_set.add(int(design_orbits[idx]))
        accum_vol += ov

    # Guarantee at least one void neighbor addition when void candidates have top-quartile strain
    if void_order.size > 0 and added_vol == 0.0 and len(keep_orbit_set) > 1:
        top_void = int(void_order[0])
        # Swap lowest-sensitivity retained solid orbit with highest-sensitivity void neighbor
        retained_solid = [
            idx
            for idx in ranked
            if int(design_orbits[idx]) in keep_orbit_set and orbit_currently_solid[idx]
        ]
        if retained_solid and orbit_sens[top_void] >= 0.85 * orbit_sens[retained_solid[-1]]:
            drop_idx = retained_solid[-1]
            keep_orbit_set.remove(int(design_orbits[drop_idx]))
            keep_orbit_set.add(int(design_orbits[top_void]))

    removed_count = 0
    added_count = 0
    for oid in design_orbits:
        omask = (orbit_ids == oid) & is_design_element
        was_solid = bool(np.all(current_densities[omask] >= 0.5))
        now_solid = int(oid) in keep_orbit_set
        n_elem_in_orbit = int(np.sum(omask))
        if was_solid and not now_solid:
            removed_count += n_elem_in_orbit
        elif not was_solid and now_solid:
            added_count += n_elem_in_orbit
        new_densities[omask] = 1.0 if now_solid else _SOFT_STIFFNESS_RATIO

    return new_densities, removed_count, added_count


# --------------------------------------------------------------------------- #
# Smoothed watertight .stl surface mesh extraction from converged density field
# --------------------------------------------------------------------------- #
def export_smoothed_stl(
    mesh: _StructuredHexMesh,
    densities: FloatArray,
    output_stl_path: str | os.PathLike[str],
    *,
    smoothing_iterations: int = 6,
    smoothing_lambda: float = 0.35,
) -> Path:
    """Extract the active solid boundary surface, apply Laplacian smoothing, and export ``.stl``."""
    stl_path = Path(output_stl_path)
    stl_path.parent.mkdir(parents=True, exist_ok=True)

    # 6 oriented faces of a C3D8 hex (outward normal with right-hand rule)
    hex_faces: tuple[tuple[int, int, int, int], ...] = (
        (0, 3, 2, 1),  # -Z bottom
        (4, 5, 6, 7),  # +Z top
        (0, 1, 5, 4),  # -theta
        (3, 7, 6, 2),  # +theta
        (0, 4, 7, 3),  # -R inner
        (1, 2, 6, 5),  # +R outer
    )

    # Count occurrences of each unordered quad face among active solid elements (rho >= 0.5);
    # boundary faces appear exactly once, internal shared faces appear twice.
    face_map: dict[frozenset[int], tuple[int, int, int, int]] = {}
    for idx, (_eid, conn) in enumerate(mesh.elem_connectivity):
        if densities[idx] < 0.5:
            continue
        for f0, f1, f2, f3 in hex_faces:
            quad = (conn[f0], conn[f1], conn[f2], conn[f3])
            key = frozenset(quad)
            if key in face_map:
                del face_map[key]
            else:
                face_map[key] = quad

    # Build vertex table & adjacency on the boundary surface for Taubin/Laplacian smoothing
    boundary_quads = list(face_map.values())
    surface_nids = sorted({nid for quad in boundary_quads for nid in quad})
    nid_to_vidx = {nid: i for i, nid in enumerate(surface_nids)}
    verts = np.array([mesh.node_coords_m[nid] for nid in surface_nids], dtype=np.float64)

    adj: list[set[int]] = [set() for _ in range(len(surface_nids))]
    triangles: list[tuple[int, int, int]] = []
    for n0, n1, n2, n3 in boundary_quads:
        v0, v1, v2, v3 = nid_to_vidx[n0], nid_to_vidx[n1], nid_to_vidx[n2], nid_to_vidx[n3]
        triangles.append((v0, v1, v2))
        triangles.append((v0, v2, v3))
        for a, b in ((v0, v1), (v1, v2), (v2, v3), (v3, v0)):
            adj[a].add(b)
            adj[b].add(a)

    # Taubin alternating (+lambda / -mu) surface smoothing preserves volume while smoothing stairs
    mu = -smoothing_lambda / (1.0 - 0.1 * smoothing_lambda)
    for step in range(smoothing_iterations):
        factor = smoothing_lambda if (step % 2 == 0) else mu
        new_verts = verts.copy()
        for i, nbrs in enumerate(adj):
            if not nbrs:
                continue
            nbr_mean = np.mean(verts[list(nbrs)], axis=0)
            new_verts[i] = verts[i] + factor * (nbr_mean - verts[i])
        verts = new_verts

    # Export ASCII STL in millimeters (matching CAD STEP unit convention)
    stl_lines: list[str] = ["solid cem_topology_optimized"]
    for i0, i1, i2 in triangles:
        p0 = verts[i0] * 1.0e3
        p1 = verts[i1] * 1.0e3
        p2 = verts[i2] * 1.0e3
        u = p1 - p0
        v = p2 - p0
        normal = np.cross(u, v)
        norm_len = float(np.linalg.norm(normal))
        if norm_len <= 1.0e-12:
            continue
        n = normal / norm_len
        stl_lines.extend(
            [
                f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}",
                "    outer loop",
                f"      vertex {p0[0]:.6e} {p0[1]:.6e} {p0[2]:.6e}",
                f"      vertex {p1[0]:.6e} {p1[1]:.6e} {p1[2]:.6e}",
                f"      vertex {p2[0]:.6e} {p2[1]:.6e} {p2[2]:.6e}",
                "    endloop",
                "  endfacet",
            ]
        )
    stl_lines.append("endsolid cem_topology_optimized")
    stl_path.write_text("\n".join(stl_lines) + "\n", encoding="utf-8")
    return stl_path


# --------------------------------------------------------------------------- #
# Top-level BESO Topology Optimization Pipeline
# --------------------------------------------------------------------------- #
def run_topology_optimization(
    state_or_requirements: EngineState | Ballistics1DSolution | DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_TOPOLOGY_OUTPUT_DIR,
    target_volume_fraction: float = DEFAULT_TARGET_VOLUME_FRACTION,
    target_mass_reduction_fraction: float | None = None,
    filter_radius_m: float | None = None,
    evolutionary_rate: float = 0.10,
    max_addition_ratio: float = 0.08,
    max_iterations: int = 12,
    bolt_count: int = 6,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    db_path: str | os.PathLike[str] | None = None,
) -> BESOTopologySolution:
    """Run 3-zone CalculiX BESO topology optimization (bulkhead, nozzle ribs, aft collar)."""
    if target_mass_reduction_fraction is not None:
        if not (0.20 <= target_mass_reduction_fraction <= 0.55):
            raise ValueError(
                "target_mass_reduction_fraction must lie in [0.20, 0.55], "
                f"got {target_mass_reduction_fraction}"
            )
        target_volume_fraction = 1.0 - float(target_mass_reduction_fraction)
    if not (0.15 <= target_volume_fraction < 1.0):
        raise ValueError(
            f"target_volume_fraction must lie in [0.15, 1.0), got {target_volume_fraction}"
        )
    if max_iterations < 2:
        raise ValueError(f"max_iterations must be >= 2, got {max_iterations}")

    if isinstance(state_or_requirements, Ballistics1DSolution):
        state = state_or_requirements.state
    elif isinstance(state_or_requirements, DesignRequirements):
        state = solve_ballistics_1d(state_or_requirements, db_path=db_path).state
    else:
        state = state_or_requirements
        if state.casing is None or state.nozzle is None or state.ballistics is None:
            state = solve_ballistics_1d(state, db_path=db_path).state

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if state.mass is None:
        state = generate_motor_cad(
            state,
            output_dir=out_dir / "baseline_cad",
            wall_temperature_K=wall_temperature_K,
            db_path=db_path,
        ).state

    spec = derive_motor_cad_spec(
        state,
        wall_temperature_K=wall_temperature_K,
        db_path=db_path,
    )
    design_space = derive_topology_design_space(spec, bolt_count=bolt_count)
    mesh = _build_structured_beso_mesh(design_space)

    r_min = filter_radius_m if filter_radius_m is not None else 1.75 * mesh.char_elem_size_m
    if r_min <= 0.0:
        raise ValueError(f"filter_radius_m must be positive, got {r_min}")

    req = state.requirements
    mat_props = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)
    rho = mat_props.density_kg_m3

    neighbors = _build_spatial_filter_weights(mesh.elem_centroids_m, r_min)
    num_elems = len(mesh.elem_connectivity)
    densities = np.ones(num_elems, dtype=np.float64)

    design_mask = mesh.is_design_element
    non_design_mask = ~design_mask
    initial_design_vol = float(np.sum(mesh.elem_volumes_m3[design_mask]))
    non_design_vol = float(np.sum(mesh.elem_volumes_m3[non_design_mask]))
    initial_design_mass = initial_design_vol * rho
    initial_component_mass = (initial_design_vol + non_design_vol) * rho

    ccx_bin, ccx_env = find_ccx_binary()
    history: list[BESOIterationMetrics] = []
    prev_sens: FloatArray | None = None
    current_vf = 1.0
    removed_prev = 0
    added_prev = 0

    for iteration in range(max_iterations):
        job_stem = out_dir / f"beso_iter_{iteration:02d}"
        inp_path = job_stem.with_suffix(".inp")
        _write_beso_inp(
            inp_path=inp_path,
            mesh=mesh,
            densities=densities,
            youngs_modulus_Pa=mat_props.youngs_modulus_Pa,
            poisson_ratio=mat_props.poisson_ratio,
            total_axial_load_N=spec.axial_ejection_force_N,
        )

        proc = subprocess.run(
            [ccx_bin, "-i", job_stem.name],
            cwd=str(out_dir),
            env=ccx_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"CalculiX failed at BESO iteration {iteration} (rc={proc.returncode}):\n"
                f"{proc.stdout[-1000:]}\n{proc.stderr[-1000:]}"
            )

        ener_J_m3 = parse_calculix_ener(job_stem.with_suffix(".dat"), num_elems)
        elem_strain_energy_J = ener_J_m3 * mesh.elem_volumes_m3
        total_u_J = float(np.sum(elem_strain_energy_J))
        compliance_J = 2.0 * total_u_J

        active_design_vol = float(np.sum(mesh.elem_volumes_m3[design_mask & (densities >= 0.5)]))
        achieved_vf = active_design_vol / initial_design_vol
        design_mass = active_design_vol * rho
        total_mass = (active_design_vol + non_design_vol) * rho

        history.append(
            BESOIterationMetrics(
                iteration=iteration,
                design_volume_fraction=achieved_vf,
                design_mass_kg=design_mass,
                total_component_mass_kg=total_mass,
                total_strain_energy_J=total_u_J,
                compliance_J=compliance_J,
                max_ener_J_m3=float(np.max(ener_J_m3)),
                removed_elements=removed_prev,
                added_elements=added_prev,
            )
        )

        # Check convergence once target volume fraction has been reached and stabilized
        if (
            iteration >= 2
            and abs(achieved_vf - target_volume_fraction) <= 0.035
            and abs(history[-1].design_volume_fraction - history[-2].design_volume_fraction)
            <= 1.0e-4
        ):
            break

        # Filter, symmetrize, and historically average sensitivities (Huang & Xie BESO)
        sym_sens = _filter_and_symmetrize_sensitivities(
            ener_J_m3, densities, neighbors, mesh.orbit_ids
        )
        if prev_sens is not None:
            sym_sens = 0.5 * (sym_sens + prev_sens)
        prev_sens = sym_sens

        current_vf = max(target_volume_fraction, current_vf * (1.0 - evolutionary_rate))
        densities, removed_prev, added_prev = _beso_bidirectional_update(
            sensitivities=sym_sens,
            current_densities=densities,
            is_design_element=design_mask,
            elem_volumes_m3=mesh.elem_volumes_m3,
            orbit_ids=mesh.orbit_ids,
            neighbors=neighbors,
            target_step_vf=current_vf,
            max_addition_ratio=max_addition_ratio,
        )

    final_metrics = history[-1]
    initial_compliance = history[0].compliance_J
    peak_compliance = max(m.compliance_J for m in history)
    final_compliance = final_metrics.compliance_J

    stl_path = export_smoothed_stl(
        mesh,
        densities,
        out_dir / "topology_optimized.stl",
    )
    step_path = build_topology_optimized_step(
        spec,
        design_space,
        achieved_volume_fraction=final_metrics.design_volume_fraction,
        output_step_path=out_dir / "topology_optimized.step",
    )

    topo_result = TopologyOptimizationResult(
        target_volume_fraction=target_volume_fraction,
        achieved_volume_fraction=final_metrics.design_volume_fraction,
        filter_radius_m=r_min,
        initial_design_mass_kg=initial_design_mass,
        optimized_design_mass_kg=final_metrics.design_mass_kg,
        initial_component_mass_kg=initial_component_mass,
        optimized_component_mass_kg=final_metrics.total_component_mass_kg,
        initial_compliance_J=initial_compliance,
        peak_compliance_J=peak_compliance,
        final_compliance_J=final_compliance,
        iterations=len(history),
        stl_path=str(stl_path),
        step_path=str(step_path),
    )

    mass_saved_kg = max(0.0, initial_design_mass - final_metrics.design_mass_kg)
    updated_mass: MassBudget | None = state.mass
    if state.mass is not None:
        new_closures_mass = max(1.0e-3, state.mass.closures_mass_kg - mass_saved_kg)
        updated_mass = MassBudget(
            propellant_mass_kg=state.mass.propellant_mass_kg,
            casing_mass_kg=state.mass.casing_mass_kg,
            nozzle_mass_kg=state.mass.nozzle_mass_kg,
            closures_mass_kg=new_closures_mass,
            other_mass_kg=state.mass.other_mass_kg,
        )

    zone_titles: tuple[tuple[int, str], ...] = (
        (0, "Forward Thrust Bulkhead & Mounting Flange"),
        (1, "External Nozzle Stiffening Ribs & Bell Collar"),
        (2, "Aft Retaining Collar & Thrust-Stand Lugs"),
    )
    zone_summaries_list: list[ZoneTopologySummary] = []
    for dom_id, z_name in zone_titles:
        dom_mask = mesh.domain_ids == dom_id
        if not np.any(dom_mask):
            continue
        init_m = float(np.sum(mesh.elem_volumes_m3[dom_mask])) * rho
        opt_m = float(np.sum(mesh.elem_volumes_m3[dom_mask & (densities >= 0.5)])) * rho
        saved_pct = ((init_m - opt_m) / init_m * 100.0) if init_m > 0.0 else 0.0
        zone_summaries_list.append(
            ZoneTopologySummary(
                zone_name=z_name,
                initial_mass_kg=init_m,
                optimized_mass_kg=opt_m,
                mass_saved_pct=saved_pct,
                keep_out_elements=int(np.sum(dom_mask & (~design_mask))),
                design_elements=int(np.sum(dom_mask & design_mask)),
            )
        )

    updated_state = state.with_log(
        "topology_opt",
        (
            f"BESO converged in {len(history)} iters "
            f"(VF={final_metrics.design_volume_fraction:.3f}, "
            f"mass={initial_design_mass * 1e3:.1f}->{final_metrics.design_mass_kg * 1e3:.1f} g, "
            f"peak_C={peak_compliance:.4e} J)"
        ),
        topology=topo_result,
        mass=updated_mass,
    )

    return BESOTopologySolution(
        state=updated_state,
        design_space=design_space,
        history=tuple(history),
        element_densities=densities,
        is_design_element=design_mask,
        element_centroids_m=mesh.elem_centroids_m,
        element_volumes_m3=mesh.elem_volumes_m3,
        orbit_ids=mesh.orbit_ids,
        stl_path=stl_path,
        step_path=step_path,
        initial_design_mass_kg=initial_design_mass,
        optimized_design_mass_kg=final_metrics.design_mass_kg,
        initial_component_mass_kg=initial_component_mass,
        optimized_component_mass_kg=final_metrics.total_component_mass_kg,
        initial_compliance_J=initial_compliance,
        peak_compliance_J=peak_compliance,
        final_compliance_J=final_compliance,
        achieved_volume_fraction=final_metrics.design_volume_fraction,
        filter_radius_m=r_min,
        zone_summaries=tuple(zone_summaries_list),
    )
