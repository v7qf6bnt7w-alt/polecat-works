"""Coupled Bartz convective heating and headless CalculiX transient thermo-structural FEA.

Implements a three-stage aerospace thermal-structural verification pipeline:

1. **Bartz Convective Heat Transfer Correlation (:func:`compute_bartz_htc`,
   :func:`evaluate_bartz_profile`):**
   Computes spatially varying hot-gas convective heat-transfer coefficient
   ``h_g(x)`` [W/(m^2*K)], adiabatic wall recovery temperature ``T_aw(x)`` [K],
   Mach number ``M(x)``, and static gas pressure ``P(x)`` [Pa] along the
   combustion chamber, convergent cone, circular throat fillet, and supersonic
   divergent nozzle from solved :mod:`polecat_rt.solvers.ballistics_1d` conditions
   (``P_c``, ``T_c``, ``c_star``, ``gamma``).
2. **Transient Heat-Transfer & Post-Burn Soak (:func:`run_transient_heat_transfer`):**
   Meshes the multi-material CAD assembly (aluminum/steel/Inconel casing +
   forward bulkhead and graphite/steel De Laval nozzle) with second-order
   10-node ``DC3D10`` elements in ``Gmsh`` and runs a two-step ``CalculiX``
   (``*HEAT TRANSFER``) transient solve over ``burn_time_s`` followed by a
   ``5.0 s`` post-burn heat soak to capture nodal temperature histories
   ``T(node, t)`` across all solid domains.
3. **Coupled Thermo-Structural Static Check (:func:`run_coupled_thermo_structural_fea`):**
   Maps peak nodal temperatures ``max_t T(node, t)`` into a ``CalculiX``
   ``*STATIC`` ``C3D10`` structural analysis alongside internal pressure loads,
   injecting temperature-interpolated ``E(T)``, ``nu(T)``, ``alpha(T)``, and
   evaluating local thermal-derated yield/fracture allowables ``sigma_y(T)``
   from :mod:`polecat_rt.database`.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import gmsh
import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    MotorCADSpec,
    derive_motor_cad_spec,
    generate_motor_cad,
)
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    MaterialId,
    ThermalStructuralResult,
)
from polecat_rt.database import (
    R_UNIVERSAL_J_molK,
    get_material_info,
    get_material_property_table,
    get_material_props,
)
from polecat_rt.external_solvers.structural_check import find_ccx_binary
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_AMBIENT_HTC_W_M2K",
    "DEFAULT_INITIAL_TEMP_K",
    "DEFAULT_LINER_CONDUCTIVITY_W_MK",
    "DEFAULT_POST_BURN_SOAK_S",
    "DEFAULT_THERMAL_OUTPUT_DIR",
    "BartzProfileResult",
    "ThermalCouplingResult",
    "ThermoStructuralMesh",
    "TransientThermalResult",
    "compute_bartz_htc",
    "evaluate_bartz_profile",
    "mesh_thermo_structural_assembly",
    "parse_calculix_heat_transfer_dat",
    "run_coupled_thermo_structural_fea",
    "run_transient_heat_transfer",
]

# --------------------------------------------------------------------------- #
# Physical & Engineering Constants (strict SI)
# --------------------------------------------------------------------------- #
DEFAULT_THERMAL_OUTPUT_DIR: Final[Path] = Path("outputs/thermal_fea")
DEFAULT_INITIAL_TEMP_K: Final[float] = 293.15
DEFAULT_POST_BURN_SOAK_S: Final[float] = 5.0
DEFAULT_AMBIENT_HTC_W_M2K: Final[float] = 12.0
#: Thermal conductivity of EPDM / phenolic chamber liner [W/(m*K)].
DEFAULT_LINER_CONDUCTIVITY_W_MK: Final[float] = 0.22
#: Effective conductance across dual-O-ring / grease-packed nozzle carrier interface [W/(m^2*K)].
NOZZLE_SEAT_CONTACT_CONDUCTANCE_W_M2K: Final[float] = 165.0

_MM_TO_M: Final[float] = 1.0e-3
_GMSH_TET10_TYPE: Final[int] = 11
_GMSH_TRI6_TYPE: Final[int] = 9
_C3D10_EDGE_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),
    (1, 2),
    (2, 0),
    (0, 3),
    (1, 3),
    (2, 3),
)
_DLOAD_TO_FILM_FACE: Final[dict[str, str]] = {
    "P1": "F1",
    "P2": "F2",
    "P3": "F3",
    "P4": "F4",
}

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- #
# Data Records (strict SI)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class BartzProfileResult:
    """1D axial Bartz convective heating & gas-dynamic profile along the motor (SI units)."""

    z_m: FloatArray
    radius_m: FloatArray
    area_ratio: FloatArray
    mach: FloatArray
    static_pressure_Pa: FloatArray
    T_aw_K: FloatArray
    h_g_W_m2K: FloatArray
    z_throat_m: float
    throat_htc_W_m2K: float
    chamber_htc_W_m2K: float
    exit_htc_W_m2K: float


@dataclass(frozen=True, slots=True)
class ThermoStructuralMesh:
    """Multi-material Gmsh 10-node tetrahedral mesh for coupled thermal-structural FEA."""

    node_coords_m: dict[int, tuple[float, float, float]]
    casing_elems: tuple[tuple[int, tuple[int, ...]], ...]
    nozzle_elems: tuple[tuple[int, tuple[int, ...]], ...]
    elem_centroids_m: dict[int, tuple[float, float, float]]
    chamber_wetted_faces: tuple[tuple[int, str, float], ...]
    nozzle_wetted_faces: tuple[tuple[int, str, float], ...]
    aft_seat_casing_faces: tuple[tuple[int, str, float], ...]
    aft_retainer_faces: tuple[tuple[int, str], ...]
    outer_ambient_faces: tuple[tuple[int, str], ...]
    forward_mount_nodes: tuple[int, ...]
    nozzle_shoulder_nodes: tuple[int, ...]
    casing_node_ids: frozenset[int]
    nozzle_node_ids: frozenset[int]
    r_inner_m: float
    r_outer_m: float


@dataclass(frozen=True, slots=True)
class TransientThermalResult:
    """CalculiX ``*HEAT TRANSFER`` transient temperature histories over burn + soak."""

    heat_inp_path: Path
    heat_dat_path: Path
    heat_frd_path: Path
    times_s: FloatArray
    nodal_temp_history_K: dict[int, FloatArray]
    peak_nodal_temps_K: dict[int, float]
    end_of_burn_casing_max_K: float
    post_soak_casing_max_K: float
    peak_casing_temp_K: float
    peak_nozzle_temp_K: float


@dataclass(frozen=True, slots=True)
class ThermalCouplingResult:
    """Complete coupled Bartz + transient heat-soak + thermo-structural CalculiX result."""

    state: EngineState
    cad: CADAssemblyResult
    bartz: BartzProfileResult
    mesh: ThermoStructuralMesh
    thermal: TransientThermalResult
    static_inp_path: Path
    static_dat_path: Path
    static_frd_path: Path
    peak_casing_von_mises_Pa: float
    peak_nozzle_von_mises_Pa: float
    casing_allowable_stress_Pa: float
    nozzle_allowable_stress_Pa: float
    casing_thermal_margin: float
    nozzle_thermal_margin: float
    thermal_soak_margin: float
    max_radial_deflection_m: float
    passed: bool


# --------------------------------------------------------------------------- #
# 1. Bartz Hot-Gas Convective Heat Transfer Correlation
# --------------------------------------------------------------------------- #
def _solve_mach_from_area_ratio(
    area_ratio: float,
    gamma: float,
    *,
    supersonic: bool,
) -> float:
    """Solve isentropic Mach number ``M`` from ``A / A_t >= 1`` on subsonic or supersonic branch."""
    eps = max(1.0, float(area_ratio))
    if eps <= 1.0 + 1.0e-9:
        return 1.0

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    exponent = gp1 / (2.0 * gm1)

    def residual(mach: float) -> float:
        base = (2.0 / gp1) * (1.0 + 0.5 * gm1 * mach * mach)
        return (1.0 / mach) * math.pow(base, exponent) - eps

    if supersonic:
        return float(brentq(residual, 1.0 + 1.0e-9, 25.0, xtol=1.0e-11, rtol=1.0e-11))
    return float(brentq(residual, 1.0e-6, 1.0 - 1.0e-9, xtol=1.0e-11, rtol=1.0e-11))


def compute_bartz_htc(
    *,
    area_ratio_A_over_At: float,
    supersonic: bool,
    chamber_pressure_Pa: float,
    flame_temp_K: float,
    c_star_m_s: float,
    gamma: float,
    molar_mass_kg_mol: float,
    throat_diameter_m: float,
    throat_curvature_radius_m: float,
    wall_temp_K: float = 550.0,
) -> tuple[float, float, float, float]:
    """Compute local Bartz ``(h_g_W_m2K, T_aw_K, mach, static_pressure_Pa)`` in strict SI.

    Implements the NASA SP-8120 / Bartz turbulent boundary-layer correlation:
    ``h_g = [0.026 / D_t^0.2 * (mu^0.2 * cp / Pr^0.6) * (P_c / c*)^0.8 * (D_t / R_c)^0.1]``
    ``      * (A_t / A)^0.9 * sigma``.
    """
    if chamber_pressure_Pa <= 0.0:
        raise ValueError(f"chamber_pressure_Pa must be positive, got {chamber_pressure_Pa}")
    if flame_temp_K <= 0.0:
        raise ValueError(f"flame_temp_K must be positive, got {flame_temp_K}")
    if c_star_m_s <= 0.0:
        raise ValueError(f"c_star_m_s must be positive, got {c_star_m_s}")
    if throat_diameter_m <= 0.0:
        raise ValueError(f"throat_diameter_m must be positive, got {throat_diameter_m}")

    eps = max(1.0, area_ratio_A_over_At)
    mach = _solve_mach_from_area_ratio(eps, gamma, supersonic=supersonic)

    # Combustion gas transport properties (Eucken Prandtl + Bartz viscosity in coherent SI [Pa*s]:
    # mu_0 = 46.6e-10 [lb/(in*s)] * 17.858 [Pa*s/(lb/(in*s))] * 1.8^0.6 * M^0.5 * T_K^0.6)
    r_spec = R_UNIVERSAL_J_molK / molar_mass_kg_mol
    cp_gas = (gamma / (gamma - 1.0)) * r_spec
    pr_gas = (4.0 * gamma) / (9.0 * gamma - 5.0)
    molar_mass_g_mol = molar_mass_kg_mol * 1.0e3
    mu_0_Pa_s = 1.1841e-7 * math.sqrt(molar_mass_g_mol) * math.pow(flame_temp_K, 0.6)

    gm1_half = 0.5 * (gamma - 1.0)
    stag_factor = 1.0 + gm1_half * mach * mach
    recovery_factor = math.pow(pr_gas, 1.0 / 3.0)
    t_aw_K = flame_temp_K * ((1.0 + recovery_factor * gm1_half * mach * mach) / stag_factor)
    p_static_Pa = chamber_pressure_Pa * math.pow(stag_factor, -gamma / (gamma - 1.0))

    r_curv = max(0.2 * throat_diameter_m, throat_curvature_radius_m)
    sigma_bartz = math.pow(
        0.5 * (wall_temp_K / flame_temp_K) * stag_factor + 0.5,
        -0.68,
    ) * math.pow(stag_factor, -0.12)

    throat_group = (
        (0.026 / math.pow(throat_diameter_m, 0.2))
        * ((math.pow(mu_0_Pa_s, 0.2) * cp_gas) / math.pow(pr_gas, 0.6))
        * math.pow(chamber_pressure_Pa / c_star_m_s, 0.8)
        * math.pow(throat_diameter_m / r_curv, 0.1)
    )
    h_g = throat_group * math.pow(1.0 / eps, 0.9) * sigma_bartz
    return h_g, t_aw_K, mach, p_static_Pa


def _nozzle_axial_stations(spec: MotorCADSpec) -> tuple[float, float, float, float, float, float]:
    """Return ``(z_noz_start, z_join_conv, z_throat, z_join_div, z_exit, r_inlet)`` [m]."""
    r_t = spec.r_throat_m
    r_e = spec.r_exit_m
    R_f = spec.throat_fillet_radius_m
    alpha = spec.nozzle_convergent_half_angle_rad
    r_carrier = spec.r_inner_m - spec.radial_clearance_m
    r_neck = spec.nozzle_shoulder_radius_m

    z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
    min_radial_wall = max(2.0e-3, 0.15 * (r_carrier - r_t))
    max_up_drop = min(
        0.65 * max(1.0e-3, r_carrier - min_radial_wall - r_t) / R_f,
        1.0 - math.cos(alpha),
    )
    alpha_arc = math.acos(max(-0.5, 1.0 - max_up_drop))
    dr_conv_arc = R_f * (1.0 - math.cos(alpha_arc))
    dz_conv_arc = R_f * math.sin(alpha_arc)
    r_inlet = min(r_carrier - min_radial_wall, r_neck - 0.5 * min_radial_wall)
    r_join_conv = r_t + dr_conv_arc
    if r_inlet <= r_join_conv + 0.5e-3:
        r_inlet = min(r_carrier - 0.8e-3, r_join_conv + 1.0e-3)
    dz_conv_cone = max(0.5e-3, (r_inlet - r_join_conv) / math.tan(alpha))
    z_throat = z_noz_start + dz_conv_cone + dz_conv_arc
    z_join_conv = z_throat - dz_conv_arc

    theta_n_target = (
        math.radians(24.0)
        if spec.nozzle_contour == "rao_parabolic"
        else spec.nozzle_divergent_half_angle_rad
    )
    max_cos_drop = min(0.45 * (r_e - r_t) / R_f, 1.0 - math.cos(theta_n_target))
    theta_n = math.acos(max(0.1, 1.0 - max_cos_drop))
    z_join_div = z_throat + R_f * math.sin(theta_n)
    r_join_div = r_t + R_f * (1.0 - math.cos(theta_n))

    cone_15_len = (r_e - r_join_div) / math.tan(math.radians(15.0))
    div_len = 0.85 * cone_15_len if spec.nozzle_contour == "rao_parabolic" else cone_15_len
    z_after_casing = spec.casing_length_m + 2.0 * spec.axial_clearance_m
    z_exit = max(z_join_div + max(div_len, 4.0e-3), z_after_casing + 8.0e-3)
    return z_noz_start, z_join_conv, z_throat, z_join_div, z_exit, r_inlet


def _gas_path_radius_at_z(z: float, spec: MotorCADSpec) -> tuple[float, bool]:
    """Return ``(local_gas_radius_m, is_supersonic)`` at axial coordinate ``z`` [m]."""
    z_noz_start, z_join_conv, z_throat, z_join_div, z_exit, r_inlet = _nozzle_axial_stations(spec)
    r_t = spec.r_throat_m
    r_e = spec.r_exit_m
    R_f = spec.throat_fillet_radius_m

    if z <= z_noz_start:
        return spec.r_inner_m, False
    if z < z_join_conv:
        w = (z - z_noz_start) / max(1.0e-9, z_join_conv - z_noz_start)
        r_join_c = r_t + R_f - math.sqrt(max(0.0, R_f * R_f - (z_throat - z_join_conv) ** 2))
        return r_inlet + w * (r_join_c - r_inlet), False
    if z <= z_throat:
        dz = z_throat - z
        return r_t + R_f - math.sqrt(max(0.0, R_f * R_f - dz * dz)), False
    if z <= z_join_div:
        dz = z - z_throat
        return r_t + R_f - math.sqrt(max(0.0, R_f * R_f - dz * dz)), True

    w = min(1.0, (z - z_join_div) / max(1.0e-9, z_exit - z_join_div))
    dz_div = z_join_div - z_throat
    r_join_d = r_t + R_f - math.sqrt(max(0.0, R_f * R_f - dz_div * dz_div))
    if spec.nozzle_contour == "rao_parabolic":
        # Smooth concave-down parabolic expansion matching bell contour
        r_val = r_join_d + (r_e - r_join_d) * (1.35 * w - 0.35 * w * w)
        return min(r_e, max(r_join_d, r_val)), True
    return r_join_d + w * (r_e - r_join_d), True


def evaluate_bartz_profile(
    state_or_solution: EngineState | Ballistics1DSolution | DesignRequirements,
    *,
    num_axial_points: int = 121,
    wall_temp_ref_K: float = 550.0,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> BartzProfileResult:
    """Evaluate 1D Bartz ``h_g(x)`` across chamber, convergent cone, throat, and divergent bell."""
    if isinstance(state_or_solution, Ballistics1DSolution):
        state = state_or_solution.state
    elif isinstance(state_or_solution, DesignRequirements):
        state = solve_ballistics_1d(state_or_solution, db_path=db_path).state
    else:
        state = state_or_solution
        if state.casing is None or state.nozzle is None or state.ballistics is None:
            state = solve_ballistics_1d(state, db_path=db_path).state

    assert state.propellant is not None
    assert state.ballistics is not None
    spec = derive_motor_cad_spec(state, db_path=db_path)
    z_noz_start, _, z_throat, _, z_exit, _ = _nozzle_axial_stations(spec)

    # Ensure exact throat station z_throat is always sampled in the profile
    z_start = spec.fwd_insert_length_m
    n_up = max(15, num_axial_points // 2)
    n_dn = max(15, num_axial_points - n_up)
    z_up = np.linspace(z_start, z_throat, n_up, endpoint=False, dtype=np.float64)
    z_dn = np.linspace(z_throat, z_exit, n_dn, dtype=np.float64)
    z_grid: FloatArray = np.concatenate((z_up, z_dn))

    d_throat = 2.0 * spec.r_throat_m
    a_throat = math.pi * spec.r_throat_m * spec.r_throat_m
    pc = state.ballistics.max_chamber_pressure_Pa
    tc = state.propellant.flame_temp_K
    c_star = state.propellant.c_star_m_s
    gamma = state.propellant.gamma
    m_mol = state.propellant.molar_mass_kg_mol

    radii = np.empty_like(z_grid)
    eps_arr = np.empty_like(z_grid)
    mach_arr = np.empty_like(z_grid)
    p_arr = np.empty_like(z_grid)
    taw_arr = np.empty_like(z_grid)
    hg_arr = np.empty_like(z_grid)

    for i, z_val in enumerate(z_grid):
        r_loc, is_sup = _gas_path_radius_at_z(float(z_val), spec)
        eps_loc = max(1.0, (math.pi * r_loc * r_loc) / a_throat)
        hg, taw, mach, p_stat = compute_bartz_htc(
            area_ratio_A_over_At=eps_loc,
            supersonic=is_sup,
            chamber_pressure_Pa=pc,
            flame_temp_K=tc,
            c_star_m_s=c_star,
            gamma=gamma,
            molar_mass_kg_mol=m_mol,
            throat_diameter_m=d_throat,
            throat_curvature_radius_m=spec.throat_fillet_radius_m,
            wall_temp_K=wall_temp_ref_K,
        )
        radii[i] = r_loc
        eps_arr[i] = eps_loc
        mach_arr[i] = mach
        p_arr[i] = p_stat
        taw_arr[i] = taw
        hg_arr[i] = hg

    throat_idx = int(np.argmin(np.abs(z_grid - z_throat)))
    if use_empirical_laws:
        from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

        laws = load_active_empirical_laws(memory_db_path)
        if laws is not None and laws.thermal_biot_soak is not None:
            cas_info = get_material_props(
                state.requirements.casing_material_id, wall_temp_ref_K, db_path=db_path
            )
            t_wall_cas = state.casing.wall_thickness_m if state.casing is not None else 3.0e-3
            mu_gas = 6.5e-5 * math.pow(max(300.0, tc) / 1800.0, 0.65)
            re_t = (2.0 * pc * spec.r_throat_m) / max(1.0e-8, c_star * mu_gas)
            bi_est = max(
                1.0e-3,
                (float(hg_arr[throat_idx]) * t_wall_cas)
                / max(1.0, cas_info.thermal_conductivity_W_mK),
            )
            scale = laws.predict_thermal_htc_multiplier(bi_est, re_t, 0.72)
            hg_arr = hg_arr * scale

    chamber_mask = z_grid <= z_noz_start
    chamber_htc = float(np.mean(hg_arr[chamber_mask])) if np.any(chamber_mask) else float(hg_arr[0])

    return BartzProfileResult(
        z_m=z_grid,
        radius_m=radii,
        area_ratio=eps_arr,
        mach=mach_arr,
        static_pressure_Pa=p_arr,
        T_aw_K=taw_arr,
        h_g_W_m2K=hg_arr,
        z_throat_m=z_throat,
        throat_htc_W_m2K=float(hg_arr[throat_idx]),
        chamber_htc_W_m2K=chamber_htc,
        exit_htc_W_m2K=float(hg_arr[-1]),
    )


# --------------------------------------------------------------------------- #
# 2. Multi-Material Gmsh DC3D10 / C3D10 Meshing & Transient Heat Transfer
# --------------------------------------------------------------------------- #
def mesh_thermo_structural_assembly(
    cad: CADAssemblyResult,
    *,
    mesh_size_from_curvature: int = 14,
    mesh_size_min_mm: float = 2.4,
    mesh_size_max_mm: float = 12.0,
) -> ThermoStructuralMesh:
    """Mesh ``casing.step``, ``forward_bulkhead.step``, and ``nozzle.step`` into 10-node tets."""
    spec = cad.spec
    cas_path = cad.casing.step_path
    fwd_path = cad.forward_bulkhead.step_path
    noz_path = cad.nozzle.step_path

    z_shift_fwd_mm = -45.0
    z_shift_noz_mm = 70.0

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("polecat_thermo_structural")

        v_cas = gmsh.model.occ.importShapes(str(cas_path))
        v_fwd = gmsh.model.occ.importShapes(str(fwd_path))
        v_noz = gmsh.model.occ.importShapes(str(noz_path))
        if not v_cas or not v_fwd or not v_noz:
            raise RuntimeError("Gmsh failed to import casing, bulkhead, or nozzle STEP solids")

        gmsh.model.occ.translate(v_fwd, 0.0, 0.0, z_shift_fwd_mm)
        gmsh.model.occ.translate(v_noz, 0.0, 0.0, z_shift_noz_mm)
        gmsh.model.occ.synchronize()

        cas_vol = int(v_cas[0][1])
        fwd_vol = int(v_fwd[0][1])
        noz_vol = int(v_noz[0][1])

        cas_bb = gmsh.model.getBoundingBox(3, cas_vol)
        fwd_bb = gmsh.model.getBoundingBox(3, fwd_vol)
        noz_bb = gmsh.model.getBoundingBox(3, noz_vol)

        r_outer_mm = max(abs(cas_bb[0]), abs(cas_bb[3]))
        z_cas_min, z_cas_max = cas_bb[2], cas_bb[5]
        z_fwd_max = fwd_bb[5]
        z_noz_min = noz_bb[2]
        z_shoulder_shifted_mm = (
            spec.fwd_insert_length_m + spec.chamber_length_m + spec.nozzle_insert_length_m
        ) * 1.0e3 + z_shift_noz_mm

        chamber_surfs: list[int] = []
        nozzle_gas_surfs: list[int] = []
        aft_seat_cas_surfs: list[int] = []
        aft_retainer_surfs: list[int] = []
        outer_amb_surfs: list[int] = []
        fwd_mount_surfs: list[int] = []
        noz_shoulder_surfs: list[int] = []

        for dim, tag in gmsh.model.getEntities(2):
            adj_vols = [int(v) for v in gmsh.model.getAdjacencies(dim, tag)[0]]
            surf_type = gmsh.model.getType(dim, tag)
            bb = gmsh.model.getBoundingBox(dim, tag)
            r_max = max(abs(bb[0]), abs(bb[3]))
            z_min, z_max = bb[2], bb[5]
            stag = int(tag)

            if cas_vol in adj_vols:
                if surf_type == "Cylinder" and abs(r_max - r_outer_mm) < 0.15:
                    outer_amb_surfs.append(stag)
                elif surf_type == "Cylinder" and r_max < r_outer_mm - 0.15:
                    chamber_surfs.append(stag)
                    if z_max > (spec.fwd_insert_length_m + spec.chamber_length_m) * 1.0e3 - 2.0:
                        aft_seat_cas_surfs.append(stag)
                elif surf_type == "Plane" and abs(z_min - z_cas_min) < 0.2:
                    fwd_mount_surfs.append(stag)
                elif surf_type == "Plane" and abs(z_max - z_cas_max) < 0.2:
                    aft_retainer_surfs.append(stag)
            elif fwd_vol in adj_vols:
                if surf_type == "Plane" and abs(z_min - z_fwd_max) < 0.2:
                    chamber_surfs.append(stag)
                elif (
                    surf_type == "Plane"
                    and abs(r_max - r_outer_mm) < 2.0
                    and z_max < (z_shift_fwd_mm - 1.0)
                ):
                    fwd_mount_surfs.append(stag)
            elif noz_vol in adj_vols:
                if surf_type in ("Cone", "Torus", "BSplineSurface") or (
                    surf_type == "Plane" and abs(z_min - z_noz_min) < 0.25
                ):
                    nozzle_gas_surfs.append(stag)
                elif surf_type == "Plane" and abs(z_min - z_shoulder_shifted_mm) < 0.35:
                    noz_shoulder_surfs.append(stag)
                elif surf_type == "Cylinder" and z_max > (
                    spec.casing_length_m * 1.0e3 + z_shift_noz_mm
                ):
                    outer_amb_surfs.append(stag)

        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(mesh_size_from_curvature))
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size_min_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_max_mm)
        try:
            gmsh.model.mesh.generate(3)
        except Exception:
            gmsh.model.mesh.clear()
            gmsh.option.setNumber(
                "Mesh.MeshSizeFromCurvature",
                float(max(22, mesh_size_from_curvature + 8)),
            )
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(1.8, mesh_size_min_mm))
            gmsh.option.setNumber("Mesh.MeshSizeMax", min(9.5, mesh_size_max_mm))
            gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        nodes_m: dict[int, list[float]] = {}
        for idx, ntag in enumerate(node_tags):
            nodes_m[int(ntag)] = [
                float(node_coords[3 * idx]) * _MM_TO_M,
                float(node_coords[3 * idx + 1]) * _MM_TO_M,
                float(node_coords[3 * idx + 2]) * _MM_TO_M,
            ]

        def _vol_node_ids(vtag: int) -> set[int]:
            out: set[int] = set()
            for enodes in gmsh.model.mesh.getElements(3, vtag)[2]:
                out.update(int(x) for x in enodes)
            return out

        cas_nids = _vol_node_ids(cas_vol)
        fwd_nids = _vol_node_ids(fwd_vol)
        noz_nids = _vol_node_ids(noz_vol)

        for nid in fwd_nids:
            nodes_m[nid][2] -= z_shift_fwd_mm * _MM_TO_M
        for nid in noz_nids:
            nodes_m[nid][2] -= z_shift_noz_mm * _MM_TO_M

        face_lookup: dict[frozenset[int], tuple[int, str]] = {}
        casing_elems: list[tuple[int, tuple[int, ...]]] = []
        nozzle_elems: list[tuple[int, tuple[int, ...]]] = []

        for vol_tag, target_list in (
            (cas_vol, casing_elems),
            (fwd_vol, casing_elems),
            (noz_vol, nozzle_elems),
        ):
            etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(3, vol_tag)
            for etype, etags, enodes in zip(etypes, etags_list, enodes_list, strict=False):
                if int(etype) != _GMSH_TET10_TYPE:
                    continue
                for k, etag in enumerate(etags):
                    eid = int(etag)
                    ns = [int(x) for x in enodes[10 * k : 10 * (k + 1)]]
                    ccx_ns = (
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
                    )
                    for mid_offset, (ia, ib) in enumerate(_C3D10_EDGE_PAIRS, start=4):
                        pa = nodes_m[ccx_ns[ia]]
                        pb = nodes_m[ccx_ns[ib]]
                        nodes_m[ccx_ns[mid_offset]] = [
                            0.5 * (pa[0] + pb[0]),
                            0.5 * (pa[1] + pb[1]),
                            0.5 * (pa[2] + pb[2]),
                        ]
                    target_list.append((eid, ccx_ns))
                    n1, n2, n3, n4 = ccx_ns[0], ccx_ns[1], ccx_ns[2], ccx_ns[3]
                    face_lookup[frozenset((n1, n2, n3))] = (eid, "P1")
                    face_lookup[frozenset((n1, n2, n4))] = (eid, "P2")
                    face_lookup[frozenset((n2, n3, n4))] = (eid, "P3")
                    face_lookup[frozenset((n1, n3, n4))] = (eid, "P4")

        def _map_faces_with_z(surf_tags: list[int]) -> list[tuple[int, str, float]]:
            out: list[tuple[int, str, float]] = []
            for st in surf_tags:
                etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(2, st)
                for etype, etags, enodes in zip(etypes, etags_list, enodes_list, strict=False):
                    if int(etype) != _GMSH_TRI6_TYPE:
                        continue
                    for k in range(len(etags)):
                        tri = [int(x) for x in enodes[6 * k : 6 * (k + 1)]]
                        key = frozenset((tri[0], tri[1], tri[2]))
                        if key in face_lookup:
                            eid, plabel = face_lookup[key]
                            z_c = (
                                nodes_m[tri[0]][2] + nodes_m[tri[1]][2] + nodes_m[tri[2]][2]
                            ) / 3.0
                            out.append((eid, plabel, z_c))
            return out

        def _surface_nodes(surf_tags: list[int]) -> tuple[int, ...]:
            nset: set[int] = set()
            for st in surf_tags:
                for enodes in gmsh.model.mesh.getElements(2, st)[2]:
                    nset.update(int(x) for x in enodes)
            return tuple(sorted(nset))

        chamber_faces = _map_faces_with_z(chamber_surfs)
        nozzle_faces = _map_faces_with_z(nozzle_gas_surfs)
        aft_seat_faces = _map_faces_with_z(aft_seat_cas_surfs)
        aft_ret_faces = [(eid, pl) for eid, pl, _ in _map_faces_with_z(aft_retainer_surfs)]
        outer_faces = [(eid, pl) for eid, pl, _ in _map_faces_with_z(outer_amb_surfs)]
        fwd_nodes = _surface_nodes(fwd_mount_surfs)
        noz_sh_nodes = _surface_nodes(noz_shoulder_surfs)
    finally:
        gmsh.finalize()

    frozen_nodes: dict[int, tuple[float, float, float]] = {
        nid: (coords[0], coords[1], coords[2]) for nid, coords in sorted(nodes_m.items())
    }
    elem_centroids_m: dict[int, tuple[float, float, float]] = {}
    for eid, elem_ns in (*casing_elems, *nozzle_elems):
        c0, c1, c2, c3 = (
            frozen_nodes[elem_ns[0]],
            frozen_nodes[elem_ns[1]],
            frozen_nodes[elem_ns[2]],
            frozen_nodes[elem_ns[3]],
        )
        elem_centroids_m[eid] = (
            0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
            0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
            0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
        )

    return ThermoStructuralMesh(
        node_coords_m=frozen_nodes,
        casing_elems=tuple(casing_elems),
        nozzle_elems=tuple(nozzle_elems),
        elem_centroids_m=elem_centroids_m,
        chamber_wetted_faces=tuple(chamber_faces),
        nozzle_wetted_faces=tuple(nozzle_faces),
        aft_seat_casing_faces=tuple(aft_seat_faces),
        aft_retainer_faces=tuple(aft_ret_faces),
        outer_ambient_faces=tuple(outer_faces),
        forward_mount_nodes=fwd_nodes,
        nozzle_shoulder_nodes=noz_sh_nodes,
        casing_node_ids=frozenset(cas_nids | fwd_nids),
        nozzle_node_ids=frozenset(noz_nids),
        r_inner_m=spec.r_inner_m,
        r_outer_m=spec.r_outer_m,
    )


def parse_calculix_heat_transfer_dat(
    dat_path: str | os.PathLike[str],
    node_ids: frozenset[int] | set[int],
    *,
    initial_temp_K: float = DEFAULT_INITIAL_TEMP_K,
) -> tuple[FloatArray, dict[int, FloatArray], dict[int, float]]:
    """Parse CalculiX ``.dat`` ``NT`` blocks into ``(times_s, T(node, t), peak_T(node))``."""
    dpath = Path(dat_path)
    if not dpath.is_file():
        raise FileNotFoundError(f"CalculiX heat-transfer .dat file not found: {dpath}")

    frames: list[tuple[float, dict[int, float]]] = [
        (0.0, {nid: initial_temp_K for nid in node_ids})
    ]
    current_time: float | None = None
    current_temps: dict[int, float] = {}
    step_time_offset = 0.0
    last_raw_time = 0.0

    for raw in dpath.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("temperatures for set"):
            if current_time is not None and current_temps:
                frames.append((current_time, current_temps))
            tokens = line.split()
            raw_t = float(tokens[-1])
            # CalculiX Step 2 resets step time; accumulate offset if reset
            if raw_t < last_raw_time - 1.0e-9:
                step_time_offset += last_raw_time
            last_raw_time = raw_t
            current_time = step_time_offset + raw_t
            current_temps = {}
            continue
        if current_time is not None:
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit():
                current_temps[int(parts[0])] = float(parts[1])

    if current_time is not None and current_temps:
        frames.append((current_time, current_temps))

    if len(frames) < 2:
        raise RuntimeError(f"No transient temperature frames parsed from {dpath}")

    times_s = np.array([t for t, _ in frames], dtype=np.float64)
    n_frames = len(frames)
    history: dict[int, FloatArray] = {}
    peaks: dict[int, float] = {}

    for nid in sorted(node_ids):
        arr = np.empty(n_frames, dtype=np.float64)
        prev_t = initial_temp_K
        for k, (_, tmap) in enumerate(frames):
            val = tmap.get(nid, prev_t)
            arr[k] = val
            prev_t = val
        history[nid] = arr
        peaks[nid] = float(np.max(arr))

    return times_s, history, peaks


def _append_thermal_material_cards(
    lines: list[str],
    *,
    mat_name: str,
    material_id: MaterialId,
    db_path: str | os.PathLike[str] | None,
) -> None:
    table = get_material_property_table(material_id, db_path=db_path)
    lines.append(f"*MATERIAL, NAME={mat_name}")
    lines.append("*CONDUCTIVITY")
    for row in table:
        lines.append(f"{row.thermal_conductivity_W_mK:.6f}, {row.T_K:.3f}")
    lines.append("*SPECIFIC HEAT")
    for row in table:
        cp = row.specific_heat_J_kgK if row.specific_heat_J_kgK > 0.0 else 800.0
        lines.append(f"{cp:.6f}, {row.T_K:.3f}")
    lines.append("*DENSITY")
    for row in table:
        lines.append(f"{row.density_kg_m3:.6f}, {row.T_K:.3f}")


def run_transient_heat_transfer(
    mesh: ThermoStructuralMesh,
    spec: MotorCADSpec,
    bartz: BartzProfileResult,
    *,
    output_dir: str | os.PathLike[str],
    burn_time_s: float,
    post_burn_soak_s: float = DEFAULT_POST_BURN_SOAK_S,
    initial_temp_K: float = DEFAULT_INITIAL_TEMP_K,
    thermal_liner_thickness_m: float = DEFAULT_THERMAL_LINER_THICKNESS_M,
    liner_conductivity_W_mK: float = DEFAULT_LINER_CONDUCTIVITY_W_MK,
    ambient_htc_W_m2K: float = DEFAULT_AMBIENT_HTC_W_M2K,
    db_path: str | os.PathLike[str] | None = None,
) -> TransientThermalResult:
    """Run two-step CalculiX ``*HEAT TRANSFER`` over ``burn_time_s + post_burn_soak_s``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp_path = out_dir / "transient_heat.inp"

    lines: list[str] = [
        "*HEADING",
        "Polecat Works Transient Bartz Heat Transfer + Post-Burn Soak (SI: m, K, W, J, s)",
        "*NODE, NSET=NALL",
    ]
    for nid, (x, y, z) in mesh.node_coords_m.items():
        lines.append(f"{nid}, {x:.9e}, {y:.9e}, {z:.9e}")

    lines.append("*ELEMENT, TYPE=DC3D10, ELSET=ECASING")
    for eid, ns in mesh.casing_elems:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))
    lines.append("*ELEMENT, TYPE=DC3D10, ELSET=ENOZZLE")
    for eid, ns in mesh.nozzle_elems:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))

    _append_thermal_material_cards(
        lines, mat_name="CASING_MAT", material_id=spec.casing_material_id, db_path=db_path
    )
    _append_thermal_material_cards(
        lines, mat_name="NOZZLE_MAT", material_id=spec.nozzle_material_id, db_path=db_path
    )

    lines.extend(
        [
            "*SOLID SECTION, ELSET=ECASING, MATERIAL=CASING_MAT",
            "*SOLID SECTION, ELSET=ENOZZLE, MATERIAL=NOZZLE_MAT",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {initial_temp_K:.4f}",
        ]
    )

    # Step 1: Active rocket motor burn [0, burn_time_s] with spatially varying Bartz h_g(z)
    dt_burn = max(0.05, burn_time_s / 5.0)
    lines.extend(
        [
            "*STEP, INC=200",
            "*HEAT TRANSFER",
            f"{dt_burn:.6f}, {burn_time_s:.6f}, {1.0e-3:.6f}, {max(0.1, burn_time_s / 4.0):.6f}",
            "*FILM",
        ]
    )

    z_noz_start = spec.fwd_insert_length_m + spec.chamber_length_m
    r_liner_resistance = (
        thermal_liner_thickness_m / max(1.0e-4, liner_conductivity_W_mK)
        if thermal_liner_thickness_m > 0.0
        else 0.0
    )

    for eid, plabel, z_c in mesh.nozzle_wetted_faces:
        flabel = _DLOAD_TO_FILM_FACE[plabel]
        hg_loc = float(np.interp(z_c, bartz.z_m, bartz.h_g_W_m2K))
        taw_loc = float(np.interp(z_c, bartz.z_m, bartz.T_aw_K))
        lines.append(f"{eid}, {flabel}, {taw_loc:.4f}, {hg_loc:.4f}")

    for eid, plabel, z_c in mesh.chamber_wetted_faces:
        flabel = _DLOAD_TO_FILM_FACE[plabel]
        if z_c < spec.fwd_insert_length_m or z_c > z_noz_start:
            # O-ring sealed forward/aft spigot pockets experience conductive contact warming
            h_eff = 1.0 / (1.0 / bartz.chamber_htc_W_m2K + 2.5 * max(2.0e-3, r_liner_resistance))
            t_sink = 0.5 * (initial_temp_K + float(bartz.T_aw_K[0]))
        else:
            # Lined combustion chamber wall
            h_eff = 1.0 / (1.0 / bartz.chamber_htc_W_m2K + r_liner_resistance)
            t_sink = float(bartz.T_aw_K[0])
        lines.append(f"{eid}, {flabel}, {t_sink:.4f}, {h_eff:.4f}")

    for eid, plabel in mesh.outer_ambient_faces:
        flabel = _DLOAD_TO_FILM_FACE[plabel]
        lines.append(f"{eid}, {flabel}, {initial_temp_K:.4f}, {ambient_htc_W_m2K:.4f}")

    lines.extend(
        [
            "*NODE PRINT, NSET=NALL",
            "NT",
            "*NODE FILE",
            "NT",
            "*END STEP",
        ]
    )

    # Step 2: Post-burn heat soak [burn_time_s, burn_time_s + post_burn_soak_s]
    if post_burn_soak_s > 0.0:
        dt_soak = min(1.0, max(0.1, post_burn_soak_s / 5.0))
        # Estimate hot nozzle carrier temperature driving interfacial soak into aft casing seat
        nozzle_soak_source_K = initial_temp_K + min(
            320.0,
            0.22
            * (float(bartz.T_aw_K[0]) - initial_temp_K)
            * math.sqrt(min(burn_time_s, 10.0) / 2.0),
        )
        dt_soak_max = max(0.25, post_burn_soak_s / 4.0)
        lines.extend(
            [
                "*STEP, INC=200",
                "*HEAT TRANSFER",
                f"{dt_soak:.6f}, {post_burn_soak_s:.6f}, 0.02, {dt_soak_max:.6f}",
                "*FILM, OP=NEW",
            ]
        )
        for eid, plabel in mesh.outer_ambient_faces:
            flabel = _DLOAD_TO_FILM_FACE[plabel]
            lines.append(f"{eid}, {flabel}, {initial_temp_K:.4f}, {ambient_htc_W_m2K:.4f}")
        for eid, plabel, _z_c in mesh.aft_seat_casing_faces:
            flabel = _DLOAD_TO_FILM_FACE[plabel]
            lines.append(
                f"{eid}, {flabel}, {nozzle_soak_source_K:.4f}, "
                f"{NOZZLE_SEAT_CONTACT_CONDUCTANCE_W_M2K:.4f}"
            )
        lines.extend(
            [
                "*NODE PRINT, NSET=NALL",
                "NT",
                "*NODE FILE",
                "NT",
                "*END STEP",
            ]
        )

    inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ccx_bin, env = find_ccx_binary()
    job_stem = inp_path.resolve().with_suffix("")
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
            f"CalculiX transient *HEAT TRANSFER failed with code {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    dat_path = job_stem.with_suffix(".dat")
    frd_path = job_stem.with_suffix(".frd")
    all_nids = frozenset(mesh.node_coords_m.keys())
    times_s, history, peaks = parse_calculix_heat_transfer_dat(
        dat_path, all_nids, initial_temp_K=initial_temp_K
    )

    burn_idx = int(np.argmin(np.abs(times_s - burn_time_s)))
    eob_casing_max = max(float(history[nid][burn_idx]) for nid in mesh.casing_node_ids)
    post_soak_casing_max = max(
        float(np.max(history[nid][burn_idx:])) for nid in mesh.casing_node_ids
    )
    peak_casing_K = max(peaks[nid] for nid in mesh.casing_node_ids)
    peak_nozzle_K = max(peaks[nid] for nid in mesh.nozzle_node_ids)

    return TransientThermalResult(
        heat_inp_path=inp_path,
        heat_dat_path=dat_path,
        heat_frd_path=frd_path,
        times_s=times_s,
        nodal_temp_history_K=history,
        peak_nodal_temps_K=peaks,
        end_of_burn_casing_max_K=eob_casing_max,
        post_soak_casing_max_K=post_soak_casing_max,
        peak_casing_temp_K=peak_casing_K,
        peak_nozzle_temp_K=peak_nozzle_K,
    )


# --------------------------------------------------------------------------- #
# 3. Coupled *STATIC Thermo-Structural Analysis
# --------------------------------------------------------------------------- #
def _append_structural_material_cards(
    lines: list[str],
    *,
    mat_name: str,
    material_id: MaterialId,
    zero_temp_K: float,
    db_path: str | os.PathLike[str] | None,
) -> tuple[float, float]:
    table = get_material_property_table(material_id, db_path=db_path)
    lines.append(f"*MATERIAL, NAME={mat_name}")
    lines.append("*ELASTIC")
    for row in table:
        lines.append(f"{row.youngs_modulus_Pa:.9e}, {row.poisson_ratio:.6f}, {row.T_K:.3f}")
    lines.append(f"*EXPANSION, ZERO={zero_temp_K:.4f}")
    for row in table:
        alpha = row.thermal_expansion_per_K if row.thermal_expansion_per_K > 0.0 else 1.5e-5
        lines.append(f"{alpha:.9e}, {row.T_K:.3f}")
    return table[0].T_K, table[-1].T_K


def _von_mises(sxx: float, syy: float, szz: float, sxy: float, sxz: float, syz: float) -> float:
    return math.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy * sxy + sxz * sxz + syz * syz)
    )


def run_coupled_thermo_structural_fea(
    state_or_cad: EngineState | CADAssemblyResult | Ballistics1DSolution | DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_THERMAL_OUTPUT_DIR,
    post_burn_soak_s: float = DEFAULT_POST_BURN_SOAK_S,
    initial_temp_K: float = DEFAULT_INITIAL_TEMP_K,
    thermal_liner_thickness_m: float = DEFAULT_THERMAL_LINER_THICKNESS_M,
    mesh_size_from_curvature: int = 14,
    mesh_size_min_mm: float = 2.4,
    mesh_size_max_mm: float = 12.0,
    use_empirical_laws: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ThermalCouplingResult:
    """Run Bartz -> CalculiX ``*HEAT TRANSFER`` (burn + 5s soak) -> coupled ``*STATIC`` check."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(state_or_cad, CADAssemblyResult):
        cad = state_or_cad
    else:
        cad = generate_motor_cad(state_or_cad, output_dir=out_dir / "cad", db_path=db_path)

    state = cad.state
    assert state.ballistics is not None
    req = state.requirements
    burn_time_s = state.ballistics.burn_time_s
    max_pc_Pa = state.ballistics.max_chamber_pressure_Pa

    bartz = evaluate_bartz_profile(
        state,
        use_empirical_laws=use_empirical_laws,
        memory_db_path=memory_db_path,
        db_path=db_path,
    )
    mesh = mesh_thermo_structural_assembly(
        cad,
        mesh_size_from_curvature=mesh_size_from_curvature,
        mesh_size_min_mm=mesh_size_min_mm,
        mesh_size_max_mm=mesh_size_max_mm,
    )
    thermal_res = run_transient_heat_transfer(
        mesh,
        cad.spec,
        bartz,
        output_dir=out_dir,
        burn_time_s=burn_time_s,
        post_burn_soak_s=post_burn_soak_s,
        initial_temp_K=initial_temp_K,
        thermal_liner_thickness_m=thermal_liner_thickness_m,
        db_path=db_path,
    )

    static_inp = out_dir / "coupled_thermo_static.inp"
    lines: list[str] = [
        "*HEADING",
        "Polecat Works Coupled Thermo-Structural C3D10 Analysis (SI: m, Pa, N, K)",
        "*NODE, NSET=NALL",
    ]
    for nid, (x, y, z) in mesh.node_coords_m.items():
        lines.append(f"{nid}, {x:.9e}, {y:.9e}, {z:.9e}")

    lines.append("*ELEMENT, TYPE=C3D10, ELSET=ECASING")
    for eid, ns in mesh.casing_elems:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))
    lines.append("*ELEMENT, TYPE=C3D10, ELSET=ENOZZLE")
    for eid, ns in mesh.nozzle_elems:
        lines.append(f"{eid}, " + ", ".join(str(n) for n in ns))

    def _append_nset(name: str, nids: tuple[int, ...] | list[int]) -> None:
        if not nids:
            return
        lines.append(f"*NSET, NSET={name}")
        for i in range(0, len(nids), 10):
            lines.append(", ".join(str(n) for n in nids[i : i + 10]))

    _append_nset("forward_thrust_mount", mesh.forward_mount_nodes)
    _append_nset("nozzle_shoulder_z", mesh.nozzle_shoulder_nodes)

    # Kinematic centering on thrust mount & nozzle shoulder: reacts full axial thrust (U3=0)
    # and eliminates rigid-body X/Y translation & Z-spin without artificially clamping radial
    # thermal expansion delta_r = alpha(T) * dT * r at the mounting plane.
    cas_x_lock = sorted(
        mesh.forward_mount_nodes,
        key=lambda n: abs(mesh.node_coords_m[n][0]),
    )[:2]
    cas_y_lock = sorted(
        mesh.forward_mount_nodes,
        key=lambda n: abs(mesh.node_coords_m[n][1]),
    )[:2]
    noz_x_lock = sorted(
        mesh.nozzle_shoulder_nodes,
        key=lambda n: abs(mesh.node_coords_m[n][0]),
    )[:2]
    noz_y_lock = sorted(
        mesh.nozzle_shoulder_nodes,
        key=lambda n: abs(mesh.node_coords_m[n][1]),
    )[:2]
    _append_nset("casing_center_x", cas_x_lock)
    _append_nset("casing_center_y", cas_y_lock)
    _append_nset("nozzle_center_x", noz_x_lock)
    _append_nset("nozzle_center_y", noz_y_lock)

    cas_tmin, cas_tmax = _append_structural_material_cards(
        lines,
        mat_name="CASING_MAT",
        material_id=req.casing_material_id,
        zero_temp_K=initial_temp_K,
        db_path=db_path,
    )
    noz_tmin, noz_tmax = _append_structural_material_cards(
        lines,
        mat_name="NOZZLE_MAT",
        material_id=req.nozzle_material_id,
        zero_temp_K=initial_temp_K,
        db_path=db_path,
    )

    lines.extend(
        [
            "*SOLID SECTION, ELSET=ECASING, MATERIAL=CASING_MAT",
            "*SOLID SECTION, ELSET=ENOZZLE, MATERIAL=NOZZLE_MAT",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE",
            f"NALL, {initial_temp_K:.4f}",
            "*BOUNDARY",
            "forward_thrust_mount, 3, 3, 0.0",
            "casing_center_x, 1, 1, 0.0",
            "casing_center_y, 2, 2, 0.0",
            "nozzle_shoulder_z, 3, 3, 0.0",
            "nozzle_center_x, 1, 1, 0.0",
            "nozzle_center_y, 2, 2, 0.0",
            "*STEP",
            "*STATIC",
            "*TEMPERATURE",
        ]
    )

    for nid in sorted(mesh.node_coords_m):
        t_peak = thermal_res.peak_nodal_temps_K[nid]
        if nid in mesh.casing_node_ids:
            t_clamped = min(max(t_peak, cas_tmin), cas_tmax)
        else:
            t_clamped = min(max(t_peak, noz_tmin), noz_tmax)
        lines.append(f"{nid}, {t_clamped:.4f}")

    annulus_ratio = (mesh.r_inner_m * mesh.r_inner_m) / max(
        1.0e-9, mesh.r_outer_m * mesh.r_outer_m - mesh.r_inner_m * mesh.r_inner_m
    )
    aft_traction_Pa = -max_pc_Pa * annulus_ratio

    lines.append("*DLOAD")
    for eid, plabel, _z_c in mesh.chamber_wetted_faces:
        lines.append(f"{eid}, {plabel}, {max_pc_Pa:.9e}")
    for eid, plabel, z_c in mesh.nozzle_wetted_faces:
        p_loc = float(np.interp(z_c, bartz.z_m, bartz.static_pressure_Pa))
        lines.append(f"{eid}, {plabel}, {p_loc:.9e}")
    for eid, plabel in mesh.aft_retainer_faces:
        lines.append(f"{eid}, {plabel}, {aft_traction_Pa:.9e}")

    lines.extend(
        [
            "*NODE PRINT, NSET=NALL",
            "U",
            "*EL PRINT, ELSET=ECASING",
            "S",
            "*EL PRINT, ELSET=ENOZZLE",
            "S",
            "*NODE FILE",
            "U",
            "*EL FILE",
            "S",
            "*END STEP",
        ]
    )
    static_inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ccx_bin, env = find_ccx_binary()
    job_stem = static_inp.resolve().with_suffix("")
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
            f"CalculiX coupled *STATIC thermo-structural solve failed ({proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    static_dat = job_stem.with_suffix(".dat")
    static_frd = job_stem.with_suffix(".frd")

    cas_eids = {eid for eid, _ in mesh.casing_elems}
    noz_eids = {eid for eid, _ in mesh.nozzle_elems}

    peak_cas_vm = 0.0
    peak_noz_vm = 0.0
    max_dr_m = 0.0
    mode: str | None = None

    for raw in static_dat.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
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
            ux, uy = float(parts[1]), float(parts[2])
            if nid in mesh.casing_node_ids:
                x0, y0, _ = mesh.node_coords_m[nid]
                max_dr_m = max(max_dr_m, abs(math.hypot(x0 + ux, y0 + uy) - math.hypot(x0, y0)))
        elif mode == "S" and len(parts) == 8 and parts[0].isdigit():
            eid = int(parts[0])
            vm = _von_mises(
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
                float(parts[6]),
                float(parts[7]),
            )
            if eid in cas_eids:
                peak_cas_vm = max(peak_cas_vm, vm)
            elif eid in noz_eids:
                peak_noz_vm = max(peak_noz_vm, vm)

    # Temperature-interpolated allowable stresses sigma_y(T_peak) / FoS from database.py
    cas_eval_T = min(max(thermal_res.peak_casing_temp_K, cas_tmin), cas_tmax)
    noz_eval_T = min(max(thermal_res.peak_nozzle_temp_K, noz_tmin), noz_tmax)
    cas_props = get_material_props(req.casing_material_id, cas_eval_T, db_path=db_path)
    noz_props = get_material_props(req.nozzle_material_id, noz_eval_T, db_path=db_path)
    cas_info = get_material_info(req.casing_material_id, db_path=db_path)

    cas_allow_Pa = cas_props.yield_strength_Pa / req.safety_factor
    # Isomolded graphite in compressive/thermal shock throat service uses ultimate strength
    # (or 3D multi-axial compressive strength ~ 3.2x tensile rating for IG-11 graphite).
    noz_strength_eff = (
        3.2 * noz_props.ultimate_strength_Pa
        if cas_info.is_brittle or req.nozzle_material_id is MaterialId.ISOMOLDED_GRAPHITE
        else noz_props.yield_strength_Pa
    )
    noz_allow_Pa = noz_strength_eff / req.safety_factor

    cas_margin = (cas_allow_Pa / max(1.0, peak_cas_vm)) - 1.0
    noz_margin = (noz_allow_Pa / max(1.0, peak_noz_vm)) - 1.0
    soak_margin = (cas_info.max_service_temp_K / max(1.0, thermal_res.peak_casing_temp_K)) - 1.0
    passed = bool(cas_margin >= 0.0 and noz_margin >= 0.0 and soak_margin >= 0.0)

    summary = ThermalStructuralResult(
        burn_time_s=burn_time_s,
        post_burn_soak_s=post_burn_soak_s,
        peak_throat_htc_W_m2K=bartz.throat_htc_W_m2K,
        peak_nozzle_temp_K=thermal_res.peak_nozzle_temp_K,
        peak_casing_temp_K=thermal_res.peak_casing_temp_K,
        peak_casing_von_mises_Pa=peak_cas_vm,
        peak_nozzle_von_mises_Pa=peak_noz_vm,
        casing_allowable_stress_Pa=cas_allow_Pa,
        nozzle_allowable_stress_Pa=noz_allow_Pa,
        casing_thermal_margin=cas_margin,
        nozzle_thermal_margin=noz_margin,
        thermal_soak_margin=soak_margin,
        passed=passed,
    )
    erosion_note = ""
    if use_empirical_laws and state.propellant is not None:
        from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

        laws = load_active_empirical_laws(memory_db_path)
        if laws is not None and laws.throat_erosion is not None:
            t_melt_noz = (
                3300.0 if req.nozzle_material_id is MaterialId.ISOMOLDED_GRAPHITE else 1600.0
            )
            dr_m = laws.predict_throat_erosion_m(
                max_pc_Pa, burn_time_s, state.propellant.flame_temp_K, t_melt_noz
            )
            erosion_note = f", empirical_dr_t={dr_m * 1e3:.3f}mm"

    updated_state = state.with_log(
        "thermal_coupling",
        (
            f"Bartz h_throat={bartz.throat_htc_W_m2K:.0f} W/(m^2*K), "
            f"T_noz_max={thermal_res.peak_nozzle_temp_K:.1f} K, "
            f"T_cas_max={thermal_res.peak_casing_temp_K:.1f} K, "
            f"cas_margin={cas_margin:.3f}, soak_margin={soak_margin:.3f}, "
            f"passed={passed}{erosion_note}"
        ),
        thermal=summary,
    )

    return ThermalCouplingResult(
        state=updated_state,
        cad=cad,
        bartz=bartz,
        mesh=mesh,
        thermal=thermal_res,
        static_inp_path=static_inp,
        static_dat_path=static_dat,
        static_frd_path=static_frd,
        peak_casing_von_mises_Pa=peak_cas_vm,
        peak_nozzle_von_mises_Pa=peak_noz_vm,
        casing_allowable_stress_Pa=cas_allow_Pa,
        nozzle_allowable_stress_Pa=noz_allow_Pa,
        casing_thermal_margin=cas_margin,
        nozzle_thermal_margin=noz_margin,
        thermal_soak_margin=soak_margin,
        max_radial_deflection_m=max_dr_m,
        passed=passed,
    )
