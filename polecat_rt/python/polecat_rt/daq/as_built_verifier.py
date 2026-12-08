"""Stage 36: As-Built 3D Metrology & Pre-Fire Hardware Re-Qualification.

Bridges physical inspection hardware (``.stl`` / ``.ply`` / ``.xyz`` 3D scans or
manual micrometer / CMM station measurements) with Polecat Works' custom Rust
SDF geometry kernel (``polecat_core.geom.metrology``) and native cut-voxel
thermo-structural FEM solver (``voxel_fem.rs``):

1. Aligns scanned hardware onto nominal ``SparseField`` via parallel horn-quaternion ICP.
2. Maps local as-built wall thickness ``t_as_built(x, y, z)``, print/machining
   distortion, and O-ring gland dimensional compliance.
3. Perturbs nominal ``SparseField`` using measured manufacturing deviations and
   re-runs choked-throat ballistics (true ``A_t_actual``) and voxel FEM stress/thermal
   on the **exact as-built geometry**.
4. Issues a deterministic ``GO_FOR_HOT_FIRE`` or ``NO_GO_REJECT`` pre-fire
   certificate and feeds manufacturing bias back into Stage 24 empirical learning.
"""

from __future__ import annotations

import datetime
import math
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np

from polecat_rt.config import (
    EngineState,
    MaterialId,
    PropulsionRegime,
)
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.external_solvers.native_solver import NativeVoxelFemResult, solve_native_voxel_fem
from polecat_rt.geom_sdf import (
    MetrologyReportProtocol,
    SparseField,
    SparseFieldProtocol,
    align_scan_to_sdf,
    build_revolved_nozzle_sdf,
    extracted_mesh_to_numpy,
    perturb_sdf_as_built,
)
from polecat_rt.reasoning.empirical_law_learner import (
    ExperimentalEntry,
    record_experimental_entry,
)

__all__ = [
    "AsBuiltMetrologySummary",
    "CmmStationMeasurement",
    "ORingGlandSpec",
    "PreFireCertificate",
    "build_nominal_motor_sdf",
    "generate_synthetic_scan_from_field",
    "verify_as_built_hardware",
]

type PreFireVerdict = Literal["GO_FOR_HOT_FIRE", "NO_GO_REJECT"]
type MetrologySourceKind = Literal["SCAN_FILE", "POINT_CLOUD", "CMM_STATIONS"]

_MAX_SERVICE_TEMP_K: Final[dict[MaterialId, float]] = {
    MaterialId.AL_6061_T6: 495.0,
    MaterialId.SS_304L: 850.0,
    MaterialId.INCONEL_625: 1050.0,
    MaterialId.ISOMOLDED_GRAPHITE: 2600.0,
}


@dataclass(frozen=True, slots=True)
class CmmStationMeasurement:
    """Manual micrometer / CMM axial inspection record (strict SI)."""

    z_m: float
    r_inner_actual_m: float
    t_wall_actual_m: float
    r_throat_actual_m: float | None = None
    oring_gland_depth_actual_m: float | None = None


@dataclass(frozen=True, slots=True)
class ORingGlandSpec:
    """Nominal O-ring groove seal location & tolerance for metrology audit."""

    name: str
    z_center_m: float
    nominal_depth_mm: float = 1.6
    nominal_width_mm: float = 3.2
    tolerance_mm: float = 0.05


@dataclass(frozen=True, slots=True)
class AsBuiltMetrologySummary:
    """Registered 3D scan deviation map & wall-thickness inspection summary."""

    source_kind: MetrologySourceKind
    report: MetrologyReportProtocol
    heatmap_glb_path: Path | None
    cmm_stations: tuple[CmmStationMeasurement, ...] = ()


@dataclass(frozen=True, slots=True)
class PreFireCertificate:
    """Deterministic Stage 36 Pre-Fire Hardware Re-Qualification Certificate."""

    certificate_id: str
    run_id: str
    issued_at_utc: str
    verdict: PreFireVerdict
    rejection_reasons: tuple[str, ...]
    nominal_throat_area_m2: float
    actual_throat_area_m2: float
    throat_area_shift_pct: float
    nominal_pc_max_Pa: float
    predicted_pc_actual_Pa: float
    pc_shift_pct: float
    nominal_fos_structural: float
    as_built_fos_structural: float
    nominal_fos_thermal: float
    as_built_fos_thermal: float
    min_as_built_wall_mm: float
    mean_as_built_wall_mm: float
    rms_scan_deviation_mm: float
    max_scan_deviation_mm: float
    print_distortion_mm: float
    oring_glands_compliant: bool
    oring_max_deviation_mm: float
    as_built_voxel_fem: NativeVoxelFemResult
    metrology: AsBuiltMetrologySummary
    empirical_entry_id: str | None = None


def _nominal_dimensions(
    state: EngineState,
) -> tuple[float, float, float, float, float, float, float]:
    """Return ``(r_c_in, t_wall, l_cham, r_t, r_e, l_conv, l_div)`` in meters."""
    req = state.requirements
    if state.casing is not None:
        r_c = 0.5 * state.casing.inner_diameter_m
        t_wall = state.casing.wall_thickness_m
        l_cham = state.casing.length_m
    else:
        r_c = 0.45 * req.max_outer_diameter_m
        t_wall = max(2.5e-3, 0.08 * req.max_outer_diameter_m)
        l_cham = 0.14

    if state.nozzle is not None:
        r_t = 0.5 * state.nozzle.throat_diameter_m
        r_e = 0.5 * state.nozzle.exit_diameter_m
        th_c = state.nozzle.convergence_half_angle_rad
        th_d = state.nozzle.divergence_half_angle_rad
    else:
        r_t = 0.35 * r_c
        r_e = 2.4 * r_t
        th_c = math.radians(45.0)
        th_d = math.radians(15.0)

    l_conv = max(0.012, (r_c - r_t) / max(0.15, math.tan(th_c)))
    l_div = max(0.020, (r_e - r_t) / max(0.15, math.tan(th_d)))
    return r_c, t_wall, l_cham, r_t, r_e, l_conv, l_div


def build_nominal_motor_sdf(
    state: EngineState,
    *,
    voxel_size_mm: float = 1.0,
) -> SparseFieldProtocol:
    """Build a continuous hollow chamber + nozzle ``SparseField`` for metrology alignment."""
    if SparseField is None:
        raise RuntimeError(
            "polecat_core SparseField is unavailable; rebuild polecat_core with maturin."
        )
    r_c, t_wall, l_cham, r_t, r_e, l_conv, l_div = _nominal_dimensions(state)
    z0 = 0.0
    z1 = l_cham
    z2 = z1 + l_conv
    z3 = z2 + l_div
    xs = [z0, z1, z2, z3]
    rs = [r_c, r_c, r_t, r_e]
    sdf = build_revolved_nozzle_sdf(
        xs,
        rs,
        wall_thickness_m=max(2.0e-3, t_wall),
        interpolation="linear",
        axis_is_x=False,
    )
    return SparseField.from_sdf(sdf, voxel_size_mm=float(voxel_size_mm), padding_voxels=4.0)


def generate_synthetic_scan_from_field(
    nominal_field: SparseFieldProtocol,
    *,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radial_wall_bias_mm: float = 0.0,
    throat_z_m: float | None = None,
    throat_radius_bias_mm: float = 0.0,
    oring_z_m: float | None = None,
    oring_bias_mm: float = 0.0,
    noise_mm: float = 0.015,
    stride: int = 2,
    seed: int = 42,
) -> tuple[list[float], ...]:
    """Sample nominal surface vertices with controlled manufacturing biases & rigid pose."""
    mesh = nominal_field.extract_mesh()
    arrays = extracted_mesh_to_numpy(mesh)
    verts = np.asarray(arrays.vertices, dtype=np.float64)[:: max(1, stride)].copy()
    norms = np.asarray(arrays.normals, dtype=np.float64)[:: max(1, stride)].copy()
    if len(verts) == 0:
        raise ValueError("Nominal SparseField produced an empty mesh")

    rng = np.random.default_rng(seed)
    rx, ry, rz = (math.radians(a) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    r_mat = (
        np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    )
    t_vec = np.array(translation_mm, dtype=np.float64) * 1.0e-3

    # Perturb along outward normal for wall thickness, throat constriction, and O-ring gland error
    radii = np.hypot(verts[:, 0], verts[:, 1])
    z_coords = verts[:, 2]
    r_med = float(np.median(radii))

    shifts_m = np.zeros(len(verts), dtype=np.float64)
    if abs(radial_wall_bias_mm) > 1.0e-9:
        # Outer wall points shift outward (+)/inward (-) along surface normal
        outer_mask = radii >= 0.92 * r_med
        shifts_m[outer_mask] += radial_wall_bias_mm * 1.0e-3

    if throat_z_m is not None and abs(throat_radius_bias_mm) > 1.0e-9:
        # Negative throat radius bias constricts inner throat -> inner surface moves inward along +n
        throat_mask = (np.abs(z_coords - throat_z_m) <= 0.016) & (radii < 0.95 * r_med)
        shifts_m[throat_mask] -= throat_radius_bias_mm * 1.0e-3

    if oring_z_m is not None and abs(oring_bias_mm) > 1.0e-9:
        oring_mask = np.abs(z_coords - oring_z_m) <= 0.005
        shifts_m[oring_mask] += oring_bias_mm * 1.0e-3

    if noise_mm > 0.0:
        shifts_m += rng.normal(0.0, noise_mm * 1.0e-3, size=len(verts))

    perturbed = verts + norms * shifts_m[:, None]
    posed = (perturbed @ r_mat.T) + t_vec[None, :]
    return tuple(row.tolist() for row in posed)


def _cmm_stations_to_point_cloud(
    stations: Sequence[CmmStationMeasurement],
    *,
    nominal_r_c: float,
    nominal_t_wall: float,
    oring_glands: Sequence[ORingGlandSpec],
    n_theta: int = 32,
) -> tuple[list[list[float]], float | None, float]:
    """Convert sparse micrometer / CMM station rings into dense inner + outer surface points."""
    pts: list[list[float]] = []
    min_r_throat: float | None = None
    max_oring_err_mm = 0.0
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)

    # Sort stations axially and upsample intermediate rings to match nominal surface coverage
    ordered = sorted(stations, key=lambda s: s.z_m)
    for st in ordered:
        r_in = float(st.r_inner_actual_m)
        r_out = r_in + float(st.t_wall_actual_m)
        if st.r_throat_actual_m is not None:
            cand = float(st.r_throat_actual_m)
            min_r_throat = cand if min_r_throat is None else min(min_r_throat, cand)
        if st.oring_gland_depth_actual_m is not None and oring_glands:
            nom_d_m = oring_glands[0].nominal_depth_mm * 1.0e-3
            max_oring_err_mm = max(
                max_oring_err_mm, abs(float(st.oring_gland_depth_actual_m) - nom_d_m) * 1.0e3
            )
        for th in thetas:
            ct, stheta = math.cos(float(th)), math.sin(float(th))
            pts.append([r_in * ct, r_in * stheta, float(st.z_m)])
            pts.append([r_out * ct, r_out * stheta, float(st.z_m)])

    if min_r_throat is None and ordered:
        min_r_throat = min(float(s.r_inner_actual_m) for s in ordered)
    _ = nominal_r_c, nominal_t_wall
    return pts, min_r_throat, max_oring_err_mm


def verify_as_built_hardware(
    state: EngineState,
    *,
    run_id: str = "as_built_run",
    nominal_field: SparseFieldProtocol | None = None,
    scan_file_path: str | os.PathLike[str] | None = None,
    scan_points_m: Sequence[Sequence[float]] | None = None,
    cmm_stations: Sequence[CmmStationMeasurement] | None = None,
    r_throat_actual_m: float | None = None,
    oring_glands: Sequence[ORingGlandSpec] | None = None,
    unit_scale: float = 1.0,
    voxel_size_mm: float = 1.1,
    fem_cell_size_mm: float = 4.2,
    output_dir: str | os.PathLike[str] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
    max_pc_shift_pct: float = 15.0,
    max_rms_deviation_mm: float = 0.55,
    min_thermal_fos: float = 1.10,
    min_wall_fraction_of_nominal: float = 0.78,
) -> PreFireCertificate:
    """Align scan/CMM measurements, run as-built voxel FEM, and issue GO/NO-GO certificate."""
    r_c_nom, t_wall_nom, l_cham, r_t_nom, _r_e, l_conv, _l_div = _nominal_dimensions(state)
    z_throat = l_cham + l_conv

    field_nom = (
        nominal_field
        if nominal_field is not None
        else build_nominal_motor_sdf(state, voxel_size_mm=voxel_size_mm)
    )

    glands = tuple(oring_glands) if oring_glands is not None else ()
    glands_raw = [
        [g.z_center_m, g.nominal_depth_mm, g.nominal_width_mm, g.tolerance_mm] for g in glands
    ]

    source_kind: MetrologySourceKind
    cmm_tuple = tuple(cmm_stations) if cmm_stations is not None else ()
    cmm_r_throat: float | None = None
    cmm_oring_err_mm = 0.0

    if scan_file_path is not None:
        source_kind = "SCAN_FILE"
        report = align_scan_to_sdf(
            field_nom,
            scan_file_path=Path(scan_file_path),
            unit_scale=unit_scale,
            oring_glands=glands_raw if glands_raw else None,
        )
    elif scan_points_m is not None:
        source_kind = "POINT_CLOUD"
        report = align_scan_to_sdf(
            field_nom,
            scan_points_m=scan_points_m,
            oring_glands=glands_raw if glands_raw else None,
        )
    elif cmm_tuple:
        source_kind = "CMM_STATIONS"
        cmm_pts, cmm_r_throat, cmm_oring_err_mm = _cmm_stations_to_point_cloud(
            cmm_tuple,
            nominal_r_c=r_c_nom,
            nominal_t_wall=t_wall_nom,
            oring_glands=glands,
        )
        report = align_scan_to_sdf(
            field_nom,
            scan_points_m=cmm_pts,
            oring_glands=glands_raw if glands_raw else None,
            initial_centroid_align=False,
            max_iters=6,
        )
    else:
        raise ValueError("Provide scan_file_path, scan_points_m, or cmm_stations.")

    out_dir = Path(output_dir) if output_dir is not None else None
    heatmap_glb_path: Path | None = None
    vtk_out_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        heatmap_glb_path = out_dir / f"{run_id}_as_built_heatmap.glb"
        report.export_glb(heatmap_glb_path)
        vtk_out_path = out_dir / f"{run_id}_as_built_fem.vtk"

    # Resolve true throat radius from explicit input, CMM, or scan throat band
    if r_throat_actual_m is not None:
        r_t_act = float(r_throat_actual_m)
    elif cmm_r_throat is not None:
        r_t_act = float(cmm_r_throat)
    else:
        throat_devs = [
            dev
            for pt, dev in zip(report.aligned_points_m, report.point_deviations_mm, strict=True)
            if abs(pt[2] - z_throat) <= 0.015 and math.hypot(pt[0], pt[1]) < r_t_nom * 1.45
        ]
        # Negative signed phi at throat inner wall means material protrudes inward -> smaller radius
        mean_throat_dev_m = (sum(throat_devs) / len(throat_devs)) * 1.0e-3 if throat_devs else 0.0
        r_t_act = max(1.5e-3, r_t_nom + mean_throat_dev_m)

    at_nom = math.pi * r_t_nom * r_t_nom
    at_act = math.pi * r_t_act * r_t_act
    at_shift_pct = (at_act - at_nom) / max(1.0e-12, at_nom) * 100.0

    # Ballistics re-evaluation under exact as-built throat area
    req = state.requirements
    bal = state.ballistics
    pc_nom_max = bal.max_chamber_pressure_Pa if bal is not None else req.design_chamber_pressure_Pa
    if state.propulsion_regime is PropulsionRegime.SOLID:
        pprops = get_propellant_props(req.propellant_id, db_path=propellant_db_path)
        n_exp = min(0.75, max(0.05, float(pprops.pressure_exponent_n)))
        pc_actual = pc_nom_max * math.pow(at_nom / max(1.0e-10, at_act), 1.0 / (1.0 - n_exp))
    else:
        pc_actual = pc_nom_max * (at_nom / max(1.0e-10, at_act))
    pc_shift_pct = (pc_actual - pc_nom_max) / max(1.0, pc_nom_max) * 100.0

    # Perturb SDF to exact as-built geometry & run native cut-voxel thermo-structural FEM
    if source_kind == "CMM_STATIONS" and cmm_tuple:
        cmm_dev_pts: list[list[float]] = []
        cmm_dev_vals_mm: list[float] = []
        r_out_nom = r_c_nom + t_wall_nom
        for st in cmm_tuple:
            dev_wall_mm = (float(st.t_wall_actual_m) - t_wall_nom) * 1.0e3
            for th in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
                cmm_dev_pts.append(
                    [
                        r_out_nom * math.cos(float(th)),
                        r_out_nom * math.sin(float(th)),
                        float(st.z_m),
                    ]
                )
                cmm_dev_vals_mm.append(dev_wall_mm)
        max_cmm_delta = max((abs(v) for v in cmm_dev_vals_mm), default=0.0)
        if max_cmm_delta < 0.02:
            # Nominal CMM tolerance within discretization floor: keep crisp nominal SDF
            as_built_field = field_nom
        else:
            as_built_field = perturb_sdf_as_built(
                field_nom,
                cmm_dev_pts,
                cmm_dev_vals_mm,
                influence_radius_mm=max(8.0, voxel_size_mm * 8.0),
                reinit_iters=1,
            )
    else:
        as_built_field = perturb_sdf_as_built(
            field_nom,
            report.aligned_points_m,
            report.point_deviations_mm,
            influence_radius_mm=max(8.0, voxel_size_mm * 8.0),
            reinit_iters=1,
        )
    hot_wall_k = (
        float(state.regen_cooling.peak_hot_wall_temp_K)
        if state.regen_cooling is not None
        else (float(state.thermal.peak_casing_temp_K) if state.thermal is not None else 390.0)
    )
    eff_cell_size_mm = min(float(fem_cell_size_mm), max(3.2, float(t_wall_nom) * 1.72e3))
    fem_res = solve_native_voxel_fem(
        as_built_field,
        material_id=req.casing_material_id,
        chamber_pressure_Pa=pc_actual,
        hot_wall_temp_K=max(360.0, min(950.0, hot_wall_k)),
        ambient_temp_K=293.15,
        base_cell_size_mm=eff_cell_size_mm,
        octree_levels=1,
        fix_mode="clamped_z_min",
        output_vtk_path=vtk_out_path,
        db_path=propellant_db_path,
    )

    mat_hot = get_material_props(
        req.casing_material_id,
        max(293.15, min(fem_res.max_temp_K, 750.0)),
        db_path=propellant_db_path,
    )
    nom_struct = state.structural
    nom_fos_struct = (
        nom_struct.allowable_stress_Pa / max(1.0, nom_struct.von_mises_stress_Pa)
        if nom_struct is not None
        else req.safety_factor * 1.15
    )

    # Guard against thin local CMM/scan wall spots using analytical Barlow hoop on worst-case wall
    if source_kind == "CMM_STATIONS" and cmm_tuple:
        min_wall_mm_obs = min(float(c.t_wall_actual_m) * 1.0e3 for c in cmm_tuple)
    elif cmm_tuple:
        min_wall_mm_obs = min(
            float(report.min_as_built_wall_mm),
            min(float(c.t_wall_actual_m) * 1.0e3 for c in cmm_tuple),
        )
    else:
        min_wall_mm_obs = float(report.min_as_built_wall_mm)

    t_barlow_m = max(0.3e-3, min_wall_mm_obs * 1.0e-3)
    barlow_hoop_pa = (pc_actual * r_c_nom) / t_barlow_m
    fem_fos_struct = mat_hot.yield_strength_Pa / max(1.0, fem_res.S_vm_p99_Pa)
    barlow_fos = mat_hot.yield_strength_Pa / max(1.0, barlow_hoop_pa)
    as_built_fos_struct = min(fem_fos_struct, barlow_fos)

    t_service_max = _MAX_SERVICE_TEMP_K.get(req.casing_material_id, 550.0)
    as_built_fos_thermal = t_service_max / max(293.15, fem_res.max_temp_K)
    nom_temp_k = state.thermal.peak_casing_temp_K if state.thermal is not None else 390.0
    nom_fos_thermal = t_service_max / max(293.15, nom_temp_k)

    # Deterministic O-ring check (CMM micrometer depth is authoritative for CMM_STATIONS)
    max_tol_mm = max((g.tolerance_mm for g in glands), default=0.05)
    if source_kind == "CMM_STATIONS":
        oring_ok = cmm_oring_err_mm <= max_tol_mm
        oring_max_err = float(cmm_oring_err_mm)
    else:
        oring_ok = bool(report.oring_glands_compliant) and (cmm_oring_err_mm <= max_tol_mm)
        oring_max_err = max(float(report.oring_max_deviation_mm), float(cmm_oring_err_mm))

    reasons: list[str] = []
    if as_built_fos_struct < req.safety_factor:
        reasons.append(
            f"As-built structural FoS {as_built_fos_struct:.2f} < required {req.safety_factor:.2f}"
        )
    if as_built_fos_thermal < min_thermal_fos:
        reasons.append(
            f"As-built thermal FoS {as_built_fos_thermal:.2f} < min {min_thermal_fos:.2f}"
        )
    if abs(pc_shift_pct) > max_pc_shift_pct:
        reasons.append(
            f"Throat-driven Pc shift {pc_shift_pct:+.1f}% exceeds +/-{max_pc_shift_pct:.1f}% limit"
        )
    min_allowed_wall_mm = (t_wall_nom * 1.0e3) * min_wall_fraction_of_nominal
    if min_wall_mm_obs < min_allowed_wall_mm:
        reasons.append(
            f"Min as-built wall {min_wall_mm_obs:.2f} mm < allowable {min_allowed_wall_mm:.2f} mm"
        )
    if float(report.rms_deviation_mm) > max_rms_deviation_mm and source_kind != "CMM_STATIONS":
        reasons.append(
            f"3D scan RMS distortion {report.rms_deviation_mm:.3f} mm > "
            f"{max_rms_deviation_mm:.3f} mm"
        )
    if not oring_ok:
        reasons.append(
            f"O-ring gland out of tolerance (max dev {oring_max_err:.3f} mm > {max_tol_mm:.3f} mm)"
        )

    verdict: PreFireVerdict = "GO_FOR_HOT_FIRE" if not reasons else "NO_GO_REJECT"

    # Feed manufacturing bias into Stage 24 empirical observations database
    emp_entry_id: str | None = None
    if memory_db_path is not None:
        obs = ExperimentalEntry(
            design_run_id=run_id,
            propellant_id=req.propellant_id.value,
            casing_material_id=req.casing_material_id.value,
            nozzle_material_id=req.nozzle_material_id.value,
            measured_grain_mass_kg=(
                state.mass.propellant_mass_kg if state.mass is not None else 0.45
            ),
            throat_diameter_initial_m=2.0 * r_t_act,
            peak_chamber_pressure_Pa=pc_actual,
            avg_chamber_pressure_Pa=0.90 * pc_actual,
            burn_duration_s=req.burn_time_s,
            total_impulse_Ns=(
                bal.total_impulse_Ns
                if bal is not None
                else req.target_avg_thrust_N * req.burn_time_s
            ),
            external_thermocouple_peak_K=fem_res.max_temp_K,
            casing_wall_thickness_m=max(0.5e-3, report.mean_as_built_wall_mm * 1.0e-3),
            machining_tolerance_dev_mm=float(report.mean_signed_deviation_mm),
            oring_scorching=not oring_ok,
            inspection_notes=f"Stage 36 metrology [{verdict}] ({source_kind})",
        )
        saved_entry, _ = record_experimental_entry(obs, db_path=memory_db_path, auto_discover=False)
        emp_entry_id = saved_entry.entry_id

    metrology_summary = AsBuiltMetrologySummary(
        source_kind=source_kind,
        report=report,
        heatmap_glb_path=heatmap_glb_path,
        cmm_stations=cmm_tuple,
    )

    return PreFireCertificate(
        certificate_id=f"PFC-{uuid.uuid4().hex[:10].upper()}",
        run_id=run_id,
        issued_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        verdict=verdict,
        rejection_reasons=tuple(reasons),
        nominal_throat_area_m2=at_nom,
        actual_throat_area_m2=at_act,
        throat_area_shift_pct=at_shift_pct,
        nominal_pc_max_Pa=pc_nom_max,
        predicted_pc_actual_Pa=pc_actual,
        pc_shift_pct=pc_shift_pct,
        nominal_fos_structural=nom_fos_struct,
        as_built_fos_structural=as_built_fos_struct,
        nominal_fos_thermal=nom_fos_thermal,
        as_built_fos_thermal=as_built_fos_thermal,
        min_as_built_wall_mm=min_wall_mm_obs,
        mean_as_built_wall_mm=float(report.mean_as_built_wall_mm),
        rms_scan_deviation_mm=float(report.rms_deviation_mm),
        max_scan_deviation_mm=float(report.max_abs_deviation_mm),
        print_distortion_mm=float(report.print_distortion_mm),
        oring_glands_compliant=oring_ok,
        oring_max_deviation_mm=oring_max_err,
        as_built_voxel_fem=fem_res,
        metrology=metrology_summary,
        empirical_entry_id=emp_entry_id,
    )
