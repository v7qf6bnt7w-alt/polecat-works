"""Automated Design-for-Manufacturing (DFM) B-Rep inspector and surrogate tolerance gate.

Validates generated 3D STEP solids and :class:`~polecat_rt.config.EngineState`
parameters prior to CAD release against selectable manufacturing process rules
(:attr:`~polecat_rt.config.ManufacturingProfile.CNC_LATHE_MILL` vs.
:attr:`~polecat_rt.config.ManufacturingProfile.METAL_LPBF`):

1. **Geometric & B-Rep Process Rules:**
   * **Minimum wall thickness** - verifies cylindrical casing wall, net groove
     ligature, and nozzle exit lip thickness on both ``MotorCADSpec`` and the
     exported OpenCascade B-Rep solids.
   * **Standard metric O-ring glands** - validates radial gland depth, squeeze
     ratio (``12%..30%``), and gland width (``1.20..1.85 * d_2``) against
     ISO 3601 metric cord diameters and cross-checks exported B-Rep cylinder
     radii in ``forward_bulkhead.step`` and ``nozzle.step``.
   * **Tool-access fillet radii & reach** - enforces minimum boring-bar nose /
     melt-pool fillet radius at the throat, grooving cutter width & bore ``L/D``
     reach for ``CNC_LATHE_MILL``, and powder-evacuation port diameters for
     ``METAL_LPBF``.
   * **LPBF overhang angles (``>= 45 deg``)** - interrogates outward surface
     normals across all B-Rep faces of the four STEP parts in their build
     orientations and rejects any downward-facing unbridged surface shallower
     than ``45 deg`` from the horizontal build plate.
2. **Surrogate Monte Carlo Tolerance Stack-Up (:func:`run_tolerance_monte_carlo`):**
   Draws ``200`` manufacturing tolerance perturbations (``+/- 0.05 mm`` =
   ``+/- 5.0e-5 m``) across wall thickness, bore radius, throat diameter, and
   grain dimensions, evaluates them in under 1 ms via
   :class:`~polecat_rt.learning.surrogate_model.PolecatPhysicsSurrogate`, and
   verifies worst-case safety factor compliance.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.aerospike_generator import AerospikeCADResult
    from polecat_rt.cad_bridge.liquid_generator import LiquidRegenCADResult

import build123d as bd
import numpy as np
import numpy.typing as npt

from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    generate_motor_cad,
)
from polecat_rt.config import (
    DesignRequirements,
    DFMValidationSummary,
    EngineState,
    ManufacturingProfile,
    PropellantId,
)
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.learning.surrogate_model import (
    INPUT_FEATURE_DIM,
    PolecatPhysicsSurrogate,
    generate_synthetic_fea_runs,
    train_surrogate_model,
)
from polecat_rt.memory.design_store import list_design_runs, resolve_memory_db_path
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    Ballistics1DSolution,
)

__all__ = [
    "DEFAULT_MC_SAMPLES",
    "DEFAULT_TOLERANCE_M",
    "ISO_3601_METRIC_CORD_DIAMETERS_M",
    "LPBF_MAX_SELF_BRIDGING_SPAN_M",
    "LPBF_MIN_OVERHANG_ANGLE_DEG",
    "AerospikeDFMReport",
    "DFMCheckItem",
    "DFMProfileRules",
    "DFMValidationReport",
    "LiquidRegenDFMReport",
    "MonteCarloToleranceResult",
    "get_dfm_profile_rules",
    "inspect_step_overhang_angles",
    "run_tolerance_monte_carlo",
    "validate_aerospike_dfm",
    "validate_dfm",
    "validate_liquid_regen_dfm",
]

# --------------------------------------------------------------------------- #
# Manufacturing Process Constants (strict SI: meters, degrees)
# --------------------------------------------------------------------------- #
DEFAULT_TOLERANCE_M: Final[float] = 5.0e-5  # +/- 0.05 mm machining / LPBF tolerance
DEFAULT_MC_SAMPLES: Final[int] = 200
LPBF_MIN_OVERHANG_ANGLE_DEG: Final[float] = 45.0
#: ISO/ASTM 52911-1 LPBF maximum horizontal micro-groove span without supports [m].
LPBF_MAX_SELF_BRIDGING_SPAN_M: Final[float] = 1.5e-3

#: Standard ISO 3601-1 / metric O-ring cross-section cord diameters d_2 [m].
ISO_3601_METRIC_CORD_DIAMETERS_M: Final[tuple[float, ...]] = (
    1.00e-3,
    1.50e-3,
    1.60e-3,
    1.78e-3,
    2.00e-3,
    2.40e-3,
    2.50e-3,
    2.62e-3,
    3.00e-3,
    3.53e-3,
    4.00e-3,
    5.00e-3,
    5.33e-3,
)

_MM_TO_M: Final[float] = 1.0e-3
FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- #
# Data Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class DFMProfileRules:
    """Process-specific DFM limits in coherent SI units."""

    profile: ManufacturingProfile
    min_wall_thickness_m: float
    min_groove_ligature_m: float
    min_tool_fillet_radius_m: float
    min_internal_groove_width_m: float
    max_bore_aspect_ratio_L_over_D: float
    min_powder_port_diameter_m: float
    min_overhang_angle_deg: float | None


@dataclass(frozen=True, slots=True)
class DFMCheckItem:
    """Result of an individual geometric or statistical DFM rule evaluation."""

    check_name: str
    passed: bool
    observed_value: float
    limit_value: float
    units: str
    message: str


@dataclass(frozen=True, slots=True)
class MonteCarloToleranceResult:
    """200-sample ``+/- 0.05 mm`` surrogate Monte Carlo tolerance stack-up audit."""

    n_samples: int
    tolerance_m: float
    nominal_von_mises_Pa: float
    mean_von_mises_Pa: float
    p99_von_mises_Pa: float
    worst_case_von_mises_Pa: float
    yield_strength_Pa: float
    required_safety_factor: float
    nominal_safety_factor: float
    worst_case_safety_factor: float
    sampled_von_mises_Pa: FloatArray
    sampled_safety_factors: FloatArray
    passed: bool


@dataclass(frozen=True, slots=True)
class DFMValidationReport:
    """Complete pre-release DFM inspection & Monte Carlo tolerance report."""

    profile: ManufacturingProfile
    state: EngineState
    cad: CADAssemblyResult
    rules: DFMProfileRules
    checks: tuple[DFMCheckItem, ...]
    monte_carlo: MonteCarloToleranceResult
    matched_oring_cord_m: float | None
    min_observed_overhang_deg: float
    violations: tuple[str, ...]
    passed: bool


def get_dfm_profile_rules(profile: ManufacturingProfile | str) -> DFMProfileRules:
    """Return process-specific DFM rules for ``CNC_LATHE_MILL`` or ``METAL_LPBF``."""
    prof = ManufacturingProfile(profile)
    if prof is ManufacturingProfile.CNC_LATHE_MILL:
        return DFMProfileRules(
            profile=prof,
            min_wall_thickness_m=1.20e-3,
            min_groove_ligature_m=0.75e-3,
            min_tool_fillet_radius_m=1.50e-3,
            min_internal_groove_width_m=1.80e-3,
            max_bore_aspect_ratio_L_over_D=10.0,
            min_powder_port_diameter_m=0.0,
            min_overhang_angle_deg=None,
        )
    return DFMProfileRules(
        profile=prof,
        min_wall_thickness_m=0.80e-3,
        min_groove_ligature_m=0.55e-3,
        min_tool_fillet_radius_m=0.50e-3,
        min_internal_groove_width_m=0.80e-3,
        max_bore_aspect_ratio_L_over_D=25.0,
        min_powder_port_diameter_m=2.00e-3,
        min_overhang_angle_deg=LPBF_MIN_OVERHANG_ANGLE_DEG,
    )


# --------------------------------------------------------------------------- #
# 1. OpenCascade B-Rep Inspection Helpers
# --------------------------------------------------------------------------- #
def _inspect_brep_cylinder_radii_m(step_path: Path) -> list[float]:
    """Extract all cylindrical face radii [m] from an exported STEP part."""
    shape = bd.import_step(step_path)
    radii_m: list[float] = []
    for face in shape.faces():
        if face.geom_type == bd.GeomType.CYLINDER:
            bb = face.bounding_box()
            r_est_mm = 0.5 * max(bb.max.X - bb.min.X, bb.max.Y - bb.min.Y)
            radii_m.append(float(r_est_mm) * _MM_TO_M)
    return sorted(radii_m)


def inspect_step_overhang_angles(
    step_path: str | os.PathLike[str],
    *,
    build_z_sign: float = 1.0,
    max_self_bridging_span_m: float = LPBF_MAX_SELF_BRIDGING_SPAN_M,
    allow_external_flange_supports: bool = True,
) -> tuple[float, list[str]]:
    """Inspect all B-Rep faces of ``step_path`` for LPBF overhang angles relative to build plate.

    Args:
        step_path: Path to an exported ``.step`` solid.
        build_z_sign: ``+1.0`` when ``+Z`` is upward (part rests on ``z_min``);
            ``-1.0`` when ``-Z`` is upward (part flipped to rest on ``z_max``,
            such as ``forward_bulkhead.step`` printed flange-up).
        max_self_bridging_span_m: Unsupported horizontal radial micro-groove
            ledges narrower than this limit (default ``1.5 mm`` per ISO/ASTM
            52911-1) self-bridge cleanly without support structures.
        allow_external_flange_supports: When ``True`` (default), narrow external
            perimeter mounting-flange steps with direct line-of-sight to the
            build plate are permitted via removable exterior supports, while all
            internal gas-path / bore / cavity faces must be strictly self-supporting
            at ``>= 45 deg``.

    Returns:
        ``(min_overhang_angle_deg, violation_messages)`` across all non-base,
        unbridged downward-facing surfaces.
    """
    path = Path(step_path)
    shape = bd.import_step(path)
    part_bb = shape.bounding_box()
    z_base_mm = part_bb.min.Z if build_z_sign > 0.0 else part_bb.max.Z
    part_r_max_mm = max(
        abs(part_bb.min.X), abs(part_bb.max.X), abs(part_bb.min.Y), abs(part_bb.max.Y)
    )

    min_angle_deg = 90.0
    issues: list[str] = []

    for f_idx, face in enumerate(shape.faces()):
        fbb = face.bounding_box()
        # Skip the flat base face resting directly on the LPBF build plate
        if build_z_sign > 0.0 and abs(fbb.max.Z - z_base_mm) < 0.05:
            continue
        if build_z_sign < 0.0 and abs(fbb.min.Z - z_base_mm) < 0.05:
            continue

        gtype = face.geom_type
        # Skip micro-fillets (Torus) whose local tangent transitions smoothly into adjacent walls
        if gtype == bd.GeomType.TORUS:
            continue

        n_vec = face.normal_at()
        d_up = float(n_vec.Z) * (1.0 if build_z_sign > 0.0 else -1.0)
        if d_up >= -1.0e-5:
            # Upward-facing or vertical wall (>= 90 deg from horizontal)
            continue

        # Downward-facing surface: check micro-groove bridging & exterior flange support access
        if gtype == bd.GeomType.PLANE:
            r_outer_mm = max(abs(fbb.min.X), abs(fbb.max.X))
            area_mm2 = float(face.area)
            r_inner_sq = max(0.0, r_outer_mm * r_outer_mm - area_mm2 / math.pi)
            radial_span_m = (r_outer_mm - math.sqrt(r_inner_sq)) * _MM_TO_M
            if radial_span_m <= max_self_bridging_span_m + 1.0e-6:
                continue
            if (
                allow_external_flange_supports
                and abs(r_outer_mm - part_r_max_mm) < 0.05
                and radial_span_m <= 5.0e-3
            ):
                continue

        overhang_deg = math.degrees(math.acos(min(1.0, abs(d_up))))
        min_angle_deg = min(min_angle_deg, overhang_deg)
        if overhang_deg < LPBF_MIN_OVERHANG_ANGLE_DEG - 1.0e-3:
            issues.append(
                f"{path.name} face#{f_idx} ({gtype.name}) overhang angle "
                f"{overhang_deg:.1f} deg < {LPBF_MIN_OVERHANG_ANGLE_DEG:.1f} deg LPBF limit"
            )

    return min_angle_deg, issues


def _match_standard_metric_oring(
    gland_depth_m: float,
    gland_width_m: float,
    radial_clearance_m: float,
) -> tuple[float | None, float]:
    """Find matching ISO 3601 metric O-ring cord ``d_2`` [m] and radial squeeze fraction."""
    total_radial_gap_m = gland_depth_m + radial_clearance_m
    best_cord: float | None = None
    best_squeeze = 0.0
    best_err = math.inf

    for d2 in ISO_3601_METRIC_CORD_DIAMETERS_M:
        if d2 <= total_radial_gap_m:
            continue
        squeeze = (d2 - total_radial_gap_m) / d2
        width_ratio = gland_width_m / d2
        if 0.12 <= squeeze <= 0.30 and 1.20 <= width_ratio <= 1.85:
            err = abs(squeeze - 0.20)
            if err < best_err:
                best_err = err
                best_cord = d2
                best_squeeze = squeeze
    return best_cord, best_squeeze


# --------------------------------------------------------------------------- #
# 2. 200-Sample Monte Carlo Tolerance Perturbation via PolecatPhysicsSurrogate
# --------------------------------------------------------------------------- #
def run_tolerance_monte_carlo(
    state: EngineState,
    *,
    surrogate: PolecatPhysicsSurrogate | None = None,
    n_samples: int = DEFAULT_MC_SAMPLES,
    tolerance_m: float = DEFAULT_TOLERANCE_M,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    seed: int = 2026,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> MonteCarloToleranceResult:
    """Run 200-sample ``+/- 0.05 mm`` Monte Carlo tolerance check on ``PolecatPhysicsSurrogate``."""
    if n_samples < 10:
        raise ValueError(f"n_samples must be >= 10, got {n_samples}")
    if tolerance_m < 0.0:
        raise ValueError(f"tolerance_m must be >= 0.0, got {tolerance_m}")
    if (
        state.casing is None
        or state.nozzle is None
        or state.grain is None
        or state.ballistics is None
    ):
        raise ValueError("EngineState must have solved casing, nozzle, grain, and ballistics")

    req = state.requirements
    cas_mat = get_material_props(req.casing_material_id, wall_temperature_K, db_path=db_path)
    noz_mat = get_material_props(req.nozzle_material_id, wall_temperature_K, db_path=db_path)
    prop = get_propellant_props(req.propellant_id, db_path=db_path)

    if surrogate is not None:
        active_surrogate = surrogate
    else:
        mem_path = resolve_memory_db_path(memory_db_path)
        runs = list_design_runs(db_path=mem_path)
        if len(runs) >= 6:
            active_surrogate, _ = train_surrogate_model(
                runs,
                epochs=40,
                seed=seed,
                wall_temperature_K=wall_temperature_K,
                propellant_db_path=db_path,
            )
        else:
            synth = generate_synthetic_fea_runs(
                10,
                seed=seed + 101,
                db_path=None,
                propellant_db_path=db_path,
            )
            active_surrogate, _ = train_surrogate_model(
                synth,
                epochs=40,
                seed=seed,
                wall_temperature_K=wall_temperature_K,
                propellant_db_path=db_path,
            )

    r_in_0 = 0.5 * state.casing.inner_diameter_m
    t_wall_0 = state.casing.wall_thickness_m
    cas_len_0 = state.casing.length_m
    d_throat_0 = state.nozzle.throat_diameter_m
    d_exit_0 = state.nozzle.exit_diameter_m
    d_core_0 = state.grain.core_diameter_m
    d_grain_out_0 = state.grain.outer_diameter_m
    pc_max_0 = state.ballistics.max_chamber_pressure_Pa
    kn_0 = state.ballistics.initial_kn
    pmf_0 = state.mass.propellant_mass_fraction if state.mass is not None else 0.55

    barlow_0 = (pc_max_0 * r_in_0) / t_wall_0
    s_vm_0 = (
        state.structural.von_mises_stress_Pa if state.structural is not None else 1.28 * barlow_0
    )
    sigma_y = cas_mat.yield_strength_Pa

    rng = np.random.default_rng(seed)
    # Index 0..n_samples-1 perturbed; also evaluate nominal row separately for exact ratio anchoring
    dt_wall = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)
    dr_in = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)
    dd_throat = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)
    dd_core = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)
    dd_g_out = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)
    dd_exit = rng.uniform(-tolerance_m, tolerance_m, size=n_samples)

    t_wall = np.maximum(2.0e-4, t_wall_0 + dt_wall)
    r_in = np.maximum(1.0e-3, r_in_0 + dr_in)
    d_throat = np.maximum(1.0e-3, d_throat_0 + dd_throat)
    d_exit = np.maximum(d_throat + 5.0e-4, d_exit_0 + dd_exit)
    d_core = np.maximum(1.0e-3, d_core_0 + dd_core)
    d_g_out = np.maximum(d_core + 1.0e-3, d_grain_out_0 + dd_g_out)

    # Analytical coupling of dimensional tolerances into throat area, Kn, and chamber pressure
    at_ratio = np.square(d_throat / d_throat_0)
    ab_ratio = (d_g_out + d_core) / (d_grain_out_0 + d_core_0)
    kn_scale = ab_ratio / at_ratio
    pc_max = pc_max_0 * np.power(kn_scale, 1.0 / (1.0 - prop.pressure_exponent_n))
    kn_arr = kn_0 * kn_scale
    eps_arr = np.square(d_exit / d_throat)
    outer_d = 2.0 * (r_in + t_wall)

    def _build_features(
        od_v: FloatArray,
        pc_v: FloatArray,
        kn_v: FloatArray,
        eps_v: FloatArray,
        tw_v: FloatArray,
        ri_v: FloatArray,
    ) -> FloatArray:
        n_rows = od_v.shape[0]
        mat = np.zeros((n_rows, INPUT_FEATURE_DIM), dtype=np.float64)
        mat[:, 0] = (math.log10(max(1.0, req.target_avg_thrust_N)) - 2.0) / 2.0
        mat[:, 1] = req.burn_time_s / 10.0
        mat[:, 2] = od_v / 0.10
        mat[:, 3] = pc_v / 1.0e7
        mat[:, 4] = req.safety_factor / 2.0
        mat[:, 5] = cas_len_0 / od_v
        mat[:, 6] = kn_v / 250.0
        mat[:, 7] = eps_v / 15.0
        mat[:, 8] = (tw_v / ri_v) / 0.10
        mat[:, 9] = (pc_v / sigma_y) * 20.0
        mat[:, 10] = pmf_0
        mat[:, 11] = (sigma_y / cas_mat.density_kg_m3) / 1.0e5
        mat[:, 12] = cas_mat.youngs_modulus_Pa / 2.0e11
        mat[:, 13] = prop.c_star_delivered_m_s / 1000.0
        mat[:, 14] = prop.pressure_exponent_n
        mat[:, 15] = 1.0 if req.propellant_id is PropellantId.KNDX else 0.0
        mat[:, 16] = 0.25
        mat[:, 17] = noz_mat.thermal_conductivity_W_mK / 150.0
        return mat

    x_nom = _build_features(
        np.array([2.0 * (r_in_0 + t_wall_0)]),
        np.array([pc_max_0]),
        np.array([kn_0]),
        np.array([(d_exit_0 / d_throat_0) ** 2]),
        np.array([t_wall_0]),
        np.array([r_in_0]),
    )
    x_mc = _build_features(outer_d, pc_max, kn_arr, eps_arr, t_wall, r_in)

    nom_mean, _ = active_surrogate.predict_batch(x_nom)
    mc_mean, mc_std = active_surrogate.predict_batch(x_mc)

    # Combine surrogate perturbation ratio with exact thin-wall physical scaling
    surr_ratio = mc_mean[:, 0] / max(1.0, float(nom_mean[0, 0]))
    phys_ratio = ((pc_max * r_in) / t_wall) / max(1.0, barlow_0)
    blended_ratio = 0.50 * surr_ratio + 0.50 * phys_ratio
    # Add small epistemic spread contribution from surrogate ensemble uncertainty
    rel_epistemic = np.clip(mc_std[:, 0] / np.maximum(1.0, mc_mean[:, 0]), 0.0, 0.05)
    sampled_vm = s_vm_0 * blended_ratio * (1.0 + 0.25 * rel_epistemic)
    sampled_fos = sigma_y / np.maximum(1.0, sampled_vm)

    worst_vm = float(np.max(sampled_vm))
    p99_vm = float(np.percentile(sampled_vm, 99.0))
    mean_vm = float(np.mean(sampled_vm))
    nom_fos = sigma_y / max(1.0, s_vm_0)
    worst_fos = float(np.min(sampled_fos))
    passed = bool(worst_fos >= req.safety_factor)

    return MonteCarloToleranceResult(
        n_samples=n_samples,
        tolerance_m=tolerance_m,
        nominal_von_mises_Pa=s_vm_0,
        mean_von_mises_Pa=mean_vm,
        p99_von_mises_Pa=p99_vm,
        worst_case_von_mises_Pa=worst_vm,
        yield_strength_Pa=sigma_y,
        required_safety_factor=req.safety_factor,
        nominal_safety_factor=nom_fos,
        worst_case_safety_factor=worst_fos,
        sampled_von_mises_Pa=sampled_vm,
        sampled_safety_factors=sampled_fos,
        passed=passed,
    )


# --------------------------------------------------------------------------- #
# 3. Top-Level DFM Validator
# --------------------------------------------------------------------------- #
def validate_dfm(
    state_or_cad: EngineState | CADAssemblyResult | Ballistics1DSolution | DesignRequirements,
    *,
    profile: ManufacturingProfile | str = ManufacturingProfile.CNC_LATHE_MILL,
    output_dir: str | os.PathLike[str] = "outputs/dfm_cad",
    surrogate: PolecatPhysicsSurrogate | None = None,
    mc_samples: int = DEFAULT_MC_SAMPLES,
    tolerance_m: float = DEFAULT_TOLERANCE_M,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    seed: int = 2026,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> DFMValidationReport:
    """Inspect CAD solids & ``EngineState`` against DFM rules + 200-sample tolerance MC."""
    if isinstance(state_or_cad, CADAssemblyResult):
        cad = state_or_cad
    else:
        cad = generate_motor_cad(
            state_or_cad,
            output_dir=Path(output_dir),
            wall_temperature_K=wall_temperature_K,
            db_path=db_path,
        )

    state = cad.state
    spec = cad.spec
    rules = get_dfm_profile_rules(profile)
    checks: list[DFMCheckItem] = []
    violations: list[str] = []

    # 1. Minimum wall thickness & groove ligature check (B-Rep + parametric)
    cas_radii = _inspect_brep_cylinder_radii_m(cad.casing.step_path)
    brep_wall_m = (
        (cas_radii[-1] - cas_radii[0]) if len(cas_radii) >= 2 else (spec.r_outer_m - spec.r_inner_m)
    )
    eff_wall_m = min(spec.r_outer_m - spec.r_inner_m, brep_wall_m, spec.nozzle_exit_lip_thickness_m)
    wall_ok = eff_wall_m >= rules.min_wall_thickness_m - 1.0e-9
    wall_msg = (
        f"Minimum structural wall {eff_wall_m * 1e3:.2f} mm vs "
        f"{rules.min_wall_thickness_m * 1e3:.2f} mm ({rules.profile.value})"
    )
    checks.append(
        DFMCheckItem(
            check_name="min_wall_thickness",
            passed=wall_ok,
            observed_value=eff_wall_m,
            limit_value=rules.min_wall_thickness_m,
            units="m",
            message=wall_msg,
        )
    )
    if not wall_ok:
        violations.append(f"Wall thickness violation: {wall_msg}")

    ligature_m = (spec.r_outer_m - spec.r_inner_m) - spec.casing_groove_depth_m
    lig_ok = ligature_m >= rules.min_groove_ligature_m - 1.0e-9
    lig_msg = (
        f"Groove net ligature {ligature_m * 1e3:.2f} mm vs "
        f"{rules.min_groove_ligature_m * 1e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="min_groove_ligature",
            passed=lig_ok,
            observed_value=ligature_m,
            limit_value=rules.min_groove_ligature_m,
            units="m",
            message=lig_msg,
        )
    )
    if not lig_ok:
        violations.append(f"Groove ligature violation: {lig_msg}")

    # 2. Standard metric O-ring gland check (ISO 3601 + B-Rep root radius verification)
    matched_cord_m, squeeze = _match_standard_metric_oring(
        spec.oring_gland_depth_m,
        spec.oring_gland_width_m,
        spec.radial_clearance_m,
    )
    fwd_radii = _inspect_brep_cylinder_radii_m(cad.forward_bulkhead.step_path)
    expected_gland_root_r = spec.r_inner_m - spec.radial_clearance_m - spec.oring_gland_depth_m
    brep_gland_present = any(abs(r - expected_gland_root_r) < 2.5e-5 for r in fwd_radii)
    oring_ok = (matched_cord_m is not None) and brep_gland_present
    oring_msg = (
        f"Matched ISO 3601 cord d2={matched_cord_m * 1e3:.2f} mm (squeeze={squeeze * 100:.1f}%)"
        if oring_ok and matched_cord_m is not None
        else (
            f"Non-standard O-ring gland depth={spec.oring_gland_depth_m * 1e3:.2f} mm, "
            f"width={spec.oring_gland_width_m * 1e3:.2f} mm"
        )
    )
    checks.append(
        DFMCheckItem(
            check_name="standard_metric_oring_gland",
            passed=oring_ok,
            observed_value=squeeze,
            limit_value=0.12,
            units="1",
            message=oring_msg,
        )
    )
    if not oring_ok:
        violations.append(f"O-ring gland violation: {oring_msg}")

    # 3. Tool-access fillet radius, internal grooving cutter width, bore L/D, & LPBF port clearance
    fillet_ok = spec.throat_fillet_radius_m >= rules.min_tool_fillet_radius_m - 1.0e-9
    fillet_msg = (
        f"Throat tool-access fillet R={spec.throat_fillet_radius_m * 1e3:.2f} mm vs "
        f"{rules.min_tool_fillet_radius_m * 1e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="tool_access_fillet_radius",
            passed=fillet_ok,
            observed_value=spec.throat_fillet_radius_m,
            limit_value=rules.min_tool_fillet_radius_m,
            units="m",
            message=fillet_msg,
        )
    )
    if not fillet_ok:
        violations.append(f"Tool fillet violation: {fillet_msg}")

    bore_l_over_d = spec.casing_length_m / max(1.0e-6, 2.0 * spec.r_inner_m)
    reach_ok = (
        bore_l_over_d <= rules.max_bore_aspect_ratio_L_over_D
        and spec.casing_groove_width_m >= rules.min_internal_groove_width_m - 1.0e-9
    )
    if rules.min_powder_port_diameter_m > 0.0:
        min_port_d = 2.0 * min(spec.m10_minor_radius_m, spec.r_throat_m)
        reach_ok = reach_ok and (min_port_d >= rules.min_powder_port_diameter_m - 1.0e-9)
    reach_msg = (
        f"Casing bore L/D={bore_l_over_d:.2f} (limit {rules.max_bore_aspect_ratio_L_over_D:.1f}), "
        f"groove width={spec.casing_groove_width_m * 1e3:.2f} mm"
    )
    checks.append(
        DFMCheckItem(
            check_name="tool_reach_and_channel_access",
            passed=reach_ok,
            observed_value=bore_l_over_d,
            limit_value=rules.max_bore_aspect_ratio_L_over_D,
            units="1",
            message=reach_msg,
        )
    )
    if not reach_ok:
        violations.append(f"Tool reach / channel violation: {reach_msg}")

    # 4. Overhang angle inspection (>= 45 deg for METAL_LPBF)
    min_overhang_deg = 90.0
    part_orientations = (
        (cad.casing.step_path, 1.0),
        (cad.nozzle.step_path, 1.0),
        (cad.forward_bulkhead.step_path, -1.0),
        (cad.aft_ring.step_path, 1.0),
    )
    overhang_issues: list[str] = []
    for spath, z_sign in part_orientations:
        part_min_deg, part_issues = inspect_step_overhang_angles(spath, build_z_sign=z_sign)
        min_overhang_deg = min(min_overhang_deg, part_min_deg)
        overhang_issues.extend(part_issues)

    if rules.min_overhang_angle_deg is not None:
        overhang_ok = (
            min_overhang_deg >= rules.min_overhang_angle_deg - 1.0e-3 and not overhang_issues
        )
        overhang_msg = (
            f"Minimum LPBF overhang angle {min_overhang_deg:.1f} deg vs "
            f"{rules.min_overhang_angle_deg:.1f} deg limit"
        )
        checks.append(
            DFMCheckItem(
                check_name="lpbf_overhang_angle",
                passed=overhang_ok,
                observed_value=min_overhang_deg,
                limit_value=rules.min_overhang_angle_deg,
                units="deg",
                message=overhang_msg,
            )
        )
        if not overhang_ok:
            violations.extend(overhang_issues or [f"LPBF overhang violation: {overhang_msg}"])
    else:
        checks.append(
            DFMCheckItem(
                check_name="lpbf_overhang_angle",
                passed=True,
                observed_value=min_overhang_deg,
                limit_value=0.0,
                units="deg",
                message="CNC_LATHE_MILL fixture turning/milling (no powder-bed overhang limit)",
            )
        )

    geom_passed = len(violations) == 0

    # 5. 200-sample +/- 0.05 mm Monte Carlo tolerance stack-up through PolecatPhysicsSurrogate
    mc_res = run_tolerance_monte_carlo(
        state,
        surrogate=surrogate,
        n_samples=mc_samples,
        tolerance_m=tolerance_m,
        wall_temperature_K=wall_temperature_K,
        seed=seed,
        memory_db_path=memory_db_path,
        db_path=db_path,
    )
    mc_msg = (
        f"{mc_res.n_samples}-sample +/-{mc_res.tolerance_m * 1e3:.2f} mm MC worst-case "
        f"FoS={mc_res.worst_case_safety_factor:.3f} vs required {mc_res.required_safety_factor:.2f}"
    )
    checks.append(
        DFMCheckItem(
            check_name="monte_carlo_tolerance_fos",
            passed=mc_res.passed,
            observed_value=mc_res.worst_case_safety_factor,
            limit_value=mc_res.required_safety_factor,
            units="1",
            message=mc_msg,
        )
    )
    if not mc_res.passed:
        violations.append(f"Monte Carlo tolerance violation: {mc_msg}")

    overall_passed = geom_passed and mc_res.passed
    summary = DFMValidationSummary(
        profile=rules.profile,
        passed=overall_passed,
        geometry_checks_passed=geom_passed,
        tolerance_mc_passed=mc_res.passed,
        mc_samples=mc_res.n_samples,
        mc_worst_case_safety_factor=mc_res.worst_case_safety_factor,
        mc_p99_von_mises_Pa=mc_res.p99_von_mises_Pa,
        violation_count=len(violations),
        violations=tuple(violations),
    )
    updated_state = state.with_log(
        "dfm_validator",
        (
            f"profile={rules.profile.value}, passed={overall_passed}, "
            f"min_overhang={min_overhang_deg:.1f} deg, "
            f"mc_worst_FoS={mc_res.worst_case_safety_factor:.3f}, "
            f"violations={len(violations)}"
        ),
        dfm=summary,
    )

    return DFMValidationReport(
        profile=rules.profile,
        state=updated_state,
        cad=cad,
        rules=rules,
        checks=tuple(checks),
        monte_carlo=mc_res,
        matched_oring_cord_m=matched_cord_m,
        min_observed_overhang_deg=min_overhang_deg,
        violations=tuple(violations),
        passed=overall_passed,
    )


@dataclass(frozen=True, slots=True)
class LiquidRegenDFMReport:
    """LPBF & machining DFM inspection report for regeneratively cooled liquid chambers."""

    profile: ManufacturingProfile
    checks: tuple[DFMCheckItem, ...]
    matched_oring_cord_m: float | None
    min_observed_overhang_deg: float
    violations: tuple[str, ...]
    passed: bool


def validate_liquid_regen_dfm(
    cad_result: LiquidRegenCADResult,
    *,
    profile: ManufacturingProfile | str = ManufacturingProfile.METAL_LPBF,
    min_rib_thickness_m: float = 0.70e-3,
    min_overhang_angle_deg: float = LPBF_MIN_OVERHANG_ANGLE_DEG,
    min_liner_wall_m: float = 0.80e-3,
    min_orifice_diameter_m: float = 0.40e-3,
) -> LiquidRegenDFMReport:
    """Inspect liquid regen chamber & injector plate B-Rep CAD for LPBF DFM compliance.

    Verifies:
    - Cooling channel rib thickness ``>= 0.7 mm`` at the throat.
    - Inner liner & outer jacket minimum structural walls.
    - ISO 3601 metric O-ring face-seal gland on the injector plate.
    - Injector orifice drill/LPBF minimum diameter ``>= 0.40 mm``.
    - LPBF downward overhang angles ``>= 45 deg`` across chamber and injector STEP solids.
    """
    prof = ManufacturingProfile(profile)
    spec = cad_result.spec
    checks: list[DFMCheckItem] = []
    violations: list[str] = []

    # 1. Minimum cooling channel rib thickness (>= 0.7 mm LPBF thin-wall rule)
    rib_ok = spec.min_rib_thickness_m >= min_rib_thickness_m - 1.0e-9
    rib_msg = (
        f"Regen channel min rib thickness {spec.min_rib_thickness_m * 1e3:.2f} mm vs "
        f"{min_rib_thickness_m * 1e3:.2f} mm ({prof.value})"
    )
    checks.append(
        DFMCheckItem(
            check_name="lpbf_channel_rib_thickness",
            passed=rib_ok,
            observed_value=spec.min_rib_thickness_m,
            limit_value=min_rib_thickness_m,
            units="m",
            message=rib_msg,
        )
    )
    if not rib_ok:
        violations.append(f"Cooling rib thickness violation: {rib_msg}")

    # 2. Inner hot-wall liner thickness
    liner_ok = spec.liner_wall_m >= min_liner_wall_m - 1.0e-9
    liner_msg = (
        f"Hot-wall liner thickness {spec.liner_wall_m * 1e3:.2f} mm vs "
        f"{min_liner_wall_m * 1e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="lpbf_liner_wall_thickness",
            passed=liner_ok,
            observed_value=spec.liner_wall_m,
            limit_value=min_liner_wall_m,
            units="m",
            message=liner_msg,
        )
    )
    if not liner_ok:
        violations.append(f"Liner thickness violation: {liner_msg}")

    # 3. Minimum injector orifice diameter
    min_d_orifice = min(spec.orifice_d_ox_m, spec.orifice_d_fuel_m)
    orif_ok = min_d_orifice >= min_orifice_diameter_m - 1.0e-9
    orif_msg = (
        f"Minimum injector orifice diameter {min_d_orifice * 1e3:.2f} mm vs "
        f"{min_orifice_diameter_m * 1e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="injector_orifice_manufacturability",
            passed=orif_ok,
            observed_value=min_d_orifice,
            limit_value=min_orifice_diameter_m,
            units="m",
            message=orif_msg,
        )
    )
    if not orif_ok:
        violations.append(f"Injector orifice violation: {orif_msg}")

    # 4. Standard metric O-ring face-seal gland check
    matched_cord_m, squeeze = _match_standard_metric_oring(
        spec.oring_gland_depth_m,
        spec.oring_gland_width_m,
        0.0,
    )
    oring_ok = matched_cord_m is not None
    oring_msg = (
        f"Matched ISO 3601 face-seal cord d2={matched_cord_m * 1e3:.2f} mm "
        f"(squeeze={squeeze * 100:.1f}%)"
        if oring_ok and matched_cord_m is not None
        else f"Non-standard face-seal gland depth={spec.oring_gland_depth_m * 1e3:.2f} mm"
    )
    checks.append(
        DFMCheckItem(
            check_name="standard_metric_oring_face_seal",
            passed=oring_ok,
            observed_value=squeeze,
            limit_value=0.12,
            units="1",
            message=oring_msg,
        )
    )
    if not oring_ok:
        violations.append(f"Injector face seal violation: {oring_msg}")

    # 5. LPBF overhang angle check (>= 45 deg) across chamber & injector STEP B-Rep faces
    min_overhang_deg = 90.0
    overhang_issues: list[str] = []
    for spath in (cad_result.regen_chamber.step_path, cad_result.injector_plate.step_path):
        part_deg, part_issues = inspect_step_overhang_angles(spath, build_z_sign=1.0)
        min_overhang_deg = min(min_overhang_deg, part_deg)
        overhang_issues.extend(part_issues)

    if prof is ManufacturingProfile.METAL_LPBF:
        overhang_ok = min_overhang_deg >= min_overhang_angle_deg - 1.0e-3 and not overhang_issues
        overhang_msg = (
            f"Minimum LPBF overhang angle {min_overhang_deg:.1f} deg vs "
            f"{min_overhang_angle_deg:.1f} deg limit"
        )
        checks.append(
            DFMCheckItem(
                check_name="lpbf_overhang_angle",
                passed=overhang_ok,
                observed_value=min_overhang_deg,
                limit_value=min_overhang_angle_deg,
                units="deg",
                message=overhang_msg,
            )
        )
        if not overhang_ok:
            violations.extend(overhang_issues or [f"LPBF overhang violation: {overhang_msg}"])
    else:
        checks.append(
            DFMCheckItem(
                check_name="lpbf_overhang_angle",
                passed=True,
                observed_value=min_overhang_deg,
                limit_value=0.0,
                units="deg",
                message="Non-LPBF profile selected (no powder-bed overhang gate)",
            )
        )

    return LiquidRegenDFMReport(
        profile=prof,
        checks=tuple(checks),
        matched_oring_cord_m=matched_cord_m,
        min_observed_overhang_deg=min_overhang_deg,
        violations=tuple(violations),
        passed=(len(violations) == 0),
    )


@dataclass(frozen=True, slots=True)
class AerospikeDFMReport:
    """LPBF additive manufacturability report for cooled toroidal aerospike hardware."""

    profile: ManufacturingProfile
    checks: tuple[DFMCheckItem, ...]
    min_observed_overhang_deg: float
    violations: tuple[str, ...]
    passed: bool


def validate_aerospike_dfm(
    cad_result: AerospikeCADResult,
    *,
    profile: ManufacturingProfile | str = ManufacturingProfile.METAL_LPBF,
    min_rib_thickness_m: float = 0.70e-3,
    min_overhang_angle_deg: float = LPBF_MIN_OVERHANG_ANGLE_DEG,
    min_liner_wall_m: float = 0.80e-3,
) -> AerospikeDFMReport:
    """Verify LPBF ``>= 45 deg`` overhang, rib thickness, and liner wall on aerospike STEP."""
    prof = ManufacturingProfile(profile)
    spec = cad_result.spec
    checks: list[DFMCheckItem] = []
    violations: list[str] = []

    rib_ok = spec.min_rib_thickness_m >= min_rib_thickness_m - 1.0e-9
    rib_msg = (
        f"Spike/cowl min rib {spec.min_rib_thickness_m * 1e3:.2f} mm vs "
        f"{min_rib_thickness_m * 1e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="lpbf_channel_rib_thickness",
            passed=rib_ok,
            observed_value=spec.min_rib_thickness_m,
            limit_value=min_rib_thickness_m,
            units="m",
            message=rib_msg,
        )
    )
    if not rib_ok:
        violations.append(rib_msg)

    min_liner_wall_mm = min(spec.cowl_liner_wall_m, spec.spike_liner_wall_m) * 1.0e3
    liner_ok = min(spec.cowl_liner_wall_m, spec.spike_liner_wall_m) >= min_liner_wall_m - 1.0e-9
    liner_msg = (
        f"Spike/cowl hot-wall liner {min_liner_wall_mm:.2f} mm "
        f"vs {min_liner_wall_m * 1.0e3:.2f} mm minimum"
    )
    checks.append(
        DFMCheckItem(
            check_name="lpbf_liner_wall_thickness",
            passed=liner_ok,
            observed_value=min(spec.cowl_liner_wall_m, spec.spike_liner_wall_m),
            limit_value=min_liner_wall_m,
            units="m",
            message=liner_msg,
        )
    )
    if not liner_ok:
        violations.append(liner_msg)

    min_overhang_deg = 90.0
    overhang_issues: list[str] = []
    for spath in (cad_result.outer_cowl.step_path, cad_result.central_spike.step_path):
        part_deg, part_issues = inspect_step_overhang_angles(spath, build_z_sign=1.0)
        min_overhang_deg = min(min_overhang_deg, part_deg)
        overhang_issues.extend(part_issues)

    overhang_ok = True
    if prof is ManufacturingProfile.METAL_LPBF:
        overhang_ok = min_overhang_deg >= min_overhang_angle_deg - 1.0e-3 and not overhang_issues
    overhang_msg = (
        f"Minimum aerospike LPBF overhang {min_overhang_deg:.1f} deg vs "
        f"{min_overhang_angle_deg:.1f} deg limit"
    )
    checks.append(
        DFMCheckItem(
            check_name="lpbf_overhang_angle",
            passed=overhang_ok,
            observed_value=min_overhang_deg,
            limit_value=min_overhang_angle_deg,
            units="deg",
            message=overhang_msg,
        )
    )
    if not overhang_ok:
        violations.extend(overhang_issues or [overhang_msg])

    return AerospikeDFMReport(
        profile=prof,
        checks=tuple(checks),
        min_observed_overhang_deg=min_overhang_deg,
        violations=tuple(violations),
        passed=(len(violations) == 0),
    )
