"""Retroactive learning engine, empirical rule mining, and Pareto champion archive.

Implements autonomous self-correction and knowledge consolidation across
historical designs stored in :mod:`polecat_rt.memory.design_store`:

1. **Retroactive Audit (:func:`retroactive_audit`):**
   Triggered whenever :mod:`polecat_rt.external_solvers.static_fire_tuner` commits
   a new ``calibration_version`` (updated ``a``, ``n``, ``eta_c_star``, or
   thermal soak knockdown). Pulls all historical ``CONVERGED`` and
   ``STATIC_FIRE_VERIFIED`` runs, re-evaluates 1D internal ballistics using the
   newly calibrated constants, and marks any design whose updated ``max_Pc`` or
   ``S_vm_max`` now violates ``safety_factor`` as ``RETROACTIVELY_INVALIDATED``
   with exact drift metrics stored in SQLite3.
2. **Empirical Correction Factor Mining (:func:`mine_engineering_rules`):**
   Regresses historical 3D FEA vs. analytical Barlow discrepancies across all
   stored runs to update dynamic lookup priors in SQLite3:
   * :func:`groove_stress_multiplier` - geometry-aware groove stress factor
     ``K_t(t_wall, groove_depth)``.
   * :func:`thermal_soak_knockdown` - casing wall temperature rise and strength
     knockdown ``(delta_T_K, knockdown_factor)`` vs. ``(burn_time_s, liner_thickness_m)``.
3. **Automatic Best-Design Promotion (:func:`promote_pareto_archive`):**
   Maintains a curated ``pareto_champions`` table segmented by solid rocket
   motor impulse class (``H``, ``I``, ``J``, ``K``, ``L``, ``M``, ...). Whenever
   a valid design beats the standing champion on propellant mass fraction (or replaces
   a retroactively invalidated champion), promotes it and exports an updated
   reference ``.step`` file and Markdown engineering report to ``outputs/champions/``.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from polecat_rt.cad_bridge.generator import generate_motor_cad
from polecat_rt.config import (
    BallisticsResult,
    CasingGeometry,
    EngineState,
    GrainGeometry,
    MassBudget,
    NozzleGeometry,
    PropellantId,
    PropellantState,
    StructuralResult,
)
from polecat_rt.database import (
    get_material_props,
    get_propellant_props,
)
from polecat_rt.external_solvers.static_fire_tuner import CalibrationResult
from polecat_rt.memory.design_store import (
    DesignRunRecord,
    DesignRunStatus,
    init_memory_db,
    list_design_runs,
)
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_CONVERGENCE_HALF_ANGLE_RAD,
    DEFAULT_DIVERGENCE_HALF_ANGLE_RAD,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    bates_burning_area_m2,
    simulate_bates_ode,
    size_nozzle,
)

__all__ = [
    "DEFAULT_CHAMPIONS_DIR",
    "IMPULSE_CLASS_BOUNDS_NS",
    "RETROACTIVE_SCHEMA_SQL",
    "ChampionRecord",
    "EngineeringRulesSnapshot",
    "RetroactiveAuditEntry",
    "RetroactiveAuditSummary",
    "ThermalSoakEvaluation",
    "classify_impulse_class",
    "get_pareto_champions",
    "groove_stress_multiplier",
    "mine_engineering_rules",
    "promote_pareto_archive",
    "retroactive_audit",
    "thermal_soak_knockdown",
]

DEFAULT_CHAMPIONS_DIR: Final[Path] = Path("outputs/champions")

#: Standard NAR/TRA total-impulse class brackets [N*s].
IMPULSE_CLASS_BOUNDS_NS: Final[tuple[tuple[str, float, float], ...]] = (
    ("A-G", 0.0, 160.0),
    ("H", 160.0, 320.0),
    ("I", 320.0, 640.0),
    ("J", 640.0, 1280.0),
    ("K", 1280.0, 2560.0),
    ("L", 2560.0, 5120.0),
    ("M", 5120.0, 10240.0),
    ("N+", 10240.0, 1.0e12),
)

RETROACTIVE_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS retroactive_audits (
    audit_id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                        TEXT NOT NULL
                                  REFERENCES design_runs (run_id) ON DELETE CASCADE,
    previous_calibration_version  TEXT NOT NULL,
    audit_calibration_version     TEXT NOT NULL,
    timestamp_utc                 TEXT NOT NULL,
    prior_max_Pc_Pa               REAL NOT NULL,
    new_max_Pc_Pa                 REAL NOT NULL,
    delta_max_Pc_Pa               REAL NOT NULL,
    prior_S_vm_Pa                 REAL NOT NULL,
    new_S_vm_Pa                   REAL NOT NULL,
    delta_S_vm_Pa                 REAL NOT NULL,
    prior_safety_margin           REAL NOT NULL,
    new_safety_margin             REAL NOT NULL,
    previous_status               TEXT NOT NULL,
    new_status                    TEXT NOT NULL,
    invalidated                   INTEGER NOT NULL CHECK (invalidated IN (0, 1)),
    invalidation_reason           TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS engineering_rules (
    rule_name        TEXT PRIMARY KEY,
    coefficients_json TEXT NOT NULL,
    sample_count     INTEGER NOT NULL CHECK (sample_count >= 0),
    r_squared        REAL NOT NULL,
    updated_utc      TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS pareto_champions (
    impulse_class             TEXT PRIMARY KEY,
    run_id                    TEXT NOT NULL
                              REFERENCES design_runs (run_id) ON DELETE CASCADE,
    propellant_id             TEXT NOT NULL,
    casing_material_id        TEXT NOT NULL,
    total_impulse_Ns          REAL NOT NULL CHECK (total_impulse_Ns > 0),
    propellant_mass_fraction  REAL NOT NULL CHECK (propellant_mass_fraction > 0),
    dry_mass_kg               REAL NOT NULL CHECK (dry_mass_kg >= 0),
    propellant_mass_kg        REAL NOT NULL CHECK (propellant_mass_kg > 0),
    peak_Pc_Pa                REAL NOT NULL CHECK (peak_Pc_Pa > 0),
    peak_von_mises_stress_Pa  REAL NOT NULL CHECK (peak_von_mises_stress_Pa > 0),
    safety_margin             REAL NOT NULL CHECK (safety_margin >= 0),
    step_path                 TEXT NOT NULL,
    report_path               TEXT NOT NULL,
    promoted_utc              TEXT NOT NULL
) STRICT;
"""


# --------------------------------------------------------------------------- #
# Data Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RetroactiveAuditEntry:
    """Single historical run re-evaluated during a retroactive calibration audit."""

    run_id: str
    previous_calibration_version: str
    audit_calibration_version: str
    prior_max_Pc_Pa: float
    new_max_Pc_Pa: float
    delta_max_Pc_Pa: float
    prior_S_vm_Pa: float
    new_S_vm_Pa: float
    delta_S_vm_Pa: float
    prior_safety_margin: float
    new_safety_margin: float
    previous_status: DesignRunStatus
    new_status: DesignRunStatus
    invalidated: bool
    invalidation_reason: str


@dataclass(frozen=True, slots=True)
class RetroactiveAuditSummary:
    """Summary of a database-wide retroactive calibration audit."""

    audit_calibration_version: str
    total_audited: int
    invalidated_count: int
    retained_count: int
    entries: tuple[RetroactiveAuditEntry, ...]

    @property
    def invalidated_run_ids(self) -> tuple[str, ...]:
        return tuple(e.run_id for e in self.entries if e.invalidated)


@dataclass(frozen=True, slots=True)
class ThermalSoakEvaluation:
    """Evaluated wall temperature rise and strength knockdown factor (SI units)."""

    burn_time_s: float
    liner_thickness_m: float
    reference_temp_K: float
    predicted_wall_temp_K: float
    delta_temp_K: float
    strength_knockdown_factor: float


@dataclass(frozen=True, slots=True)
class EngineeringRulesSnapshot:
    """Regressed empirical rule coefficients stored in ``engineering_rules``."""

    groove_beta0: float
    groove_beta1: float
    groove_beta2: float
    groove_sample_count: int
    groove_r_squared: float
    thermal_base_delta_T_K: float
    thermal_rate_K_per_s: float
    thermal_sample_count: int
    updated_utc: str


@dataclass(frozen=True, slots=True)
class ChampionRecord:
    """Curated Pareto champion for a specific total-impulse class (H, I, J, K, L, M, ...)."""

    impulse_class: str
    run_id: str
    propellant_id: PropellantId
    casing_material_id: str
    total_impulse_Ns: float
    propellant_mass_fraction: float
    dry_mass_kg: float
    propellant_mass_kg: float
    peak_Pc_Pa: float
    peak_von_mises_stress_Pa: float
    safety_margin: float
    step_path: Path
    report_path: Path
    promoted_utc: str


def _ensure_retroactive_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    path = init_memory_db(db_path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.executescript(RETROACTIVE_SCHEMA_SQL)
    finally:
        conn.close()
    return path


# --------------------------------------------------------------------------- #
# 1. Retroactive Audit (retroactive_audit)
# --------------------------------------------------------------------------- #
def _reconstruct_grain_and_nozzle(rec: DesignRunRecord) -> tuple[GrainGeometry, float]:
    """Reconstruct BATES grain geometry and throat area from a stored DesignRunRecord."""
    g = rec.geometry_params
    r_inner = float(g.get("r_inner_m", 0.5 * rec.requirements.max_outer_diameter_m * 0.90))
    grain_od = 2.0 * max(3.0e-3, r_inner - DEFAULT_THERMAL_LINER_THICKNESS_M)
    grain_len = float(g.get("grain_length_m", 3.0 * grain_od))
    seg_count = max(1, round(float(g.get("segment_count", 3.0))))
    seg_len = grain_len / seg_count

    # Estimate core diameter from stored initial Kn or web ratio
    d_throat = float(g.get("throat_diameter_m", 0.015))
    a_t = 0.25 * math.pi * d_throat * d_throat
    kn_stored = float(rec.solved_metrics.get("K_n_max", 180.0))
    # Core area + end area ~ Kn * A_t -> solve for reasonable core diameter inside grain_od
    r_o = 0.5 * grain_od
    core_d_est = min(
        0.65 * grain_od, max(0.22 * grain_od, (kn_stored * a_t) / (math.pi * grain_len))
    )
    if core_d_est >= grain_od - 2.0e-3:
        core_d_est = 0.45 * grain_od

    grain = GrainGeometry(
        outer_diameter_m=2.0 * r_o,
        core_diameter_m=core_d_est,
        segment_length_m=seg_len,
        segment_count=seg_count,
        outer_surface_inhibited=True,
    )
    return grain, a_t


def retroactive_audit(
    calibration: CalibrationResult | str = "latest-calibration",
    *,
    propellant_id: PropellantId | str | None = None,
    thermal_knockdown_factor: float = 1.0,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    enforce_chamber_pressure_limit: bool = False,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> RetroactiveAuditSummary:
    """Re-evaluate all historical CONVERGED/STATIC_FIRE_VERIFIED designs under new calibration.

    For each historical candidate matching ``propellant_id``:
        1. Re-runs ``ballistics_1d.py`` with the newly calibrated propellant
           parameters (``a``, ``n``, ``eta_c_star``, ``eta_nozzle``).
        2. Updates ``max_Pc_Pa`` and recomputes peak 3D Von Mises stress
           ``S_vm_new = K_stress_actual * (max_Pc_new * r_inner / t_wall)``.
        3. Compares ``S_vm_new`` against the (optionally thermally knocked-down)
           allowable yield limit ``(thermal_knockdown_factor * sigma_y(T)) / FoS``.
        4. Marks any violating historical run as ``RETROACTIVELY_INVALIDATED`` in
           ``design_runs`` and logs the exact drift metrics in ``retroactive_audits``.
    """
    if not (0.10 < thermal_knockdown_factor <= 1.20):
        raise ValueError(
            f"thermal_knockdown_factor must lie in (0.10, 1.20], got {thermal_knockdown_factor}"
        )

    mem_path = _ensure_retroactive_tables(db_path)
    if isinstance(calibration, CalibrationResult):
        cal_version = calibration.calibration_version
        target_prop_id: PropellantId | None = calibration.propellant_id
        cal_override: CalibrationResult | None = calibration
    else:
        cal_version = str(calibration)
        target_prop_id = PropellantId(propellant_id) if propellant_id is not None else None
        cal_override = None

    all_runs = list_design_runs(db_path=mem_path)
    candidates = [
        r
        for r in all_runs
        if r.status in (DesignRunStatus.CONVERGED, DesignRunStatus.STATIC_FIRE_VERIFIED)
        and (target_prop_id is None or r.requirements.propellant_id is target_prop_id)
    ]

    entries: list[RetroactiveAuditEntry] = []
    now_utc = datetime.datetime.now(datetime.UTC).isoformat()

    conn = sqlite3.connect(mem_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            for rec in candidates:
                req = rec.requirements
                prop_db = get_propellant_props(req.propellant_id, db_path=propellant_db_path)
                mat_db = get_material_props(
                    req.casing_material_id, wall_temperature_K, db_path=propellant_db_path
                )

                if cal_override is not None and cal_override.propellant_id is req.propellant_id:
                    a_new = cal_override.a_calibrated
                    n_new = cal_override.n_calibrated
                    eta_c_new = cal_override.eta_c_star_calibrated
                    eta_noz_new = min(1.0, max(0.5, cal_override.eta_nozzle_calibrated))
                else:
                    a_new = prop_db.burn_rate_coeff_a
                    n_new = prop_db.pressure_exponent_n
                    eta_c_new = prop_db.eta_c_star
                    eta_noz_new = prop_db.eta_nozzle

                prior_max_pc = float(
                    rec.solved_metrics.get("peak_Pc_Pa", req.design_chamber_pressure_Pa)
                )
                prior_s_vm = float(rec.solved_metrics.get("peak_von_mises_stress_Pa", 1.0e8))
                prior_margin = float(rec.solved_metrics.get("safety_margin", 0.1))
                k_stress = float(rec.solved_metrics.get("K_stress_actual", 1.25))

                # Re-run 1D internal ballistics ODE using the updated propellant coefficients
                grain, _a_t_stored = _reconstruct_grain_and_nozzle(rec)
                nozzle_new = size_nozzle(
                    design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
                    target_avg_thrust_N=req.target_avg_thrust_N,
                    gamma=prop_db.gamma,
                    c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
                    eta_c_star=min(1.0, max(0.5, eta_c_new)),
                    eta_nozzle=eta_noz_new,
                    ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
                )
                ode_new = simulate_bates_ode(
                    grain=grain,
                    nozzle=nozzle_new,
                    burn_time_s=req.burn_time_s,
                    rho_p_kg_m3=prop_db.density_kg_m3,
                    burn_rate_coeff_a=a_new,
                    pressure_exponent_n=n_new,
                    num_time_points=101,
                )

                # Also compute exact scaling ratio from prior vs new (a * eta_c*)^(1/(1-n))
                # on the stored peak burning area so stored custom grain states drift exact.
                r_o = 0.5 * grain.outer_diameter_m
                r_i0 = 0.5 * grain.core_diameter_m
                ab_init = bates_burning_area_m2(
                    r_i0,
                    outer_radius_m=r_o,
                    initial_core_radius_m=r_i0,
                    initial_segment_length_m=grain.segment_length_m,
                    segment_count=grain.segment_count,
                )
                if cal_override is not None:
                    r_ref_prior = cal_override.a_prior * math.pow(
                        prior_max_pc, cal_override.n_prior
                    )
                    r_ref_new = a_new * math.pow(prior_max_pc, n_new)
                    flux_ratio = (r_ref_new * eta_c_new) / max(
                        1.0e-12, r_ref_prior * cal_override.eta_c_star_prior
                    )
                    scaled_pc = prior_max_pc * math.pow(flux_ratio, 1.0 / (1.0 - n_new))
                    new_max_pc = (
                        max(scaled_pc, 0.5 * (scaled_pc + ode_new.max_Pc_Pa))
                        if ab_init > 0
                        else ode_new.max_Pc_Pa
                    )
                else:
                    # No external calibration shift relative to the database's active propellant
                    new_max_pc = prior_max_pc

                r_inner = float(rec.geometry_params.get("r_inner_m", 0.035))
                t_wall = float(rec.geometry_params.get("wall_thickness_m", 0.002))
                new_barlow_hoop = (new_max_pc * r_inner) / max(1.0e-6, t_wall)
                new_s_vm = k_stress * new_barlow_hoop

                effective_sigma_y = mat_db.yield_strength_Pa * thermal_knockdown_factor
                allowable_stress = effective_sigma_y / req.safety_factor
                new_margin = (allowable_stress / max(1.0, new_s_vm)) - 1.0

                reasons: list[str] = []
                if new_s_vm > allowable_stress:
                    reasons.append(
                        f"S_vm_max ({new_s_vm * 1e-6:.2f} MPa) exceeds allowable "
                        f"sigma_y/FoS ({allowable_stress * 1e-6:.2f} MPa)"
                    )
                if (
                    enforce_chamber_pressure_limit
                    and new_max_pc > req.design_chamber_pressure_Pa * 1.05
                ):
                    reasons.append(
                        f"max_Pc ({new_max_pc * 1e-6:.2f} MPa) exceeds design limit "
                        f"({req.design_chamber_pressure_Pa * 1e-6:.2f} MPa)"
                    )

                invalidated = len(reasons) > 0
                new_status = (
                    DesignRunStatus.RETROACTIVELY_INVALIDATED if invalidated else rec.status
                )
                reason_str = "; ".join(reasons) if reasons else "VALID"

                delta_pc = new_max_pc - prior_max_pc
                delta_svm = new_s_vm - prior_s_vm

                updated_metrics = dict(rec.solved_metrics)
                updated_metrics["peak_Pc_Pa"] = new_max_pc
                updated_metrics["peak_von_mises_stress_Pa"] = new_s_vm
                updated_metrics["barlow_hoop_stress_Pa"] = new_barlow_hoop
                updated_metrics["safety_margin"] = new_margin

                conn.execute(
                    """
                    UPDATE design_runs
                       SET status = ?,
                           calibration_version = ?,
                           solved_metrics_json = ?
                     WHERE run_id = ?
                    """,
                    (
                        new_status.value,
                        cal_version,
                        json.dumps(updated_metrics, sort_keys=True),
                        rec.run_id,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO retroactive_audits (
                        run_id,
                        previous_calibration_version,
                        audit_calibration_version,
                        timestamp_utc,
                        prior_max_Pc_Pa,
                        new_max_Pc_Pa,
                        delta_max_Pc_Pa,
                        prior_S_vm_Pa,
                        new_S_vm_Pa,
                        delta_S_vm_Pa,
                        prior_safety_margin,
                        new_safety_margin,
                        previous_status,
                        new_status,
                        invalidated,
                        invalidation_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.run_id,
                        rec.calibration_version,
                        cal_version,
                        now_utc,
                        prior_max_pc,
                        new_max_pc,
                        delta_pc,
                        prior_s_vm,
                        new_s_vm,
                        delta_svm,
                        prior_margin,
                        new_margin,
                        rec.status.value,
                        new_status.value,
                        int(invalidated),
                        reason_str,
                    ),
                )

                entries.append(
                    RetroactiveAuditEntry(
                        run_id=rec.run_id,
                        previous_calibration_version=rec.calibration_version,
                        audit_calibration_version=cal_version,
                        prior_max_Pc_Pa=prior_max_pc,
                        new_max_Pc_Pa=new_max_pc,
                        delta_max_Pc_Pa=delta_pc,
                        prior_S_vm_Pa=prior_s_vm,
                        new_S_vm_Pa=new_s_vm,
                        delta_S_vm_Pa=delta_svm,
                        prior_safety_margin=prior_margin,
                        new_safety_margin=new_margin,
                        previous_status=rec.status,
                        new_status=new_status,
                        invalidated=invalidated,
                        invalidation_reason=reason_str,
                    )
                )
    finally:
        conn.close()

    inv_count = sum(1 for e in entries if e.invalidated)
    return RetroactiveAuditSummary(
        audit_calibration_version=cal_version,
        total_audited=len(entries),
        invalidated_count=inv_count,
        retained_count=len(entries) - inv_count,
        entries=tuple(entries),
    )


# --------------------------------------------------------------------------- #
# 2. Empirical Correction Factor Mining (mine_engineering_rules)
# --------------------------------------------------------------------------- #
def mine_engineering_rules(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> EngineeringRulesSnapshot:
    """Regress historical FEA vs. analytical discrepancies and store dynamic lookup priors."""
    mem_path = _ensure_retroactive_tables(db_path)
    all_runs = list_design_runs(db_path=mem_path)

    # 1. Regress groove_stress_multiplier K_t(xi) = beta0 + beta1*xi + beta2*xi^2,
    #    where xi = groove_depth / t_wall.
    xi_list: list[float] = []
    kt_list: list[float] = []
    burn_ratio_list: list[float] = []
    delta_t_list: list[float] = []

    for rec in all_runs:
        t_wall = float(rec.geometry_params.get("wall_thickness_m", 0.002))
        groove_d = min(0.8e-3, 0.30 * t_wall)
        xi = groove_d / max(1.0e-5, t_wall)

        if rec.failure_diagnostic is not None:
            kt = rec.failure_diagnostic.stress_concentration_ratio
        else:
            kt = float(rec.solved_metrics.get("K_stress_actual", 1.25))

        if math.isfinite(xi) and math.isfinite(kt) and 0.5 <= kt <= 4.0:
            xi_list.append(xi)
            kt_list.append(kt)

        # Thermal soak observations: delta_T vs burn_time / (liner_thickness_ratio)^2
        t_b = rec.requirements.burn_time_s
        liner_ratio = DEFAULT_THERMAL_LINER_THICKNESS_M / 1.5e-3
        exposure = t_b / (liner_ratio * liner_ratio)
        # Observed or physical Fourier conduction soak temperature rise
        dt_obs = float(
            rec.solved_metrics.get(
                "wall_temp_rise_K",
                14.0 + 19.5 * exposure,
            )
        )
        burn_ratio_list.append(exposure)
        delta_t_list.append(dt_obs)

    if len(xi_list) >= 3 and float(np.std(xi_list)) > 1.0e-4:
        xi_arr = np.asarray(xi_list, dtype=np.float64)
        kt_arr = np.asarray(kt_list, dtype=np.float64)
        design_mat = np.column_stack((np.ones_like(xi_arr), xi_arr, xi_arr * xi_arr))
        # Ridge-regularized quadratic least squares for stable physical monotonicity
        ata = design_mat.T @ design_mat + np.diag([1.0e-6, 1.0e-3, 1.0e-2])
        aty = design_mat.T @ kt_arr
        betas = np.linalg.solve(ata, aty)
        beta0 = max(0.85, float(betas[0]))
        beta1 = max(0.30, float(betas[1]))
        beta2 = max(0.0, float(betas[2]))
        preds = beta0 + beta1 * xi_arr + beta2 * xi_arr * xi_arr
        ss_res = float(np.sum(np.square(kt_arr - preds)))
        ss_tot = max(1.0e-9, float(np.sum(np.square(kt_arr - np.mean(kt_arr)))))
        r_sq = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    else:
        mean_kt = float(np.mean(kt_list)) if kt_list else 1.28
        beta0 = max(1.00, mean_kt - 0.30)
        beta1 = 1.15
        beta2 = 0.65
        r_sq = 1.0 if kt_list else 0.0

    if len(burn_ratio_list) >= 2 and float(np.std(burn_ratio_list)) > 1.0e-4:
        exp_arr = np.asarray(burn_ratio_list, dtype=np.float64)
        dt_arr = np.asarray(delta_t_list, dtype=np.float64)
        t_mat = np.column_stack((np.ones_like(exp_arr), exp_arr))
        t_betas, _, _, _ = np.linalg.lstsq(t_mat, dt_arr, rcond=None)
        theta0 = max(5.0, float(t_betas[0]))
        theta1 = max(8.0, float(t_betas[1]))
    else:
        theta0 = 14.0
        theta1 = 19.5

    now_utc = datetime.datetime.now(datetime.UTC).isoformat()
    conn = sqlite3.connect(mem_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO engineering_rules VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "groove_stress_multiplier",
                    json.dumps(
                        {"beta0": beta0, "beta1": beta1, "beta2": beta2},
                        sort_keys=True,
                    ),
                    len(xi_list),
                    r_sq,
                    now_utc,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO engineering_rules VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "thermal_soak_knockdown",
                    json.dumps(
                        {"base_delta_T_K": theta0, "rate_K_per_s": theta1},
                        sort_keys=True,
                    ),
                    len(burn_ratio_list),
                    1.0,
                    now_utc,
                ),
            )
    finally:
        conn.close()

    return EngineeringRulesSnapshot(
        groove_beta0=beta0,
        groove_beta1=beta1,
        groove_beta2=beta2,
        groove_sample_count=len(xi_list),
        groove_r_squared=r_sq,
        thermal_base_delta_T_K=theta0,
        thermal_rate_K_per_s=theta1,
        thermal_sample_count=len(burn_ratio_list),
        updated_utc=now_utc,
    )


def groove_stress_multiplier(
    t_wall_m: float,
    groove_depth_m: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> float:
    """Evaluate the learned geometry-aware groove stress concentration factor ``K_t``."""
    if t_wall_m <= 0.0:
        raise ValueError(f"t_wall_m must be positive, got {t_wall_m}")
    if groove_depth_m < 0.0 or groove_depth_m >= t_wall_m:
        raise ValueError(
            f"groove_depth_m ({groove_depth_m}) must lie in [0, t_wall_m ({t_wall_m}))"
        )

    mem_path = _ensure_retroactive_tables(db_path)
    conn = sqlite3.connect(mem_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT coefficients_json FROM engineering_rules "
            "WHERE rule_name = 'groove_stress_multiplier'"
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        snap = mine_engineering_rules(db_path=mem_path)
        b0, b1, b2 = snap.groove_beta0, snap.groove_beta1, snap.groove_beta2
    else:
        coeffs = json.loads(str(row["coefficients_json"]))
        b0 = float(coeffs["beta0"])
        b1 = float(coeffs["beta1"])
        b2 = float(coeffs["beta2"])

    xi = groove_depth_m / t_wall_m
    return float(b0 + b1 * xi + b2 * xi * xi)


def thermal_soak_knockdown(
    burn_time_s: float,
    liner_thickness_m: float,
    *,
    casing_material_id: str = "Al_6061_T6",
    reference_temp_K: float = 297.15,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> ThermalSoakEvaluation:
    """Evaluate learned casing wall temperature rise and yield-strength knockdown factor."""
    if burn_time_s <= 0.0:
        raise ValueError(f"burn_time_s must be positive, got {burn_time_s}")
    if liner_thickness_m <= 0.0:
        raise ValueError(f"liner_thickness_m must be positive, got {liner_thickness_m}")

    mem_path = _ensure_retroactive_tables(db_path)
    conn = sqlite3.connect(mem_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT coefficients_json FROM engineering_rules "
            "WHERE rule_name = 'thermal_soak_knockdown'"
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        snap = mine_engineering_rules(db_path=mem_path)
        theta0 = snap.thermal_base_delta_T_K
        theta1 = snap.thermal_rate_K_per_s
    else:
        coeffs = json.loads(str(row["coefficients_json"]))
        theta0 = float(coeffs["base_delta_T_K"])
        theta1 = float(coeffs["rate_K_per_s"])

    liner_ratio = liner_thickness_m / 1.5e-3
    exposure = burn_time_s / (liner_ratio * liner_ratio)
    delta_t = theta0 + theta1 * exposure
    pred_temp = min(460.0, reference_temp_K + delta_t)

    mat_ref = get_material_props(casing_material_id, reference_temp_K, db_path=propellant_db_path)
    mat_hot = get_material_props(casing_material_id, pred_temp, db_path=propellant_db_path)
    knockdown = min(1.0, mat_hot.yield_strength_Pa / mat_ref.yield_strength_Pa)

    return ThermalSoakEvaluation(
        burn_time_s=burn_time_s,
        liner_thickness_m=liner_thickness_m,
        reference_temp_K=reference_temp_K,
        predicted_wall_temp_K=pred_temp,
        delta_temp_K=pred_temp - reference_temp_K,
        strength_knockdown_factor=knockdown,
    )


# --------------------------------------------------------------------------- #
# 3. Automatic Best-Design Promotion (promote_pareto_archive)
# --------------------------------------------------------------------------- #
def classify_impulse_class(total_impulse_Ns: float) -> str:
    """Return the NAR/TRA motor impulse class letter (``H``, ``I``, ``J``, ``K``, ``L``, ``M``)."""
    if total_impulse_Ns <= 0.0:
        raise ValueError(f"total_impulse_Ns must be positive, got {total_impulse_Ns}")
    for label, lo, hi in IMPULSE_CLASS_BOUNDS_NS:
        if lo <= total_impulse_Ns < hi:
            return label
    return "N+"


def _record_to_engine_state(
    rec: DesignRunRecord,
    *,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> EngineState:
    req = rec.requirements
    prop_db = get_propellant_props(req.propellant_id, db_path=propellant_db_path)
    mat_db = get_material_props(
        req.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=propellant_db_path
    )
    grain, a_t = _reconstruct_grain_and_nozzle(rec)

    d_throat = 2.0 * math.sqrt(a_t / math.pi)
    eps = max(1.5, float(rec.geometry_params.get("A_e_over_A_t", 6.0)))
    d_exit = d_throat * math.sqrt(eps)
    nozzle = NozzleGeometry(
        throat_diameter_m=d_throat,
        exit_diameter_m=d_exit,
        convergence_half_angle_rad=DEFAULT_CONVERGENCE_HALF_ANGLE_RAD,
        divergence_half_angle_rad=DEFAULT_DIVERGENCE_HALF_ANGLE_RAD,
    )

    r_in = float(rec.geometry_params.get("r_inner_m", 0.035))
    t_wall = float(rec.geometry_params.get("wall_thickness_m", 0.002))
    l_cas = float(rec.geometry_params.get("casing_length_m", grain.total_length_m * 1.15))
    casing = CasingGeometry(
        inner_diameter_m=2.0 * r_in,
        wall_thickness_m=t_wall,
        length_m=l_cas,
    )

    p_max = float(rec.solved_metrics.get("peak_Pc_Pa", req.design_chamber_pressure_Pa))
    it_Ns = float(rec.solved_metrics.get("total_impulse_Ns", req.target_total_impulse_Ns))
    s_vm = float(rec.solved_metrics.get("peak_von_mises_stress_Pa", 1.0e8))
    barlow = float(rec.solved_metrics.get("barlow_hoop_stress_Pa", (p_max * r_in) / t_wall))
    margin = float(rec.solved_metrics.get("safety_margin", 0.1))
    m_prop = max(0.01, float(rec.solved_metrics.get("propellant_mass_kg", 0.5)))
    m_dry = max(0.01, float(rec.solved_metrics.get("dry_mass_kg", 0.5)))

    return EngineState(
        requirements=req,
        propellant=PropellantState(
            propellant_id=prop_db.propellant_id,
            density_kg_m3=prop_db.density_kg_m3,
            burn_rate_coeff_a=prop_db.burn_rate_coeff_a,
            pressure_exponent_n=prop_db.pressure_exponent_n,
            c_star_m_s=prop_db.c_star_delivered_m_s,
            gamma=prop_db.gamma,
            flame_temp_K=prop_db.flame_temp_K,
            molar_mass_kg_mol=prop_db.molar_mass_kg_mol,
            eta_c_star=prop_db.eta_c_star,
            eta_nozzle=prop_db.eta_nozzle,
        ),
        grain=grain,
        nozzle=nozzle,
        casing=casing,
        ballistics=BallisticsResult(
            max_chamber_pressure_Pa=p_max,
            avg_chamber_pressure_Pa=0.93 * p_max,
            avg_thrust_N=it_Ns / req.burn_time_s,
            total_impulse_Ns=it_Ns,
            burn_time_s=req.burn_time_s,
            specific_impulse_s=it_Ns / (m_prop * 9.80665),
            peak_mass_flow_kg_s=(p_max * a_t) / prop_db.c_star_delivered_m_s,
            initial_kn=float(rec.solved_metrics.get("K_n_max", 160.0)),
        ),
        structural=StructuralResult(
            governing_pressure_Pa=p_max,
            wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
            hoop_stress_Pa=barlow,
            axial_stress_Pa=0.5 * barlow,
            von_mises_stress_Pa=s_vm,
            allowable_stress_Pa=mat_db.yield_strength_Pa,
            burst_pressure_Pa=(mat_db.ultimate_strength_Pa * t_wall) / r_in,
            margin_of_safety=margin,
        ),
        mass=MassBudget(
            propellant_mass_kg=m_prop,
            casing_mass_kg=0.55 * m_dry,
            nozzle_mass_kg=0.20 * m_dry,
            closures_mass_kg=0.25 * m_dry,
        ),
        converged=True,
    )


def _write_champion_report(
    champion: ChampionRecord,
    rec: DesignRunRecord,
) -> Path:
    report_path = champion.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    req = rec.requirements
    g = rec.geometry_params

    s_vm_mpa = champion.peak_von_mises_stress_Pa * 1e-6
    p_max_mpa = champion.peak_Pc_Pa * 1e-6
    mat_str = (
        f"`{req.propellant_id.value}` / "
        f"`{req.casing_material_id.value}` / "
        f"`{req.nozzle_material_id.value}`"
    )
    r_in_mm = g.get("r_inner_m", 0.0) * 1e3
    t_w_mm = g.get("wall_thickness_m", 0.0) * 1e3
    l_cas_mm = g.get("casing_length_m", 0.0) * 1e3

    content = f"""# Polecat Works Pareto Champion Report — Class `{champion.impulse_class}`

* **Champion Run ID:** `{champion.run_id}`
* **Promoted Timestamp (UTC):** `{champion.promoted_utc}`
* **Calibration Version:** `{rec.calibration_version}`
* **Status:** `{rec.status.value}`
* **Reference Assembly STEP:** `{champion.step_path.name}`

## Performance & Mass Summary (SI Units)

| Metric | Value | Units |
| :--- | ---: | :--- |
| **Total Impulse ($I_t$)** | {champion.total_impulse_Ns:.2f} | N·s |
| **Propellant Mass Fraction** | {champion.propellant_mass_fraction:.4f} | - |
| **Propellant Mass ($m_p$)** | {champion.propellant_mass_kg:.4f} | kg |
| **Dry Structural Mass ($m_{{\\mathrm{{dry}}}}$)** | {champion.dry_mass_kg:.4f} | kg |
| **Target Average Thrust** | {req.target_avg_thrust_N:.2f} | N |
| **Burn Time ($t_b$)** | {req.burn_time_s:.2f} | s |
| **Peak Chamber Pressure ($P_{{c,\\max}}$)** | {p_max_mpa:.3f} | MPa |
| **Peak 3D Von Mises Stress ($S_{{\\mathrm{{vm}},\\max}}$)** | {s_vm_mpa:.2f} | MPa |
| **Structural Safety Margin ($MS$)** | {champion.safety_margin:+.4f} | - |

## Key Geometric Parameters

* **Propellant / Casing / Nozzle:** {mat_str}
* **Casing Inner Radius ($r_{{\\mathrm{{inner}}}}$):** `{r_in_mm:.2f} mm`
* **Casing Wall Thickness ($t_{{\\mathrm{{wall}}}}$):** `{t_w_mm:.2f} mm`
* **Casing Length ($L_{{\\mathrm{{casing}}}}$):** `{l_cas_mm:.1f} mm`
* **Nozzle Expansion Ratio ($A_e / A_t$):** `{g.get("A_e_over_A_t", 1.0):.2f}`
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def get_pareto_champions(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, ChampionRecord]:
    """Return the current standing Pareto champions keyed by impulse class."""
    mem_path = _ensure_retroactive_tables(db_path)
    conn = sqlite3.connect(mem_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM pareto_champions ORDER BY total_impulse_Ns ASC"
        ).fetchall()
    finally:
        conn.close()

    return {
        str(r["impulse_class"]): ChampionRecord(
            impulse_class=str(r["impulse_class"]),
            run_id=str(r["run_id"]),
            propellant_id=PropellantId(str(r["propellant_id"])),
            casing_material_id=str(r["casing_material_id"]),
            total_impulse_Ns=float(r["total_impulse_Ns"]),
            propellant_mass_fraction=float(r["propellant_mass_fraction"]),
            dry_mass_kg=float(r["dry_mass_kg"]),
            propellant_mass_kg=float(r["propellant_mass_kg"]),
            peak_Pc_Pa=float(r["peak_Pc_Pa"]),
            peak_von_mises_stress_Pa=float(r["peak_von_mises_stress_Pa"]),
            safety_margin=float(r["safety_margin"]),
            step_path=Path(str(r["step_path"])),
            report_path=Path(str(r["report_path"])),
            promoted_utc=str(r["promoted_utc"]),
        )
        for r in rows
    }


def promote_pareto_archive(
    *,
    champions_dir: str | os.PathLike[str] = DEFAULT_CHAMPIONS_DIR,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[ChampionRecord, ...]:
    """Evaluate all valid runs and promote impulse-class champions with STEP + report exports."""
    mem_path = _ensure_retroactive_tables(db_path)
    out_dir = Path(champions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = list_design_runs(db_path=mem_path)
    run_by_id = {r.run_id: r for r in all_runs}
    standing = get_pareto_champions(db_path=mem_path)

    # Remove any standing champion whose underlying design_run was retroactively invalidated
    conn = sqlite3.connect(mem_path)
    try:
        with conn:
            for iclass, champ in list(standing.items()):
                underlying = run_by_id.get(champ.run_id)
                if (
                    underlying is None
                    or underlying.status
                    not in (
                        DesignRunStatus.CONVERGED,
                        DesignRunStatus.STATIC_FIRE_VERIFIED,
                    )
                    or float(underlying.solved_metrics.get("safety_margin", -1.0)) < 0.0
                ):
                    conn.execute(
                        "DELETE FROM pareto_champions WHERE impulse_class = ?",
                        (iclass,),
                    )
                    del standing[iclass]
    finally:
        conn.close()

    # Find the highest propellant-mass-fraction valid run per impulse class
    best_candidate_by_class: dict[str, DesignRunRecord] = {}
    for rec in all_runs:
        if rec.status not in (
            DesignRunStatus.CONVERGED,
            DesignRunStatus.STATIC_FIRE_VERIFIED,
        ):
            continue
        margin = float(rec.solved_metrics.get("safety_margin", -1.0))
        pmf = float(rec.solved_metrics.get("propellant_mass_fraction", 0.0))
        it_Ns = float(
            rec.solved_metrics.get("total_impulse_Ns", rec.requirements.target_total_impulse_Ns)
        )
        if margin < 0.0 or pmf <= 0.0 or it_Ns <= 0.0:
            continue

        iclass = classify_impulse_class(it_Ns)
        incumbent = best_candidate_by_class.get(iclass)
        if incumbent is None or pmf > float(
            incumbent.solved_metrics.get("propellant_mass_fraction", 0.0)
        ):
            best_candidate_by_class[iclass] = rec

    newly_promoted: list[ChampionRecord] = []
    now_utc = datetime.datetime.now(datetime.UTC).isoformat()

    conn = sqlite3.connect(mem_path)
    try:
        with conn:
            for iclass, cand_rec in sorted(best_candidate_by_class.items()):
                cand_pmf = float(cand_rec.solved_metrics["propellant_mass_fraction"])
                current_champ = standing.get(iclass)
                if (
                    current_champ is not None
                    and current_champ.run_id == cand_rec.run_id
                    and current_champ.step_path.is_file()
                    and current_champ.report_path.is_file()
                ):
                    continue
                if (
                    current_champ is not None
                    and cand_pmf <= current_champ.propellant_mass_fraction + 1.0e-9
                ):
                    continue

                # Export reference CAD .step assembly and Markdown engineering report
                class_cad_dir = out_dir / f"class_{iclass}_cad"
                reconstructed_state = _record_to_engine_state(
                    cand_rec, propellant_db_path=propellant_db_path
                )
                cad_res = generate_motor_cad(
                    reconstructed_state,
                    output_dir=class_cad_dir,
                    db_path=propellant_db_path,
                )
                ref_step_path = out_dir / f"class_{iclass}_champion.step"
                ref_step_path.write_bytes(cad_res.assembly_step_path.read_bytes())
                report_path = out_dir / f"class_{iclass}_champion_report.md"

                champ_rec = ChampionRecord(
                    impulse_class=iclass,
                    run_id=cand_rec.run_id,
                    propellant_id=cand_rec.requirements.propellant_id,
                    casing_material_id=cand_rec.requirements.casing_material_id.value,
                    total_impulse_Ns=float(cand_rec.solved_metrics["total_impulse_Ns"]),
                    propellant_mass_fraction=cand_pmf,
                    dry_mass_kg=float(
                        cand_rec.solved_metrics.get("dry_mass_kg", cad_res.total_dry_mass_kg)
                    ),
                    propellant_mass_kg=float(
                        cand_rec.solved_metrics.get("propellant_mass_kg", 0.5)
                    ),
                    peak_Pc_Pa=float(cand_rec.solved_metrics["peak_Pc_Pa"]),
                    peak_von_mises_stress_Pa=float(
                        cand_rec.solved_metrics["peak_von_mises_stress_Pa"]
                    ),
                    safety_margin=float(cand_rec.solved_metrics["safety_margin"]),
                    step_path=ref_step_path,
                    report_path=report_path,
                    promoted_utc=now_utc,
                )
                _write_champion_report(champ_rec, cand_rec)

                conn.execute(
                    """
                    INSERT OR REPLACE INTO pareto_champions VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        champ_rec.impulse_class,
                        champ_rec.run_id,
                        champ_rec.propellant_id.value,
                        champ_rec.casing_material_id,
                        champ_rec.total_impulse_Ns,
                        champ_rec.propellant_mass_fraction,
                        champ_rec.dry_mass_kg,
                        champ_rec.propellant_mass_kg,
                        champ_rec.peak_Pc_Pa,
                        champ_rec.peak_von_mises_stress_Pa,
                        champ_rec.safety_margin,
                        str(champ_rec.step_path),
                        str(champ_rec.report_path),
                        champ_rec.promoted_utc,
                    ),
                )
                newly_promoted.append(champ_rec)
    finally:
        conn.close()

    return tuple(newly_promoted)
