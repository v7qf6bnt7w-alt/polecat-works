"""Polecat Works self-learning design lineage store and warm-start retrieval engine.

Backed by SQLite3 (default: ``<repo>/data/polecat_memory.db``), this module
records every candidate design run—both converged winners and rejected failures—
together with normalized feature vectors and physics failure diagnostics:

1. **Normalized Lineage Schema (`design_runs` & `failure_diagnostics`):**
   Tracks parent-to-child iterative lineage (``parent_run_id``), calibration
   version tags, serialized requirements, geometry parameters, solved metrics
   (dry mass, propellant mass, total impulse, propellant mass fraction, peak
   ``P_c``, peak Von Mises stress, safety margin, and empirical stress factor
   ``K_stress_actual``), FEA iteration counts, wall-clock duration, and status
   (``CONVERGED``, ``FEA_STRESS_FAIL``, ``EROSIVE_BURN_FAIL``,
   ``ENVELOPE_EXCEEDED``, ``STATIC_FIRE_VERIFIED``).
2. **Feature Vector Extraction (:func:`featurize_design`):**
   Converts any ``(DesignRequirements, EngineState)`` pair into an 18-element
   normalized numerical NumPy vector of dimensionless Buckingham-Pi ratios
   (``L/D``, ``K_n_max``, ``A_e/A_t``, ``t_wall/r_inner``, ``P_max/sigma_y(T)``)
   plus continuous material/propellant physics embeddings. Missing solved fields
   on partially evaluated states are deterministically imputed from 1D
   analytical scaling laws so feature vectors never contain ``NaN`` or ``inf``.
3. **Warm-Start Nearest-Neighbor Retrieval (:func:`query_nearest_designs`):**
   Performs Euclidean or cosine similarity search in normalized requirement
   space to retrieve the top-``k`` historical converged/verified designs and
   their empirical correction factors (e.g., actual 3D FEA peak stress vs.
   analytical Barlow hoop stress ratio ``K_stress_actual``).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt

from polecat_rt._paths import find_repo_root
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    MaterialId,
    PropellantId,
)
from polecat_rt.database import (
    get_material_props,
    get_propellant_props,
)
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    solve_expansion_ratio,
)

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.dfm_validator import DFMValidationReport
    from polecat_rt.external_solvers.structural_check import FEAOptimizationResult, FEASolverResult
    from polecat_rt.external_solvers.su2_nozzle import NozzleCFDResult
    from polecat_rt.external_solvers.thermal_coupling import ThermalCouplingResult

__all__ = [
    "DEFAULT_MEMORY_DB_PATH",
    "FEATURE_NAMES",
    "MEMORY_DB_ENV_VAR",
    "MEMORY_SCHEMA_SQL",
    "REQUIREMENT_FEATURE_INDICES",
    "DesignRunRecord",
    "DesignRunStatus",
    "FailureDiagnostic",
    "SimilarityMetric",
    "WarmStartMatch",
    "WarmStartPriors",
    "compute_warm_start_priors",
    "featurize_design",
    "featurize_requirements",
    "get_design_lineage",
    "get_design_run",
    "get_failure_diagnostic",
    "init_memory_db",
    "list_design_runs",
    "query_nearest_designs",
    "record_design_run",
    "resolve_memory_db_path",
    "update_run_cfd_metrics",
]

# --------------------------------------------------------------------------- #
# Constants & Feature Schema
# --------------------------------------------------------------------------- #
MEMORY_DB_ENV_VAR: Final[str] = "POLECAT_MEMORY_DB"
DEFAULT_MEMORY_DB_PATH: Final[Path] = find_repo_root(__file__) / "data" / "polecat_memory.db"

FloatArray = npt.NDArray[np.float64]
type SimilarityMetric = Literal["euclidean", "cosine"]

FEATURE_NAMES: Final[tuple[str, ...]] = (
    # Requirement-space features (indices 0..4)
    "log10_thrust_norm",
    "burn_time_norm",
    "max_outer_diameter_norm",
    "design_chamber_pressure_norm",
    "safety_factor_norm",
    # Dimensionless solved geometric & ballistic ratios (indices 5..10)
    "L_over_D",
    "K_n_max",
    "A_e_over_A_t",
    "t_wall_over_r_inner",
    "P_max_over_sigma_y",
    "propellant_mass_fraction",
    # Material & propellant physics embeddings (indices 11..17)
    "casing_specific_strength_norm",
    "casing_stiffness_norm",
    "propellant_c_star_norm",
    "propellant_exponent_n",
    "is_propellant_KNDX",
    "casing_material_code",
    "nozzle_conductivity_norm",
)

#: Indices of FEATURE_NAMES that depend solely on DesignRequirements and DB
#: material/propellant lookups (available prior to running any solver).
REQUIREMENT_FEATURE_INDICES: Final[tuple[int, ...]] = (
    0,
    1,
    2,
    3,
    4,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
)

_CASING_MATERIAL_EMBEDDING: Final[dict[MaterialId, float]] = {
    MaterialId.AL_6061_T6: 0.25,
    MaterialId.SS_304L: 0.60,
    MaterialId.INCONEL_625: 1.00,
    MaterialId.ISOMOLDED_GRAPHITE: 0.00,
}


class DesignRunStatus(StrEnum):
    """Lifecycle/termination status of a recorded Polecat Works design run."""

    CONVERGED = "CONVERGED"
    FEA_STRESS_FAIL = "FEA_STRESS_FAIL"
    THERMAL_SOAK_FAIL = "THERMAL_SOAK_FAIL"
    DFM_FAIL = "DFM_FAIL"
    EROSIVE_BURN_FAIL = "EROSIVE_BURN_FAIL"
    ENVELOPE_EXCEEDED = "ENVELOPE_EXCEEDED"
    STATIC_FIRE_VERIFIED = "STATIC_FIRE_VERIFIED"
    RETROACTIVELY_INVALIDATED = "RETROACTIVELY_INVALIDATED"


FAILURE_STATUSES: Final[frozenset[DesignRunStatus]] = frozenset(
    {
        DesignRunStatus.FEA_STRESS_FAIL,
        DesignRunStatus.THERMAL_SOAK_FAIL,
        DesignRunStatus.DFM_FAIL,
        DesignRunStatus.EROSIVE_BURN_FAIL,
        DesignRunStatus.ENVELOPE_EXCEEDED,
    }
)
SUCCESS_STATUSES: Final[frozenset[DesignRunStatus]] = frozenset(
    {
        DesignRunStatus.CONVERGED,
        DesignRunStatus.STATIC_FIRE_VERIFIED,
    }
)


# --------------------------------------------------------------------------- #
# SQLite3 Normalized Schema
# --------------------------------------------------------------------------- #
MEMORY_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS design_runs (
    run_id                   TEXT PRIMARY KEY,
    timestamp                TEXT NOT NULL,
    parent_run_id            TEXT REFERENCES design_runs (run_id) ON DELETE SET NULL,
    calibration_version      TEXT NOT NULL,
    requirements_json        TEXT NOT NULL,
    geometry_params_json     TEXT NOT NULL,
    solved_metrics_json      TEXT NOT NULL,
    feature_vector_json      TEXT NOT NULL,
    requirement_vector_json  TEXT NOT NULL,
    fea_iterations           INTEGER NOT NULL CHECK (fea_iterations >= 0),
    wall_clock_s             REAL NOT NULL CHECK (wall_clock_s >= 0.0),
    thermal_soak_margin      REAL NOT NULL DEFAULT 0.0,
    dfm_passed               INTEGER NOT NULL DEFAULT 1 CHECK (dfm_passed IN (0, 1)),
    dfm_profile              TEXT NOT NULL DEFAULT 'CNC_LATHE_MILL',
    status                   TEXT NOT NULL CHECK (
                                 status IN (
                                     'CONVERGED',
                                     'FEA_STRESS_FAIL',
                                     'THERMAL_SOAK_FAIL',
                                     'DFM_FAIL',
                                     'EROSIVE_BURN_FAIL',
                                     'ENVELOPE_EXCEEDED',
                                     'STATIC_FIRE_VERIFIED',
                                     'RETROACTIVELY_INVALIDATED'
                                 )
                             )
) STRICT;

CREATE INDEX IF NOT EXISTS idx_design_runs_parent
    ON design_runs (parent_run_id);

CREATE INDEX IF NOT EXISTS idx_design_runs_status
    ON design_runs (status);

CREATE TABLE IF NOT EXISTS failure_diagnostics (
    diagnostic_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                      TEXT NOT NULL UNIQUE
                                REFERENCES design_runs (run_id) ON DELETE CASCADE,
    failure_mode                TEXT NOT NULL CHECK (
                                    failure_mode IN (
                                        'FEA_STRESS_FAIL',
                                        'THERMAL_SOAK_FAIL',
                                        'DFM_FAIL',
                                        'EROSIVE_BURN_FAIL',
                                        'ENVELOPE_EXCEEDED'
                                    )
                                ),
    failure_node_coords_json    TEXT NOT NULL,
    stress_concentration_ratio  REAL NOT NULL CHECK (stress_concentration_ratio > 0.0),
    peak_Kn_ratio               REAL NOT NULL CHECK (peak_Kn_ratio > 0.0),
    allowable_limit_SI          REAL NOT NULL,
    observed_value_SI           REAL NOT NULL,
    notes                       TEXT NOT NULL
) STRICT;
"""


# --------------------------------------------------------------------------- #
# Public Data Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FailureDiagnostic:
    """Physics failure diagnostic attached to a rejected design candidate (SI units)."""

    run_id: str
    failure_mode: DesignRunStatus
    failure_node_coords: tuple[float, float, float]
    stress_concentration_ratio: float
    peak_Kn_ratio: float
    allowable_limit_SI: float = 0.0
    observed_value_SI: float = 0.0
    notes: str = ""


@dataclass(frozen=True, slots=True)
class DesignRunRecord:
    """Immutable record of a design iteration stored in ``design_runs``."""

    run_id: str
    timestamp: str
    parent_run_id: str | None
    calibration_version: str
    requirements: DesignRequirements
    geometry_params: dict[str, float]
    solved_metrics: dict[str, float]
    feature_vector: FloatArray
    requirement_vector: FloatArray
    fea_iterations: int
    wall_clock_s: float
    status: DesignRunStatus
    thermal_soak_margin: float = 0.0
    dfm_passed: bool = True
    dfm_profile: str = "CNC_LATHE_MILL"
    failure_diagnostic: FailureDiagnostic | None = None

    @property
    def K_stress_actual(self) -> float:
        """Ratio of actual 3D FEA Von Mises stress to nominal analytical Barlow hoop stress."""
        return float(self.solved_metrics.get("K_stress_actual", 1.0))


@dataclass(frozen=True, slots=True)
class WarmStartMatch:
    """Single historical converged design retrieved by :func:`query_nearest_designs`."""

    record: DesignRunRecord
    distance: float
    similarity: float
    K_stress_actual: float
    wall_thickness_scale_vs_barlow: float
    t_wall_over_r_inner: float
    L_over_D: float
    A_e_over_A_t: float


@dataclass(frozen=True, slots=True)
class WarmStartPriors:
    """Aggregated empirical correction priors from top-``k`` nearest historical designs."""

    match_count: int
    weighted_K_stress_actual: float
    weighted_wall_thickness_scale: float
    weighted_t_wall_over_r_inner: float
    weighted_L_over_D: float
    nearest_run_id: str


# --------------------------------------------------------------------------- #
# Database Connection & Initialization
# --------------------------------------------------------------------------- #
def resolve_memory_db_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the Polecat memory database path: argument > ``$POLECAT_MEMORY_DB`` > default."""
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    env = os.environ.get(MEMORY_DB_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_MEMORY_DB_PATH


def init_memory_db(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Ensure the Polecat Works SQLite database and lineage tables exist."""
    path = resolve_memory_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.executescript(MEMORY_SCHEMA_SQL)
            existing_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(design_runs)").fetchall()
            }
            if "thermal_soak_margin" not in existing_cols:
                conn.execute(
                    "ALTER TABLE design_runs ADD COLUMN thermal_soak_margin "
                    "REAL NOT NULL DEFAULT 0.0"
                )
            if "dfm_passed" not in existing_cols:
                conn.execute(
                    "ALTER TABLE design_runs ADD COLUMN dfm_passed "
                    "INTEGER NOT NULL DEFAULT 1 CHECK (dfm_passed IN (0, 1))"
                )
            if "dfm_profile" not in existing_cols:
                conn.execute(
                    "ALTER TABLE design_runs ADD COLUMN dfm_profile "
                    "TEXT NOT NULL DEFAULT 'CNC_LATHE_MILL'"
                )
    finally:
        conn.close()
    return path


def _connect_memory(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    path = init_memory_db(db_path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# --------------------------------------------------------------------------- #
# 2. Feature Vector Extraction (featurize_design & featurize_requirements)
# --------------------------------------------------------------------------- #
def featurize_design(
    requirements: DesignRequirements,
    state: EngineState | None = None,
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> FloatArray:
    """Convert a ``(DesignRequirements, EngineState)`` pair into an 18-D normalized feature vector.

    All 18 entries are dimensionless or reference-scaled to ``O(1)``:
        * ``0..4``: normalized requirements (log10 thrust, burn time, envelope OD,
          chamber pressure, safety factor).
        * ``5..10``: dimensionless solved ratios (``L/D``, ``K_n_max``,
          ``A_e/A_t``, ``t_wall/r_inner``, ``P_max/sigma_y(T)``, and propellant
          mass fraction). When ``state`` has missing sub-models (e.g., an early
          envelope rejection), analytical 1D similarity estimates are imputed so
          no ``NaN`` or ``inf`` values ever enter downstream ML pipelines.
        * ``11..17``: material and propellant physics embeddings (specific
          strength, Young's modulus, delivered ``c*``, pressure exponent ``n``,
          propellant indicator, casing material code, nozzle thermal conductivity).
    """
    cas_mat = get_material_props(
        requirements.casing_material_id, wall_temperature_K, db_path=propellant_db_path
    )
    noz_mat = get_material_props(
        requirements.nozzle_material_id, wall_temperature_K, db_path=propellant_db_path
    )
    prop = get_propellant_props(requirements.propellant_id, db_path=propellant_db_path)

    sigma_y = cas_mat.yield_strength_Pa
    e_mod = cas_mat.youngs_modulus_Pa
    rho_cas = cas_mat.density_kg_m3
    k_noz = noz_mat.thermal_conductivity_W_mK
    c_star_deliv = prop.c_star_delivered_m_s

    # 1. Normalized requirement features (0..4)
    log10_thrust_norm = (math.log10(max(1.0, requirements.target_avg_thrust_N)) - 2.0) / 2.0
    burn_time_norm = requirements.burn_time_s / 10.0
    max_od_norm = requirements.max_outer_diameter_m / 0.10
    pc_norm = requirements.design_chamber_pressure_Pa / 1.0e7
    fos_norm = requirements.safety_factor / 2.0

    # 2. Dimensionless geometric, ballistic & structural ratios (5..10) with analytical imputation
    p_max = (
        state.ballistics.max_chamber_pressure_Pa
        if (state is not None and state.ballistics is not None)
        else requirements.design_chamber_pressure_Pa
    )

    if state is not None and state.casing is not None:
        r_inner = 0.5 * state.casing.inner_diameter_m
        t_wall = state.casing.wall_thickness_m
        l_over_d = state.casing.length_m / state.casing.outer_diameter_m
    else:
        t_over_r_est = (p_max * requirements.safety_factor) / sigma_y
        r_inner = (0.5 * requirements.max_outer_diameter_m) / (1.0 + t_over_r_est)
        t_wall = r_inner * t_over_r_est
        l_over_d = 4.0

    t_wall_over_r_inner = t_wall / max(1.0e-6, r_inner)
    p_max_over_sigma_y = p_max / sigma_y

    if state is not None and state.nozzle is not None:
        a_e_over_a_t = state.nozzle.expansion_ratio
    else:
        a_e_over_a_t = solve_expansion_ratio(
            requirements.design_chamber_pressure_Pa, prop.gamma, AMBIENT_PRESSURE_PA
        )

    if state is not None and state.ballistics is not None:
        kn_max = state.ballistics.initial_kn * math.pow(
            state.ballistics.max_chamber_pressure_Pa / state.ballistics.avg_chamber_pressure_Pa,
            1.0 - prop.pressure_exponent_n,
        )
    else:
        r_dot = prop.burn_rate_coeff_a * math.pow(
            requirements.design_chamber_pressure_Pa, prop.pressure_exponent_n
        )
        kn_max = requirements.design_chamber_pressure_Pa / (
            prop.density_kg_m3 * r_dot * c_star_deliv
        )

    if state is not None and state.mass is not None and state.mass.total_mass_kg > 0.0:
        pmf = state.mass.propellant_mass_fraction
    else:
        pmf = 0.55

    # 3. Material & propellant embeddings (11..17)
    specific_strength_norm = (sigma_y / rho_cas) / 1.0e5
    stiffness_norm = e_mod / 2.0e11
    c_star_norm = c_star_deliv / 1000.0
    n_exp = prop.pressure_exponent_n
    is_kndx = 1.0 if requirements.propellant_id is PropellantId.KNDX else 0.0
    cas_code = _CASING_MATERIAL_EMBEDDING.get(requirements.casing_material_id, 0.5)
    noz_k_norm = k_noz / 150.0

    vec = np.array(
        [
            log10_thrust_norm,
            burn_time_norm,
            max_od_norm,
            pc_norm,
            fos_norm,
            l_over_d,
            kn_max / 250.0,
            a_e_over_a_t / 15.0,
            t_wall_over_r_inner / 0.10,
            p_max_over_sigma_y * 20.0,
            pmf,
            specific_strength_norm,
            stiffness_norm,
            c_star_norm,
            n_exp,
            is_kndx,
            cas_code,
            noz_k_norm,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Non-finite entry produced in featurize_design: {vec}")
    return vec


def featurize_requirements(
    requirements: DesignRequirements,
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> FloatArray:
    """Extract the 12-D requirement-only sub-vector for pre-solve warm-start retrieval."""
    full_vec = featurize_design(
        requirements,
        state=None,
        wall_temperature_K=wall_temperature_K,
        propellant_db_path=propellant_db_path,
    )
    return full_vec[list(REQUIREMENT_FEATURE_INDICES)]


# --------------------------------------------------------------------------- #
# 1. Recording & Querying Design Lineage Runs
# --------------------------------------------------------------------------- #
def _extract_geometry_and_metrics(
    requirements: DesignRequirements,
    state: EngineState | None,
    *,
    wall_temperature_K: float,
    propellant_db_path: str | os.PathLike[str] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    cas_mat = get_material_props(
        requirements.casing_material_id, wall_temperature_K, db_path=propellant_db_path
    )
    sigma_y = cas_mat.yield_strength_Pa

    p_max = (
        state.ballistics.max_chamber_pressure_Pa
        if (state is not None and state.ballistics is not None)
        else requirements.design_chamber_pressure_Pa
    )
    if state is not None and state.casing is not None:
        r_inner = 0.5 * state.casing.inner_diameter_m
        r_outer = 0.5 * state.casing.outer_diameter_m
        t_wall = state.casing.wall_thickness_m
        casing_len = state.casing.length_m
    else:
        t_barlow_est = (
            p_max * 0.5 * requirements.max_outer_diameter_m * requirements.safety_factor
        ) / sigma_y
        r_outer = 0.5 * requirements.max_outer_diameter_m
        t_wall = max(1.0e-3, t_barlow_est)
        r_inner = max(1.0e-3, r_outer - t_wall)
        casing_len = 4.0 * requirements.max_outer_diameter_m

    a_e_over_a_t = (
        state.nozzle.expansion_ratio if (state is not None and state.nozzle is not None) else 1.0
    )
    throat_d = (
        state.nozzle.throat_diameter_m if (state is not None and state.nozzle is not None) else 0.01
    )
    exit_d = (
        state.nozzle.exit_diameter_m if (state is not None and state.nozzle is not None) else 0.02
    )
    grain_len = (
        state.grain.total_length_m
        if (state is not None and state.grain is not None)
        else 0.8 * casing_len
    )
    seg_count = (
        float(state.grain.segment_count) if (state is not None and state.grain is not None) else 1.0
    )

    l_over_d = casing_len / max(1.0e-6, 2.0 * r_outer)
    t_over_r = t_wall / max(1.0e-6, r_inner)
    t_barlow = (p_max * r_inner * requirements.safety_factor) / sigma_y
    barlow_hoop_Pa = (p_max * r_inner) / max(1.0e-9, t_wall)

    if state is not None and state.structural is not None:
        s_vm_max = state.structural.von_mises_stress_Pa
        safety_margin = state.structural.margin_of_safety
    else:
        s_vm_max = barlow_hoop_Pa
        safety_margin = (sigma_y / (requirements.safety_factor * max(1.0, s_vm_max))) - 1.0

    k_stress_actual = s_vm_max / max(1.0, barlow_hoop_Pa)
    wall_scale_vs_barlow = t_wall / max(1.0e-9, t_barlow)

    if state is not None and state.mass is not None:
        prop_mass = state.mass.propellant_mass_kg
        dry_mass = state.mass.total_mass_kg - prop_mass
        pmf = state.mass.propellant_mass_fraction
    else:
        prop_mass = 0.0
        dry_mass = 0.0
        pmf = 0.0

    total_impulse = (
        state.ballistics.total_impulse_Ns
        if (state is not None and state.ballistics is not None)
        else requirements.target_total_impulse_Ns
    )
    kn_max = (
        state.ballistics.initial_kn
        if (state is not None and state.ballistics is not None)
        else 150.0
    )

    geometry_params: dict[str, float] = {
        "r_inner_m": r_inner,
        "r_outer_m": r_outer,
        "wall_thickness_m": t_wall,
        "casing_length_m": casing_len,
        "grain_length_m": grain_len,
        "segment_count": seg_count,
        "throat_diameter_m": throat_d,
        "exit_diameter_m": exit_d,
        "theta_conv_deg": state.theta_conv if state is not None else requirements.theta_conv,
        "r_fillet": state.r_fillet if state is not None else requirements.r_fillet,
        "L_over_D": l_over_d,
        "A_e_over_A_t": a_e_over_a_t,
        "t_wall_over_r_inner": t_over_r,
        "wall_thickness_scale_vs_barlow": wall_scale_vs_barlow,
    }
    solved_metrics: dict[str, float] = {
        "dry_mass_kg": dry_mass,
        "propellant_mass_kg": prop_mass,
        "total_impulse_Ns": total_impulse,
        "propellant_mass_fraction": pmf,
        "peak_Pc_Pa": p_max,
        "peak_von_mises_stress_Pa": s_vm_max,
        "barlow_hoop_stress_Pa": barlow_hoop_Pa,
        "K_stress_actual": k_stress_actual,
        "safety_margin": safety_margin,
        "K_n_max": kn_max,
    }
    if state is not None and state.thermal is not None:
        solved_metrics["thermal_soak_margin"] = state.thermal.thermal_soak_margin
        solved_metrics["casing_thermal_margin"] = state.thermal.casing_thermal_margin
        solved_metrics["nozzle_thermal_margin"] = state.thermal.nozzle_thermal_margin
        solved_metrics["peak_casing_temp_K"] = state.thermal.peak_casing_temp_K
        solved_metrics["peak_nozzle_temp_K"] = state.thermal.peak_nozzle_temp_K
    if state is not None and state.dfm is not None:
        solved_metrics["dfm_passed"] = 1.0 if state.dfm.passed else 0.0
        solved_metrics["dfm_mc_worst_case_fos"] = state.dfm.mc_worst_case_safety_factor
        solved_metrics["dfm_mc_p99_von_mises_Pa"] = state.dfm.mc_p99_von_mises_Pa
    return geometry_params, solved_metrics


def record_design_run(
    requirements_or_state: DesignRequirements | EngineState | FEAOptimizationResult,
    *,
    state: EngineState | None = None,
    fea_result: FEASolverResult | FEAOptimizationResult | None = None,
    thermal_result: ThermalCouplingResult | None = None,
    dfm_report: DFMValidationReport | None = None,
    cfd_result: NozzleCFDResult | None = None,
    thermal_soak_margin: float | None = None,
    dfm_passed: bool | None = None,
    dfm_profile: str | None = None,
    status: DesignRunStatus | str | None = None,
    run_id: str | None = None,
    parent_run_id: str | None = None,
    calibration_version: str = "nominal-v1",
    fea_iterations: int | None = None,
    wall_clock_s: float = 0.1,
    failure_node_coords: tuple[float, float, float] | None = None,
    stress_concentration_ratio: float | None = None,
    peak_Kn_ratio: float | None = None,
    allowable_limit_SI: float = 0.0,
    observed_value_SI: float = 0.0,
    failure_notes: str = "",
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> DesignRunRecord:
    """Persist a design run (and failure diagnostic if rejected) into ``polecat_memory.db``."""
    from polecat_rt.external_solvers.structural_check import FEAOptimizationResult, FEASolverResult

    active_fea_solver: FEASolverResult | None = None
    inferred_fea_iters = 1
    if isinstance(requirements_or_state, FEAOptimizationResult):
        resolved_state: EngineState | None = requirements_or_state.state
        req = requirements_or_state.state.requirements
        active_fea_solver = requirements_or_state.fea
        inferred_fea_iters = len(requirements_or_state.history)
    elif isinstance(requirements_or_state, EngineState):
        resolved_state = requirements_or_state
        req = requirements_or_state.requirements
    else:
        req = requirements_or_state
        resolved_state = state

    if isinstance(fea_result, FEAOptimizationResult):
        active_fea_solver = fea_result.fea
        inferred_fea_iters = len(fea_result.history)
        if resolved_state is None:
            resolved_state = fea_result.state
    elif isinstance(fea_result, FEASolverResult):
        active_fea_solver = fea_result

    if dfm_report is not None and resolved_state is None:
        resolved_state = dfm_report.state
    if thermal_result is not None and resolved_state is None:
        resolved_state = thermal_result.state

    resolved_fea_iterations = fea_iterations if fea_iterations is not None else inferred_fea_iters

    # Resolve thermal-soak margin & DFM pass/fail flags
    if thermal_soak_margin is not None:
        eff_soak_margin = float(thermal_soak_margin)
        thermal_ok = eff_soak_margin >= 0.0
    elif thermal_result is not None:
        eff_soak_margin = float(thermal_result.thermal_soak_margin)
        thermal_ok = bool(thermal_result.passed)
    elif resolved_state is not None and resolved_state.thermal is not None:
        eff_soak_margin = float(resolved_state.thermal.thermal_soak_margin)
        thermal_ok = bool(resolved_state.thermal.passed)
    else:
        eff_soak_margin = 0.0
        thermal_ok = True

    if dfm_passed is not None:
        eff_dfm_passed = bool(dfm_passed)
    elif dfm_report is not None:
        eff_dfm_passed = bool(dfm_report.passed)
    elif resolved_state is not None and resolved_state.dfm is not None:
        eff_dfm_passed = bool(resolved_state.dfm.passed)
    else:
        eff_dfm_passed = True

    if dfm_profile is not None:
        eff_dfm_profile = str(dfm_profile)
    elif dfm_report is not None:
        eff_dfm_profile = dfm_report.profile.value
    elif resolved_state is not None and resolved_state.dfm is not None:
        eff_dfm_profile = resolved_state.dfm.profile.value
    else:
        eff_dfm_profile = "CNC_LATHE_MILL"

    if status is not None:
        run_status = DesignRunStatus(status)
    elif active_fea_solver is not None and not active_fea_solver.converged:
        run_status = DesignRunStatus(active_fea_solver.status)
    elif not thermal_ok:
        run_status = DesignRunStatus.THERMAL_SOAK_FAIL
    elif not eff_dfm_passed:
        run_status = DesignRunStatus.DFM_FAIL
    else:
        run_status = DesignRunStatus.CONVERGED

    if active_fea_solver is not None and not active_fea_solver.converged:
        if failure_node_coords is None:
            failure_node_coords = active_fea_solver.peak_stress_coords_m
        if stress_concentration_ratio is None:
            stress_concentration_ratio = active_fea_solver.stress_concentration_ratio
        if allowable_limit_SI == 0.0:
            allowable_limit_SI = active_fea_solver.allowable_stress_Pa
        if observed_value_SI == 0.0:
            observed_value_SI = active_fea_solver.S_vm_max_Pa
        if not failure_notes:
            failure_notes = (
                "CalculiX 3D FEA peak Von Mises stress exceeded allowable yield/safety_factor"
            )
    elif run_status is DesignRunStatus.THERMAL_SOAK_FAIL and not failure_notes:
        failure_notes = (
            f"Post-burn thermal soak / thermo-structural margin failed ({eff_soak_margin:.3f})"
        )
    elif run_status is DesignRunStatus.DFM_FAIL and not failure_notes:
        if dfm_report is not None and dfm_report.violations:
            failure_notes = "; ".join(dfm_report.violations)
        elif resolved_state is not None and resolved_state.dfm is not None:
            failure_notes = "; ".join(resolved_state.dfm.violations)
        else:
            failure_notes = f"DFM validation failed under profile {eff_dfm_profile}"

    if resolved_fea_iterations < 0:
        raise ValueError(f"fea_iterations must be >= 0, got {resolved_fea_iterations}")
    if wall_clock_s < 0.0:
        raise ValueError(f"wall_clock_s must be >= 0.0, got {wall_clock_s}")

    active_run_id = run_id if run_id is not None else str(uuid.uuid4())
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()

    geom_params, solved_metrics = _extract_geometry_and_metrics(
        req,
        resolved_state,
        wall_temperature_K=wall_temperature_K,
        propellant_db_path=propellant_db_path,
    )
    if active_fea_solver is not None:
        solved_metrics["peak_von_mises_stress_Pa"] = active_fea_solver.S_vm_max_Pa
        solved_metrics["K_stress_actual"] = active_fea_solver.stress_concentration_ratio
        solved_metrics["safety_margin"] = active_fea_solver.margin_of_safety
    solved_metrics["thermal_soak_margin"] = eff_soak_margin
    solved_metrics["dfm_passed"] = 1.0 if eff_dfm_passed else 0.0
    if cfd_result is not None:
        solved_metrics["eta_nozzle_cfd"] = float(cfd_result.eta_nozzle_cfd)
        solved_metrics["Cf_cfd"] = float(cfd_result.Cf_cfd)
        solved_metrics["Cf_ideal"] = float(cfd_result.Cf_ideal)
        solved_metrics["cfd_max_mach"] = float(cfd_result.max_mach)
        solved_metrics["peak_cfd_heat_flux_W_m2"] = float(cfd_result.peak_wall_heat_flux_W_m2)
        solved_metrics["flow_separation_detected"] = (
            1.0 if cfd_result.flow_separation_detected else 0.0
        )
    feat_vec = featurize_design(
        req,
        resolved_state,
        wall_temperature_K=wall_temperature_K,
        propellant_db_path=propellant_db_path,
    )
    req_vec = feat_vec[list(REQUIREMENT_FEATURE_INDICES)]

    diagnostic: FailureDiagnostic | None = None
    if (
        run_status in FAILURE_STATUSES
        or failure_node_coords is not None
        or stress_concentration_ratio is not None
        or peak_Kn_ratio is not None
    ):
        f_mode = run_status if run_status in FAILURE_STATUSES else DesignRunStatus.FEA_STRESS_FAIL
        coords = (
            failure_node_coords
            if failure_node_coords is not None
            else (geom_params["r_inner_m"], 0.0, 0.005)
        )
        kt_ratio = (
            stress_concentration_ratio
            if stress_concentration_ratio is not None
            else max(1.0, solved_metrics["K_stress_actual"])
        )
        kn_ratio = (
            peak_Kn_ratio
            if peak_Kn_ratio is not None
            else max(0.1, solved_metrics["K_n_max"] / 250.0)
        )
        diagnostic = FailureDiagnostic(
            run_id=active_run_id,
            failure_mode=f_mode,
            failure_node_coords=(float(coords[0]), float(coords[1]), float(coords[2])),
            stress_concentration_ratio=float(kt_ratio),
            peak_Kn_ratio=float(kn_ratio),
            allowable_limit_SI=float(allowable_limit_SI),
            observed_value_SI=float(observed_value_SI),
            notes=failure_notes,
        )

    conn = _connect_memory(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO design_runs (
                    run_id,
                    timestamp,
                    parent_run_id,
                    calibration_version,
                    requirements_json,
                    geometry_params_json,
                    solved_metrics_json,
                    feature_vector_json,
                    requirement_vector_json,
                    fea_iterations,
                    wall_clock_s,
                    thermal_soak_margin,
                    dfm_passed,
                    dfm_profile,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    active_run_id,
                    now_iso,
                    parent_run_id,
                    calibration_version,
                    req.model_dump_json(),
                    json.dumps(geom_params, sort_keys=True),
                    json.dumps(solved_metrics, sort_keys=True),
                    json.dumps(feat_vec.tolist()),
                    json.dumps(req_vec.tolist()),
                    resolved_fea_iterations,
                    wall_clock_s,
                    eff_soak_margin,
                    int(eff_dfm_passed),
                    eff_dfm_profile,
                    run_status.value,
                ),
            )
            if diagnostic is not None:
                conn.execute(
                    """
                    INSERT INTO failure_diagnostics (
                        run_id,
                        failure_mode,
                        failure_node_coords_json,
                        stress_concentration_ratio,
                        peak_Kn_ratio,
                        allowable_limit_SI,
                        observed_value_SI,
                        notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        diagnostic.run_id,
                        diagnostic.failure_mode.value,
                        json.dumps(list(diagnostic.failure_node_coords)),
                        diagnostic.stress_concentration_ratio,
                        diagnostic.peak_Kn_ratio,
                        diagnostic.allowable_limit_SI,
                        diagnostic.observed_value_SI,
                        diagnostic.notes,
                    ),
                )
    finally:
        conn.close()

    return DesignRunRecord(
        run_id=active_run_id,
        timestamp=now_iso,
        parent_run_id=parent_run_id,
        calibration_version=calibration_version,
        requirements=req,
        geometry_params=geom_params,
        solved_metrics=solved_metrics,
        feature_vector=feat_vec,
        requirement_vector=req_vec,
        fea_iterations=resolved_fea_iterations,
        wall_clock_s=wall_clock_s,
        status=run_status,
        thermal_soak_margin=eff_soak_margin,
        dfm_passed=eff_dfm_passed,
        dfm_profile=eff_dfm_profile,
        failure_diagnostic=diagnostic,
    )


def update_run_cfd_metrics(
    run_id: str,
    cfd_result: NozzleCFDResult,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignRunRecord:
    """Persist SU2 nozzle CFD metrics (including ``eta_nozzle_cfd``) onto an existing run."""
    conn = _connect_memory(db_path)
    try:
        row = conn.execute(
            "SELECT solved_metrics_json FROM design_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown run_id in design_runs: {run_id!r}")
        metrics: dict[str, float] = {
            str(k): float(v) for k, v in json.loads(str(row["solved_metrics_json"])).items()
        }
        metrics["eta_nozzle_cfd"] = float(cfd_result.eta_nozzle_cfd)
        metrics["Cf_cfd"] = float(cfd_result.Cf_cfd)
        metrics["Cf_ideal"] = float(cfd_result.Cf_ideal)
        metrics["cfd_max_mach"] = float(cfd_result.max_mach)
        metrics["peak_cfd_heat_flux_W_m2"] = float(cfd_result.peak_wall_heat_flux_W_m2)
        metrics["flow_separation_detected"] = 1.0 if cfd_result.flow_separation_detected else 0.0
        with conn:
            conn.execute(
                "UPDATE design_runs SET solved_metrics_json = ? WHERE run_id = ?",
                (json.dumps(metrics, sort_keys=True), run_id),
            )
    finally:
        conn.close()
    return get_design_run(run_id, db_path=db_path)


def _row_to_diagnostic(row: sqlite3.Row) -> FailureDiagnostic:
    coords_raw = json.loads(str(row["failure_node_coords_json"]))
    return FailureDiagnostic(
        run_id=str(row["run_id"]),
        failure_mode=DesignRunStatus(str(row["failure_mode"])),
        failure_node_coords=(
            float(coords_raw[0]),
            float(coords_raw[1]),
            float(coords_raw[2]),
        ),
        stress_concentration_ratio=float(row["stress_concentration_ratio"]),
        peak_Kn_ratio=float(row["peak_Kn_ratio"]),
        allowable_limit_SI=float(row["allowable_limit_SI"]),
        observed_value_SI=float(row["observed_value_SI"]),
        notes=str(row["notes"]),
    )


def _row_to_record(
    row: sqlite3.Row,
    diag: FailureDiagnostic | None,
) -> DesignRunRecord:
    req = DesignRequirements.model_validate_json(str(row["requirements_json"]))
    geom: dict[str, float] = {
        str(k): float(v) for k, v in json.loads(str(row["geometry_params_json"])).items()
    }
    metrics: dict[str, float] = {
        str(k): float(v) for k, v in json.loads(str(row["solved_metrics_json"])).items()
    }
    feat = np.asarray(json.loads(str(row["feature_vector_json"])), dtype=np.float64)
    req_vec = np.asarray(json.loads(str(row["requirement_vector_json"])), dtype=np.float64)
    parent = str(row["parent_run_id"]) if row["parent_run_id"] is not None else None

    row_keys = set(row.keys())
    soak_m = (
        float(row["thermal_soak_margin"])
        if "thermal_soak_margin" in row_keys
        else float(metrics.get("thermal_soak_margin", 0.0))
    )
    dfm_ok = (
        bool(row["dfm_passed"])
        if "dfm_passed" in row_keys
        else bool(metrics.get("dfm_passed", 1.0) > 0.5)
    )
    dfm_prof = str(row["dfm_profile"]) if "dfm_profile" in row_keys else "CNC_LATHE_MILL"

    return DesignRunRecord(
        run_id=str(row["run_id"]),
        timestamp=str(row["timestamp"]),
        parent_run_id=parent,
        calibration_version=str(row["calibration_version"]),
        requirements=req,
        geometry_params=geom,
        solved_metrics=metrics,
        feature_vector=feat,
        requirement_vector=req_vec,
        fea_iterations=int(row["fea_iterations"]),
        wall_clock_s=float(row["wall_clock_s"]),
        status=DesignRunStatus(str(row["status"])),
        thermal_soak_margin=soak_m,
        dfm_passed=dfm_ok,
        dfm_profile=dfm_prof,
        failure_diagnostic=diag,
    )


def get_failure_diagnostic(
    run_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> FailureDiagnostic | None:
    """Retrieve the :class:`FailureDiagnostic` for ``run_id``, or ``None`` if absent."""
    conn = _connect_memory(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM failure_diagnostics WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return _row_to_diagnostic(row) if row is not None else None
    finally:
        conn.close()


def get_design_run(
    run_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignRunRecord:
    """Retrieve a single :class:`DesignRunRecord` by ``run_id``."""
    conn = _connect_memory(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM design_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Design run {run_id!r} not found in Polecat memory database")
        diag_row = conn.execute(
            "SELECT * FROM failure_diagnostics WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        diag = _row_to_diagnostic(diag_row) if diag_row is not None else None
        return _row_to_record(row, diag)
    finally:
        conn.close()


def list_design_runs(
    *,
    status: DesignRunStatus | str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[DesignRunRecord, ...]:
    """List recorded design runs, optionally filtered by ``status``."""
    conn = _connect_memory(db_path)
    try:
        diag_map: dict[str, FailureDiagnostic] = {
            str(r["run_id"]): _row_to_diagnostic(r)
            for r in conn.execute("SELECT * FROM failure_diagnostics").fetchall()
        }
        if status is not None:
            st_val = DesignRunStatus(status).value
            rows = conn.execute(
                "SELECT * FROM design_runs WHERE status = ? ORDER BY timestamp",
                (st_val,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM design_runs ORDER BY timestamp").fetchall()
        return tuple(_row_to_record(r, diag_map.get(str(r["run_id"]))) for r in rows)
    finally:
        conn.close()


def get_design_lineage(
    run_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[DesignRunRecord, ...]:
    """Return the evolutionary ancestor chain from root ancestor to ``run_id``."""
    chain: list[DesignRunRecord] = []
    seen: set[str] = set()
    curr_id: str | None = run_id

    while curr_id is not None:
        if curr_id in seen:
            raise RuntimeError(f"Cycle detected in design lineage at run_id={curr_id!r}")
        seen.add(curr_id)
        rec = get_design_run(curr_id, db_path=db_path)
        chain.append(rec)
        curr_id = rec.parent_run_id

    chain.reverse()
    return tuple(chain)


# --------------------------------------------------------------------------- #
# 3. Warm-Start Nearest-Neighbor Retrieval API (query_nearest_designs)
# --------------------------------------------------------------------------- #
def query_nearest_designs(
    target_requirements: DesignRequirements,
    *,
    k: int = 3,
    metric: SimilarityMetric = "euclidean",
    same_propellant_only: bool = False,
    same_casing_material_only: bool = False,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[WarmStartMatch, ...]:
    """Retrieve the top-``k`` converged historical designs nearest to ``target_requirements``.

    Searches over historical designs with ``status IN ('CONVERGED', 'STATIC_FIRE_VERIFIED')``
    in the normalized 12-D requirement feature subspace using either ``"euclidean"``
    or ``"cosine"`` similarity, returning each match with its empirical structural
    and geometric correction factors (such as ``K_stress_actual``).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if metric not in ("euclidean", "cosine"):
        raise ValueError(f"Unsupported similarity metric: {metric!r}")

    target_vec = featurize_requirements(
        target_requirements,
        wall_temperature_K=wall_temperature_K,
        propellant_db_path=propellant_db_path,
    )
    target_norm = float(np.linalg.norm(target_vec))

    conn = _connect_memory(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM design_runs
             WHERE status IN ('CONVERGED', 'STATIC_FIRE_VERIFIED')
             ORDER BY timestamp
            """
        ).fetchall()
    finally:
        conn.close()

    matches: list[WarmStartMatch] = []
    for row in rows:
        rec = _row_to_record(row, None)
        if (
            same_propellant_only
            and rec.requirements.propellant_id is not target_requirements.propellant_id
        ):
            continue
        if (
            same_casing_material_only
            and rec.requirements.casing_material_id is not target_requirements.casing_material_id
        ):
            continue

        cand_vec = rec.requirement_vector
        if metric == "euclidean":
            dist = float(np.linalg.norm(target_vec - cand_vec))
            sim = 1.0 / (1.0 + dist)
        else:
            cand_norm = float(np.linalg.norm(cand_vec))
            denom = max(1.0e-12, target_norm * cand_norm)
            sim = float(np.clip(np.dot(target_vec, cand_vec) / denom, -1.0, 1.0))
            dist = max(0.0, 1.0 - sim)

        matches.append(
            WarmStartMatch(
                record=rec,
                distance=dist,
                similarity=sim,
                K_stress_actual=float(rec.solved_metrics.get("K_stress_actual", 1.0)),
                wall_thickness_scale_vs_barlow=float(
                    rec.geometry_params.get("wall_thickness_scale_vs_barlow", 1.0)
                ),
                t_wall_over_r_inner=float(rec.geometry_params.get("t_wall_over_r_inner", 0.05)),
                L_over_D=float(rec.geometry_params.get("L_over_D", 4.0)),
                A_e_over_A_t=float(rec.geometry_params.get("A_e_over_A_t", 6.0)),
            )
        )

    matches.sort(key=lambda m: (m.distance, -m.similarity))
    return tuple(matches[:k])


def compute_warm_start_priors(matches: Sequence[WarmStartMatch]) -> WarmStartPriors:
    """Aggregate inverse-distance-weighted empirical priors from top-``k`` matches."""
    if not matches:
        raise ValueError("Cannot compute warm-start priors from an empty match sequence")

    weights = np.array(
        [1.0 / max(1.0e-6, m.distance + 1.0e-3) for m in matches],
        dtype=np.float64,
    )
    weights /= float(np.sum(weights))

    k_stress = float(np.sum([w * m.K_stress_actual for w, m in zip(weights, matches, strict=True)]))
    wall_scale = float(
        np.sum(
            [w * m.wall_thickness_scale_vs_barlow for w, m in zip(weights, matches, strict=True)]
        )
    )
    t_over_r = float(
        np.sum([w * m.t_wall_over_r_inner for w, m in zip(weights, matches, strict=True)])
    )
    l_over_d = float(np.sum([w * m.L_over_D for w, m in zip(weights, matches, strict=True)]))

    return WarmStartPriors(
        match_count=len(matches),
        weighted_K_stress_actual=k_stress,
        weighted_wall_thickness_scale=wall_scale,
        weighted_t_wall_over_r_inner=t_over_r,
        weighted_L_over_D=l_over_d,
        nearest_run_id=matches[0].record.run_id,
    )
