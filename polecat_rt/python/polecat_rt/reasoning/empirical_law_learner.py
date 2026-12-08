"""Stage 24: Empirical Buckingham-Pi Symbolic Law Learner & Workshop Data Ingestion.

Allows human propulsion engineers to log real workshop measurements, static-fire
observations, hydrostatic proof tests, and post-burn inspection notes into
``polecat_memory.db`` (``experimental_observations``), and discovers explicit,
human-readable mathematical formulas via dimensionless Buckingham-Pi groups,
sparse log-space ``LassoCV`` regression, nonlinear ``scipy.optimize.curve_fit``
refinement, and ``SymPy`` symbolic expression generation.

No opaque neural weights are used anywhere in this module.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
import uuid
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import sympy as sp  # type: ignore[import-untyped]
from scipy.optimize import curve_fit
from sklearn.linear_model import LassoCV  # type: ignore[import-untyped]

from polecat_rt._paths import find_repo_root

__all__ = [
    "DEFAULT_MEMORY_DB_PATH",
    "EMPIRICAL_LAWS_SCHEMA_SQL",
    "MEMORY_DB_ENV_VAR",
    "BuckinghamPiGroups",
    "DiscoveredPhysicalLaw",
    "EmpiricalLawBundle",
    "ExperimentalEntry",
    "compute_buckingham_pi_groups",
    "discover_physical_laws",
    "init_empirical_tables",
    "list_experimental_observations",
    "load_active_empirical_laws",
    "record_experimental_entry",
]

FloatArray = npt.NDArray[np.float64]

MEMORY_DB_ENV_VAR: Final[str] = "POLECAT_MEMORY_DB"
DEFAULT_MEMORY_DB_PATH: Final[Path] = find_repo_root(__file__) / "data" / "polecat_memory.db"

_CASING_THERMAL_CONDUCTIVITY_W_MK: Final[dict[str, float]] = {
    "Al_6061_T6": 167.0,
    "SS_304L": 16.2,
    "Inconel_625": 11.4,
    "CuCrZr": 315.0,
    "Isomolded_Graphite": 120.0,
}

_LAW_ORDER: Final[tuple[str, ...]] = (
    "throat_erosion",
    "discharge_efficiency",
    "stress_concentration",
    "thermal_biot_soak",
)

EMPIRICAL_LAWS_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS experimental_observations (
    entry_id                         TEXT PRIMARY KEY,
    design_run_id                    TEXT NOT NULL,
    created_at_utc                   TEXT NOT NULL,
    propellant_id                    TEXT NOT NULL,
    casing_material_id               TEXT NOT NULL,
    nozzle_material_id               TEXT NOT NULL,
    measured_grain_mass_kg           REAL NOT NULL,
    measured_grain_density_kg_m3     REAL NOT NULL,
    throat_diameter_initial_m        REAL NOT NULL,
    post_burn_throat_erosion_mm      REAL NOT NULL,
    peak_chamber_pressure_Pa         REAL NOT NULL,
    avg_chamber_pressure_Pa          REAL NOT NULL,
    burn_duration_s                  REAL NOT NULL,
    total_impulse_Ns                 REAL NOT NULL,
    external_thermocouple_peak_K     REAL NOT NULL,
    chamber_l_star_m                 REAL NOT NULL,
    expansion_ratio                  REAL NOT NULL,
    kn_avg                           REAL NOT NULL,
    flame_temp_K                     REAL NOT NULL,
    nozzle_melt_temp_K               REAL NOT NULL,
    c_star_ideal_m_s                 REAL NOT NULL,
    c_star_measured_m_s              REAL NOT NULL,
    measured_eta_c_star              REAL NOT NULL,
    groove_depth_m                   REAL NOT NULL,
    groove_fillet_m                  REAL NOT NULL,
    casing_wall_thickness_m          REAL NOT NULL,
    measured_hoop_strain             REAL NOT NULL,
    hydrostatic_proof_pressure_Pa    REAL NOT NULL,
    measured_stress_concentration_kt REAL NOT NULL,
    soot_slag_deposition             INTEGER NOT NULL CHECK (soot_slag_deposition IN (0, 1)),
    oring_scorching                  INTEGER NOT NULL CHECK (oring_scorching IN (0, 1)),
    machining_tolerance_dev_mm       REAL NOT NULL,
    inspection_notes                 TEXT NOT NULL,
    pi_groups_json                   TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_exp_obs_run_id
    ON experimental_observations(design_run_id, created_at_utc DESC);

CREATE TABLE IF NOT EXISTS discovered_symbolic_laws (
    law_id               TEXT PRIMARY KEY,
    updated_at_utc       TEXT NOT NULL,
    law_name             TEXT NOT NULL,
    target_symbol        TEXT NOT NULL,
    target_units         TEXT NOT NULL,
    sympy_expr           TEXT NOT NULL,
    latex_equation       TEXT NOT NULL,
    unicode_equation     TEXT NOT NULL,
    coefficients_json    TEXT NOT NULL,
    pi_groups_used_json  TEXT NOT NULL,
    r_squared            REAL NOT NULL,
    rmse                 REAL NOT NULL,
    sample_count         INTEGER NOT NULL,
    regression_method    TEXT NOT NULL,
    is_active            INTEGER NOT NULL CHECK (is_active IN (0, 1))
) STRICT;
"""


def _resolve_db_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_override = os.environ.get(MEMORY_DB_ENV_VAR)
    if env_override:
        return Path(env_override)
    return DEFAULT_MEMORY_DB_PATH


def _connect_wal(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@dataclass(frozen=True, slots=True)
class BuckinghamPiGroups:
    """Dimensionless Buckingham-Pi similarity numbers extracted from a test firing."""

    Re: float
    Pr: float
    L_star_over_Dt: float
    Ae_over_At: float
    Kn: float
    Bi: float
    Tc_over_Tmelt: float
    groove_aspect_d_over_r: float
    wall_slenderness_d_over_t: float

    def to_dict(self) -> dict[str, float]:
        """Serialize dimensionless Pi groups to a JSON-compatible dictionary."""
        return {
            "Re": float(self.Re),
            "Pr": float(self.Pr),
            "L_star_over_Dt": float(self.L_star_over_Dt),
            "Ae_over_At": float(self.Ae_over_At),
            "Kn": float(self.Kn),
            "Bi": float(self.Bi),
            "Tc_over_Tmelt": float(self.Tc_over_Tmelt),
            "groove_aspect_d_over_r": float(self.groove_aspect_d_over_r),
            "wall_slenderness_d_over_t": float(self.wall_slenderness_d_over_t),
        }


@dataclass(frozen=True, slots=True)
class ExperimentalEntry:
    """Human-logged workshop, hydrostatic proof, and static-fire test record (SI + mm)."""

    design_run_id: str
    propellant_id: str = "KNSO"
    casing_material_id: str = "Al_6061_T6"
    nozzle_material_id: str = "Isomolded_Graphite"
    measured_grain_mass_kg: float = 0.45
    measured_grain_density_kg_m3: float = 1840.0
    throat_diameter_initial_m: float = 0.012
    post_burn_throat_erosion_mm: float = 0.20
    peak_chamber_pressure_Pa: float = 4.5e6
    avg_chamber_pressure_Pa: float = 0.0
    burn_duration_s: float = 2.5
    total_impulse_Ns: float = 600.0
    external_thermocouple_peak_K: float = 365.0
    chamber_l_star_m: float = 0.90
    expansion_ratio: float = 6.5
    kn_avg: float = 190.0
    flame_temp_K: float = 1750.0
    nozzle_melt_temp_K: float = 3300.0
    c_star_ideal_m_s: float = 1040.0
    c_star_measured_m_s: float = 0.0
    measured_eta_c_star: float = 0.0
    groove_depth_m: float = 1.5e-3
    groove_fillet_m: float = 0.40e-3
    casing_wall_thickness_m: float = 3.0e-3
    measured_hoop_strain: float = 0.0012
    hydrostatic_proof_pressure_Pa: float = 6.75e6
    measured_stress_concentration_kt: float = 1.85
    soot_slag_deposition: bool = False
    oring_scorching: bool = False
    machining_tolerance_dev_mm: float = 0.02
    inspection_notes: str = ""
    entry_id: str = ""
    created_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.design_run_id.strip():
            raise ValueError("design_run_id must be a non-empty identifier.")
        if not self.entry_id:
            object.__setattr__(self, "entry_id", f"exp-{uuid.uuid4().hex[:10]}")
        if not self.created_at_utc:
            object.__setattr__(
                self, "created_at_utc", datetime.datetime.now(datetime.UTC).isoformat()
            )
        if self.avg_chamber_pressure_Pa <= 0.0:
            object.__setattr__(
                self, "avg_chamber_pressure_Pa", 0.88 * self.peak_chamber_pressure_Pa
            )

        if self.c_star_measured_m_s <= 0.0:
            a_t = 0.25 * math.pi * self.throat_diameter_initial_m**2
            mdot = max(1.0e-4, self.measured_grain_mass_kg / self.burn_duration_s)
            if self.measured_eta_c_star > 0.0:
                c_meas = self.measured_eta_c_star * self.c_star_ideal_m_s
            else:
                c_meas = (self.avg_chamber_pressure_Pa * a_t) / mdot
            object.__setattr__(self, "c_star_measured_m_s", float(c_meas))

        if self.measured_eta_c_star <= 0.0:
            eta_raw = self.c_star_measured_m_s / max(1.0, self.c_star_ideal_m_s)
            object.__setattr__(self, "measured_eta_c_star", float(min(0.999, max(0.40, eta_raw))))

        numeric_checks = {
            "measured_grain_mass_kg": self.measured_grain_mass_kg,
            "measured_grain_density_kg_m3": self.measured_grain_density_kg_m3,
            "throat_diameter_initial_m": self.throat_diameter_initial_m,
            "peak_chamber_pressure_Pa": self.peak_chamber_pressure_Pa,
            "avg_chamber_pressure_Pa": self.avg_chamber_pressure_Pa,
            "burn_duration_s": self.burn_duration_s,
            "total_impulse_Ns": self.total_impulse_Ns,
            "external_thermocouple_peak_K": self.external_thermocouple_peak_K,
            "chamber_l_star_m": self.chamber_l_star_m,
            "expansion_ratio": self.expansion_ratio,
            "kn_avg": self.kn_avg,
            "flame_temp_K": self.flame_temp_K,
            "nozzle_melt_temp_K": self.nozzle_melt_temp_K,
            "c_star_ideal_m_s": self.c_star_ideal_m_s,
            "c_star_measured_m_s": self.c_star_measured_m_s,
            "measured_eta_c_star": self.measured_eta_c_star,
            "groove_depth_m": self.groove_depth_m,
            "groove_fillet_m": self.groove_fillet_m,
            "casing_wall_thickness_m": self.casing_wall_thickness_m,
            "hydrostatic_proof_pressure_Pa": self.hydrostatic_proof_pressure_Pa,
            "measured_stress_concentration_kt": self.measured_stress_concentration_kt,
        }
        for name, val in numeric_checks.items():
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val}")
        if (
            not math.isfinite(self.post_burn_throat_erosion_mm)
            or self.post_burn_throat_erosion_mm < 0.0
        ):
            raise ValueError(
                f"post_burn_throat_erosion_mm must be finite and >= 0, "
                f"got {self.post_burn_throat_erosion_mm}"
            )
        if not math.isfinite(self.measured_hoop_strain) or self.measured_hoop_strain < 0.0:
            raise ValueError(
                f"measured_hoop_strain must be finite and >= 0, got {self.measured_hoop_strain}"
            )
        if not math.isfinite(self.machining_tolerance_dev_mm):
            raise ValueError("machining_tolerance_dev_mm must be finite.")

    @property
    def post_burn_throat_erosion_m(self) -> float:
        """Return measured radial throat erosion converted to coherent SI meters."""
        return float(self.post_burn_throat_erosion_mm * 1.0e-3)


def compute_buckingham_pi_groups(entry: ExperimentalEntry) -> BuckinghamPiGroups:
    """Compute dimensionless Buckingham-Pi groups from an experimental observation."""
    dt_m = max(1.0e-4, entry.throat_diameter_initial_m)
    a_t = 0.25 * math.pi * dt_m * dt_m
    mdot_mass = max(1.0e-4, entry.measured_grain_mass_kg / entry.burn_duration_s)
    mdot_pc = (entry.avg_chamber_pressure_Pa * a_t) / max(1.0, entry.c_star_measured_m_s)
    mdot = 0.5 * (mdot_mass + mdot_pc)

    mu_gas = 6.5e-5 * math.pow(max(300.0, entry.flame_temp_K) / 1800.0, 0.65)
    pr_val = 0.72 + (0.04 if entry.soot_slag_deposition else 0.0)
    re_val = (4.0 * mdot) / (math.pi * dt_m * mu_gas)

    l_star_over_dt = entry.chamber_l_star_m / dt_m
    ae_over_at = entry.expansion_ratio
    kn_val = entry.kn_avg

    # First-principles Bartz throat convection scaling for Biot number Bi = h_g * t_w / k_w
    cp_gas = 1950.0
    h_g_est = (
        0.026
        / math.pow(dt_m, 0.2)
        * math.pow(mu_gas, 0.2)
        * cp_gas
        / math.pow(pr_val, 0.6)
        * math.pow(
            entry.peak_chamber_pressure_Pa / max(1.0, entry.c_star_measured_m_s),
            0.8,
        )
    )
    k_wall = _CASING_THERMAL_CONDUCTIVITY_W_MK.get(entry.casing_material_id, 120.0)
    bi_val = max(1.0e-3, (h_g_est * entry.casing_wall_thickness_m) / max(1.0, k_wall))

    tc_over_tmelt = entry.flame_temp_K / max(300.0, entry.nozzle_melt_temp_K)
    groove_aspect = entry.groove_depth_m / max(1.0e-6, entry.groove_fillet_m)
    wall_slenderness = dt_m / max(1.0e-5, entry.casing_wall_thickness_m)

    return BuckinghamPiGroups(
        Re=float(re_val),
        Pr=float(pr_val),
        L_star_over_Dt=float(l_star_over_dt),
        Ae_over_At=float(ae_over_at),
        Kn=float(kn_val),
        Bi=float(bi_val),
        Tc_over_Tmelt=float(tc_over_tmelt),
        groove_aspect_d_over_r=float(groove_aspect),
        wall_slenderness_d_over_t=float(wall_slenderness),
    )


def _baseline_soak_temp_K(bi: float, burn_s: float) -> float:
    bi_eff = max(1.0e-4, bi)
    return 293.15 + 115.0 * (1.0 - math.exp(-3.0 * bi_eff)) * math.sqrt(max(0.1, burn_s) / 2.5)


@dataclass(frozen=True, slots=True)
class DiscoveredPhysicalLaw:
    """Explicit human-readable mathematical law fit from experimental entries (no NN weights)."""

    law_id: str
    updated_at_utc: str
    law_name: str
    target_symbol: str
    target_units: str
    sympy_expr: str
    latex_equation: str
    unicode_equation: str
    coefficients: Mapping[str, float]
    pi_groups_used: tuple[str, ...]
    r_squared: float
    rmse: float
    sample_count: int
    regression_method: str
    is_active: bool = True

    def evaluate(self, variables: Mapping[str, float]) -> float:
        """Evaluate the stored ``SymPy`` formula numerically at ``variables``."""
        loc = {name: sp.Symbol(name, real=True, positive=True) for name in variables}
        expr = sp.sympify(self.sympy_expr, locals=loc)
        subs = {loc[k]: float(v) for k, v in variables.items() if k in loc}
        val = expr.evalf(subs=subs)
        return float(complex(val).real)


@dataclass(frozen=True, slots=True)
class EmpiricalLawBundle:
    """Collection of active symbolic empirical laws calibrated from ``polecat_memory.db``."""

    throat_erosion: DiscoveredPhysicalLaw | None
    discharge_efficiency: DiscoveredPhysicalLaw | None
    stress_concentration: DiscoveredPhysicalLaw | None
    thermal_biot_soak: DiscoveredPhysicalLaw | None
    observation_count: int
    memory_db_path: Path

    def all_laws(self) -> tuple[DiscoveredPhysicalLaw, ...]:
        """Return ordered tuple of non-null active laws."""
        candidates = (
            self.throat_erosion,
            self.discharge_efficiency,
            self.stress_concentration,
            self.thermal_biot_soak,
        )
        return tuple(law for law in candidates if law is not None and law.is_active)

    def predict_throat_erosion_m(
        self,
        Pc_Pa: float,
        t_burn_s: float,
        Tc_K: float,
        T_melt_K: float,
    ) -> float:
        """Evaluate calibrated throat radial erosion law and return coherent SI meters."""
        law = self.throat_erosion
        if law is None or not law.is_active:
            return 0.0
        dr_mm = law.evaluate(
            {
                "P_c": max(1.0e4, float(Pc_Pa)),
                "t_b": max(0.05, float(t_burn_s)),
                "T_c": max(300.0, float(Tc_K)),
                "T_melt": max(500.0, float(T_melt_K)),
            }
        )
        return float(max(0.0, min(5.0e-3, dr_mm * 1.0e-3)))

    def predict_eta_c_star(
        self,
        L_star_over_Dt: float,
        Re: float,
        *,
        fallback_eta: float = 0.92,
    ) -> float:
        """Evaluate calibrated discharge efficiency law clamped to ``[0.65, 0.995]``."""
        law = self.discharge_efficiency
        if law is None or not law.is_active:
            return float(fallback_eta)
        eta = law.evaluate(
            {
                "L_star_over_Dt": max(2.0, float(L_star_over_Dt)),
                "Re": max(500.0, float(Re)),
            }
        )
        return float(min(0.995, max(0.65, eta)))

    def predict_stress_concentration_kt(
        self,
        groove_depth_m: float,
        groove_fillet_m: float,
        wall_thickness_m: float,
        *,
        fallback_kt: float = 1.0,
    ) -> float:
        """Evaluate calibrated groove/structural Kt law clamped to ``[1.0, 5.0]``."""
        law = self.stress_concentration
        if law is None or not law.is_active:
            return float(fallback_kt)
        kt = law.evaluate(
            {
                "d_groove": max(1.0e-5, float(groove_depth_m)),
                "r_fillet": max(2.0e-5, float(groove_fillet_m)),
                "t_wall": max(2.0e-4, float(wall_thickness_m)),
            }
        )
        return float(min(5.0, max(1.0, kt)))

    def predict_thermal_htc_multiplier(
        self,
        Bi: float,
        Re: float,
        Pr: float,
        *,
        fallback_scale: float = 1.0,
    ) -> float:
        """Evaluate calibrated thermal Biot heat-transfer multiplier ``[0.65, 1.50]``."""
        law = self.thermal_biot_soak
        if law is None or not law.is_active:
            return float(fallback_scale)
        scale = law.evaluate(
            {
                "Bi": max(1.0e-4, float(Bi)),
                "Pr": max(0.2, float(Pr)),
                "Re": max(500.0, float(Re)),
            }
        )
        return float(min(1.50, max(0.65, scale)))


def init_empirical_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Create ``experimental_observations`` & ``discovered_symbolic_laws`` tables if missing."""
    path = _resolve_db_path(db_path)
    with _connect_wal(path) as conn:
        conn.executescript(EMPIRICAL_LAWS_SCHEMA_SQL)
        conn.commit()
    return path


def _entry_from_row(row: sqlite3.Row) -> ExperimentalEntry:
    return ExperimentalEntry(
        entry_id=str(row["entry_id"]),
        design_run_id=str(row["design_run_id"]),
        created_at_utc=str(row["created_at_utc"]),
        propellant_id=str(row["propellant_id"]),
        casing_material_id=str(row["casing_material_id"]),
        nozzle_material_id=str(row["nozzle_material_id"]),
        measured_grain_mass_kg=float(row["measured_grain_mass_kg"]),
        measured_grain_density_kg_m3=float(row["measured_grain_density_kg_m3"]),
        throat_diameter_initial_m=float(row["throat_diameter_initial_m"]),
        post_burn_throat_erosion_mm=float(row["post_burn_throat_erosion_mm"]),
        peak_chamber_pressure_Pa=float(row["peak_chamber_pressure_Pa"]),
        avg_chamber_pressure_Pa=float(row["avg_chamber_pressure_Pa"]),
        burn_duration_s=float(row["burn_duration_s"]),
        total_impulse_Ns=float(row["total_impulse_Ns"]),
        external_thermocouple_peak_K=float(row["external_thermocouple_peak_K"]),
        chamber_l_star_m=float(row["chamber_l_star_m"]),
        expansion_ratio=float(row["expansion_ratio"]),
        kn_avg=float(row["kn_avg"]),
        flame_temp_K=float(row["flame_temp_K"]),
        nozzle_melt_temp_K=float(row["nozzle_melt_temp_K"]),
        c_star_ideal_m_s=float(row["c_star_ideal_m_s"]),
        c_star_measured_m_s=float(row["c_star_measured_m_s"]),
        measured_eta_c_star=float(row["measured_eta_c_star"]),
        groove_depth_m=float(row["groove_depth_m"]),
        groove_fillet_m=float(row["groove_fillet_m"]),
        casing_wall_thickness_m=float(row["casing_wall_thickness_m"]),
        measured_hoop_strain=float(row["measured_hoop_strain"]),
        hydrostatic_proof_pressure_Pa=float(row["hydrostatic_proof_pressure_Pa"]),
        measured_stress_concentration_kt=float(row["measured_stress_concentration_kt"]),
        soot_slag_deposition=bool(row["soot_slag_deposition"]),
        oring_scorching=bool(row["oring_scorching"]),
        machining_tolerance_dev_mm=float(row["machining_tolerance_dev_mm"]),
        inspection_notes=str(row["inspection_notes"]),
    )


def _law_from_row(row: sqlite3.Row) -> DiscoveredPhysicalLaw:
    coeffs_raw = json.loads(str(row["coefficients_json"]))
    pi_raw = json.loads(str(row["pi_groups_used_json"]))
    return DiscoveredPhysicalLaw(
        law_id=str(row["law_id"]),
        updated_at_utc=str(row["updated_at_utc"]),
        law_name=str(row["law_name"]),
        target_symbol=str(row["target_symbol"]),
        target_units=str(row["target_units"]),
        sympy_expr=str(row["sympy_expr"]),
        latex_equation=str(row["latex_equation"]),
        unicode_equation=str(row["unicode_equation"]),
        coefficients={str(k): float(v) for k, v in coeffs_raw.items()},
        pi_groups_used=tuple(str(x) for x in pi_raw),
        r_squared=float(row["r_squared"]),
        rmse=float(row["rmse"]),
        sample_count=int(row["sample_count"]),
        regression_method=str(row["regression_method"]),
        is_active=bool(row["is_active"]),
    )


def record_experimental_entry(
    entry: ExperimentalEntry,
    *,
    db_path: str | os.PathLike[str] | None = None,
    auto_discover: bool = True,
) -> tuple[ExperimentalEntry, EmpiricalLawBundle]:
    """Persist an experimental observation to SQLite3 and optionally update symbolic laws."""
    path = init_empirical_tables(db_path)
    pi_groups = compute_buckingham_pi_groups(entry)
    with _connect_wal(path) as conn:
        conn.execute(
            """
            INSERT INTO experimental_observations (
                entry_id, design_run_id, created_at_utc, propellant_id,
                casing_material_id, nozzle_material_id, measured_grain_mass_kg,
                measured_grain_density_kg_m3, throat_diameter_initial_m,
                post_burn_throat_erosion_mm, peak_chamber_pressure_Pa,
                avg_chamber_pressure_Pa, burn_duration_s, total_impulse_Ns,
                external_thermocouple_peak_K, chamber_l_star_m, expansion_ratio,
                kn_avg, flame_temp_K, nozzle_melt_temp_K, c_star_ideal_m_s,
                c_star_measured_m_s, measured_eta_c_star, groove_depth_m,
                groove_fillet_m, casing_wall_thickness_m, measured_hoop_strain,
                hydrostatic_proof_pressure_Pa, measured_stress_concentration_kt,
                soot_slag_deposition, oring_scorching, machining_tolerance_dev_mm,
                inspection_notes, pi_groups_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entry_id) DO UPDATE SET
                design_run_id=excluded.design_run_id,
                created_at_utc=excluded.created_at_utc,
                propellant_id=excluded.propellant_id,
                casing_material_id=excluded.casing_material_id,
                nozzle_material_id=excluded.nozzle_material_id,
                measured_grain_mass_kg=excluded.measured_grain_mass_kg,
                measured_grain_density_kg_m3=excluded.measured_grain_density_kg_m3,
                throat_diameter_initial_m=excluded.throat_diameter_initial_m,
                post_burn_throat_erosion_mm=excluded.post_burn_throat_erosion_mm,
                peak_chamber_pressure_Pa=excluded.peak_chamber_pressure_Pa,
                avg_chamber_pressure_Pa=excluded.avg_chamber_pressure_Pa,
                burn_duration_s=excluded.burn_duration_s,
                total_impulse_Ns=excluded.total_impulse_Ns,
                external_thermocouple_peak_K=excluded.external_thermocouple_peak_K,
                chamber_l_star_m=excluded.chamber_l_star_m,
                expansion_ratio=excluded.expansion_ratio,
                kn_avg=excluded.kn_avg,
                flame_temp_K=excluded.flame_temp_K,
                nozzle_melt_temp_K=excluded.nozzle_melt_temp_K,
                c_star_ideal_m_s=excluded.c_star_ideal_m_s,
                c_star_measured_m_s=excluded.c_star_measured_m_s,
                measured_eta_c_star=excluded.measured_eta_c_star,
                groove_depth_m=excluded.groove_depth_m,
                groove_fillet_m=excluded.groove_fillet_m,
                casing_wall_thickness_m=excluded.casing_wall_thickness_m,
                measured_hoop_strain=excluded.measured_hoop_strain,
                hydrostatic_proof_pressure_Pa=excluded.hydrostatic_proof_pressure_Pa,
                measured_stress_concentration_kt=excluded.measured_stress_concentration_kt,
                soot_slag_deposition=excluded.soot_slag_deposition,
                oring_scorching=excluded.oring_scorching,
                machining_tolerance_dev_mm=excluded.machining_tolerance_dev_mm,
                inspection_notes=excluded.inspection_notes,
                pi_groups_json=excluded.pi_groups_json
            """,
            (
                entry.entry_id,
                entry.design_run_id,
                entry.created_at_utc,
                entry.propellant_id,
                entry.casing_material_id,
                entry.nozzle_material_id,
                entry.measured_grain_mass_kg,
                entry.measured_grain_density_kg_m3,
                entry.throat_diameter_initial_m,
                entry.post_burn_throat_erosion_mm,
                entry.peak_chamber_pressure_Pa,
                entry.avg_chamber_pressure_Pa,
                entry.burn_duration_s,
                entry.total_impulse_Ns,
                entry.external_thermocouple_peak_K,
                entry.chamber_l_star_m,
                entry.expansion_ratio,
                entry.kn_avg,
                entry.flame_temp_K,
                entry.nozzle_melt_temp_K,
                entry.c_star_ideal_m_s,
                entry.c_star_measured_m_s,
                entry.measured_eta_c_star,
                entry.groove_depth_m,
                entry.groove_fillet_m,
                entry.casing_wall_thickness_m,
                entry.measured_hoop_strain,
                entry.hydrostatic_proof_pressure_Pa,
                entry.measured_stress_concentration_kt,
                1 if entry.soot_slag_deposition else 0,
                1 if entry.oring_scorching else 0,
                entry.machining_tolerance_dev_mm,
                entry.inspection_notes,
                json.dumps(pi_groups.to_dict()),
            ),
        )
        conn.commit()

    if auto_discover:
        bundle = discover_physical_laws(db_path=path)
    else:
        existing = load_active_empirical_laws(db_path=path)
        obs = list_experimental_observations(db_path=path, limit=5000)
        bundle = (
            existing
            if existing is not None
            else EmpiricalLawBundle(
                throat_erosion=None,
                discharge_efficiency=None,
                stress_concentration=None,
                thermal_biot_soak=None,
                observation_count=len(obs),
                memory_db_path=path,
            )
        )
    return entry, bundle


def list_experimental_observations(
    *,
    design_run_id: str | None = None,
    limit: int = 100,
    db_path: str | os.PathLike[str] | None = None,
) -> list[ExperimentalEntry]:
    """Query stored manual experimental observations newest-first."""
    path = _resolve_db_path(db_path)
    if not path.exists():
        return []
    with _connect_wal(path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='experimental_observations'"
        ).fetchone()
        if exists is None:
            return []
        if design_run_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM experimental_observations
                WHERE design_run_id = ?
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (design_run_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM experimental_observations
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [_entry_from_row(r) for r in rows]


def _fit_power_law_hybrid(
    x_mat: FloatArray,
    y_vec: FloatArray,
    *,
    bounds_lo: FloatArray,
    bounds_hi: FloatArray,
    default_params: FloatArray,
) -> tuple[FloatArray, str]:
    """Fit ``y = C * prod(x_j ** alpha_j)`` via log-space LassoCV + bounded ``curve_fit``.

    Uses ``LassoCV`` in log space when ``n >= 5`` to perform sparse screening on the
    Buckingham-Pi exponents, or lightly regularized ridge least squares when ``n < 5``,
    followed by nonlinear ``scipy.optimize.curve_fit`` in natural physical units.
    """
    n_samples, n_features = x_mat.shape
    x_safe = np.maximum(1.0e-12, x_mat)
    y_safe = np.maximum(1.0e-9, y_vec)

    # 1. Initial linear/sparse estimate in log-log space
    log_x = np.log(x_safe)
    log_y = np.log(y_safe)

    x_std = np.std(log_x, axis=0)
    active_cols = x_std > 1.0e-9
    alpha_init = default_params[1:].copy()
    method_tag = "LassoCV_Log + curve_fit_TRF"

    if n_samples >= 5 and np.any(active_cols):
        cv_folds = min(5, n_samples)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso = LassoCV(cv=cv_folds, max_iter=4000, random_state=42)
            lasso.fit(log_x, log_y)
        est_c = math.exp(float(np.clip(lasso.intercept_, -25.0, 25.0)))
        est_alphas = np.asarray(lasso.coef_, dtype=np.float64)
        p0 = np.concatenate(([est_c], est_alphas))
    else:
        method_tag = "RidgeLog + curve_fit_TRF"
        design = np.column_stack((np.ones(n_samples, dtype=np.float64), log_x))
        reg = np.eye(n_features + 1, dtype=np.float64) * 1.0e-4
        reg[0, 0] = 0.0
        beta = np.linalg.solve(design.T @ design + reg, design.T @ log_y)
        p0 = np.concatenate(([math.exp(float(np.clip(beta[0], -25.0, 25.0)))], beta[1:]))
        if not np.all(np.isfinite(p0)):
            p0 = np.concatenate(([float(default_params[0])], alpha_init))

    p0 = np.clip(p0, bounds_lo + 1.0e-9, bounds_hi - 1.0e-9)

    # 2. Nonlinear TRF refinement directly on untransformed y residual
    def _model(xdata: FloatArray, *params: float) -> FloatArray:
        c_val = params[0]
        exps = np.asarray(params[1:], dtype=np.float64)
        # xdata has shape (n_features, n_samples)
        prod_term = np.ones(xdata.shape[1], dtype=np.float64)
        for j in range(n_features):
            prod_term *= np.power(np.maximum(1.0e-12, xdata[j]), exps[j])
        return np.asarray(c_val * prod_term, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        popt, _ = curve_fit(
            _model,
            x_safe.T,
            y_safe,
            p0=p0,
            bounds=(bounds_lo, bounds_hi),
            maxfev=8000,
        )
    return np.asarray(popt, dtype=np.float64), method_tag


def _regression_metrics(y_true: FloatArray, y_pred: FloatArray) -> tuple[float, float]:
    resid = y_true - y_pred
    rmse = float(math.sqrt(float(np.mean(resid * resid))))
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot <= 1.0e-14:
        r2 = 1.0 if ss_res <= 1.0e-12 else 0.0
    else:
        r2 = float(max(-1.0, min(1.0, 1.0 - (ss_res / ss_tot))))
    return r2, rmse


def _build_throat_erosion_law(
    entries: list[ExperimentalEntry],
    now_iso: str,
) -> DiscoveredPhysicalLaw:
    pc_mpa = np.array([e.peak_chamber_pressure_Pa * 1.0e-6 for e in entries], dtype=np.float64)
    tb = np.array([e.burn_duration_s for e in entries], dtype=np.float64)
    t_ratio = np.array(
        [e.flame_temp_K / max(300.0, e.nozzle_melt_temp_K) for e in entries],
        dtype=np.float64,
    )
    y_dr_mm = np.array(
        [max(1.0e-4, e.post_burn_throat_erosion_mm) for e in entries], dtype=np.float64
    )

    x_mat = np.column_stack((pc_mpa, tb, t_ratio))
    lo = np.array([1.0e-6, 0.0, 0.0, 0.0], dtype=np.float64)
    hi = np.array([50.0, 3.0, 2.5, 6.0], dtype=np.float64)
    p0 = np.array([0.04, 0.8, 0.9, 1.5], dtype=np.float64)

    popt, method = _fit_power_law_hybrid(
        x_mat, y_dr_mm, bounds_lo=lo, bounds_hi=hi, default_params=p0
    )
    c_mpa, a_exp, b_exp, c_exp = (float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3]))
    # Convert coefficient from MPa normalization into strict coherent SI Pa units:
    c1_si = c_mpa * math.pow(1.0e-6, a_exp)

    y_pred = np.array(
        [
            c1_si * (e.peak_chamber_pressure_Pa**a_exp) * (e.burn_duration_s**b_exp) * (r**c_exp)
            for e, r in zip(entries, t_ratio, strict=True)
        ],
        dtype=np.float64,
    )
    r2, rmse = _regression_metrics(
        np.array([e.post_burn_throat_erosion_mm for e in entries], dtype=np.float64),
        y_pred,
    )

    p_sym = sp.Symbol("P_c", real=True, positive=True)
    t_sym = sp.Symbol("t_b", real=True, positive=True)
    tc_sym = sp.Symbol("T_c", real=True, positive=True)
    tm_sym = sp.Symbol("T_melt", real=True, positive=True)

    expr = (
        sp.Float(c1_si, 6)
        * (p_sym ** sp.Float(a_exp, 4))
        * (t_sym ** sp.Float(b_exp, 4))
        * ((tc_sym / tm_sym) ** sp.Float(c_exp, 4))
    )
    latex_eq = (
        rf"\Delta r_t = {c_mpa:.4g} \cdot \left(\frac{{P_c}}{{10^6}}\right)^{{{a_exp:.3f}}}"
        rf" \cdot t_b^{{{b_exp:.3f}}} \cdot \left(\frac{{T_c}}{{T_{{\mathrm{{melt}}}}}}\right)"
        rf"^{{{c_exp:.3f}}}\;[\mathrm{{mm}}]"
    )
    unicode_eq = (
        f"Δr_t = {c_mpa:.4g} · (P_c/1e6)^{a_exp:.3f} · t_b^{b_exp:.3f} · "
        f"(T_c / T_melt)^{c_exp:.3f}  [mm]"
    )

    return DiscoveredPhysicalLaw(
        law_id="throat_erosion",
        updated_at_utc=now_iso,
        law_name="Thermochemical Nozzle Throat Erosion Law",
        target_symbol="Δr_t",
        target_units="mm",
        sympy_expr=str(expr),
        latex_equation=latex_eq,
        unicode_equation=unicode_eq,
        coefficients={"C_1_SI": c1_si, "C_1_MPa": c_mpa, "a": a_exp, "b": b_exp, "c": c_exp},
        pi_groups_used=("Tc_over_Tmelt", "P_c / P_ref", "t_b"),
        r_squared=r2,
        rmse=rmse,
        sample_count=len(entries),
        regression_method=method,
        is_active=True,
    )


def _build_discharge_efficiency_law(
    entries: list[ExperimentalEntry],
    pis: list[BuckinghamPiGroups],
    now_iso: str,
) -> DiscoveredPhysicalLaw:
    # Loss = 1 - eta_c* = C2 * (L*/Dt)^(-d) * Re^(-e)
    inv_l_dt = np.array([1.0 / max(1.0, p.L_star_over_Dt) for p in pis], dtype=np.float64)
    inv_re = np.array([1.0 / max(500.0, p.Re) for p in pis], dtype=np.float64)
    y_loss = np.array(
        [max(1.0e-4, 1.0 - min(0.9995, e.measured_eta_c_star)) for e in entries],
        dtype=np.float64,
    )

    x_mat = np.column_stack((inv_l_dt, inv_re))
    lo = np.array([1.0e-4, 0.0, 0.0], dtype=np.float64)
    hi = np.array([500.0, 2.5, 1.0], dtype=np.float64)
    p0 = np.array([0.85, 0.45, 0.12], dtype=np.float64)

    popt, method = _fit_power_law_hybrid(
        x_mat, y_loss, bounds_lo=lo, bounds_hi=hi, default_params=p0
    )
    c2, d_exp, e_exp = (float(popt[0]), float(popt[1]), float(popt[2]))

    eta_pred = np.array(
        [
            1.0 - c2 * (max(1.0, p.L_star_over_Dt) ** (-d_exp)) * (max(500.0, p.Re) ** (-e_exp))
            for p in pis
        ],
        dtype=np.float64,
    )
    eta_true = np.array([e.measured_eta_c_star for e in entries], dtype=np.float64)
    r2, rmse = _regression_metrics(eta_true, eta_pred)

    l_sym = sp.Symbol("L_star_over_Dt", real=True, positive=True)
    re_sym = sp.Symbol("Re", real=True, positive=True)
    expr = 1 - sp.Float(c2, 6) * (l_sym ** (-sp.Float(d_exp, 4))) * (
        re_sym ** (-sp.Float(e_exp, 4))
    )
    latex_eq = (
        rf"\eta_{{c^*}} = 1 - {c2:.4g} \cdot (L^*/D_t)^{{-{d_exp:.3f}}}"
        rf" \cdot Re^{{-{e_exp:.3f}}}"
    )
    unicode_eq = f"η_c* = 1 - {c2:.4g} · (L*/D_t)^(-{d_exp:.3f}) · Re^(-{e_exp:.3f})"

    return DiscoveredPhysicalLaw(
        law_id="discharge_efficiency",
        updated_at_utc=now_iso,
        law_name="Characteristic Velocity Efficiency Law",
        target_symbol="η_c*",
        target_units="-",
        sympy_expr=str(expr),
        latex_equation=latex_eq,
        unicode_equation=unicode_eq,
        coefficients={"C_2": c2, "d": d_exp, "e": e_exp},
        pi_groups_used=("L_star_over_Dt", "Re"),
        r_squared=r2,
        rmse=rmse,
        sample_count=len(entries),
        regression_method=method,
        is_active=True,
    )


def _build_stress_concentration_law(
    entries: list[ExperimentalEntry],
    now_iso: str,
) -> DiscoveredPhysicalLaw:
    # K_t - 1 = C3 * (d_groove / r_fillet)^p * (d_groove / t_wall)^q
    dg_over_rf = np.array(
        [e.groove_depth_m / max(2.0e-5, e.groove_fillet_m) for e in entries],
        dtype=np.float64,
    )
    dg_over_tw = np.array(
        [e.groove_depth_m / max(2.0e-4, e.casing_wall_thickness_m) for e in entries],
        dtype=np.float64,
    )
    y_excess = np.array(
        [max(1.0e-3, e.measured_stress_concentration_kt - 1.0) for e in entries],
        dtype=np.float64,
    )

    x_mat = np.column_stack((dg_over_rf, dg_over_tw))
    lo = np.array([1.0e-4, 0.0, 0.0], dtype=np.float64)
    hi = np.array([25.0, 1.5, 1.5], dtype=np.float64)
    p0 = np.array([0.45, 0.55, 0.30], dtype=np.float64)

    popt, method = _fit_power_law_hybrid(
        x_mat, y_excess, bounds_lo=lo, bounds_hi=hi, default_params=p0
    )
    c3, p_exp, q_exp = (float(popt[0]), float(popt[1]), float(popt[2]))

    kt_true = np.array([e.measured_stress_concentration_kt for e in entries], dtype=np.float64)
    kt_pred = 1.0 + c3 * np.power(dg_over_rf, p_exp) * np.power(dg_over_tw, q_exp)
    r2, rmse = _regression_metrics(kt_true, kt_pred)

    dg_sym = sp.Symbol("d_groove", real=True, positive=True)
    rf_sym = sp.Symbol("r_fillet", real=True, positive=True)
    tw_sym = sp.Symbol("t_wall", real=True, positive=True)
    expr = 1 + sp.Float(c3, 6) * ((dg_sym / rf_sym) ** sp.Float(p_exp, 4)) * (
        (dg_sym / tw_sym) ** sp.Float(q_exp, 4)
    )
    latex_eq = (
        rf"K_t = 1 + {c3:.4g} \cdot \left(\frac{{d_g}}{{r_f}}\right)^{{{p_exp:.3f}}}"
        rf" \cdot \left(\frac{{d_g}}{{t_w}}\right)^{{{q_exp:.3f}}}"
    )
    unicode_eq = f"K_t = 1 + {c3:.4g} · (d_g / r_f)^{p_exp:.3f} · (d_g / t_w)^{q_exp:.3f}"

    return DiscoveredPhysicalLaw(
        law_id="stress_concentration",
        updated_at_utc=now_iso,
        law_name="Calibrated Hydrostatic Stress Concentration Law",
        target_symbol="K_t",
        target_units="-",
        sympy_expr=str(expr),
        latex_equation=latex_eq,
        unicode_equation=unicode_eq,
        coefficients={"C_3": c3, "p": p_exp, "q": q_exp},
        pi_groups_used=("groove_aspect_d_over_r", "d_groove / t_wall"),
        r_squared=r2,
        rmse=rmse,
        sample_count=len(entries),
        regression_method=method,
        is_active=True,
    )


def _build_thermal_biot_law(
    entries: list[ExperimentalEntry],
    pis: list[BuckinghamPiGroups],
    now_iso: str,
) -> DiscoveredPhysicalLaw:
    # Observed thermal soak convection multiplier relative to baseline Bi soak model
    bi_arr = np.array([max(1.0e-4, p.Bi) for p in pis], dtype=np.float64)
    pr_arr = np.array([max(0.2, p.Pr) for p in pis], dtype=np.float64)
    y_scale = np.array(
        [
            min(
                1.50,
                max(
                    0.65,
                    (e.external_thermocouple_peak_K - 293.15)
                    / max(15.0, _baseline_soak_temp_K(p.Bi, e.burn_duration_s) - 293.15),
                ),
            )
            for e, p in zip(entries, pis, strict=True)
        ],
        dtype=np.float64,
    )

    x_mat = np.column_stack((bi_arr, pr_arr))
    lo = np.array([0.2, -1.0, -1.0], dtype=np.float64)
    hi = np.array([5.0, 1.0, 1.0], dtype=np.float64)
    p0 = np.array([1.0, 0.05, 0.0], dtype=np.float64)

    popt, method = _fit_power_law_hybrid(
        x_mat, y_scale, bounds_lo=lo, bounds_hi=hi, default_params=p0
    )
    c4, m_exp, k_exp = (float(popt[0]), float(popt[1]), float(popt[2]))

    y_pred = c4 * np.power(bi_arr, m_exp) * np.power(pr_arr, k_exp)
    r2, rmse = _regression_metrics(y_scale, y_pred)

    bi_sym = sp.Symbol("Bi", real=True, positive=True)
    pr_sym = sp.Symbol("Pr", real=True, positive=True)
    expr = sp.Float(c4, 6) * (bi_sym ** sp.Float(m_exp, 4)) * (pr_sym ** sp.Float(k_exp, 4))
    latex_eq = (
        rf"\Phi_{{h_g}} = {c4:.4g} \cdot \mathrm{{Bi}}^{{{m_exp:.3f}}}"
        rf" \cdot \mathrm{{Pr}}^{{{k_exp:.3f}}}"
    )
    unicode_eq = f"Φ_hg = {c4:.4g} · Bi^{m_exp:.3f} · Pr^{k_exp:.3f}"

    return DiscoveredPhysicalLaw(
        law_id="thermal_biot_soak",
        updated_at_utc=now_iso,
        law_name="Biot-Number Convective Thermal Soak Calibration Law",
        target_symbol="Φ_hg",
        target_units="-",
        sympy_expr=str(expr),
        latex_equation=latex_eq,
        unicode_equation=unicode_eq,
        coefficients={"C_4": c4, "m": m_exp, "k": k_exp},
        pi_groups_used=("Bi", "Pr"),
        r_squared=r2,
        rmse=rmse,
        sample_count=len(entries),
        regression_method=method,
        is_active=True,
    )


def discover_physical_laws(
    db_path: str | os.PathLike[str] | None = None,
    *,
    min_samples: int = 3,
) -> EmpiricalLawBundle:
    """Fit Buckingham-Pi symbolic laws from stored experimental observations & persist them."""
    path = init_empirical_tables(db_path)
    entries = list_experimental_observations(db_path=path, limit=5000)
    if len(entries) < min_samples:
        existing = load_active_empirical_laws(db_path=path)
        if existing is not None:
            return EmpiricalLawBundle(
                throat_erosion=existing.throat_erosion,
                discharge_efficiency=existing.discharge_efficiency,
                stress_concentration=existing.stress_concentration,
                thermal_biot_soak=existing.thermal_biot_soak,
                observation_count=len(entries),
                memory_db_path=path,
            )
        return EmpiricalLawBundle(
            throat_erosion=None,
            discharge_efficiency=None,
            stress_concentration=None,
            thermal_biot_soak=None,
            observation_count=len(entries),
            memory_db_path=path,
        )

    pis = [compute_buckingham_pi_groups(e) for e in entries]
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()

    law_erosion = _build_throat_erosion_law(entries, now_iso)
    law_eta = _build_discharge_efficiency_law(entries, pis, now_iso)
    law_kt = _build_stress_concentration_law(entries, now_iso)
    law_biot = _build_thermal_biot_law(entries, pis, now_iso)

    laws = (law_erosion, law_eta, law_kt, law_biot)
    with _connect_wal(path) as conn:
        for law in laws:
            conn.execute(
                """
                INSERT INTO discovered_symbolic_laws (
                    law_id, updated_at_utc, law_name, target_symbol, target_units,
                    sympy_expr, latex_equation, unicode_equation, coefficients_json,
                    pi_groups_used_json, r_squared, rmse, sample_count,
                    regression_method, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(law_id) DO UPDATE SET
                    updated_at_utc=excluded.updated_at_utc,
                    law_name=excluded.law_name,
                    target_symbol=excluded.target_symbol,
                    target_units=excluded.target_units,
                    sympy_expr=excluded.sympy_expr,
                    latex_equation=excluded.latex_equation,
                    unicode_equation=excluded.unicode_equation,
                    coefficients_json=excluded.coefficients_json,
                    pi_groups_used_json=excluded.pi_groups_used_json,
                    r_squared=excluded.r_squared,
                    rmse=excluded.rmse,
                    sample_count=excluded.sample_count,
                    regression_method=excluded.regression_method,
                    is_active=excluded.is_active
                """,
                (
                    law.law_id,
                    law.updated_at_utc,
                    law.law_name,
                    law.target_symbol,
                    law.target_units,
                    law.sympy_expr,
                    law.latex_equation,
                    law.unicode_equation,
                    json.dumps(dict(law.coefficients)),
                    json.dumps(list(law.pi_groups_used)),
                    law.r_squared,
                    law.rmse,
                    law.sample_count,
                    law.regression_method,
                    1 if law.is_active else 0,
                ),
            )
        conn.commit()

    return EmpiricalLawBundle(
        throat_erosion=law_erosion,
        discharge_efficiency=law_eta,
        stress_concentration=law_kt,
        thermal_biot_soak=law_biot,
        observation_count=len(entries),
        memory_db_path=path,
    )


def load_active_empirical_laws(
    db_path: str | os.PathLike[str] | None = None,
) -> EmpiricalLawBundle | None:
    """Fast-path read of active symbolic laws from SQLite3 without creating an empty DB."""
    path = _resolve_db_path(db_path)
    if not path.exists():
        return None
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='discovered_symbolic_laws'"
        ).fetchone()
        if tbl is None:
            return None
        rows = conn.execute("SELECT * FROM discovered_symbolic_laws WHERE is_active = 1").fetchall()
        if not rows:
            return None
        obs_row = conn.execute("SELECT COUNT(*) AS cnt FROM experimental_observations").fetchone()
        obs_cnt = int(obs_row["cnt"]) if obs_row is not None else 0

    by_id = {str(r["law_id"]): _law_from_row(r) for r in rows}
    return EmpiricalLawBundle(
        throat_erosion=by_id.get("throat_erosion"),
        discharge_efficiency=by_id.get("discharge_efficiency"),
        stress_concentration=by_id.get("stress_concentration"),
        thermal_biot_soak=by_id.get("thermal_biot_soak"),
        observation_count=obs_cnt,
        memory_db_path=path,
    )
