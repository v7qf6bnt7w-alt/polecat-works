"""Static test-stand telemetry ingestion, Butterworth filtering, and ballistic calibration.

Closes the loop between physical static-fire hardware runs and the 1D internal
ballistics solver (:mod:`polecat_rt.solvers.ballistics_1d`):

1. **Sensor Log Ingestion (:func:`ingest_static_fire_csv`):**
   Parses noisy test-stand CSV telemetry (``timestamp_s``,
   ``chamber_pressure_bar``, ``thrust_N``) with :mod:`pandas`, converts pressure
   to strict SI Pascals (``1 bar = 1e5 Pa``), and applies a zero-phase
   Butterworth low-pass filter (:func:`scipy.signal.butter` +
   :func:`scipy.signal.filtfilt`) to strip high-frequency structural vibration
   without distorting ignition or tail-off transients.
2. **Automated Burn Window & Metrics Extraction (:func:`extract_burn_window_and_metrics`):**
   Detects ignition (``t_0``) and burnout (``t_b``), integrates delivered
   ``total_impulse_Ns`` and pressure integral ``int(P_c dt)``, and computes
   experimental ``c_star_exp = (integral(P_c dt) * A_t) / m_propellant_actual``
   and ``eta_c_star = c_star_exp / c_star_ideal``.
3. **Parameter Calibration (:func:`calibrate_from_static_fire`):**
   Fits updated propellant ballistic coefficients (``a_calibrated``,
   ``n_calibrated``) and ``eta_c_star`` using
   :func:`scipy.optimize.least_squares` so the simulated ``P_c(t)`` and ``F(t)``
   trajectories minimize RMSE against the filtered test-stand telemetry.
4. **Database Versioning (:func:`get_calibration_history`):**
   Persists the calibration audit record (before/after RMSE, experimental metrics,
   and calibrated parameters) to SQLite3 under a timestamped
   ``calibration_version`` tag and updates the active propellant table so future
   engine generations automatically inherit real-world hardware accuracy.
"""

from __future__ import annotations

import datetime
import math
import os
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

from polecat_rt.config import (
    EngineState,
    GrainGeometry,
    PropellantId,
)
from polecat_rt.database import (
    clear_cache,
    ensure_database,
    get_propellant_props,
    resolve_db_path,
)
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    Ballistics1DSolution,
    bates_burning_area_m2,
    bates_propellant_volume_m3,
    size_nozzle,
)

__all__ = [
    "BAR_TO_PA",
    "CALIBRATION_SCHEMA_SQL",
    "REQUIRED_CSV_COLUMNS",
    "BurnWindowMetrics",
    "CalibrationResult",
    "FilteredStaticFireLog",
    "calibrate_from_static_fire",
    "extract_burn_window_and_metrics",
    "generate_synthetic_static_fire_csv",
    "get_calibration_history",
    "ingest_static_fire_csv",
]

# --------------------------------------------------------------------------- #
# Constants (strict SI)
# --------------------------------------------------------------------------- #
BAR_TO_PA: Final[float] = 1.0e5
REQUIRED_CSV_COLUMNS: Final[tuple[str, str, str]] = (
    "timestamp_s",
    "chamber_pressure_bar",
    "thrust_N",
)
_REF_PRESSURE_PA: Final[float] = 5.0e6

FloatArray = npt.NDArray[np.float64]

CALIBRATION_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS propellant_calibrations (
    calibration_version        TEXT PRIMARY KEY,
    propellant_id              TEXT NOT NULL
                               REFERENCES propellants (propellant_id) ON DELETE CASCADE,
    timestamp_utc              TEXT NOT NULL,
    t_ignition_s               REAL NOT NULL CHECK (t_ignition_s >= 0),
    t_burnout_s                REAL NOT NULL CHECK (t_burnout_s > t_ignition_s),
    burn_duration_s            REAL NOT NULL CHECK (burn_duration_s > 0),
    total_impulse_Ns           REAL NOT NULL CHECK (total_impulse_Ns > 0),
    propellant_mass_actual_kg  REAL NOT NULL CHECK (propellant_mass_actual_kg > 0),
    throat_area_m2             REAL NOT NULL CHECK (throat_area_m2 > 0),
    c_star_ideal_m_s           REAL NOT NULL CHECK (c_star_ideal_m_s > 0),
    c_star_exp_m_s             REAL NOT NULL CHECK (c_star_exp_m_s > 0),
    a_prior                    REAL NOT NULL CHECK (a_prior > 0),
    n_prior                    REAL NOT NULL CHECK (n_prior > -1 AND n_prior < 1),
    eta_c_star_prior           REAL NOT NULL CHECK (eta_c_star_prior > 0 AND eta_c_star_prior <= 1),
    a_calibrated               REAL NOT NULL CHECK (a_calibrated > 0),
    n_calibrated               REAL NOT NULL CHECK (n_calibrated > -1 AND n_calibrated < 1),
    eta_c_star_calibrated      REAL NOT NULL
                               CHECK (eta_c_star_calibrated > 0 AND eta_c_star_calibrated <= 1.2),
    eta_nozzle_calibrated      REAL NOT NULL
                               CHECK (eta_nozzle_calibrated > 0 AND eta_nozzle_calibrated <= 1.2),
    pressure_rmse_before_Pa    REAL NOT NULL CHECK (pressure_rmse_before_Pa >= 0),
    pressure_rmse_after_Pa     REAL NOT NULL CHECK (pressure_rmse_after_Pa >= 0),
    thrust_rmse_before_N       REAL NOT NULL CHECK (thrust_rmse_before_N >= 0),
    thrust_rmse_after_N        REAL NOT NULL CHECK (thrust_rmse_after_N >= 0)
) STRICT;
"""


# --------------------------------------------------------------------------- #
# Data records (strict SI)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FilteredStaticFireLog:
    """Ingested and Butterworth low-pass-filtered static test-stand telemetry (SI units)."""

    timestamp_s: FloatArray
    raw_chamber_pressure_Pa: FloatArray
    raw_thrust_N: FloatArray
    filtered_chamber_pressure_Pa: FloatArray
    filtered_thrust_N: FloatArray
    sample_rate_hz: float
    cutoff_frequency_hz: float
    filter_order: int


@dataclass(frozen=True, slots=True)
class BurnWindowMetrics:
    """Detected ignition/burnout window and experimental ballistic metrics (SI units)."""

    t_0_s: float
    t_b_s: float
    burn_duration_s: float
    burn_time_s: FloatArray
    window_pressure_Pa: FloatArray
    window_thrust_N: FloatArray
    pressure_integral_Pa_s: float
    total_impulse_Ns: float
    avg_pressure_Pa: float
    max_pressure_Pa: float
    avg_thrust_N: float
    max_thrust_N: float
    propellant_mass_actual_kg: float
    throat_area_m2: float
    c_star_ideal_m_s: float
    c_star_exp_m_s: float
    eta_c_star_exp: float
    C_f_exp: float

    @property
    def t_0(self) -> float:
        return self.t_0_s

    @property
    def t_b(self) -> float:
        return self.t_b_s

    @property
    def c_star_exp(self) -> float:
        return self.c_star_exp_m_s

    @property
    def eta_c_star(self) -> float:
        return self.eta_c_star_exp


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Fitted ballistic parameters, before/after RMSE audit, and DB version tag."""

    calibration_version: str
    propellant_id: PropellantId
    timestamp_utc: str
    metrics: BurnWindowMetrics
    a_prior: float
    n_prior: float
    eta_c_star_prior: float
    a_calibrated: float
    n_calibrated: float
    eta_c_star_calibrated: float
    eta_nozzle_calibrated: float
    pressure_rmse_before_Pa: float
    pressure_rmse_after_Pa: float
    thrust_rmse_before_N: float
    thrust_rmse_after_N: float
    simulated_pressure_before_Pa: FloatArray
    simulated_pressure_after_Pa: FloatArray
    simulated_thrust_before_N: FloatArray
    simulated_thrust_after_N: FloatArray

    @property
    def eta_c_star(self) -> float:
        return self.eta_c_star_calibrated


# --------------------------------------------------------------------------- #
# 1. Sensor Log Ingestion & Butterworth Low-Pass Filtering
# --------------------------------------------------------------------------- #
def ingest_static_fire_csv(
    csv_source: str | os.PathLike[str] | pd.DataFrame,
    *,
    cutoff_frequency_hz: float | None = 20.0,
    filter_order: int = 4,
) -> FilteredStaticFireLog:
    """Parse static test-stand CSV telemetry and apply a zero-phase Butterworth low-pass filter.

    Expected CSV columns:
        * ``timestamp_s`` - sample timestamp [s]
        * ``chamber_pressure_bar`` - gauge/chamber pressure [bar] (converted to Pa)
        * ``thrust_N`` - measured axial thrust [N]
    """
    if isinstance(csv_source, pd.DataFrame):
        df = csv_source.copy()
    else:
        path = Path(csv_source)
        if not path.is_file():
            raise FileNotFoundError(f"Static-fire CSV log not found: {path}")
        df = pd.read_csv(path)

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Static-fire CSV is missing required column(s): {missing}")
    if len(df) < 25:
        raise ValueError(f"Static-fire log must contain at least 25 samples, got {len(df)}")
    if filter_order < 1:
        raise ValueError(f"filter_order must be >= 1, got {filter_order}")

    t_arr: FloatArray = df["timestamp_s"].to_numpy(dtype=np.float64)
    p_raw_Pa: FloatArray = df["chamber_pressure_bar"].to_numpy(dtype=np.float64) * BAR_TO_PA
    f_raw_N: FloatArray = df["thrust_N"].to_numpy(dtype=np.float64)

    if not (
        np.all(np.isfinite(t_arr))
        and np.all(np.isfinite(p_raw_Pa))
        and np.all(np.isfinite(f_raw_N))
    ):
        raise ValueError("Static-fire CSV contains non-finite (NaN or inf) values")

    dt_arr = np.diff(t_arr)
    if np.any(dt_arr <= 0.0):
        raise ValueError("timestamp_s must be strictly monotonically increasing")

    median_dt = float(np.median(dt_arr))
    fs_hz = 1.0 / median_dt
    nyquist_hz = 0.5 * fs_hz

    effective_cutoff_hz = (
        min(cutoff_frequency_hz, 0.40 * fs_hz) if cutoff_frequency_hz is not None else 0.15 * fs_hz
    )
    if effective_cutoff_hz <= 0.0 or effective_cutoff_hz >= nyquist_hz:
        raise ValueError(
            f"Invalid cutoff_frequency_hz={effective_cutoff_hz} for sample_rate_hz={fs_hz}"
        )

    b, a = butter(filter_order, effective_cutoff_hz, btype="low", fs=fs_hz)
    p_filt_Pa: FloatArray = np.asarray(filtfilt(b, a, p_raw_Pa), dtype=np.float64)
    f_filt_N: FloatArray = np.asarray(filtfilt(b, a, f_raw_N), dtype=np.float64)

    return FilteredStaticFireLog(
        timestamp_s=t_arr,
        raw_chamber_pressure_Pa=p_raw_Pa,
        raw_thrust_N=f_raw_N,
        filtered_chamber_pressure_Pa=p_filt_Pa,
        filtered_thrust_N=f_filt_N,
        sample_rate_hz=fs_hz,
        cutoff_frequency_hz=effective_cutoff_hz,
        filter_order=filter_order,
    )


# --------------------------------------------------------------------------- #
# 2. Automated Burn Window & Experimental Ballistic Metrics Extraction
# --------------------------------------------------------------------------- #
def extract_burn_window_and_metrics(
    log: FilteredStaticFireLog,
    *,
    throat_area_m2: float,
    propellant_mass_actual_kg: float,
    c_star_ideal_m_s: float,
    ignition_threshold_fraction: float = 0.50,
) -> BurnWindowMetrics:
    """Detect ``t_0`` and ``t_b`` and compute ``total_impulse_Ns`` and ``c_star_exp``."""
    if throat_area_m2 <= 0.0:
        raise ValueError(f"throat_area_m2 must be positive, got {throat_area_m2}")
    if propellant_mass_actual_kg <= 0.0:
        raise ValueError(
            f"propellant_mass_actual_kg must be positive, got {propellant_mass_actual_kg}"
        )
    if c_star_ideal_m_s <= 0.0:
        raise ValueError(f"c_star_ideal_m_s must be positive, got {c_star_ideal_m_s}")
    if not (0.01 <= ignition_threshold_fraction <= 0.75):
        raise ValueError(
            "ignition_threshold_fraction must lie in [0.01, 0.75], "
            f"got {ignition_threshold_fraction}"
        )

    t = log.timestamp_s
    p = log.filtered_chamber_pressure_Pa
    f = log.filtered_thrust_N

    # Estimate pre-fire baseline from leading 5% of samples if below 10% of peak
    p_peak = float(np.max(p))
    if p_peak <= 0.0:
        raise ValueError("Filtered chamber pressure peak is non-positive")

    n_lead = max(3, len(p) // 20)
    lead_median = float(np.median(p[:n_lead]))
    baseline_Pa = lead_median if lead_median < 0.10 * p_peak else 0.0

    p_net = np.maximum(0.0, p - baseline_Pa)
    f_net = np.maximum(0.0, f)
    threshold_Pa = ignition_threshold_fraction * float(np.max(p_net))

    active_indices = np.nonzero(p_net >= threshold_Pa)[0]
    if active_indices.size < 5:
        raise ValueError("Failed to detect a valid burn window exceeding threshold")

    idx_start = int(active_indices[0])
    idx_end = int(active_indices[-1])

    t_0 = float(t[idx_start])
    t_b = float(t[idx_end])
    burn_duration = t_b - t_0
    if burn_duration <= 0.0:
        raise ValueError(f"Detected non-positive burn duration ({burn_duration} s)")

    # Integrate total impulse and pressure integral across the full active signal
    # (zero-phase Butterworth filtering preserves the time integral of the pulse).
    low_gate = 0.05 * float(np.max(p_net))
    pulse_indices = np.nonzero(p_net >= low_gate)[0]
    p_start = int(pulse_indices[0])
    p_end = int(pulse_indices[-1])
    pressure_integral = float(trapezoid(p_net[p_start : p_end + 1], t[p_start : p_end + 1]))
    total_impulse = float(trapezoid(f_net[p_start : p_end + 1], t[p_start : p_end + 1]))

    # Trim the zero-phase Butterworth step-response kernel width at both edges
    # so the quasi-steady window trajectory is free of filter step-ringing.
    edge_trim = min(
        (idx_end - idx_start) // 6,
        max(1, round(0.65 * log.sample_rate_hz / log.cutoff_frequency_hz)),
    )
    win_start = idx_start + edge_trim
    win_end = idx_end - edge_trim

    t_win: FloatArray = t[win_start : win_end + 1] - t_0
    p_win: FloatArray = p_net[win_start : win_end + 1]
    f_win: FloatArray = f_net[win_start : win_end + 1]

    c_star_exp = (pressure_integral * throat_area_m2) / propellant_mass_actual_kg
    eta_c_star_exp = c_star_exp / c_star_ideal_m_s
    c_f_exp = total_impulse / max(1.0e-9, pressure_integral * throat_area_m2)

    return BurnWindowMetrics(
        t_0_s=t_0,
        t_b_s=t_b,
        burn_duration_s=burn_duration,
        burn_time_s=t_win,
        window_pressure_Pa=p_win,
        window_thrust_N=f_win,
        pressure_integral_Pa_s=pressure_integral,
        total_impulse_Ns=total_impulse,
        avg_pressure_Pa=pressure_integral / burn_duration,
        max_pressure_Pa=float(np.max(p_win)),
        avg_thrust_N=total_impulse / burn_duration,
        max_thrust_N=float(np.max(f_win)),
        propellant_mass_actual_kg=propellant_mass_actual_kg,
        throat_area_m2=throat_area_m2,
        c_star_ideal_m_s=c_star_ideal_m_s,
        c_star_exp_m_s=c_star_exp,
        eta_c_star_exp=eta_c_star_exp,
        C_f_exp=c_f_exp,
    )


# --------------------------------------------------------------------------- #
# 3. 1D Forward Simulation & scipy.optimize.least_squares Calibration
# --------------------------------------------------------------------------- #
def _simulate_trajectories_on_grid(
    *,
    t_eval_s: FloatArray,
    burn_duration_target_s: float,
    grain: GrainGeometry,
    throat_area_m2: float,
    rho_p_kg_m3: float,
    burn_rate_coeff_a: float,
    pressure_exponent_n: float,
    c_star_ideal_m_s: float,
    eta_c_star: float,
    c_f: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Simulate ``P_c(t)`` and ``F(t)`` on ``t_eval_s`` and return ``(P_c, F, r_at_burnout)``."""
    r_o = 0.5 * grain.outer_diameter_m
    r_i0 = 0.5 * grain.core_diameter_m
    seg_len0 = grain.segment_length_m
    seg_count = grain.segment_count
    c_star_actual = eta_c_star * c_star_ideal_m_s

    def _ab_at(r_val: float) -> float:
        r_clamped = min(max(r_val, r_i0), math.nextafter(r_o, r_i0))
        return bates_burning_area_m2(
            r_clamped,
            outer_radius_m=r_o,
            initial_core_radius_m=r_i0,
            initial_segment_length_m=seg_len0,
            segment_count=seg_count,
            outer_surface_inhibited=grain.outer_surface_inhibited,
        )

    def _pc_at(r_val: float) -> float:
        ab = _ab_at(r_val)
        if ab <= 0.0:
            return 0.0
        base = (rho_p_kg_m3 * ab * burn_rate_coeff_a * c_star_actual) / throat_area_m2
        return math.pow(base, 1.0 / (1.0 - pressure_exponent_n))

    def ode_rhs(_t: float, y: FloatArray) -> list[float]:
        r_curr = float(y[0])
        pc = _pc_at(r_curr)
        if pc <= 0.0:
            return [0.0]
        return [burn_rate_coeff_a * math.pow(pc, pressure_exponent_n)]

    t_end = max(float(t_eval_s[-1]), burn_duration_target_s)
    sol = solve_ivp(
        ode_rhs,
        t_span=(0.0, t_end),
        y0=np.array([r_i0], dtype=np.float64),
        method="RK45",
        rtol=1.0e-7,
        atol=1.0e-9,
        dense_output=True,
    )
    r_unclipped = np.asarray(sol.sol(t_eval_s)[0], dtype=np.float64)
    r_end_unclipped = float(sol.sol(burn_duration_target_s)[0])

    pc_list: list[float] = []
    for r_val in r_unclipped:
        # Smooth tail-off roll-off if simulated web finishes early or late relative to t_eval_s
        if r_val <= r_o:
            pc_list.append(_pc_at(float(r_val)))
        else:
            over = (float(r_val) - r_o) / max(1.0e-6, r_o - r_i0)
            pc_list.append(_pc_at(r_o) * math.exp(-12.0 * over))

    pc_arr = np.asarray(pc_list, dtype=np.float64)
    f_arr = c_f * pc_arr * throat_area_m2
    return pc_arr, f_arr, r_end_unclipped


def _rmse(a: FloatArray, b: FloatArray) -> float:
    return float(np.sqrt(np.mean(np.square(a - b))))


def calibrate_from_static_fire(
    csv_source: str | os.PathLike[str] | pd.DataFrame,
    state_or_solution: EngineState | Ballistics1DSolution,
    *,
    cutoff_frequency_hz: float | None = 20.0,
    filter_order: int = 4,
    ignition_threshold_fraction: float = 0.50,
    propellant_mass_actual_kg: float | None = None,
    calibration_version: str | None = None,
    apply_to_propellants_table: bool = True,
    db_path: str | os.PathLike[str] | None = None,
) -> CalibrationResult:
    """Ingest static-fire CSV log, fit ``(a, n, eta_c_star)`` via ``least_squares``, and store."""
    if isinstance(state_or_solution, Ballistics1DSolution):
        state = state_or_solution.state
    else:
        state = state_or_solution

    if state.grain is None or state.nozzle is None:
        raise ValueError("EngineState must contain solved grain and nozzle geometry")

    req = state.requirements
    prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
    grain = state.grain
    throat_area_m2 = state.nozzle.throat_area_m2

    r_o = 0.5 * grain.outer_diameter_m
    r_i0 = 0.5 * grain.core_diameter_m
    initial_vol_m3 = bates_propellant_volume_m3(
        r_i0,
        outer_radius_m=r_o,
        initial_core_radius_m=r_i0,
        initial_segment_length_m=grain.segment_length_m,
        segment_count=grain.segment_count,
    )
    actual_mass_kg = (
        propellant_mass_actual_kg
        if propellant_mass_actual_kg is not None
        else initial_vol_m3 * prop_db.density_kg_m3
    )

    log = ingest_static_fire_csv(
        csv_source,
        cutoff_frequency_hz=cutoff_frequency_hz,
        filter_order=filter_order,
    )
    metrics = extract_burn_window_and_metrics(
        log,
        throat_area_m2=throat_area_m2,
        propellant_mass_actual_kg=actual_mass_kg,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        ignition_threshold_fraction=ignition_threshold_fraction,
    )

    # Compute nominal C_f_ideal and prior C_f from size_nozzle
    nozzle_nom = size_nozzle(
        design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
        target_avg_thrust_N=req.target_avg_thrust_N,
        gamma=prop_db.gamma,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=prop_db.eta_c_star,
        eta_nozzle=prop_db.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )

    a_prior = prop_db.burn_rate_coeff_a
    n_prior = prop_db.pressure_exponent_n
    eta_c_prior = prop_db.eta_c_star
    c_f_prior = nozzle_nom.C_f
    eta_nozzle_cal = min(1.15, max(0.50, metrics.C_f_exp / nozzle_nom.C_f_ideal))
    c_f_cal = metrics.C_f_exp

    t_win = metrics.burn_time_s
    p_exp = metrics.window_pressure_Pa
    f_exp = metrics.window_thrust_N

    # Evaluate baseline (pre-calibration) simulation on the experimental time grid
    p_sim_before, f_sim_before, _ = _simulate_trajectories_on_grid(
        t_eval_s=t_win,
        burn_duration_target_s=metrics.burn_duration_s,
        grain=grain,
        throat_area_m2=throat_area_m2,
        rho_p_kg_m3=prop_db.density_kg_m3,
        burn_rate_coeff_a=a_prior,
        pressure_exponent_n=n_prior,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=eta_c_prior,
        c_f=c_f_prior,
    )
    p_rmse_before = _rmse(p_sim_before, p_exp)
    f_rmse_before = _rmse(f_sim_before, f_exp)

    # Subsample up to 120 points across the burn window for fast least_squares Jacobian evals
    if len(t_win) > 120:
        sample_idx = np.unique(np.linspace(0, len(t_win) - 1, 120, dtype=np.int64))
    else:
        sample_idx = np.arange(len(t_win), dtype=np.int64)
    t_sub = t_win[sample_idx]
    p_sub = p_exp[sample_idx]
    f_sub = f_exp[sample_idx]

    p_scale = max(1.0e5, metrics.avg_pressure_Pa)
    f_scale = max(10.0, metrics.avg_thrust_N)
    web_thickness = r_o - r_i0
    r_dot_ref_prior = a_prior * math.pow(_REF_PRESSURE_PA, n_prior)

    def _unpack_params(theta: FloatArray) -> tuple[float, float, float]:
        r_dot_scale = float(theta[0])
        n_val = float(theta[1])
        eta_c_val = float(theta[2])
        a_val = (r_dot_scale * r_dot_ref_prior) * math.pow(_REF_PRESSURE_PA, -n_val)
        return a_val, n_val, eta_c_val

    def _residuals(theta: FloatArray) -> FloatArray:
        a_val, n_val, eta_c_val = _unpack_params(theta)
        p_sim, f_sim, r_end = _simulate_trajectories_on_grid(
            t_eval_s=t_sub,
            burn_duration_target_s=metrics.burn_duration_s,
            grain=grain,
            throat_area_m2=throat_area_m2,
            rho_p_kg_m3=prop_db.density_kg_m3,
            burn_rate_coeff_a=a_val,
            pressure_exponent_n=n_val,
            c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
            eta_c_star=eta_c_val,
            c_f=c_f_cal,
        )
        res_p = (p_sim - p_sub) / p_scale
        res_f = (f_sim - f_sub) / f_scale
        # Tie web completion at t_b and mass-conservation eta_c_star_exp
        res_web = np.array(
            [
                4.0 * ((r_end - r_o) / web_thickness),
                6.0 * (eta_c_val - metrics.eta_c_star_exp),
            ],
            dtype=np.float64,
        )
        return np.concatenate((res_p, res_f, res_web))

    theta0 = np.array(
        [
            (web_thickness / metrics.burn_duration_s) / r_dot_ref_prior,
            n_prior,
            min(1.05, max(0.60, metrics.eta_c_star_exp)),
        ],
        dtype=np.float64,
    )
    theta0[0] = float(np.clip(theta0[0], 0.35, 2.80))

    lsq = least_squares(
        _residuals,
        x0=theta0,
        bounds=([0.30, 0.05, 0.55], [3.00, 0.85, 1.15]),
        method="trf",
        ftol=1.0e-9,
        xtol=1.0e-9,
        gtol=1.0e-9,
        max_nfev=60,
    )
    a_cal, n_cal, eta_c_cal = _unpack_params(np.asarray(lsq.x, dtype=np.float64))

    p_sim_after, f_sim_after, _ = _simulate_trajectories_on_grid(
        t_eval_s=t_win,
        burn_duration_target_s=metrics.burn_duration_s,
        grain=grain,
        throat_area_m2=throat_area_m2,
        rho_p_kg_m3=prop_db.density_kg_m3,
        burn_rate_coeff_a=a_cal,
        pressure_exponent_n=n_cal,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=eta_c_cal,
        c_f=c_f_cal,
    )
    p_rmse_after = _rmse(p_sim_after, p_exp)
    f_rmse_after = _rmse(f_sim_after, f_exp)

    now_utc = datetime.datetime.now(datetime.UTC)
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    version_tag = (
        calibration_version
        if calibration_version is not None
        else f"{req.propellant_id.value}-cal-{stamp}-{uuid.uuid4().hex[:6]}"
    )

    result = CalibrationResult(
        calibration_version=version_tag,
        propellant_id=req.propellant_id,
        timestamp_utc=now_utc.isoformat(),
        metrics=metrics,
        a_prior=a_prior,
        n_prior=n_prior,
        eta_c_star_prior=eta_c_prior,
        a_calibrated=a_cal,
        n_calibrated=n_cal,
        eta_c_star_calibrated=eta_c_cal,
        eta_nozzle_calibrated=eta_nozzle_cal,
        pressure_rmse_before_Pa=p_rmse_before,
        pressure_rmse_after_Pa=p_rmse_after,
        thrust_rmse_before_N=f_rmse_before,
        thrust_rmse_after_N=f_rmse_after,
        simulated_pressure_before_Pa=p_sim_before,
        simulated_pressure_after_Pa=p_sim_after,
        simulated_thrust_before_N=f_sim_before,
        simulated_thrust_after_N=f_sim_after,
    )

    _persist_calibration_sqlite(
        result,
        apply_to_propellants_table=apply_to_propellants_table,
        db_path=db_path,
    )
    return result


# --------------------------------------------------------------------------- #
# 4. SQLite3 Versioning & Propellant Coefficient Inheritance
# --------------------------------------------------------------------------- #
def _persist_calibration_sqlite(
    result: CalibrationResult,
    *,
    apply_to_propellants_table: bool,
    db_path: str | os.PathLike[str] | None,
) -> None:
    path = ensure_database(db_path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.executescript(CALIBRATION_SCHEMA_SQL)
            m = result.metrics
            conn.execute(
                """
                INSERT OR REPLACE INTO propellant_calibrations VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    result.calibration_version,
                    result.propellant_id.value,
                    result.timestamp_utc,
                    m.t_0_s,
                    m.t_b_s,
                    m.burn_duration_s,
                    m.total_impulse_Ns,
                    m.propellant_mass_actual_kg,
                    m.throat_area_m2,
                    m.c_star_ideal_m_s,
                    m.c_star_exp_m_s,
                    result.a_prior,
                    result.n_prior,
                    result.eta_c_star_prior,
                    result.a_calibrated,
                    result.n_calibrated,
                    result.eta_c_star_calibrated,
                    result.eta_nozzle_calibrated,
                    result.pressure_rmse_before_Pa,
                    result.pressure_rmse_after_Pa,
                    result.thrust_rmse_before_N,
                    result.thrust_rmse_after_N,
                ),
            )
            if apply_to_propellants_table:
                eta_c_clamped = min(1.0, max(0.01, result.eta_c_star_calibrated))
                eta_n_clamped = min(1.0, max(0.01, result.eta_nozzle_calibrated))
                conn.execute(
                    """
                    UPDATE propellants
                       SET burn_rate_coeff_a = ?,
                           pressure_exponent_n = ?,
                           eta_c_star = ?,
                           eta_nozzle = ?
                     WHERE propellant_id = ?
                    """,
                    (
                        result.a_calibrated,
                        result.n_calibrated,
                        eta_c_clamped,
                        eta_n_clamped,
                        result.propellant_id.value,
                    ),
                )
    finally:
        conn.close()
    clear_cache()


def get_calibration_history(
    propellant_id: PropellantId | str | None = None,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> list[dict[str, str | float]]:
    """Return stored calibration version records ordered by timestamp."""
    path = resolve_db_path(db_path)
    if not path.is_file():
        return []
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='propellant_calibrations'"
        ).fetchone()
        if exists is None:
            return []
        if propellant_id is not None:
            pid = PropellantId(propellant_id).value
            rows = conn.execute(
                "SELECT * FROM propellant_calibrations "
                "WHERE propellant_id = ? ORDER BY timestamp_utc",
                (pid,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM propellant_calibrations ORDER BY timestamp_utc"
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Synthetic Test-Stand Telemetry Generator (for verification & testing)
# --------------------------------------------------------------------------- #
def generate_synthetic_static_fire_csv(
    state_or_solution: EngineState | Ballistics1DSolution,
    output_csv_path: str | os.PathLike[str],
    *,
    true_a_scale: float = 1.08,
    true_n_offset: float = 0.015,
    true_eta_c_star: float = 0.92,
    sample_rate_hz: float = 500.0,
    pre_fire_padding_s: float = 0.25,
    post_fire_padding_s: float = 0.25,
    vibration_freq_hz: float = 140.0,
    pressure_noise_bar: float = 0.65,
    thrust_noise_N: float = 12.0,
    seed: int = 42,
    db_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Generate a realistic noisy static test-stand CSV log with known ground-truth parameters."""
    state = (
        state_or_solution.state
        if isinstance(state_or_solution, Ballistics1DSolution)
        else state_or_solution
    )
    assert state.grain is not None
    assert state.nozzle is not None

    req = state.requirements
    prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
    grain = state.grain
    throat_area_m2 = state.nozzle.throat_area_m2

    n_true = prop_db.pressure_exponent_n + true_n_offset
    r_dot_ref_prior = prop_db.burn_rate_coeff_a * math.pow(
        _REF_PRESSURE_PA, prop_db.pressure_exponent_n
    )
    a_true = (true_a_scale * r_dot_ref_prior) * math.pow(_REF_PRESSURE_PA, -n_true)

    nozzle_nom = size_nozzle(
        design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
        target_avg_thrust_N=req.target_avg_thrust_N,
        gamma=prop_db.gamma,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=true_eta_c_star,
        eta_nozzle=prop_db.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )

    r_o = 0.5 * grain.outer_diameter_m
    r_i0 = 0.5 * grain.core_diameter_m
    c_star_actual = true_eta_c_star * prop_db.c_star_ideal_m_s

    def _pc_at(r_val: float) -> float:
        ab = bates_burning_area_m2(
            min(max(r_val, r_i0), math.nextafter(r_o, r_i0)),
            outer_radius_m=r_o,
            initial_core_radius_m=r_i0,
            initial_segment_length_m=grain.segment_length_m,
            segment_count=grain.segment_count,
            outer_surface_inhibited=grain.outer_surface_inhibited,
        )
        base = (prop_db.density_kg_m3 * ab * a_true * c_star_actual) / throat_area_m2
        return math.pow(base, 1.0 / (1.0 - n_true))

    def burnout_event(_t: float, y: FloatArray) -> float:
        return float(r_o - y[0])

    burnout_event.terminal = True  # type: ignore[attr-defined]
    burnout_event.direction = -1  # type: ignore[attr-defined]

    sol = solve_ivp(
        lambda _t, y: [a_true * math.pow(_pc_at(float(y[0])), n_true)],
        t_span=(0.0, req.burn_time_s * 2.0),
        y0=np.array([r_i0], dtype=np.float64),
        method="RK45",
        events=burnout_event,
        rtol=1.0e-9,
        atol=1.0e-11,
        dense_output=True,
    )
    true_burn_time_s = float(sol.t[-1])

    total_time_s = pre_fire_padding_s + true_burn_time_s + post_fire_padding_s
    n_samples = round(total_time_s * sample_rate_hz) + 1
    t_grid = np.linspace(0.0, total_time_s, n_samples, dtype=np.float64)

    p_clean_Pa = np.zeros_like(t_grid)
    for idx, t_val in enumerate(t_grid):
        tau = float(t_val) - pre_fire_padding_s
        if 0.0 <= tau <= true_burn_time_s:
            r_val = float(sol.sol(tau)[0])
            p_clean_Pa[idx] = _pc_at(r_val)

    f_clean_N = nozzle_nom.C_f * p_clean_Pa * throat_area_m2

    rng = np.random.default_rng(seed)
    vib_wave = np.sin(2.0 * math.pi * vibration_freq_hz * t_grid)
    p_noisy_bar = (p_clean_Pa / BAR_TO_PA) + pressure_noise_bar * (
        0.7 * vib_wave + 0.3 * rng.normal(0.0, 1.0, size=n_samples)
    )
    f_noisy_N = f_clean_N + thrust_noise_N * (
        0.7 * vib_wave + 0.3 * rng.normal(0.0, 1.0, size=n_samples)
    )

    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "timestamp_s": t_grid,
            "chamber_pressure_bar": p_noisy_bar,
            "thrust_N": f_noisy_N,
        }
    )
    df.to_csv(out_path, index=False)
    return out_path
