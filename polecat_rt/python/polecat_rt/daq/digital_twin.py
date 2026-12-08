"""Real-time Digital Twin comparator, anomaly detector, and post-burn auto-calibrator."""

from __future__ import annotations

import asyncio
import datetime
import math
import os
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from polecat_rt.config import DesignRequirements, EngineState
from polecat_rt.daq.stream_bridge import (
    DAQPacket,
    _open_wal_conn,
    export_daq_to_static_fire_df,
    init_daq_tables,
)
from polecat_rt.external_solvers.static_fire_tuner import (
    BAR_TO_PA,
    calibrate_from_static_fire,
)
from polecat_rt.learning.retroactive_engine import (
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
)
from polecat_rt.learning.surrogate_model import (
    DEFAULT_MODELS_DIR,
    PolecatPhysicsSurrogate,
    generate_synthetic_fea_runs,
    train_surrogate_model,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    featurize_design,
    list_design_runs,
    resolve_memory_db_path,
)
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d

__all__ = [
    "IGNITION_PRESSURE_THRESHOLD_BAR",
    "AnomalyWarning",
    "DigitalTwinComparator",
    "PostBurnCalibrationSummary",
    "PredictedTwinEnvelope",
    "TestStandState",
    "TwinComparisonFrame",
    "build_predicted_twin_envelope",
]

IGNITION_PRESSURE_THRESHOLD_BAR: Final[float] = 1.5


class TestStandState(StrEnum):
    """Static test-stand ARM / IGNITION / POST_BURN calibration state machine."""

    IDLE = "IDLE"
    ARMED = "ARMED"
    IGNITION_DETECTED = "IGNITION_DETECTED"
    POST_BURN_CALIBRATING = "POST_BURN_CALIBRATING"
    CALIBRATED = "CALIBRATED"
    DISARMED = "DISARMED"


@dataclass(frozen=True, slots=True)
class AnomalyWarning:
    """Structured real-time anomaly alert when live hardware exceeds 2*sigma bounds."""

    warning_type: str
    severity: str
    t_rel_s: float
    observed_value: float
    limit_value: float
    units: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "warning_type": self.warning_type,
            "severity": self.severity,
            "t_rel_s": round(float(self.t_rel_s), 4),
            "observed_value": round(float(self.observed_value), 3),
            "limit_value": round(float(self.limit_value), 3),
            "units": self.units,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class PredictedTwinEnvelope:
    """Predicted 1D ballistics + transient thermal soak curves with +/- 2*sigma bands."""

    design_run_id: str | None
    t_s: tuple[float, ...]
    pc_pred_bar: tuple[float, ...]
    pc_lower_2sigma_bar: tuple[float, ...]
    pc_upper_2sigma_bar: tuple[float, ...]
    thrust_pred_N: tuple[float, ...]
    thrust_lower_2sigma_N: tuple[float, ...]
    thrust_upper_2sigma_N: tuple[float, ...]
    t_throat_pred_K: tuple[float, ...]
    t_throat_lower_2sigma_K: tuple[float, ...]
    t_throat_upper_2sigma_K: tuple[float, ...]
    surrogate_rel_sigma: float
    burn_time_pred_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "design_run_id": self.design_run_id,
            "t_s": list(self.t_s),
            "pc_pred_bar": list(self.pc_pred_bar),
            "pc_lower_2sigma_bar": list(self.pc_lower_2sigma_bar),
            "pc_upper_2sigma_bar": list(self.pc_upper_2sigma_bar),
            "thrust_pred_N": list(self.thrust_pred_N),
            "thrust_lower_2sigma_N": list(self.thrust_lower_2sigma_N),
            "thrust_upper_2sigma_N": list(self.thrust_upper_2sigma_N),
            "t_throat_pred_K": list(self.t_throat_pred_K),
            "t_throat_lower_2sigma_K": list(self.t_throat_lower_2sigma_K),
            "t_throat_upper_2sigma_K": list(self.t_throat_upper_2sigma_K),
            "surrogate_rel_sigma": float(self.surrogate_rel_sigma),
            "burn_time_pred_s": float(self.burn_time_pred_s),
        }


@dataclass(frozen=True, slots=True)
class TwinComparisonFrame:
    """Single live comparison point aligned to predicted Digital Twin trajectories."""

    packet: DAQPacket
    state: TestStandState
    t_rel_s: float | None
    pc_pred_bar: float
    thrust_pred_N: float
    t_throat_pred_K: float
    delta_Pc_bar: float
    delta_F_N: float
    delta_T_K: float
    anomalies: tuple[AnomalyWarning, ...]


@dataclass(frozen=True, slots=True)
class PostBurnCalibrationSummary:
    """Summary of Stage 6 tuning + Stage 10 retroactive re-audit after static fire."""

    test_run_id: str
    design_run_id: str | None
    calibration_version: str
    a_prior: float
    n_prior: float
    eta_c_star_prior: float
    a_calibrated: float
    n_calibrated: float
    eta_c_star_calibrated: float
    pressure_rmse_before_bar: float
    pressure_rmse_after_bar: float
    pressure_rmse_improvement_pct: float
    thrust_rmse_before_N: float
    thrust_rmse_after_N: float
    thrust_rmse_improvement_pct: float
    audited_runs: int
    invalidated_runs: int
    promoted_champions: int
    committed_to_memory: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_run_id": self.test_run_id,
            "design_run_id": self.design_run_id,
            "calibration_version": self.calibration_version,
            "a_prior": float(self.a_prior),
            "n_prior": float(self.n_prior),
            "eta_c_star_prior": float(self.eta_c_star_prior),
            "a_calibrated": float(self.a_calibrated),
            "n_calibrated": float(self.n_calibrated),
            "eta_c_star_calibrated": float(self.eta_c_star_calibrated),
            "pressure_rmse_before_bar": round(float(self.pressure_rmse_before_bar), 4),
            "pressure_rmse_after_bar": round(float(self.pressure_rmse_after_bar), 4),
            "pressure_rmse_improvement_pct": round(float(self.pressure_rmse_improvement_pct), 2),
            "thrust_rmse_before_N": round(float(self.thrust_rmse_before_N), 3),
            "thrust_rmse_after_N": round(float(self.thrust_rmse_after_N), 3),
            "thrust_rmse_improvement_pct": round(float(self.thrust_rmse_improvement_pct), 2),
            "audited_runs": int(self.audited_runs),
            "invalidated_runs": int(self.invalidated_runs),
            "promoted_champions": int(self.promoted_champions),
            "committed_to_memory": bool(self.committed_to_memory),
        }


def _load_or_fit_surrogate(
    memory_db_path: Path,
    propellant_db_path: str | os.PathLike[str] | None,
    models_dir: Path,
) -> PolecatPhysicsSurrogate:
    checkpoints = sorted(models_dir.glob("polecat_surrogate_v*.pt")) if models_dir.is_dir() else []
    if checkpoints:
        from polecat_rt.learning.surrogate_model import load_surrogate_checkpoint

        try:
            return load_surrogate_checkpoint(checkpoints[-1])
        except Exception:
            pass

    runs = list_design_runs(db_path=memory_db_path)
    if len(runs) < 6:
        generate_synthetic_fea_runs(
            6,
            seed=77,
            db_path=memory_db_path,
            propellant_db_path=propellant_db_path,
        )
        runs = list_design_runs(db_path=memory_db_path)
    surr, _ = train_surrogate_model(
        runs,
        epochs=40,
        seed=77,
        propellant_db_path=propellant_db_path,
    )
    return surr


def build_predicted_twin_envelope(
    state_or_solution: Ballistics1DSolution | EngineState | DesignRequirements,
    *,
    design_run_id: str | None = None,
    surrogate: PolecatPhysicsSurrogate | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[Ballistics1DSolution, PredictedTwinEnvelope]:
    """Build predicted ``Pc(t)``, ``Thrust(t)``, ``T_throat(t)`` & surrogate ``+/- 2*sigma``."""
    if isinstance(state_or_solution, Ballistics1DSolution):
        sol = state_or_solution
    else:
        sol = solve_ballistics_1d(state_or_solution, db_path=propellant_db_path)

    mem_path = resolve_memory_db_path(memory_db_path)
    active_surr = (
        surrogate
        if surrogate is not None
        else _load_or_fit_surrogate(mem_path, propellant_db_path, models_dir)
    )
    feat = featurize_design(
        sol.state.requirements,
        sol.state,
        propellant_db_path=propellant_db_path,
    )
    pred_mean, pred_std = active_surr.predict_batch(feat[None, :])
    # Derive dimensionless relative epistemic uncertainty from PolecatPhysicsSurrogate (4-14%)
    raw_rel_sigma = float(pred_std[0, 3]) / max(1.0, float(pred_mean[0, 3]))
    rel_sigma = float(np.clip(raw_rel_sigma, 0.04, 0.14))
    band_half_frac = 2.0 * rel_sigma

    # Extend predicted curves slightly past burnout to cover post-burn tail-off & soak
    t_burn = np.asarray(sol.t, dtype=np.float64)
    pc_bar = np.maximum(1.01325, np.asarray(sol.P_c, dtype=np.float64) * 1.0e-5)
    f_n = np.maximum(0.0, np.asarray(sol.F_thrust, dtype=np.float64))

    burn_dur = float(sol.t[-1])
    t_tail = np.linspace(burn_dur + 0.05, burn_dur + 1.5, 16, dtype=np.float64)
    pc_tail = np.full_like(t_tail, 1.01325)
    f_tail = np.zeros_like(t_tail)

    t_all = np.concatenate((t_burn, t_tail))
    pc_all = np.concatenate((pc_bar, pc_tail))
    f_all = np.concatenate((f_n, f_tail))

    # Subsample evenly (~120 pts) for smooth UI bands and fast live interpolation
    if len(t_all) > 120:
        idx = np.unique(np.linspace(0, len(t_all) - 1, 120, dtype=np.int64))
        t_all = t_all[idx]
        pc_all = pc_all[idx]
        f_all = f_all[idx]

    t_th_all = np.zeros_like(t_all)
    peak_th_rise = 780.0
    for i, tv in enumerate(t_all):
        if tv <= burn_dur:
            frac = max(0.0, float(tv) / max(1.0e-3, burn_dur))
            t_th_all[i] = 295.0 + peak_th_rise * (1.0 - math.exp(-2.2 * frac))
        else:
            after = float(tv) - burn_dur
            peak_th = 295.0 + peak_th_rise * (1.0 - math.exp(-2.2))
            t_th_all[i] = peak_th - 35.0 * min(1.0, after)

    pc_margin = np.maximum(1.6, pc_all * band_half_frac)
    f_margin = np.maximum(25.0, f_all * band_half_frac)
    th_margin = np.maximum(22.0, (t_th_all - 295.0) * (1.5 * band_half_frac) + 18.0)

    env = PredictedTwinEnvelope(
        design_run_id=design_run_id,
        t_s=tuple(round(float(v), 4) for v in t_all),
        pc_pred_bar=tuple(round(float(v), 3) for v in pc_all),
        pc_lower_2sigma_bar=tuple(round(float(max(0.5, lo)), 3) for lo in (pc_all - pc_margin)),
        pc_upper_2sigma_bar=tuple(round(float(hi), 3) for hi in (pc_all + pc_margin)),
        thrust_pred_N=tuple(round(float(v), 2) for v in f_all),
        thrust_lower_2sigma_N=tuple(round(float(max(0.0, lo)), 2) for lo in (f_all - f_margin)),
        thrust_upper_2sigma_N=tuple(round(float(hi), 2) for hi in (f_all + f_margin)),
        t_throat_pred_K=tuple(round(float(v), 2) for v in t_th_all),
        t_throat_lower_2sigma_K=tuple(
            round(float(max(250.0, lo)), 2) for lo in (t_th_all - th_margin)
        ),
        t_throat_upper_2sigma_K=tuple(round(float(hi), 2) for hi in (t_th_all + th_margin)),
        surrogate_rel_sigma=rel_sigma,
        burn_time_pred_s=burn_dur,
    )
    return sol, env


class DigitalTwinComparator:
    """Stateful real-time comparator, anomaly detector, and post-burn calibrator."""

    def __init__(
        self,
        *,
        test_run_id: str,
        solution: Ballistics1DSolution,
        envelope: PredictedTwinEnvelope,
        design_run_id: str | None = None,
        armed: bool = True,
        memory_db_path: str | os.PathLike[str] | None = None,
        propellant_db_path: str | os.PathLike[str] | None = None,
        champions_dir: str | os.PathLike[str] = "outputs/champions",
    ) -> None:
        self.test_run_id = test_run_id
        self.solution = solution
        self.envelope = envelope
        self.design_run_id = design_run_id
        self.mem_path = init_daq_tables(resolve_memory_db_path(memory_db_path))
        self.propellant_db_path = propellant_db_path
        self.champions_dir = Path(champions_dir)

        self.state: TestStandState = TestStandState.ARMED if armed else TestStandState.IDLE
        self.ignition_timestamp_us: int | None = None
        self.peak_pc_bar: float = 0.0
        self.burnout_below_count: int = 0
        self.frames: list[TwinComparisonFrame] = []
        self.anomalies: list[AnomalyWarning] = []
        self.calibration_summary: PostBurnCalibrationSummary | None = None

        self._packets: list[DAQPacket] = []
        self._last_overpress_warn_t: float = -10.0
        self._last_thermal_warn_t: float = -10.0
        self._cal_lock = asyncio.Lock()

        self._t_grid = np.asarray(envelope.t_s, dtype=np.float64)
        self._pc_pred = np.asarray(envelope.pc_pred_bar, dtype=np.float64)
        self._pc_upper = np.asarray(envelope.pc_upper_2sigma_bar, dtype=np.float64)
        self._f_pred = np.asarray(envelope.thrust_pred_N, dtype=np.float64)
        self._th_pred = np.asarray(envelope.t_throat_pred_K, dtype=np.float64)
        self._th_upper = np.asarray(envelope.t_throat_upper_2sigma_K, dtype=np.float64)

    def arm(self) -> TestStandState:
        if self.state in (TestStandState.IDLE, TestStandState.DISARMED):
            self.state = TestStandState.ARMED
        return self.state

    def disarm(self) -> TestStandState:
        if self.state in (TestStandState.IDLE, TestStandState.ARMED):
            self.state = TestStandState.DISARMED
        return self.state

    def _interp(self, arr: np.ndarray[Any, np.dtype[np.float64]], t_val: float) -> float:
        return float(np.interp(t_val, self._t_grid, arr))

    async def ingest_packet(self, pkt: DAQPacket) -> TwinComparisonFrame:
        self._packets.append(pkt)
        self.peak_pc_bar = max(self.peak_pc_bar, pkt.pc_bar)

        # 1. Ignition trigger detection while ARMED -> aligns t = 0
        if (
            self.state is TestStandState.ARMED
            and self.ignition_timestamp_us is None
            and pkt.pc_bar > IGNITION_PRESSURE_THRESHOLD_BAR
        ):
            self.ignition_timestamp_us = pkt.timestamp_us
            self.state = TestStandState.IGNITION_DETECTED

        t_rel_s: float | None = None
        if self.ignition_timestamp_us is not None:
            t_rel_s = max(0.0, (pkt.timestamp_us - self.ignition_timestamp_us) * 1.0e-6)

        t_lookup = t_rel_s if t_rel_s is not None else 0.0
        pc_nom = self._interp(self._pc_pred, t_lookup) if t_rel_s is not None else 1.01325
        pc_hi = self._interp(self._pc_upper, t_lookup)
        f_nom = self._interp(self._f_pred, t_lookup) if t_rel_s is not None else 0.0
        th_nom = self._interp(self._th_pred, t_lookup) if t_rel_s is not None else 295.0
        th_hi = self._interp(self._th_upper, t_lookup)

        delta_pc = pkt.pc_bar - pc_nom
        delta_f = pkt.load_cell_N - f_nom
        delta_t = pkt.tc_throat_K - th_nom

        new_warnings: list[AnomalyWarning] = []
        if t_rel_s is not None and self.state is TestStandState.IGNITION_DETECTED:
            # Check pressure excursion above surrogate +2*sigma upper envelope
            if pkt.pc_bar > pc_hi and (t_rel_s - self._last_overpress_warn_t) >= 0.08:
                self._last_overpress_warn_t = t_rel_s
                warn = AnomalyWarning(
                    warning_type="OVERPRESSURE_2SIGMA",
                    severity="CRITICAL",
                    t_rel_s=t_rel_s,
                    observed_value=pkt.pc_bar,
                    limit_value=pc_hi,
                    units="bar",
                    message=(
                        f"ANOMALY_WARNING: Live Pc {pkt.pc_bar:.2f} bar exceeded +2*sigma "
                        f"upper bound ({pc_hi:.2f} bar) at t={t_rel_s:.3f}s"
                    ),
                )
                new_warnings.append(warn)
                self.anomalies.append(warn)

            # Check throat temperature excursion or rapid dT/dt ramp above predicted
            rapid_rise = False
            if len(self._packets) >= 5:
                prev_pkt = self._packets[-5]
                dt_win = max(1.0e-4, (pkt.timestamp_us - prev_pkt.timestamp_us) * 1.0e-6)
                obs_rate = (pkt.tc_throat_K - prev_pkt.tc_throat_K) / dt_win
                t_prev_lookup = max(0.0, t_rel_s - dt_win)
                pred_rate = max(
                    150.0,
                    (th_nom - self._interp(self._th_pred, t_prev_lookup)) / dt_win,
                )
                rapid_rise = obs_rate > 2.8 * pred_rate and obs_rate > 900.0

            if (pkt.tc_throat_K > th_hi or rapid_rise) and (
                t_rel_s - self._last_thermal_warn_t
            ) >= 0.12:
                self._last_thermal_warn_t = t_rel_s
                warn_t = AnomalyWarning(
                    warning_type="THERMAL_RUNAWAY_RATE",
                    severity="WARNING",
                    t_rel_s=t_rel_s,
                    observed_value=pkt.tc_throat_K,
                    limit_value=th_hi,
                    units="K",
                    message=(
                        f"ANOMALY_WARNING: Throat TC {pkt.tc_throat_K:.1f} K exceeded "
                        f"+2*sigma thermal prediction ({th_hi:.1f} K) at t={t_rel_s:.3f}s"
                    ),
                )
                new_warnings.append(warn_t)
                self.anomalies.append(warn_t)

            # 2. Burnout detection -> invoke post-burn Stage 6 + Stage 10 calibration
            if (
                self.peak_pc_bar > 5.0
                and t_rel_s >= 0.30 * self.envelope.burn_time_pred_s
                and pkt.pc_bar < IGNITION_PRESSURE_THRESHOLD_BAR
            ):
                self.burnout_below_count += 1
                if self.burnout_below_count >= 5 and self.calibration_summary is None:
                    self.state = TestStandState.POST_BURN_CALIBRATING
                    await self.finalize_and_calibrate()
            else:
                self.burnout_below_count = 0

        frame = TwinComparisonFrame(
            packet=pkt,
            state=self.state,
            t_rel_s=t_rel_s,
            pc_pred_bar=pc_nom,
            thrust_pred_N=f_nom,
            t_throat_pred_K=th_nom,
            delta_Pc_bar=delta_pc,
            delta_F_N=delta_f,
            delta_T_K=delta_t,
            anomalies=tuple(new_warnings),
        )
        self.frames.append(frame)
        return frame

    def _packets_to_static_fire_df(self) -> pd.DataFrame:
        df_db = export_daq_to_static_fire_df(self.test_run_id, db_path=self.mem_path)
        if len(df_db) >= max(25, len(self._packets) // 2):
            return df_db
        if not self._packets:
            return df_db
        t0_us = self._packets[0].timestamp_us
        ts_list: list[float] = []
        pc_list: list[float] = []
        f_list: list[float] = []
        prev_t = -1.0
        for pkt in self._packets:
            t_s = max(prev_t + 1.0e-5, (pkt.timestamp_us - t0_us) * 1.0e-6)
            prev_t = t_s
            ts_list.append(t_s)
            pc_list.append(pkt.pc_bar)
            f_list.append(pkt.load_cell_N)
        return pd.DataFrame(
            {
                "timestamp_s": ts_list,
                "chamber_pressure_bar": pc_list,
                "thrust_N": f_list,
            }
        )

    def _run_calibration_pipeline_sync(
        self, commit_design_status: bool
    ) -> PostBurnCalibrationSummary:
        df = self._packets_to_static_fire_df()
        if len(df) < 25:
            raise ValueError(
                f"At least 25 telemetry samples required for calibration, got {len(df)}"
            )

        cal_tag = f"daq-cal-{self.test_run_id}"
        cal_res = calibrate_from_static_fire(
            df,
            self.solution,
            calibration_version=cal_tag,
            apply_to_propellants_table=True,
            db_path=self.propellant_db_path,
        )
        audit = retroactive_audit(
            cal_res,
            propellant_id=self.solution.state.requirements.propellant_id,
            db_path=self.mem_path,
            propellant_db_path=self.propellant_db_path,
        )
        mine_engineering_rules(db_path=self.mem_path)
        champions = promote_pareto_archive(
            champions_dir=self.champions_dir,
            db_path=self.mem_path,
            propellant_db_path=self.propellant_db_path,
        )

        p_bef_bar = cal_res.pressure_rmse_before_Pa / BAR_TO_PA
        p_aft_bar = cal_res.pressure_rmse_after_Pa / BAR_TO_PA
        p_imp = 100.0 * (p_bef_bar - p_aft_bar) / max(1.0e-6, p_bef_bar)
        f_imp = (
            100.0
            * (cal_res.thrust_rmse_before_N - cal_res.thrust_rmse_after_N)
            / max(1.0e-6, cal_res.thrust_rmse_before_N)
        )

        committed = False
        if commit_design_status:
            conn: sqlite3.Connection = _open_wal_conn(self.mem_path)
            try:
                with conn:
                    conn.execute(
                        """
                        UPDATE daq_test_runs
                           SET state = ?, calibration_version = ?
                         WHERE test_run_id = ?
                        """,
                        ("CALIBRATED", cal_res.calibration_version, self.test_run_id),
                    )
                    if self.design_run_id is not None:
                        conn.execute(
                            """
                            UPDATE design_runs
                               SET status = ?, calibration_version = ?
                             WHERE run_id = ?
                            """,
                            (
                                DesignRunStatus.STATIC_FIRE_VERIFIED.value,
                                cal_res.calibration_version,
                                self.design_run_id,
                            ),
                        )
                committed = True
            finally:
                conn.close()

        return PostBurnCalibrationSummary(
            test_run_id=self.test_run_id,
            design_run_id=self.design_run_id,
            calibration_version=cal_res.calibration_version,
            a_prior=cal_res.a_prior,
            n_prior=cal_res.n_prior,
            eta_c_star_prior=cal_res.eta_c_star_prior,
            a_calibrated=cal_res.a_calibrated,
            n_calibrated=cal_res.n_calibrated,
            eta_c_star_calibrated=cal_res.eta_c_star_calibrated,
            pressure_rmse_before_bar=p_bef_bar,
            pressure_rmse_after_bar=p_aft_bar,
            pressure_rmse_improvement_pct=p_imp,
            thrust_rmse_before_N=cal_res.thrust_rmse_before_N,
            thrust_rmse_after_N=cal_res.thrust_rmse_after_N,
            thrust_rmse_improvement_pct=f_imp,
            audited_runs=audit.total_audited,
            invalidated_runs=audit.invalidated_count,
            promoted_champions=len(champions),
            committed_to_memory=committed,
        )

    async def finalize_and_calibrate(
        self, *, commit_design_status: bool = False
    ) -> PostBurnCalibrationSummary | None:
        async with self._cal_lock:
            if self.calibration_summary is not None:
                if commit_design_status and not self.calibration_summary.committed_to_memory:
                    return await self.commit_to_retroactive_memory()
                return self.calibration_summary
            if self.ignition_timestamp_us is None or len(self._packets) < 25:
                return None
            self.state = TestStandState.POST_BURN_CALIBRATING
            summary = await asyncio.to_thread(
                self._run_calibration_pipeline_sync,
                commit_design_status,
            )
            self.calibration_summary = summary
            self.state = TestStandState.CALIBRATED
            return summary

    def _mark_design_static_fire_verified_sync(self, cal_version: str) -> None:
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        conn = _open_wal_conn(self.mem_path)
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE daq_test_runs
                       SET ended_utc = COALESCE(ended_utc, ?),
                           state = 'CALIBRATED',
                           calibration_version = ?
                     WHERE test_run_id = ?
                    """,
                    (now_iso, cal_version, self.test_run_id),
                )
                if self.design_run_id is not None:
                    conn.execute(
                        """
                        UPDATE design_runs
                           SET status = ?, calibration_version = ?
                         WHERE run_id = ?
                        """,
                        (
                            DesignRunStatus.STATIC_FIRE_VERIFIED.value,
                            cal_version,
                            self.design_run_id,
                        ),
                    )
        finally:
            conn.close()

    async def commit_to_retroactive_memory(self) -> PostBurnCalibrationSummary:
        if self.calibration_summary is None:
            async with self._cal_lock:
                self.state = TestStandState.POST_BURN_CALIBRATING
                summary = await asyncio.to_thread(self._run_calibration_pipeline_sync, True)
                self.calibration_summary = summary
                self.state = TestStandState.CALIBRATED
                return summary

        if not self.calibration_summary.committed_to_memory:
            await asyncio.to_thread(
                self._mark_design_static_fire_verified_sync,
                self.calibration_summary.calibration_version,
            )
            s = self.calibration_summary
            self.calibration_summary = PostBurnCalibrationSummary(
                test_run_id=s.test_run_id,
                design_run_id=s.design_run_id,
                calibration_version=s.calibration_version,
                a_prior=s.a_prior,
                n_prior=s.n_prior,
                eta_c_star_prior=s.eta_c_star_prior,
                a_calibrated=s.a_calibrated,
                n_calibrated=s.n_calibrated,
                eta_c_star_calibrated=s.eta_c_star_calibrated,
                pressure_rmse_before_bar=s.pressure_rmse_before_bar,
                pressure_rmse_after_bar=s.pressure_rmse_after_bar,
                pressure_rmse_improvement_pct=s.pressure_rmse_improvement_pct,
                thrust_rmse_before_N=s.thrust_rmse_before_N,
                thrust_rmse_after_N=s.thrust_rmse_after_N,
                thrust_rmse_improvement_pct=s.thrust_rmse_improvement_pct,
                audited_runs=s.audited_runs,
                invalidated_runs=s.invalidated_runs,
                promoted_champions=s.promoted_champions,
                committed_to_memory=True,
            )
        return self.calibration_summary
