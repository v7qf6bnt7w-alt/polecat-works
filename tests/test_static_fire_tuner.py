"""Validation suite for static-fire test-stand ingestion, Butterworth filtering, and calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.database import build_database, get_propellant_props
from polecat_rt.external_solvers.static_fire_tuner import (
    BAR_TO_PA,
    calibrate_from_static_fire,
    extract_burn_window_and_metrics,
    generate_synthetic_static_fire_csv,
    get_calibration_history,
    ingest_static_fire_csv,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


def _sample_requirements(propellant_id: PropellantId = PropellantId.KNSO) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=propellant_id,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


@pytest.fixture
def cal_db_path(tmp_path: Path) -> Path:
    """Isolated writable SQLite database for calibration versioning tests."""
    return build_database(tmp_path / "materials_propellants.db")


class TestSensorLogIngestionAndFiltering:
    def test_butterworth_low_pass_removes_vibration_and_converts_bar_to_pa(
        self, tmp_path: Path, cal_db_path: Path
    ) -> None:
        sol = solve_ballistics_1d(_sample_requirements(), db_path=cal_db_path)
        csv_path = generate_synthetic_static_fire_csv(
            sol,
            tmp_path / "static_fire.csv",
            pressure_noise_bar=0.80,
            thrust_noise_N=15.0,
            db_path=cal_db_path,
        )

        df = pd.read_csv(csv_path)
        assert list(df.columns) == ["timestamp_s", "chamber_pressure_bar", "thrust_N"]

        log = ingest_static_fire_csv(csv_path, cutoff_frequency_hz=20.0, filter_order=4)
        assert log.sample_rate_hz == pytest.approx(500.0, rel=1.0e-3)
        np.testing.assert_allclose(
            log.raw_chamber_pressure_Pa,
            df["chamber_pressure_bar"].to_numpy() * BAR_TO_PA,
            rtol=1.0e-12,
        )

        # High-frequency difference (second difference) must drop sharply after Butterworth filter
        raw_hf_rms = float(np.sqrt(np.mean(np.square(np.diff(log.raw_chamber_pressure_Pa, n=2)))))
        filt_hf_rms = float(
            np.sqrt(np.mean(np.square(np.diff(log.filtered_chamber_pressure_Pa, n=2))))
        )
        assert filt_hf_rms < 0.15 * raw_hf_rms

    def test_rejects_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"timestamp_s": np.linspace(0.0, 1.0, 50), "thrust_N": np.ones(50)})
        with pytest.raises(ValueError, match="missing required column"):
            ingest_static_fire_csv(bad_df)


class TestBurnWindowAndExperimentalMetrics:
    def test_detects_ignition_burnout_and_computes_c_star_exp(
        self, tmp_path: Path, cal_db_path: Path
    ) -> None:
        req = _sample_requirements()
        sol = solve_ballistics_1d(req, db_path=cal_db_path)
        prop = get_propellant_props(req.propellant_id, db_path=cal_db_path)

        true_eta_c = 0.91
        csv_path = generate_synthetic_static_fire_csv(
            sol,
            tmp_path / "window_test.csv",
            true_a_scale=1.0,
            true_n_offset=0.0,
            true_eta_c_star=true_eta_c,
            pre_fire_padding_s=0.30,
            post_fire_padding_s=0.30,
            pressure_noise_bar=0.40,
            thrust_noise_N=8.0,
            db_path=cal_db_path,
        )
        log = ingest_static_fire_csv(csv_path, cutoff_frequency_hz=20.0)
        assert sol.state.nozzle is not None
        m_prop = sol.ode.initial_propellant_mass_kg
        a_t = sol.state.nozzle.throat_area_m2

        metrics = extract_burn_window_and_metrics(
            log,
            throat_area_m2=a_t,
            propellant_mass_actual_kg=m_prop,
            c_star_ideal_m_s=prop.c_star_ideal_m_s,
        )

        # Ignition t_0 detected near 0.30 s pre-fire padding
        assert metrics.t_0_s == pytest.approx(0.30, abs=0.025)
        assert metrics.t_b_s > metrics.t_0_s + 1.5
        # Verify c_star_exp = (integral(P_c dt) * A_t) / m_propellant_actual
        expected_c_star_exp = (metrics.pressure_integral_Pa_s * a_t) / m_prop
        assert metrics.c_star_exp_m_s == pytest.approx(expected_c_star_exp, rel=1.0e-12)
        assert metrics.eta_c_star_exp == pytest.approx(
            metrics.c_star_exp_m_s / prop.c_star_ideal_m_s, rel=1.0e-12
        )
        assert metrics.eta_c_star_exp == pytest.approx(true_eta_c, rel=0.015)


class TestParameterCalibrationAndDatabaseVersioning:
    def test_least_squares_calibration_reduces_rmse_and_versions_sqlite_db(
        self, tmp_path: Path, cal_db_path: Path
    ) -> None:
        req = _sample_requirements(PropellantId.KNSO)
        sol = solve_ballistics_1d(req, db_path=cal_db_path)
        prop_prior = get_propellant_props(req.propellant_id, db_path=cal_db_path)

        true_a_scale = 1.09
        true_n_offset = 0.015
        true_eta_c_star = 0.915
        csv_path = generate_synthetic_static_fire_csv(
            sol,
            tmp_path / "cal_run.csv",
            true_a_scale=true_a_scale,
            true_n_offset=true_n_offset,
            true_eta_c_star=true_eta_c_star,
            pressure_noise_bar=0.35,
            thrust_noise_N=7.0,
            db_path=cal_db_path,
        )

        cal = calibrate_from_static_fire(
            csv_path,
            sol,
            calibration_version="KNSO-cal-20261130T193800Z-v1",
            db_path=cal_db_path,
        )

        # 1. RMSE after calibration is substantially lower than RMSE before calibration
        assert cal.pressure_rmse_after_Pa < 0.25 * cal.pressure_rmse_before_Pa
        assert cal.thrust_rmse_after_N < 0.25 * cal.thrust_rmse_before_N

        # 2. Calibrated eta_c_star and reference burn rate at 5 MPa match synthetic ground truth
        assert cal.eta_c_star_calibrated == pytest.approx(true_eta_c_star, rel=0.015)
        r_ref_prior = prop_prior.burn_rate_coeff_a * math.pow(5.0e6, prop_prior.pressure_exponent_n)
        r_ref_cal = cal.a_calibrated * math.pow(5.0e6, cal.n_calibrated)
        assert r_ref_cal / r_ref_prior == pytest.approx(true_a_scale, rel=0.025)

        # 3. Database versioning record stored in propellant_calibrations table
        history = get_calibration_history(PropellantId.KNSO, db_path=cal_db_path)
        assert len(history) == 1
        row = history[0]
        assert row["calibration_version"] == "KNSO-cal-20261130T193800Z-v1"
        assert float(row["pressure_rmse_after_Pa"]) == pytest.approx(
            cal.pressure_rmse_after_Pa, rel=1.0e-12
        )
        assert float(row["thrust_rmse_after_N"]) == pytest.approx(
            cal.thrust_rmse_after_N, rel=1.0e-12
        )
        assert float(row["a_calibrated"]) == pytest.approx(cal.a_calibrated, rel=1.0e-12)
        assert float(row["n_calibrated"]) == pytest.approx(cal.n_calibrated, rel=1.0e-12)

        # 4. Future engine queries inherit calibrated coefficients from propellants table
        prop_updated = get_propellant_props(PropellantId.KNSO, db_path=cal_db_path)
        assert prop_updated.burn_rate_coeff_a == pytest.approx(cal.a_calibrated, rel=1.0e-12)
        assert prop_updated.pressure_exponent_n == pytest.approx(cal.n_calibrated, rel=1.0e-12)
        assert prop_updated.eta_c_star == pytest.approx(cal.eta_c_star_calibrated, rel=1.0e-12)
