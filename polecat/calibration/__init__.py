"""Static-fire test-stand ingestion, signal processing, and ballistic calibration package."""

from polecat.calibration.static_fire_tuner import (
    CALIBRATION_SCHEMA_SQL,
    BurnWindowMetrics,
    CalibrationResult,
    FilteredStaticFireLog,
    calibrate_from_static_fire,
    extract_burn_window_and_metrics,
    generate_synthetic_static_fire_csv,
    get_calibration_history,
    ingest_static_fire_csv,
)

__all__ = [
    "CALIBRATION_SCHEMA_SQL",
    "BurnWindowMetrics",
    "CalibrationResult",
    "FilteredStaticFireLog",
    "calibrate_from_static_fire",
    "extract_burn_window_and_metrics",
    "generate_synthetic_static_fire_csv",
    "get_calibration_history",
    "ingest_static_fire_csv",
]
