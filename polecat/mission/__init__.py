"""6-DoF flight mission digital twin and multi-stage trajectory optimizer."""

from polecat.mission.multistage_optimizer import (
    MAX_STATIC_MARGIN_CALIBERS,
    MIN_RAIL_EXIT_VELOCITY_M_S,
    MIN_STATIC_MARGIN_CALIBERS,
    MultiStageCandidate,
    MultiStageMissionRequirements,
    MultiStageOptimizationRecord,
    MultiStageOptimizationResult,
    RecoveryDispersionResult,
    StageDesignSummary,
    TwoStageFlightResult,
    list_multistage_runs,
    optimize_multistage_vehicle,
    simulate_two_stage_mission,
)
from polecat.mission.rocketpy_twin import (
    DEFAULT_MISSION_OUTPUT_DIR,
    FlightMissionResult,
    VehicleAirframeConfig,
    simulate_flight_mission,
    simulate_tvc_controlled_mission,
)

__all__ = [
    "DEFAULT_MISSION_OUTPUT_DIR",
    "MAX_STATIC_MARGIN_CALIBERS",
    "MIN_RAIL_EXIT_VELOCITY_M_S",
    "MIN_STATIC_MARGIN_CALIBERS",
    "FlightMissionResult",
    "MultiStageCandidate",
    "MultiStageMissionRequirements",
    "MultiStageOptimizationRecord",
    "MultiStageOptimizationResult",
    "RecoveryDispersionResult",
    "StageDesignSummary",
    "TwoStageFlightResult",
    "VehicleAirframeConfig",
    "list_multistage_runs",
    "optimize_multistage_vehicle",
    "simulate_flight_mission",
    "simulate_tvc_controlled_mission",
    "simulate_two_stage_mission",
]
