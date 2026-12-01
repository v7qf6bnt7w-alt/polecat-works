"""Polecat Works: deterministic, self-learning solid rocket motor engineering platform.

All physical quantities are coherent SI (Pa, K, m, kg, s, N). See
:mod:`polecat.config` for the unit policy and data models, and
:mod:`polecat.database` for the material/propellant property store.
"""

from polecat.cad.dfm_validator import (
    validate_dfm,
)
from polecat.cad.generator import (
    generate_motor_cad,
    validate_step_file,
)
from polecat.calibration.static_fire_tuner import (
    calibrate_from_static_fire,
)
from polecat.config import (
    DesignRequirements,
    EngineState,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
)
from polecat.database import (
    get_material_props,
    get_propellant_props,
)
from polecat.fea.structural_check import (
    optimize_wall_thickness,
    verify_structure_fea,
)
from polecat.fea.thermal_coupling import (
    run_coupled_thermo_structural_fea,
)
from polecat.fea.topology_opt import (
    run_topology_optimization,
)
from polecat.learning.optimizer import (
    CandidateArchitecture,
    OptimizationCycleResult,
    VerifiedFinalist,
    optimize_engine_architecture,
)
from polecat.learning.retroactive_engine import (
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
)
from polecat.learning.surrogate_model import (
    PolecatPhysicsSurrogate,
    RetrainStatus,
    SurrogatePrediction,
    retrain_if_ready,
    train_surrogate_model,
)
from polecat.memory.design_store import (
    DEFAULT_MEMORY_DB_PATH,
    FEATURE_NAMES,
    DesignRunRecord,
    DesignRunStatus,
    FailureDiagnostic,
    WarmStartMatch,
    WarmStartPriors,
    compute_warm_start_priors,
    featurize_design,
    featurize_requirements,
    get_design_lineage,
    get_design_run,
    get_failure_diagnostic,
    init_memory_db,
    query_nearest_designs,
    record_design_run,
)
from polecat.solvers.ballistics_1d import (
    plot_ballistics_preview,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_MEMORY_DB_PATH",
    "FEATURE_NAMES",
    "CandidateArchitecture",
    "DesignRequirements",
    "DesignRunRecord",
    "DesignRunStatus",
    "EngineState",
    "FailureDiagnostic",
    "ManufacturingProfile",
    "MaterialId",
    "OptimizationCycleResult",
    "PolecatPhysicsSurrogate",
    "PropellantId",
    "RetrainStatus",
    "SurrogatePrediction",
    "VerifiedFinalist",
    "WarmStartMatch",
    "WarmStartPriors",
    "__version__",
    "calibrate_from_static_fire",
    "compute_warm_start_priors",
    "featurize_design",
    "featurize_requirements",
    "generate_motor_cad",
    "get_design_lineage",
    "get_design_run",
    "get_failure_diagnostic",
    "get_material_props",
    "get_propellant_props",
    "init_memory_db",
    "mine_engineering_rules",
    "optimize_engine_architecture",
    "optimize_wall_thickness",
    "plot_ballistics_preview",
    "promote_pareto_archive",
    "query_nearest_designs",
    "record_design_run",
    "retrain_if_ready",
    "retroactive_audit",
    "run_coupled_thermo_structural_fea",
    "run_topology_optimization",
    "solve_ballistics_1d",
    "train_surrogate_model",
    "validate_dfm",
    "validate_step_file",
    "verify_structure_fea",
]

__version__ = "0.1.0"
