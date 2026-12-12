//! Async process-isolated Tier-2/Tier-3 solver adapters for SU2 and CalculiX.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalSolverBackend {
    Su2Rans,
    Su2DiscreteAdjoint,
    CalculixThermoElastoPlastic,
}
