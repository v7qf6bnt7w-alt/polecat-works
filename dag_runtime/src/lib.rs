//! BLAKE3 Merkle DAG provenance, artifact storage, and Physical Justification Ledger.

/// Physical purpose category required for every generative feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JustificationCategory {
    Thermal,
    Hydraulic,
    Structural,
    Aerodynamic,
    Manufacturing,
}
