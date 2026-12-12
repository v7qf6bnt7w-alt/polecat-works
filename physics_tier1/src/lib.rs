//! Sub-50ms Tier-1 physics kernels for regeneratively cooled aerospike, liquid, hybrid, and solid propulsion.

/// Wake closure regime for truncated toroidal aerospike nozzles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AerospikeWakeRegime {
    OpenWake,
    ClosedWake,
}

/// Evaluate isentropic stagnation-to-static temperature ratio `T / T0`.
#[must_use]
pub fn isentropic_temp_ratio(mach: f64, gamma: f64) -> f64 {
    1.0 / (1.0 + 0.5 * (gamma - 1.0) * mach * mach)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sonic_temp_ratio_matches_isentropic_law() {
        let ratio = isentropic_temp_ratio(1.0, 1.4);
        assert!((ratio - (1.0 / 1.2)).abs() < 1e-12);
    }
}
