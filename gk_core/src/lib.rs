//! Double-precision analytical geometry kernel (`gk_core`) for rocket propulsion.
//!
//! Ownership boundary:
//! * C# (`sk_propulsion` / `PicoGK`) owns voxel, lattice, channel, and quasi-crystal synthesis.
//! * Rust (`gk_core` + `mesh_bridge`) owns double-precision `f64` Method-of-Characteristics (MOC),
//!   Class Shape Transformation (CST) profiles, B-Rep contours, and Hermite Dual Contouring.

/// Axial 2D axisymmetric coordinate `(z_m, r_m)` in double-precision SI meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisymmetricPoint {
    pub z_m: f64,
    pub r_m: f64,
}

/// Evaluate a double-precision Bernstein-polynomial CST curve `C(u) * S(u)` on `u in [0, 1]`.
#[must_use]
pub fn evaluate_cst_curve(u: f64, n1: f64, n2: f64, weights: &[f64]) -> f64 {
    let u_clamped = u.clamp(0.0, 1.0);
    let class_fn = u_clamped.powf(n1) * (1.0 - u_clamped).powf(n2);
    if weights.is_empty() {
        return class_fn;
    }
    let degree = weights.len() - 1;
    let mut shape = 0.0_f64;
    let mut binom = 1.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        if i > 0 {
            binom = binom * ((degree - i + 1) as f64) / (i as f64);
        }
        let basis = binom * u_clamped.powi(i as i32) * (1.0 - u_clamped).powi((degree - i) as i32);
        shape += w * basis;
    }
    class_fn * shape
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cst_curve_unit_endpoints_and_midpoint() {
        let mid = evaluate_cst_curve(0.5, 0.5, 1.0, &[1.0, 1.0]);
        assert!(mid > 0.0);
        assert_eq!(evaluate_cst_curve(0.0, 0.5, 1.0, &[1.0]), 0.0);
        assert_eq!(evaluate_cst_curve(1.0, 0.5, 1.0, &[1.0]), 0.0);
    }
}
