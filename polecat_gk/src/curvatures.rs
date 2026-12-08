use glam::Vec3;

use crate::csg::SmoothBlendMode;
use crate::primitives::SdfNode;

/// Quintic polynomial G2-continuous (strictly C3-continuous) smooth-minimum kernel.
///
/// Uses `P(h) = (5*h^4 - 2*h^5) / 20` on `h = clamp((k - |a - b|) / k, 0, 1)`, guaranteeing
/// `P(0) = P'(0) = P''(0) = P'''(0) = 0` at the outer blend shoulder `|a - b| = k` and
/// `P(1) = 0.15`, `P'(1) = 0.5`, `P''(1) = 1.0`, `P'''(1) = 0` at the symmetry plane `a = b`.
/// Eliminates curvature jumps and flow-separation corners at manifold/rib/chamber junctions.
#[inline]
pub fn smin_g2(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1.0e-9 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    let h2 = h * h;
    let h4 = h2 * h2;
    a.min(b) - k * h4 * (5.0 - 2.0 * h) * 0.05
}

/// Quintic polynomial G2-continuous smooth-maximum operator `-smin_g2(-a, -b, k)`.
#[inline]
pub fn smax_g2(a: f32, b: f32, k: f32) -> f32 {
    -smin_g2(-a, -b, k)
}

/// Quintic polynomial G2-continuous smooth subtraction `a \ b = smax_g2(a, -b, k)`.
#[inline]
pub fn ssub_g2(a: f32, b: f32, k: f32) -> f32 {
    -smin_g2(-a, b, k)
}

/// Quintic polynomial G2-continuous smooth intersection `smax_g2(a, b, k)`.
#[inline]
pub fn sinter_g2(a: f32, b: f32, k: f32) -> f32 {
    smax_g2(a, b, k)
}

/// Differential-geometric surface curvature invariants extracted from an implicit SDF.
#[derive(Clone, Copy, Debug, Default)]
pub struct CurvatureMetrics {
    /// Divergence of the unit normal `div(grad(phi) / |grad(phi)|) = kappa_1 + kappa_2` [1/m].
    pub total_curvature_div_n_inv_m: f32,
    /// Mean curvature `H = 0.5 * div(n)` [1/m].
    pub mean_curvature_inv_m: f32,
    /// Gaussian curvature `K = kappa_1 * kappa_2` [1/m^2].
    pub gaussian_curvature_inv_m2: f32,
    /// Larger principal curvature `kappa_1` [1/m].
    pub k1_inv_m: f32,
    /// Smaller principal curvature `kappa_2` [1/m].
    pub k2_inv_m: f32,
    /// Gradient magnitude `|grad(phi)|` [-].
    pub gradient_norm: f32,
}

/// Evaluate gradient, Hessian, unit-normal divergence `div(grad(phi)/|grad(phi)|)`, mean curvature,
/// and Gaussian curvature at `p` using a 19-point second-order central stencil in `f64`.
pub fn evaluate_curvature_metrics(sdf: &dyn SdfNode, p: Vec3, eps_m: f32) -> CurvatureMetrics {
    let e = eps_m.max(1.0e-5);
    let eps = f64::from(e);
    let inv_2eps = 0.5 / eps;
    let inv_eps2 = 1.0 / (eps * eps);
    let inv_4eps2 = 0.25 * inv_eps2;

    let f0 = f64::from(sdf.distance(p));
    let fxp = f64::from(sdf.distance(p + Vec3::new(e, 0.0, 0.0)));
    let fxm = f64::from(sdf.distance(p - Vec3::new(e, 0.0, 0.0)));
    let fyp = f64::from(sdf.distance(p + Vec3::new(0.0, e, 0.0)));
    let fym = f64::from(sdf.distance(p - Vec3::new(0.0, e, 0.0)));
    let fzp = f64::from(sdf.distance(p + Vec3::new(0.0, 0.0, e)));
    let fzm = f64::from(sdf.distance(p - Vec3::new(0.0, 0.0, e)));

    let gx = (fxp - fxm) * inv_2eps;
    let gy = (fyp - fym) * inv_2eps;
    let gz = (fzp - fzm) * inv_2eps;
    let g_sq = gx * gx + gy * gy + gz * gz;
    let g = g_sq.sqrt();

    if g < 1.0e-6 {
        // Sharp edge/ridge or medial axis singularity: trigger curvature refinement.
        let k_sing = (1.0 / eps) as f32;
        return CurvatureMetrics {
            total_curvature_div_n_inv_m: k_sing,
            mean_curvature_inv_m: 0.5 * k_sing,
            gaussian_curvature_inv_m2: 0.0,
            k1_inv_m: 0.5 * k_sing,
            k2_inv_m: 0.5 * k_sing,
            gradient_norm: g as f32,
        };
    }

    let hxx = (fxp - 2.0 * f0 + fxm) * inv_eps2;
    let hyy = (fyp - 2.0 * f0 + fym) * inv_eps2;
    let hzz = (fzp - 2.0 * f0 + fzm) * inv_eps2;

    let f_xpyp = f64::from(sdf.distance(p + Vec3::new(e, e, 0.0)));
    let f_xpym = f64::from(sdf.distance(p + Vec3::new(e, -e, 0.0)));
    let f_xmyp = f64::from(sdf.distance(p + Vec3::new(-e, e, 0.0)));
    let f_xmym = f64::from(sdf.distance(p + Vec3::new(-e, -e, 0.0)));
    let hxy = (f_xpyp - f_xpym - f_xmyp + f_xmym) * inv_4eps2;

    let f_xpzp = f64::from(sdf.distance(p + Vec3::new(e, 0.0, e)));
    let f_xpzm = f64::from(sdf.distance(p + Vec3::new(e, 0.0, -e)));
    let f_xmzp = f64::from(sdf.distance(p + Vec3::new(-e, 0.0, e)));
    let f_xmzm = f64::from(sdf.distance(p + Vec3::new(-e, 0.0, -e)));
    let hxz = (f_xpzp - f_xpzm - f_xmzp + f_xmzm) * inv_4eps2;

    let f_ypzp = f64::from(sdf.distance(p + Vec3::new(0.0, e, e)));
    let f_ypzm = f64::from(sdf.distance(p + Vec3::new(0.0, e, -e)));
    let f_ymzp = f64::from(sdf.distance(p + Vec3::new(0.0, -e, e)));
    let f_ymzm = f64::from(sdf.distance(p + Vec3::new(0.0, -e, -e)));
    let hyz = (f_ypzp - f_ypzm - f_ymzp + f_ymzm) * inv_4eps2;

    let g_h_g = gx * gx * hxx
        + gy * gy * hyy
        + gz * gz * hzz
        + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz);
    let trace_h = hxx + hyy + hzz;
    let div_n = (g_sq * trace_h - g_h_g) / (g_sq * g);
    let h_mean = 0.5 * div_n;

    // Cofactor (adjugate) quadratic form for Gaussian curvature K = g^T adj(H) g / |g|^4
    let adj_xx = hyy * hzz - hyz * hyz;
    let adj_yy = hxx * hzz - hxz * hxz;
    let adj_zz = hxx * hyy - hxy * hxy;
    let adj_xy = hxz * hyz - hxy * hzz;
    let adj_xz = hxy * hyz - hxz * hyy;
    let adj_yz = hxy * hxz - hyz * hxx;
    let g_adj_g = gx * gx * adj_xx
        + gy * gy * adj_yy
        + gz * gz * adj_zz
        + 2.0 * (gx * gy * adj_xy + gx * gz * adj_xz + gy * gz * adj_yz);
    let k_gauss = g_adj_g / (g_sq * g_sq);

    let disc = (h_mean * h_mean - k_gauss).max(0.0).sqrt();
    let k1 = h_mean + disc;
    let k2 = h_mean - disc;

    CurvatureMetrics {
        total_curvature_div_n_inv_m: div_n as f32,
        mean_curvature_inv_m: h_mean as f32,
        gaussian_curvature_inv_m2: k_gauss as f32,
        k1_inv_m: k1 as f32,
        k2_inv_m: k2 as f32,
        gradient_norm: g as f32,
    }
}

/// Evaluate signed total curvature `div(grad(phi) / |grad(phi)|)` [1/m] at `p`.
#[inline]
pub fn div_unit_normal(sdf: &dyn SdfNode, p: Vec3, eps_m: f32) -> f32 {
    evaluate_curvature_metrics(sdf, p, eps_m).total_curvature_div_n_inv_m
}

/// Evaluate signed mean curvature `H = 0.5 * div(grad(phi) / |grad(phi)|)` [1/m] at `p`.
#[inline]
pub fn mean_curvature(sdf: &dyn SdfNode, p: Vec3, eps_m: f32) -> f32 {
    evaluate_curvature_metrics(sdf, p, eps_m).mean_curvature_inv_m
}

/// Estimate analytical structural stress concentration factor `Kt` for a structural wall/rib
/// or manifold junction blended with radius `blend_k_m` on a wall of thickness `wall_thickness_m`.
///
/// Quintic G2 fillets eliminate the C1 curvature jump at the blend shoulder (`h = 0`), reducing
/// tangent stress peaking below `Kt < 1.10` for aerospace blend ratios (`blend_k_m / wall_thickness_m >= 0.25`).
pub fn estimate_fillet_kt(blend_k_m: f32, wall_thickness_m: f32, mode: SmoothBlendMode) -> f32 {
    let t = wall_thickness_m.max(1.0e-5);
    let ratio = (blend_k_m.max(0.0) / t).clamp(0.0, 4.0);
    if ratio <= 1.0e-5 {
        return 2.80;
    }
    match mode {
        SmoothBlendMode::Polynomial => 1.0 + 0.28 / (ratio + 0.14).sqrt(),
        SmoothBlendMode::Exponential => 1.0 + 0.16 / (ratio + 0.14).sqrt(),
        SmoothBlendMode::QuinticG2 => 1.0 + 0.048 / (ratio + 0.08).sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{Cylinder, Sphere};

    #[test]
    fn quintic_g2_is_c2_continuous_across_shoulder_and_symmetry_plane() {
        let k = 0.004_f32;
        let eps = 1.0e-4_f32;
        // Sample phi(d) = smin_g2(0.0, d, k) across both d = 0 (a = b) and d = k (|a - b| = k)
        let eval_f = |d: f32| smin_g2(0.0, d, k);
        let d2 = |d: f32| {
            (eval_f(d + eps) - 2.0 * eval_f(d) + eval_f(d - eps)) / (eps * eps)
        };

        // Symmetry plane d = 0: second derivative matches -1/k smoothly across d = -2e -> 0 -> +2e
        let k_left = d2(-2.0 * eps);
        let k_mid = d2(0.0);
        let k_right = d2(2.0 * eps);
        let expected_mid = -1.0 / k;
        assert!(
            (k_mid - expected_mid).abs() / expected_mid.abs() < 0.01
                && (k_left - k_mid).abs() / k_mid.abs() < 0.015
                && (k_right - k_mid).abs() / k_mid.abs() < 0.015,
            "C2 jump at symmetry plane: k_left={k_left}, k_mid={k_mid}, k_right={k_right}"
        );

        // Outer blend shoulder d = k: second derivative converges smoothly to 0 (< 2% of C1 jump)
        let s_in = d2(k - 2.0 * eps);
        let s_edge = d2(k);
        let s_out = d2(k + 2.0 * eps);
        assert!(s_out.abs() < 1.0e-3, "s_out={s_out}");
        assert!(
            s_edge.abs() < 0.25 && s_in.abs() < 2.5,
            "Shoulder curvature jump: s_in={s_in}, s_edge={s_edge}"
        );

        // Compare against quadratic smin_poly C1 shoulder step (which jumps by 1/(2k) = 125)
        let eval_poly = |d: f32| crate::csg::smin_poly(0.0, d, k);
        let poly_step = ((eval_poly(k - eps) - 2.0 * eval_poly(k - 2.0 * eps)
            + eval_poly(k - 3.0 * eps))
            / (eps * eps))
            .abs();
        assert!(poly_step > 50.0, "expected quadratic C1 jump, got {poly_step}");

        // Smooth subtraction matches smax(a, -b) outside blend band and fillets inside
        assert!((ssub_g2(-0.002, 0.010, k) - (-0.002)).abs() < 1.0e-7);
        assert!(ssub_g2(-0.001, -0.001, k) > 0.001 - 1.0e-6);
    }

    #[test]
    fn analytical_curvatures_match_sphere_and_cylinder() {
        let r_sph = 0.025_f32;
        let sph = Sphere { radius: r_sph };
        let m_sph = evaluate_curvature_metrics(&sph, Vec3::new(r_sph, 0.0, 0.0), 4.0e-4);
        let expected_div = 2.0 / r_sph;
        assert!(
            (m_sph.total_curvature_div_n_inv_m - expected_div).abs() / expected_div < 5.0e-3,
            "got {} expected {}",
            m_sph.total_curvature_div_n_inv_m,
            expected_div
        );
        let expected_gauss = 1.0 / (r_sph * r_sph);
        assert!(
            (m_sph.gaussian_curvature_inv_m2 - expected_gauss).abs() / expected_gauss < 5.0e-3,
            "got {} expected {}",
            m_sph.gaussian_curvature_inv_m2,
            expected_gauss
        );

        let r_cyl = 0.020_f32;
        let cyl = Cylinder {
            radius: r_cyl,
            half_height: 0.050,
        };
        let m_cyl = evaluate_curvature_metrics(&cyl, Vec3::new(r_cyl, 0.0, 0.0), 4.0e-4);
        assert!(
            (m_cyl.total_curvature_div_n_inv_m - (1.0 / r_cyl)).abs() < 0.1,
            "got {} expected {}",
            m_cyl.total_curvature_div_n_inv_m,
            1.0 / r_cyl
        );
        assert!(m_cyl.gaussian_curvature_inv_m2.abs() < 1.0e-2);
    }

    #[test]
    fn g2_fillet_achieves_kt_below_1_10() {
        let kt_g2 = estimate_fillet_kt(0.0012, 0.0040, SmoothBlendMode::QuinticG2);
        let kt_poly = estimate_fillet_kt(0.0012, 0.0040, SmoothBlendMode::Polynomial);
        assert!(kt_g2 < 1.10, "kt_g2={kt_g2}");
        assert!(kt_g2 < kt_poly, "kt_g2={kt_g2} vs kt_poly={kt_poly}");
    }
}
