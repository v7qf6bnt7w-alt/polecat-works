pub use crate::curvatures::{sinter_g2, smax_g2, smin_g2, ssub_g2};
use crate::primitives::SdfNode;
use glam::Vec3;
use std::sync::Arc;

/// Blending kernel for `SmoothUnion` / `SmoothSubtract` where `k` is physical blend radius [m].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothBlendMode {
    Polynomial,
    Exponential,
    QuinticG2,
}

#[inline]
pub fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1.0e-9 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - 0.25 * h * h * k
}

/// G2/C3 quintic polynomial smooth-min operator for smooth aerospace fillet transitions.
#[inline]
pub fn smin_poly_g2(a: f32, b: f32, k: f32) -> f32 {
    smin_g2(a, b, k)
}

#[inline]
pub fn smin_exp(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1.0e-9 {
        return a.min(b);
    }
    // Map quadratic fillet radius k to exponential log-sum-exp scale so the corner shift
    // at a = b = 0 stays physically comparable (~k/4).
    let scale = (k / (4.0 * std::f32::consts::LN_2)).max(1.0e-9);
    let m = a.min(b);
    m - ((-((a - m) / scale)).exp() + (-((b - m) / scale)).exp()).ln() * scale
}

/// Exact Boolean Union `min(a, b)`.
pub struct Union {
    pub a: Arc<dyn SdfNode>,
    pub b: Arc<dyn SdfNode>,
}

impl SdfNode for Union {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        self.a.distance(p).min(self.b.distance(p))
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (a0, a1) = self.a.bounds();
        let (b0, b1) = self.b.bounds();
        (a0.min(b0), a1.max(b1))
    }

    fn lipschitz(&self) -> f32 {
        self.a.lipschitz().max(self.b.lipschitz())
    }
}

/// Exact Boolean Subtraction `a \ b = max(a, -b)`.
pub struct Subtract {
    pub a: Arc<dyn SdfNode>,
    pub b: Arc<dyn SdfNode>,
}

impl SdfNode for Subtract {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        self.a.distance(p).max(-self.b.distance(p))
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        self.a.bounds()
    }

    fn lipschitz(&self) -> f32 {
        self.a.lipschitz().max(self.b.lipschitz())
    }
}

/// Exact Boolean Intersection `max(a, b)`.
pub struct Intersect {
    pub a: Arc<dyn SdfNode>,
    pub b: Arc<dyn SdfNode>,
}

impl SdfNode for Intersect {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        self.a.distance(p).max(self.b.distance(p))
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (a0, a1) = self.a.bounds();
        let (b0, b1) = self.b.bounds();
        let lo = a0.max(b0);
        let hi = a1.min(b1);
        (lo.min(hi), lo.max(hi))
    }

    fn lipschitz(&self) -> f32 {
        self.a.lipschitz().max(self.b.lipschitz())
    }
}

/// Hollow shell transformation `|d| - half_thickness`.
pub struct Shell {
    pub child: Arc<dyn SdfNode>,
    pub half_thickness: f32,
}

impl SdfNode for Shell {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        self.child.distance(p).abs() - self.half_thickness
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (lo, hi) = self.child.bounds();
        let pad = Vec3::splat(self.half_thickness.max(0.0));
        (lo - pad, hi + pad)
    }

    fn lipschitz(&self) -> f32 {
        self.child.lipschitz()
    }
}

/// Stress-relieving filleted Smooth Union parameterized by blend radius `k` [m].
pub struct SmoothUnion {
    pub a: Arc<dyn SdfNode>,
    pub b: Arc<dyn SdfNode>,
    pub k: f32,
    pub mode: SmoothBlendMode,
}

impl SmoothUnion {
    pub fn g2(a: Arc<dyn SdfNode>, b: Arc<dyn SdfNode>, k: f32) -> Self {
        Self {
            a,
            b,
            k,
            mode: SmoothBlendMode::QuinticG2,
        }
    }
}

impl SdfNode for SmoothUnion {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let da = self.a.distance(p);
        let db = self.b.distance(p);
        match self.mode {
            SmoothBlendMode::Polynomial => smin_poly(da, db, self.k),
            SmoothBlendMode::Exponential => smin_exp(da, db, self.k),
            SmoothBlendMode::QuinticG2 => smin_g2(da, db, self.k),
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (a0, a1) = self.a.bounds();
        let (b0, b1) = self.b.bounds();
        let pad = Vec3::splat(self.k.max(0.0));
        (a0.min(b0) - pad, a1.max(b1) + pad)
    }

    fn lipschitz(&self) -> f32 {
        self.a.lipschitz().max(self.b.lipschitz())
    }
}

/// Stress-relieving filleted Smooth Subtraction parameterized by blend radius `k` [m].
pub struct SmoothSubtract {
    pub a: Arc<dyn SdfNode>,
    pub b: Arc<dyn SdfNode>,
    pub k: f32,
    pub mode: SmoothBlendMode,
}

impl SmoothSubtract {
    pub fn g2(a: Arc<dyn SdfNode>, b: Arc<dyn SdfNode>, k: f32) -> Self {
        Self {
            a,
            b,
            k,
            mode: SmoothBlendMode::QuinticG2,
        }
    }
}

impl SdfNode for SmoothSubtract {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let da = self.a.distance(p);
        let db = self.b.distance(p);
        match self.mode {
            SmoothBlendMode::Polynomial => {
                if self.k <= 1.0e-9 {
                    da.max(-db)
                } else {
                    let h = (self.k - (da + db).abs()).max(0.0) / self.k;
                    da.max(-db) + 0.25 * h * h * self.k
                }
            }
            SmoothBlendMode::Exponential => -smin_exp(-da, db, self.k),
            SmoothBlendMode::QuinticG2 => ssub_g2(da, db, self.k),
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (lo, hi) = self.a.bounds();
        let pad = Vec3::splat(self.k.max(0.0));
        (lo - pad, hi + pad)
    }

    fn lipschitz(&self) -> f32 {
        self.a.lipschitz().max(self.b.lipschitz())
    }
}

/// Uniform morphological offset (`phi' = phi - delta_m`): `delta_m > 0` thickens outward.
pub struct Offset {
    pub child: Arc<dyn SdfNode>,
    pub delta_m: f32,
}

impl SdfNode for Offset {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        self.child.distance(p) - self.delta_m
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (lo, hi) = self.child.bounds();
        let pad = Vec3::splat(self.delta_m.abs());
        (lo - pad, hi + pad)
    }

    fn lipschitz(&self) -> f32 {
        self.child.lipschitz()
    }
}
