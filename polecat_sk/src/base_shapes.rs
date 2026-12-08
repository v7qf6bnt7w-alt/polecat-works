use std::f32::consts::TAU;

use glam::{Vec2, Vec3};
use polecat_gk::primitives::SdfNode;

use crate::modulations::{LineModulation, SurfaceModulation};

/// Modulated solid cylinder along Z: ``r(phi, z_norm) = outer_radius(phi, z_norm)``.
#[derive(Clone, Debug)]
pub struct BaseCylinder {
    pub z_min_m: f32,
    pub z_max_m: f32,
    pub outer_radius: SurfaceModulation,
    lip: f32,
    r_max_bound: f32,
}

impl BaseCylinder {
    pub fn new(z_min_m: f32, z_max_m: f32, outer_radius: SurfaceModulation) -> Self {
        let z0 = z_min_m.min(z_max_m);
        let z1 = z_min_m.max(z_max_m).max(z0 + 1.0e-5);
        let (_, r_hi) = outer_radius.min_max();
        let lip = outer_radius.conservative_lipschitz(z1 - z0);
        Self {
            z_min_m: z0,
            z_max_m: z1,
            outer_radius,
            lip,
            r_max_bound: r_hi.max(1.0e-4),
        }
    }
}

impl SdfNode for BaseCylinder {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let span = self.z_max_m - self.z_min_m;
        let z_norm = ((p.z - self.z_min_m) / span).clamp(0.0, 1.0);
        let phi = p.y.atan2(p.x).rem_euclid(TAU);
        let r = (p.x * p.x + p.y * p.y).sqrt();
        let r_out = self.outer_radius.eval(phi, z_norm).max(1.0e-5);

        let d_r = r - r_out;
        let d_z = (self.z_min_m - p.z).max(p.z - self.z_max_m);
        let outside = Vec2::new(d_r.max(0.0), d_z.max(0.0)).length();
        d_r.max(d_z).min(0.0) + outside
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.r_max_bound, -self.r_max_bound, self.z_min_m),
            Vec3::new(self.r_max_bound, self.r_max_bound, self.z_max_m),
        )
    }

    fn lipschitz(&self) -> f32 {
        self.lip
    }
}

/// Hollow modulated annular pipe along Z driven by ``inner_radius`` & ``outer_radius``.
#[derive(Clone, Debug)]
pub struct BasePipe {
    pub z_min_m: f32,
    pub z_max_m: f32,
    pub inner_radius: SurfaceModulation,
    pub outer_radius: SurfaceModulation,
    lip: f32,
    r_max_bound: f32,
}

impl BasePipe {
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        inner_radius: SurfaceModulation,
        outer_radius: SurfaceModulation,
    ) -> Self {
        let z0 = z_min_m.min(z_max_m);
        let z1 = z_min_m.max(z_max_m).max(z0 + 1.0e-5);
        let span = z1 - z0;
        let (_, r_out_hi) = outer_radius.min_max();
        let lip = outer_radius
            .conservative_lipschitz(span)
            .max(inner_radius.conservative_lipschitz(span));
        Self {
            z_min_m: z0,
            z_max_m: z1,
            inner_radius,
            outer_radius,
            lip,
            r_max_bound: r_out_hi.max(1.0e-4),
        }
    }
}

impl SdfNode for BasePipe {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let span = self.z_max_m - self.z_min_m;
        let z_norm = ((p.z - self.z_min_m) / span).clamp(0.0, 1.0);
        let phi = p.y.atan2(p.x).rem_euclid(TAU);
        let r = (p.x * p.x + p.y * p.y).sqrt();

        let r_in = self.inner_radius.eval(phi, z_norm).max(0.0);
        let r_out = self.outer_radius.eval(phi, z_norm).max(r_in + 1.0e-4);

        let d_r = (r - r_out).max(r_in - r);
        let d_z = (self.z_min_m - p.z).max(p.z - self.z_max_m);
        let outside = Vec2::new(d_r.max(0.0), d_z.max(0.0)).length();
        d_r.max(d_z).min(0.0) + outside
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.r_max_bound, -self.r_max_bound, self.z_min_m),
            Vec3::new(self.r_max_bound, self.r_max_bound, self.z_max_m),
        )
    }

    fn lipschitz(&self) -> f32 {
        self.lip
    }
}

/// Azimuthally modulated elliptical torus ring centered at ``z_center_m``.
#[derive(Clone, Debug)]
pub struct BaseRing {
    pub z_center_m: f32,
    pub major_radius: LineModulation,
    pub minor_radius_r: LineModulation,
    pub minor_radius_z: LineModulation,
    r_max_bound: f32,
    z_half_bound: f32,
}

impl BaseRing {
    pub fn new(
        z_center_m: f32,
        major_radius: LineModulation,
        minor_radius_r: LineModulation,
        minor_radius_z: LineModulation,
    ) -> Self {
        let (_, r_maj_hi) = major_radius.min_max();
        let (_, r_min_r_hi) = minor_radius_r.min_max();
        let (_, r_min_z_hi) = minor_radius_z.min_max();
        Self {
            z_center_m,
            major_radius,
            minor_radius_r,
            minor_radius_z,
            r_max_bound: (r_maj_hi + r_min_r_hi).max(1.0e-3),
            z_half_bound: r_min_z_hi.max(1.0e-3),
        }
    }
}

impl SdfNode for BaseRing {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let phi_norm = p.y.atan2(p.x).rem_euclid(TAU) / TAU;
        let r = (p.x * p.x + p.y * p.y).sqrt();
        let r_maj = self.major_radius.eval(phi_norm).max(1.0e-4);
        let ar = self.minor_radius_r.eval(phi_norm).max(1.0e-4);
        let az = self.minor_radius_z.eval(phi_norm).max(1.0e-4);

        let qr = (r - r_maj) / ar;
        let qz = (p.z - self.z_center_m) / az;
        let norm_e = (qr * qr + qz * qz).sqrt();
        (norm_e - 1.0) * ar.min(az)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(
                -self.r_max_bound,
                -self.r_max_bound,
                self.z_center_m - self.z_half_bound,
            ),
            Vec3::new(
                self.r_max_bound,
                self.r_max_bound,
                self.z_center_m + self.z_half_bound,
            ),
        )
    }

    fn lipschitz(&self) -> f32 {
        2.0
    }
}

/// Axisymmetric dome/bulkhead lens whose axial envelope ``z_bottom(r/R) .. z_top(r/R)``
/// varies radially via ``LineModulation`` curves.
#[derive(Clone, Debug)]
pub struct BaseLens {
    pub r_outer_m: f32,
    pub z_bottom: LineModulation,
    pub z_top: LineModulation,
    z_min_bound: f32,
    z_max_bound: f32,
    lip: f32,
}

impl BaseLens {
    pub fn new(r_outer_m: f32, z_bottom: LineModulation, z_top: LineModulation) -> Self {
        let r_eff = r_outer_m.max(1.0e-4);
        let (zb_lo, _) = z_bottom.min_max();
        let (_, zt_hi) = z_top.min_max();
        let slope = z_bottom
            .max_slope_du()
            .max(z_top.max_slope_du())
            / r_eff;
        Self {
            r_outer_m: r_eff,
            z_bottom,
            z_top,
            z_min_bound: zb_lo,
            z_max_bound: zt_hi.max(zb_lo + 1.0e-4),
            lip: (1.0 + slope * slope).sqrt().clamp(1.0, 4.0),
        }
    }
}

impl SdfNode for BaseLens {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let r = (p.x * p.x + p.y * p.y).sqrt();
        let r_norm = (r / self.r_outer_m).clamp(0.0, 1.0);
        let zb = self.z_bottom.eval(r_norm);
        let zt = self.z_top.eval(r_norm).max(zb + 1.0e-4);

        let d_z = (zb - p.z).max(p.z - zt);
        let d_r = r - self.r_outer_m;
        let outside = Vec2::new(d_r.max(0.0), d_z.max(0.0)).length();
        d_r.max(d_z).min(0.0) + outside
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.r_outer_m, -self.r_outer_m, self.z_min_bound),
            Vec3::new(self.r_outer_m, self.r_outer_m, self.z_max_bound),
        )
    }

    fn lipschitz(&self) -> f32 {
        self.lip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulated_base_pipe_and_lens_have_accurate_signed_distances() {
        let pipe = BasePipe::new(
            0.0,
            0.080,
            SurfaceModulation::Constant(0.015),
            SurfaceModulation::FromLineZ(LineModulation::linear(0.022, 0.028)),
        );
        assert!(pipe.distance(Vec3::new(0.0185, 0.0, 0.040)) < -1.0e-3);
        assert!(pipe.distance(Vec3::new(0.005, 0.0, 0.040)) > 5.0e-3);

        let lens = BaseLens::new(
            0.030,
            LineModulation::Constant(0.0),
            LineModulation::Harmonic {
                base: 0.012,
                amplitude: 0.004,
                cycles: 0.25,
                phase_rad: 0.0,
            },
        );
        assert!(lens.distance(Vec3::new(0.0, 0.0, 0.006)) < 0.0);
        assert!(lens.distance(Vec3::new(0.0, 0.0, 0.025)) > 0.0);
    }
}
