use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};
use polecat_gk::csg::smin_g2;
use polecat_gk::primitives::{ProfileInterpolation, SdfNode, sample_1d_profile};

use crate::modulations::{LineModulation, SurfaceModulation};

/// Toroidal constant-velocity distribution plenum whose cross-sectional area tapers around
/// azimuth ``phi`` as ``A(phi) = A_inlet * (1 - phi / (2*pi))`` to maintain constant propellant
/// feed velocity into cooling channels or injector orifices.
#[derive(Clone, Debug)]
pub struct ConstantVelocityManifold {
    pub z_center_m: f32,
    pub r_major_m: f32,
    pub area_inlet_m2: f32,
    pub inlet_phi_rad: f32,
    pub min_area_fraction: f32,
    pub teardrop_cap: bool,
    pub inlet_stub_length_m: f32,
    pub blend_k_m: f32,
}

impl ConstantVelocityManifold {
    pub fn new(
        z_center_m: f32,
        r_major_m: f32,
        area_inlet_m2: f32,
        inlet_phi_rad: f32,
        min_area_fraction: f32,
    ) -> Self {
        Self {
            z_center_m,
            r_major_m: r_major_m.max(2.0e-3),
            area_inlet_m2: area_inlet_m2.max(1.0e-7),
            inlet_phi_rad,
            min_area_fraction: min_area_fraction.clamp(0.05, 0.90),
            teardrop_cap: true,
            inlet_stub_length_m: 0.014,
            blend_k_m: 1.5e-3,
        }
    }

    /// Cross-sectional flow area ``A(phi) = A_inlet * (1 - phi_rel / (2*pi))`` [m^2].
    #[inline]
    pub fn area_at_phi(&self, phi_rad: f32) -> f32 {
        let dphi = (phi_rad - self.inlet_phi_rad).rem_euclid(TAU);
        let frac = (1.0 - dphi / TAU).max(self.min_area_fraction);
        self.area_inlet_m2 * frac
    }

    /// Equivalent local minor cross-section radius ``r(phi) = sqrt(A(phi) / pi)`` [m].
    #[inline]
    pub fn radius_at_phi(&self, phi_rad: f32) -> f32 {
        (self.area_at_phi(phi_rad) / PI).sqrt().max(2.0e-4)
    }

    fn raw_radius_at_phi(&self, phi_rad: f32) -> f32 {
        // Smooth cosine blend across a narrow 0.14 rad overlap right before inlet_phi_rad
        // so the full A_inlet section merges cleanly without a sharp discontinuity step.
        let dphi = (phi_rad - self.inlet_phi_rad).rem_euclid(TAU);
        let a_lin = self.area_at_phi(phi_rad);
        let blend_span = 0.14_f32;
        let a_eff = if dphi > TAU - blend_span {
            let t = (dphi - (TAU - blend_span)) / blend_span;
            let s = t * t * (3.0 - 2.0 * t);
            a_lin + (self.area_inlet_m2 - a_lin) * s
        } else {
            a_lin
        };
        (a_eff / PI).sqrt().max(2.0e-4)
    }
}

impl SdfNode for ConstantVelocityManifold {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let phi = p.y.atan2(p.x);
        let r_cyl = (p.x * p.x + p.y * p.y).sqrt();
        let rho = self.raw_radius_at_phi(phi);
        let dr = r_cyl - self.r_major_m;
        let dz = p.z - self.z_center_m;

        let d_ring = if self.teardrop_cap && dz > 0.0 {
            // Self-supporting 45-deg LPBF teardrop roof above torus centerline
            let cone_d = (dr.abs() + dz) * std::f32::consts::FRAC_1_SQRT_2 - rho * 1.15;
            let circ_d = (dr * dr + dz * dz).sqrt() - rho;
            circ_d.max(cone_d)
        } else {
            (dr * dr + dz * dz).sqrt() - rho
        };

        if self.inlet_stub_length_m > 1.0e-4 {
            let r_in = self.radius_at_phi(self.inlet_phi_rad);
            let dir = Vec2::new(self.inlet_phi_rad.cos(), self.inlet_phi_rad.sin());
            let radial_pos = p.x * dir.x + p.y * dir.y;
            let perp = (-p.x * dir.y + p.y * dir.x).abs();
            let a_start = self.r_major_m;
            let a_end = self.r_major_m + self.inlet_stub_length_m;
            let d_ax = (a_start - radial_pos).max(radial_pos - a_end);
            let d_rad = (perp * perp + dz * dz).sqrt() - r_in;
            let d_stub = d_rad.max(d_ax).min(0.0)
                + Vec2::new(d_rad.max(0.0), d_ax.max(0.0)).length();
            smin_g2(d_ring, d_stub, self.blend_k_m)
        } else {
            d_ring
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r_in = (self.area_inlet_m2 / PI).sqrt();
        let r_pad = self.r_major_m + r_in * 1.5 + self.inlet_stub_length_m.max(0.0);
        let z_pad = r_in * 1.5 + self.blend_k_m;
        (
            Vec3::new(-r_pad, -r_pad, self.z_center_m - z_pad),
            Vec3::new(r_pad, r_pad, self.z_center_m + z_pad),
        )
    }

    fn lipschitz(&self) -> f32 {
        1.5
    }
}

/// Pressure-bearing chamber/nozzle shell wrapped in helical or axial stiffening ribs blended
/// via G2 polynomial ``smin`` and constrained to self-supporting LPBF overhang angles (>= 45 deg).
#[derive(Clone, Debug)]
pub struct RibbedPressureShell {
    pub z_coords_m: Vec<f32>,
    pub r_inner_m: Vec<f32>,
    pub wall_thickness: LineModulation,
    pub n_ribs: usize,
    pub rib_height_m: f32,
    pub rib_width_m: f32,
    pub helix_angle_deg: f32,
    pub blend_k_m: f32,
    pub enforce_lpbf_overhang: bool,
    pub min_overhang_deg: f32,
    z_min: f32,
    z_max: f32,
    r_max_bound: f32,
    effective_twist_rad: f32,
    rib_surface: SurfaceModulation,
}

impl RibbedPressureShell {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z_coords_m: Vec<f32>,
        r_inner_m: Vec<f32>,
        wall_thickness: LineModulation,
        n_ribs: usize,
        rib_height_m: f32,
        rib_width_m: f32,
        helix_angle_deg: f32,
        blend_k_m: f32,
        enforce_lpbf_overhang: bool,
        min_overhang_deg: f32,
    ) -> Result<Self, String> {
        if z_coords_m.len() < 2 || z_coords_m.len() != r_inner_m.len() {
            return Err("RibbedPressureShell requires >=2 matching z_coords and r_inner points".into());
        }
        let mut idx: Vec<usize> = (0..z_coords_m.len()).collect();
        idx.sort_by(|&i, &j| z_coords_m[i].total_cmp(&z_coords_m[j]));
        let zs: Vec<f32> = idx.iter().map(|&i| z_coords_m[i]).collect();
        let rs: Vec<f32> = idx.iter().map(|&i| r_inner_m[i].max(1.0e-4)).collect();

        let z_min = zs[0];
        let z_max = zs[zs.len() - 1].max(z_min + 1.0e-4);
        let z_span = z_max - z_min;

        let min_ov = min_overhang_deg.clamp(30.0, 65.0);
        let clamped_helix_deg = if enforce_lpbf_overhang {
            let max_tilt = (90.0 - min_ov).max(5.0);
            helix_angle_deg.clamp(-max_tilt, max_tilt)
        } else {
            helix_angle_deg.clamp(-75.0, 75.0)
        };

        let (_, tw_hi) = wall_thickness.min_max();
        let r_in_max = rs.iter().copied().fold(0.0_f32, f32::max);
        let r_ref = (r_in_max + tw_hi).max(2.0e-3);
        let effective_twist_rad = (clamped_helix_deg.to_radians().tan() * z_span) / r_ref;

        let n_ribs_eff = n_ribs.max(1);
        let pitch_arc = (TAU * r_ref) / (n_ribs_eff as f32);
        let rib_w_rad = (rib_width_m / r_ref).clamp(0.015, 0.45 * (TAU / (n_ribs_eff as f32)));
        let flank_rad = (rib_height_m / r_ref).max(0.012).min(0.25 * (TAU / (n_ribs_eff as f32)));
        let _ = pitch_arc;

        let rib_surface = SurfaceModulation::HelicalRibs {
            base: 0.0,
            n_ribs: n_ribs_eff,
            rib_height_m: rib_height_m.max(0.0),
            rib_width_rad: rib_w_rad,
            twist_rad: effective_twist_rad,
            flank_blend_rad: flank_rad,
        };

        Ok(Self {
            z_coords_m: zs,
            r_inner_m: rs,
            wall_thickness,
            n_ribs: n_ribs_eff,
            rib_height_m: rib_height_m.max(0.0),
            rib_width_m,
            helix_angle_deg: clamped_helix_deg,
            blend_k_m: blend_k_m.max(0.0),
            enforce_lpbf_overhang,
            min_overhang_deg: min_ov,
            z_min,
            z_max,
            r_max_bound: r_in_max + tw_hi + rib_height_m.max(0.0) + blend_k_m.max(0.0),
            effective_twist_rad,
            rib_surface,
        })
    }

    pub fn effective_helix_angle_deg(&self) -> f32 {
        self.helix_angle_deg
    }

    pub fn effective_twist_rad(&self) -> f32 {
        self.effective_twist_rad
    }
}

impl SdfNode for RibbedPressureShell {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let span = self.z_max - self.z_min;
        let z_clamped = p.z.clamp(self.z_min, self.z_max);
        let z_norm = ((z_clamped - self.z_min) / span).clamp(0.0, 1.0);
        let phi = p.y.atan2(p.x).rem_euclid(TAU);
        let r = (p.x * p.x + p.y * p.y).sqrt();

        let r_in = sample_1d_profile(
            &self.z_coords_m,
            &self.r_inner_m,
            &[z_clamped],
            ProfileInterpolation::Linear,
        )[0];
        let t_w = self.wall_thickness.eval(z_norm).max(5.0e-4);
        let r_out_base = r_in + t_w;
        let rib_bump = if self.rib_height_m > 1.0e-6 {
            self.rib_surface.eval(phi, z_norm)
        } else {
            0.0
        };

        let d_z = (self.z_min - p.z).max(p.z - self.z_max);
        let d_base_rad = (r - r_out_base).max(r_in - r);
        let d_shell =
            d_base_rad.max(d_z).min(0.0) + Vec2::new(d_base_rad.max(0.0), d_z.max(0.0)).length();

        if self.rib_height_m <= 1.0e-6 {
            return d_shell;
        }

        // Rib ridge ring anchored from r_out_base - 0.5*t_w outward by rib_bump
        let r_out_rib = r_out_base + rib_bump;
        let d_rib_rad = (r - r_out_rib).max((r_out_base - 0.35 * t_w) - r);
        let d_rib =
            d_rib_rad.max(d_z).min(0.0) + Vec2::new(d_rib_rad.max(0.0), d_z.max(0.0)).length();

        let fused = smin_g2(d_shell, d_rib, self.blend_k_m);
        // Guarantee internal chamber bore remains strictly clean & unoccluded by fillet blend
        fused.max(r_in - r)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.r_max_bound, -self.r_max_bound, self.z_min),
            Vec3::new(self.r_max_bound, self.r_max_bound, self.z_max),
        )
    }

    fn lipschitz(&self) -> f32 {
        2.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_manifold_tapers_area_linearly() {
        let man = ConstantVelocityManifold::new(0.04, 0.036, 1.2e-4, 0.0, 0.15);
        let a0 = man.area_at_phi(0.0);
        let a90 = man.area_at_phi(0.5 * PI);
        let a180 = man.area_at_phi(PI);
        let a270 = man.area_at_phi(1.5 * PI);
        assert!((a0 - 1.2e-4).abs() < 1.0e-8);
        assert!((a90 - 0.9e-4).abs() < 1.0e-8);
        assert!((a180 - 0.6e-4).abs() < 1.0e-8);
        assert!((a270 - 0.3e-4).abs() < 1.0e-8);
    }

    #[test]
    fn ribbed_pressure_shell_clamps_helix_for_lpbf_overhang() {
        let shell = RibbedPressureShell::new(
            vec![0.0, 0.09],
            vec![0.025, 0.025],
            LineModulation::Constant(0.004),
            12,
            0.003,
            0.003,
            72.0,
            0.001,
            true,
            45.0,
        )
        .expect("shell");
        assert!(shell.effective_helix_angle_deg() <= 45.0);
        assert!(shell.distance(Vec3::new(0.027, 0.0, 0.045)) < 0.0);
        assert!(shell.distance(Vec3::new(0.010, 0.0, 0.045)) > 0.0);
    }
}
