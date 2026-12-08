use std::f32::consts::TAU;

use glam::Vec3;
use polecat_gk::adaptive_octree::RefinementZone;
use polecat_gk::primitives::SdfNode;

/// ISO 68-1 / UNJ 60-degree helical metric thread field (`internal` or `external`).
#[derive(Clone, Debug)]
pub struct HelicalThreadField {
    pub z_min_m: f32,
    pub z_max_m: f32,
    pub major_radius_m: f32,
    pub pitch_m: f32,
    pub is_internal: bool,
    pub unj_root_fillet: bool,
    pub relief_undercut_width_m: f32,
    pub relief_depth_m: f32,
}

impl HelicalThreadField {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        major_radius_m: f32,
        pitch_m: f32,
        is_internal: bool,
        unj_root_fillet: bool,
        relief_undercut_width_m: f32,
        relief_depth_m: f32,
    ) -> Result<Self, String> {
        if z_max_m <= z_min_m {
            return Err("HelicalThreadField requires z_max_m > z_min_m".into());
        }
        if major_radius_m <= 0.0 || pitch_m <= 0.0 {
            return Err("HelicalThreadField requires major_radius_m > 0 and pitch_m > 0".into());
        }
        Ok(Self {
            z_min_m,
            z_max_m,
            major_radius_m,
            pitch_m,
            is_internal,
            unj_root_fillet,
            relief_undercut_width_m: relief_undercut_width_m.max(0.0),
            relief_depth_m: relief_depth_m.max(0.0),
        })
    }

    #[inline]
    pub fn minor_radius_m(&self) -> f32 {
        // Fundamental triangle height H = sqrt(3)/2 * P
        let h_tri = 0.866_025_4 * self.pitch_m;
        let depth = if self.unj_root_fillet {
            0.5625 * h_tri // UNJ enlarged root radius reduces root depth from 5/8 H -> 9/16 H
        } else {
            0.625 * h_tri // Standard ISO 68-1 5/8 H thread depth
        };
        (self.major_radius_m - depth).max(1.0e-4)
    }

    #[inline]
    pub fn thread_surface_radius_m(&self, phi_rad: f32, z_m: f32) -> f32 {
        let r_min = self.minor_radius_m();
        if self.relief_undercut_width_m > 0.0 && z_m >= self.z_max_m - self.relief_undercut_width_m {
            return if self.is_internal {
                self.major_radius_m + self.relief_depth_m
            } else {
                (r_min - self.relief_depth_m).max(1.0e-4)
            };
        }
        let phase = ((z_m - self.z_min_m) / self.pitch_m - phi_rad / TAU).rem_euclid(1.0);
        // Normalized axial distance from crest center in [0.0, 0.5]
        let dist_crest = (phase - 0.5).abs();
        // Flat crest over central 1/8 of pitch, 60 deg flanks to root
        let u_flank = ((dist_crest - 0.0625) / 0.375).clamp(0.0, 1.0);
        let h_thread = self.major_radius_m - r_min;
        let r_local = if self.is_internal {
            // Internal nut/casing thread: crest points inward toward r_min, root is major_radius
            r_min + h_thread * u_flank
        } else {
            // External plug thread: crest points outward toward major_radius, root is r_min
            self.major_radius_m - h_thread * u_flank
        };
        if self.unj_root_fillet && u_flank > 0.85 {
            let root_blend = (u_flank - 0.85) / 0.15;
            if self.is_internal {
                r_local - 0.04 * h_thread * (root_blend * root_blend)
            } else {
                r_local + 0.04 * h_thread * (root_blend * root_blend)
            }
        } else {
            r_local
        }
    }

    /// Return a tight cylindrical octree `RefinementZone` enclosing the helical thread flanks & undercut.
    pub fn refinement_zone(&self, target_cell_size_m: f32) -> RefinementZone {
        let r_in = (self.minor_radius_m() - 0.001).max(0.0);
        let r_out = self.major_radius_m + self.relief_depth_m + 0.001;
        RefinementZone::cylinder(
            "helical_thread_closure",
            [0.0, 0.0],
            self.z_min_m - 0.5 * self.pitch_m,
            self.z_max_m + 0.5 * self.pitch_m,
            r_in,
            r_out,
            target_cell_size_m,
        )
    }
}

impl SdfNode for HelicalThreadField {
    fn distance(&self, p: Vec3) -> f32 {
        let r = p.x.hypot(p.y);
        let phi = p.y.atan2(p.x).rem_euclid(TAU);
        let r_surf = self.thread_surface_radius_m(phi, p.z);
        let z_mid = 0.5 * (self.z_min_m + self.z_max_m);
        let half_z = 0.5 * (self.z_max_m - self.z_min_m);
        let dz = (p.z - z_mid).abs() - half_z;

        // 60-degree thread flank Lipschitz factor cos(30 deg) ~= 0.866
        if self.is_internal {
            let outer_wall_r = self.major_radius_m + self.relief_depth_m + 3.0 * self.pitch_m;
            let dr_inner = (r_surf - r) * 0.866;
            let dr_outer = r - outer_wall_r;
            dr_inner.max(dr_outer).max(dz)
        } else {
            let dr = (r - r_surf) * 0.866;
            dr.max(dz)
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r_bound = if self.is_internal {
            self.major_radius_m + self.relief_depth_m + 3.2 * self.pitch_m
        } else {
            self.major_radius_m + 0.5 * self.pitch_m
        };
        (
            Vec3::new(-r_bound, -r_bound, self.z_min_m - 0.5 * self.pitch_m),
            Vec3::new(r_bound, r_bound, self.z_max_m + 0.5 * self.pitch_m),
        )
    }
}

/// Axisymmetric radial screw-ring counterbore SDF primitive (`n_screws` radial cap screws).
#[derive(Clone, Debug)]
pub struct RadialScrewRingField {
    pub n_screws: usize,
    pub screw_diameter_m: f32,
    pub counterbore_diameter_m: f32,
    pub counterbore_depth_m: f32,
    pub z_ring_m: f32,
    pub r_inner_m: f32,
    pub r_outer_m: f32,
}

impl RadialScrewRingField {
    pub fn new(
        n_screws: usize,
        screw_diameter_m: f32,
        counterbore_diameter_m: f32,
        counterbore_depth_m: f32,
        z_ring_m: f32,
        r_inner_m: f32,
        r_outer_m: f32,
    ) -> Result<Self, String> {
        if n_screws == 0 {
            return Err("RadialScrewRingField requires n_screws >= 1".into());
        }
        if screw_diameter_m <= 0.0 || r_outer_m <= r_inner_m {
            return Err("RadialScrewRingField requires positive screw diameter & r_outer > r_inner".into());
        }
        Ok(Self {
            n_screws,
            screw_diameter_m,
            counterbore_diameter_m: counterbore_diameter_m.max(screw_diameter_m),
            counterbore_depth_m: counterbore_depth_m.max(0.0),
            z_ring_m,
            r_inner_m,
            r_outer_m,
        })
    }

    /// Return a cylindrical octree `RefinementZone` enclosing the radial screw ring & counterbores.
    pub fn refinement_zone(&self, target_cell_size_m: f32) -> RefinementZone {
        let half_z = 0.65 * self.counterbore_diameter_m + 0.001;
        RefinementZone::cylinder(
            "radial_screw_ring_closure",
            [0.0, 0.0],
            self.z_ring_m - half_z,
            self.z_ring_m + half_z,
            (self.r_inner_m - 0.001).max(0.0),
            self.r_outer_m + 0.001,
            target_cell_size_m,
        )
    }
}

impl SdfNode for RadialScrewRingField {
    fn distance(&self, p: Vec3) -> f32 {
        let r_xy = p.x.hypot(p.y).max(1.0e-7);
        let phi = p.y.atan2(p.x).rem_euclid(TAU);
        let sector = TAU / (self.n_screws as f32);
        let local_phi = ((phi + 0.5 * sector).rem_euclid(sector)) - 0.5 * sector;
        let perp_y = r_xy * local_phi.sin();
        let perp_z = p.z - self.z_ring_m;
        let radial_dist = perp_y.hypot(perp_z);

        let proj_r = r_xy * local_phi.cos();
        let r_cbore_start = (self.r_outer_m - self.counterbore_depth_m).max(self.r_inner_m);

        let d_thru = (radial_dist - 0.5 * self.screw_diameter_m)
            .max(self.r_inner_m - proj_r)
            .max(proj_r - self.r_outer_m);
        let d_cbore = (radial_dist - 0.5 * self.counterbore_diameter_m)
            .max(r_cbore_start - proj_r)
            .max(proj_r - self.r_outer_m);
        d_thru.min(d_cbore)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r_pad = self.r_outer_m + 0.002;
        let half_z = 0.6 * self.counterbore_diameter_m + 0.002;
        (
            Vec3::new(-r_pad, -r_pad, self.z_ring_m - half_z),
            Vec3::new(r_pad, r_pad, self.z_ring_m + half_z),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helical_thread_advances_one_pitch_per_revolution_and_has_unj_fillet() {
        let t_iso = HelicalThreadField::new(0.0, 0.015, 0.025, 0.0015, false, false, 0.002, 0.0005)
            .expect("valid iso thread");
        let t_unj = HelicalThreadField::new(0.0, 0.015, 0.025, 0.0015, false, true, 0.002, 0.0005)
            .expect("valid unj thread");
        assert!(t_unj.minor_radius_m() > t_iso.minor_radius_m());

        let r_a = t_unj.thread_surface_radius_m(0.0, 0.006);
        let r_b = t_unj.thread_surface_radius_m(TAU * 0.5, 0.006 + 0.5 * 0.0015);
        assert!((r_a - r_b).abs() < 1.0e-5, "r_a={r_a}, r_b={r_b}");

        // Inside plug solid at r=0.020, z=0.006 -> negative SDF
        assert!(t_unj.distance(Vec3::new(0.020, 0.0, 0.006)) < 0.0);
        // Outside plug beyond major radius -> positive SDF
        assert!(t_unj.distance(Vec3::new(0.028, 0.0, 0.006)) > 0.0);
    }

    #[test]
    fn radial_screw_ring_has_negative_sdf_inside_counterbore_and_thru_hole() {
        let ring = RadialScrewRingField::new(8, 0.004, 0.007, 0.003, 0.010, 0.022, 0.032)
            .expect("valid screw ring");
        // Inside first screw axis at phi = 0, r = 0.026, z = 0.010
        assert!(ring.distance(Vec3::new(0.026, 0.0, 0.010)) < 0.0);
        // Mid-way between two screws -> positive SDF
        let half_ang = TAU / 16.0;
        assert!(ring.distance(Vec3::new(0.026 * half_ang.cos(), 0.026 * half_ang.sin(), 0.010)) > 0.0);
    }
}
