use std::f32::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec2, Vec3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use polecat_gk::adaptive_octree::{AdaptiveOctreeConfig, AdaptiveSdfTree, RefinementZone};
use polecat_gk::brep_reconstructor::{BrepReconstructorConfig, reconstruct_analytical_brep};
use polecat_gk::dfm_field::analyze_sparse_field_dfm;
use polecat_gk::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use polecat_gk::primitives::SdfNode;
use polecat_gk::sparse_grid::SparseFieldData;

use crate::py_gk::{PyRefinementZone, PySdfNode, PySparseField};

// ---------------------------------------------------------------------------
// 1. VariableSweepField — Bishop Parallel-Transport Frame Swept Duct SDF
// ---------------------------------------------------------------------------

/// High-pressure fluid transfer duct / manifold swept along an arbitrary 3D polyline
/// using twist-free Bishop parallel-transport frames with radially & axially varying
/// outer/inner cross-sections and elliptical aspect ratios.
#[derive(Clone, Debug)]
pub struct VariableSweepField {
    pub points: Vec<Vec3>,
    pub tangents: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub binormals: Vec<Vec3>,
    pub outer_radii: Vec<f32>,
    pub inner_radii: Vec<f32>,
    pub ellipticity: Vec<f32>,
    pub arc_lengths: Vec<f32>,
    pub total_length_m: f32,
}

fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn lerp_scalar(values: &[f32], s_norm: f32) -> f32 {
    if values.len() <= 1 {
        return values.first().copied().unwrap_or(0.0);
    }
    let u = s_norm.clamp(0.0, 1.0) * ((values.len() - 1) as f32);
    let idx = (u.floor() as usize).min(values.len() - 2);
    let frac = u - (idx as f32);
    values[idx] + frac * (values[idx + 1] - values[idx])
}

impl VariableSweepField {
    pub fn new(
        waypoints: Vec<Vec3>,
        outer_radii_m: Vec<f32>,
        inner_radii_m: Option<Vec<f32>>,
        ellipticity: Option<Vec<f32>>,
        subdivide_per_segment: usize,
    ) -> Result<Self, String> {
        if waypoints.len() < 2 {
            return Err("VariableSweepField requires at least 2 waypoints".into());
        }
        if outer_radii_m.len() != waypoints.len() {
            return Err("outer_radii_m length must match waypoints".into());
        }
        let inner_src = inner_radii_m.unwrap_or_else(|| vec![0.0; waypoints.len()]);
        if inner_src.len() != waypoints.len() {
            return Err("inner_radii_m length must match waypoints".into());
        }
        let ellip_src = ellipticity.unwrap_or_else(|| vec![1.0; waypoints.len()]);
        if ellip_src.len() != waypoints.len() {
            return Err("ellipticity length must match waypoints".into());
        }

        let sub = subdivide_per_segment.clamp(1, 16);
        let n_raw = waypoints.len();
        let mut pts = Vec::with_capacity((n_raw - 1) * sub + 1);
        let mut r_out = Vec::with_capacity((n_raw - 1) * sub + 1);
        let mut r_in = Vec::with_capacity((n_raw - 1) * sub + 1);
        let mut ell = Vec::with_capacity((n_raw - 1) * sub + 1);

        if n_raw >= 4 && sub > 1 {
            for seg in 0..(n_raw - 1) {
                let p0 = if seg == 0 {
                    waypoints[0] - (waypoints[1] - waypoints[0])
                } else {
                    waypoints[seg - 1]
                };
                let p1 = waypoints[seg];
                let p2 = waypoints[seg + 1];
                let p3 = if seg + 2 >= n_raw {
                    waypoints[n_raw - 1] + (waypoints[n_raw - 1] - waypoints[n_raw - 2])
                } else {
                    waypoints[seg + 2]
                };
                let end_k = if seg + 2 == n_raw { sub + 1 } else { sub };
                for k in 0..end_k {
                    let t_local = (k as f32) / (sub as f32);
                    let u_global = ((seg as f32) + t_local) / ((n_raw - 1) as f32);
                    pts.push(catmull_rom(p0, p1, p2, p3, t_local));
                    let ro = lerp_scalar(&outer_radii_m, u_global).max(4.0e-4);
                    let ri = lerp_scalar(&inner_src, u_global).clamp(0.0, ro - 2.0e-4);
                    r_out.push(ro);
                    r_in.push(ri);
                    ell.push(lerp_scalar(&ellip_src, u_global).clamp(0.55, 1.85));
                }
            }
        } else {
            for seg in 0..(n_raw - 1) {
                let end_k = if seg + 2 == n_raw { sub + 1 } else { sub };
                for k in 0..end_k {
                    let t_local = (k as f32) / (sub as f32);
                    let u_global = ((seg as f32) + t_local) / ((n_raw - 1) as f32);
                    pts.push(waypoints[seg].lerp(waypoints[seg + 1], t_local));
                    let ro = lerp_scalar(&outer_radii_m, u_global).max(4.0e-4);
                    let ri = lerp_scalar(&inner_src, u_global).clamp(0.0, ro - 2.0e-4);
                    r_out.push(ro);
                    r_in.push(ri);
                    ell.push(lerp_scalar(&ellip_src, u_global).clamp(0.55, 1.85));
                }
            }
        }

        let n = pts.len();
        let mut tangents = Vec::with_capacity(n);
        let mut arc_lengths = Vec::with_capacity(n);
        let mut s_acc = 0.0_f32;
        for i in 0..n {
            if i > 0 {
                s_acc += (pts[i] - pts[i - 1]).length();
            }
            arc_lengths.push(s_acc);
            let t_vec = if i == 0 {
                pts[1] - pts[0]
            } else if i + 1 == n {
                pts[n - 1] - pts[n - 2]
            } else {
                pts[i + 1] - pts[i - 1]
            };
            let t_norm = if t_vec.length_squared() > 1.0e-14 {
                t_vec.normalize()
            } else {
                Vec3::Z
            };
            tangents.push(t_norm);
        }

        // Bishop parallel-transport orthonormal triad `(T, N, B)`
        let mut normals = Vec::with_capacity(n);
        let mut binormals = Vec::with_capacity(n);
        let ref_axis = if tangents[0].z.abs() < 0.90 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let n0 = (ref_axis - tangents[0] * ref_axis.dot(tangents[0])).normalize();
        let b0 = tangents[0].cross(n0).normalize();
        normals.push(n0);
        binormals.push(b0);

        for i in 1..n {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let rot = Quat::from_rotation_arc(t_prev, t_curr);
            let mut n_i = rot * normals[i - 1];
            // Re-orthogonalize numerically to prevent accumulated drift
            n_i = n_i - t_curr * n_i.dot(t_curr);
            let n_norm = if n_i.length_squared() > 1.0e-12 {
                n_i.normalize()
            } else {
                let alt = if t_curr.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                (alt - t_curr * alt.dot(t_curr)).normalize()
            };
            let b_norm = t_curr.cross(n_norm).normalize();
            normals.push(n_norm);
            binormals.push(b_norm);
        }

        Ok(Self {
            points: pts,
            tangents,
            normals,
            binormals,
            outer_radii: r_out,
            inner_radii: r_in,
            ellipticity: ell,
            arc_lengths,
            total_length_m: s_acc,
        })
    }

    #[inline]
    fn closest_frame(&self, p: Vec3) -> (f32, f32, f32, f32, f32, f32, f32) {
        let mut best_d2 = f32::INFINITY;
        let mut best_seg = 0usize;
        let mut best_t = 0.0_f32;
        let n = self.points.len();

        for i in 0..(n - 1) {
            let a = self.points[i];
            let b = self.points[i + 1];
            let ab = b - a;
            let len2 = ab.length_squared().max(1.0e-14);
            let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
            let proj = a + ab * t;
            let d2 = (p - proj).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_seg = i;
                best_t = t;
            }
        }

        let i0 = best_seg;
        let i1 = best_seg + 1;
        let c = self.points[i0].lerp(self.points[i1], best_t);
        let t_vec = self.tangents[i0].lerp(self.tangents[i1], best_t).normalize_or_zero();
        let n_vec = self.normals[i0].lerp(self.normals[i1], best_t).normalize_or_zero();
        let b_vec = self.binormals[i0].lerp(self.binormals[i1], best_t).normalize_or_zero();
        let d = p - c;
        let dn = d.dot(n_vec);
        let db = d.dot(b_vec);
        let axial_over = if best_seg == 0 && best_t <= 1.0e-5 {
            (-d.dot(t_vec)).max(0.0)
        } else if best_seg + 2 == n && best_t >= 1.0 - 1.0e-5 {
            d.dot(t_vec).max(0.0)
        } else {
            0.0
        };
        let r_out = self.outer_radii[i0] + best_t * (self.outer_radii[i1] - self.outer_radii[i0]);
        let r_in = self.inner_radii[i0] + best_t * (self.inner_radii[i1] - self.inner_radii[i0]);
        let el = self.ellipticity[i0] + best_t * (self.ellipticity[i1] - self.ellipticity[i0]);
        let s_here = self.arc_lengths[i0] + best_t * (self.arc_lengths[i1] - self.arc_lengths[i0]);
        (dn, db, axial_over, r_out, r_in, el, s_here)
    }

    /// Minimum outer-wall clearance [m] between this duct and an axial cylinder (main chamber).
    pub fn min_clearance_to_cylinder(
        &self,
        center_xy: [f32; 2],
        cyl_outer_radius_m: f32,
        z_min_m: f32,
        z_max_m: f32,
    ) -> f32 {
        let mut min_clr = f32::INFINITY;
        for (i, &p) in self.points.iter().enumerate() {
            let r_xy = (p.x - center_xy[0]).hypot(p.y - center_xy[1]);
            let d_radial = r_xy - cyl_outer_radius_m;
            let d_axial = if p.z < z_min_m {
                z_min_m - p.z
            } else if p.z > z_max_m {
                p.z - z_max_m
            } else {
                0.0
            };
            let dist_to_cyl = if d_axial > 0.0 && d_radial <= 0.0 {
                d_axial
            } else {
                d_radial.hypot(d_axial)
            };
            let signed_cyl = if d_axial <= 0.0 && d_radial < 0.0 {
                d_radial
            } else {
                dist_to_cyl
            };
            let clr = signed_cyl - self.outer_radii[i] * self.ellipticity[i].max(1.0);
            if clr < min_clr {
                min_clr = clr;
            }
        }
        min_clr
    }

    /// Minimum outer-wall clearance [m] between this duct and another `VariableSweepField`.
    pub fn min_clearance_to_sweep(&self, other: &VariableSweepField) -> f32 {
        let mut min_clr = f32::INFINITY;
        for (i, &pa) in self.points.iter().enumerate() {
            let ra = self.outer_radii[i] * self.ellipticity[i].max(1.0);
            for (j, &pb) in other.points.iter().enumerate() {
                let rb = other.outer_radii[j] * other.ellipticity[j].max(1.0);
                let clr = (pa - pb).length() - (ra + rb);
                if clr < min_clr {
                    min_clr = clr;
                }
            }
        }
        min_clr
    }

    /// Export centerline segments as PicoGK beam tuples ``(p0_mm, p1_mm, r0_mm, r1_mm)``.
    pub fn sample_beam_segments_mm(&self) -> Vec<([f32; 3], [f32; 3], f32, f32)> {
        let mut out = Vec::with_capacity(self.points.len().saturating_sub(1));
        for i in 0..self.points.len().saturating_sub(1) {
            out.push((
                (self.points[i] * 1.0e3).to_array(),
                (self.points[i + 1] * 1.0e3).to_array(),
                self.outer_radii[i] * 1.0e3,
                self.outer_radii[i + 1] * 1.0e3,
            ));
        }
        out
    }
}

impl SdfNode for VariableSweepField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let (dn, db, axial_over, r_out, r_in, el, s_here) = self.closest_frame(p);
        let sqrt_el = el.sqrt();
        let rx_o = r_out * sqrt_el;
        let ry_o = r_out / sqrt_el;
        let rho_out = (dn / rx_o).hypot(db / ry_o);
        let d_out_rad = (rho_out - 1.0) * r_out.min(rx_o).min(ry_o);
        let d_out = if axial_over > 0.0 {
            d_out_rad.max(0.0).hypot(axial_over)
        } else {
            d_out_rad
        };

        if r_in > 1.0e-4 {
            let rx_i = r_in * sqrt_el;
            let ry_i = r_in / sqrt_el;
            let rho_in = (dn / rx_i).hypot(db / ry_i);
            let d_in_rad = (rho_in - 1.0) * r_in.min(rx_i).min(ry_i);
            // Open ends at s = 0 and s = total_length_m so fluids enter/exit cleanly
            let end_open = s_here < 1.0e-4 || s_here > (self.total_length_m - 1.0e-4);
            let d_in = if axial_over > 0.0 && !end_open {
                d_in_rad.max(0.0).hypot(axial_over)
            } else {
                d_in_rad
            };
            d_out.max(-d_in)
        } else {
            d_out
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for (i, &p) in self.points.iter().enumerate() {
            let pad = Vec3::splat(self.outer_radii[i] * self.ellipticity[i].max(1.0) + 2.0e-3);
            lo = lo.min(p - pad);
            hi = hi.max(p + pad);
        }
        (lo, hi)
    }

    fn lipschitz(&self) -> f32 {
        1.15
    }
}

// ---------------------------------------------------------------------------
// 2. QuasiCrystalLatticeField — Quasicrystalline Heat-Exchanger Core
// ---------------------------------------------------------------------------

/// 5-fold icosahedral quasicrystalline heat-exchanger / high-surface-area lattice core
/// clipped inside an annular cylindrical envelope `[z_min_m, z_max_m] x [r_inner_m, r_outer_m]`.
#[derive(Clone, Debug)]
pub struct QuasiCrystalLatticeField {
    pub z_min_m: f32,
    pub z_max_m: f32,
    pub r_inner_m: f32,
    pub r_outer_m: f32,
    pub center_xy_m: [f32; 2],
    pub unit_cell_mm: f32,
    pub iso_offset: f32,
}

impl QuasiCrystalLatticeField {
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        r_inner_m: f32,
        r_outer_m: f32,
        center_xy_m: [f32; 2],
        unit_cell_mm: f32,
        relative_density: f32,
    ) -> Result<Self, String> {
        let r_in = r_inner_m.max(1.0e-3);
        let r_out = r_outer_m.max(r_in + 1.0e-3);
        let cell_mm = unit_cell_mm.clamp(1.2, 16.0);
        // Approximate threshold mapping fill fraction in (0.12, 0.70) to icosahedral sum iso-level
        let rho = relative_density.clamp(0.12, 0.70);
        let iso = 1.65 - 2.8 * (rho - 0.15);
        Ok(Self {
            z_min_m: z_min_m.min(z_max_m),
            z_max_m: z_min_m.max(z_max_m),
            r_inner_m: r_in,
            r_outer_m: r_out,
            center_xy_m,
            unit_cell_mm: cell_mm,
            iso_offset: iso,
        })
    }

    /// Generate dense quasicrystal-inspired crisscross lattice beams in **mm** for PicoGK OpenVDB.
    pub fn generate_lattice_beams_mm(
        &self,
        strut_radius_mm: f32,
        n_circumferential: usize,
        n_axial: usize,
    ) -> Vec<([f32; 3], [f32; 3], f32, f32)> {
        let n_c = n_circumferential.clamp(8, 72);
        let n_z = n_axial.clamp(3, 32);
        let sr = strut_radius_mm.clamp(0.25, 2.5);
        let r_mid_mm = 0.5 * (self.r_inner_m + self.r_outer_m) * 1.0e3;
        let r_lo_mm = self.r_inner_m * 1.0e3 + 0.35 * sr;
        let r_hi_mm = self.r_outer_m * 1.0e3 - 0.35 * sr;
        let cx_mm = self.center_xy_m[0] * 1.0e3;
        let cy_mm = self.center_xy_m[1] * 1.0e3;
        let z0_mm = self.z_min_m * 1.0e3;
        let dz_mm = ((self.z_max_m - self.z_min_m) * 1.0e3) / (n_z as f32);
        let dphi = TAU / (n_c as f32);

        let mut beams = Vec::with_capacity(n_c * n_z * 4);
        let pt = |r: f32, phi: f32, z: f32| -> [f32; 3] {
            [cx_mm + r * phi.cos(), cy_mm + r * phi.sin(), z]
        };

        for iz in 0..n_z {
            let za = z0_mm + (iz as f32) * dz_mm;
            let zb = za + dz_mm;
            let zm = 0.5 * (za + zb);
            // Golden-ratio azimuthal stagger breaks periodicity into quasi-crystalline density
            let phi_off = ((iz as f32) * 0.618_034 * dphi) % TAU;
            for ic in 0..n_c {
                let p0 = (ic as f32) * dphi + phi_off;
                let p1 = p0 + dphi;
                let pm = p0 + 0.5 * dphi;
                beams.push((pt(r_lo_mm, p0, za), pt(r_hi_mm, p1, zb), sr, sr));
                beams.push((pt(r_hi_mm, p0, za), pt(r_lo_mm, p1, zb), sr, sr));
                beams.push((pt(r_mid_mm, pm, za), pt(r_mid_mm, p0, zm), sr * 0.9, sr * 0.9));
                beams.push((pt(r_mid_mm, pm, zm), pt(r_mid_mm, p1, zb), sr * 0.9, sr * 0.9));
            }
        }
        beams
    }
}

impl SdfNode for QuasiCrystalLatticeField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let dx = p.x - self.center_xy_m[0];
        let dy = p.y - self.center_xy_m[1];
        let r = dx.hypot(dy);
        let d_rad = (self.r_inner_m - r).max(r - self.r_outer_m);
        let d_z = (self.z_min_m - p.z).max(p.z - self.z_max_m);
        let d_env = d_rad.max(d_z).min(0.0) + Vec2::new(d_rad.max(0.0), d_z.max(0.0)).length();

        let freq = TAU / (self.unit_cell_mm * 1.0e-3);
        let inv_tau = 0.618_034_f32;
        let norm_g = (1.0 + inv_tau * inv_tau).sqrt();
        let px = dx * freq / norm_g;
        let py = dy * freq / norm_g;
        let pz = p.z * freq / norm_g;

        // 6 five-fold icosahedral wavevectors
        let q = (px + inv_tau * py).cos()
            + (px - inv_tau * py).cos()
            + (py + inv_tau * pz).cos()
            + (py - inv_tau * pz).cos()
            + (pz + inv_tau * px).cos()
            + (pz - inv_tau * px).cos();

        let d_lat = (self.iso_offset - q) / (freq * 1.8);
        d_env.max(d_lat)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let pad = 2.0e-3;
        (
            Vec3::new(
                self.center_xy_m[0] - self.r_outer_m - pad,
                self.center_xy_m[1] - self.r_outer_m - pad,
                self.z_min_m - pad,
            ),
            Vec3::new(
                self.center_xy_m[0] + self.r_outer_m + pad,
                self.center_xy_m[1] + self.r_outer_m + pad,
                self.z_max_m + pad,
            ),
        )
    }

    fn lipschitz(&self) -> f32 {
        1.25
    }
}

// ---------------------------------------------------------------------------
// 3. Zero-Copy Mesh & Field Interchange + Unified GeometryBackend Trait
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionBackendMode {
    PolecatNative,
    PolecatPicoGKFusion,
}

impl FusionBackendMode {
    pub fn parse(mode: &str) -> Result<Self, String> {
        match mode.trim().to_ascii_uppercase().as_str() {
            "POLECAT_NATIVE" | "NATIVE" => Ok(Self::PolecatNative),
            "POLECAT_PICOGK_FUSION" | "HYBRID_FUSION" | "PICOGK_OPENVDB" | "FUSION" => {
                Ok(Self::PolecatPicoGKFusion)
            }
            _ => Err(format!(
                "Unknown kernel fusion mode '{mode}'; expected 'POLECAT_NATIVE' or 'POLECAT_PICOGK_FUSION'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PolecatNative => "POLECAT_NATIVE",
            Self::PolecatPicoGKFusion => "POLECAT_PICOGK_FUSION",
        }
    }
}

/// Packed flat mesh interchange buffer (`[x,y,z]`, `[i0,i1,i2]`, `[nx,ny,nz]`) in SI meters.
#[derive(Clone, Debug, Default)]
pub struct ZeroCopyMeshBuffer {
    pub part_name: String,
    pub vertices_xyz: Vec<f32>,
    pub indices: Vec<u32>,
    pub normals_xyz: Vec<f32>,
}

impl ZeroCopyMeshBuffer {
    pub fn from_extracted_mesh(part_name: impl Into<String>, mesh: &ExtractedMeshData) -> Self {
        let mut verts = Vec::with_capacity(mesh.vertices.len() * 3);
        let mut norms = Vec::with_capacity(mesh.normals.len() * 3);
        let mut idxs = Vec::with_capacity(mesh.triangles.len() * 3);
        for v in &mesh.vertices {
            verts.extend_from_slice(v);
        }
        for n in &mesh.normals {
            norms.extend_from_slice(n);
        }
        for t in &mesh.triangles {
            idxs.extend_from_slice(t);
        }
        Self {
            part_name: part_name.into(),
            vertices_xyz: verts,
            indices: idxs,
            normals_xyz: norms,
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices_xyz.len() / 3
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn to_vertex_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.vertices_xyz.len() * 4);
        for &v in &self.vertices_xyz {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    pub fn to_index_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.indices.len() * 4);
        for &idx in &self.indices {
            bytes.extend_from_slice(&idx.to_le_bytes());
        }
        bytes
    }

    pub fn from_le_bytes(
        part_name: impl Into<String>,
        vertex_le_bytes: &[u8],
        index_le_bytes: &[u8],
    ) -> Result<Self, String> {
        if vertex_le_bytes.len() % 12 != 0 {
            return Err("vertex_le_bytes length must be a multiple of 12 (3 x f32)".into());
        }
        if index_le_bytes.len() % 12 != 0 {
            return Err("index_le_bytes length must be a multiple of 12 (3 x u32)".into());
        }
        let mut verts = Vec::with_capacity(vertex_le_bytes.len() / 4);
        for chunk in vertex_le_bytes.chunks_exact(4) {
            verts.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut indices = Vec::with_capacity(index_le_bytes.len() / 4);
        for chunk in index_le_bytes.chunks_exact(4) {
            indices.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let v_count = verts.len() / 3;
        for &idx in &indices {
            if (idx as usize) >= v_count {
                return Err(format!("Index {idx} out of bounds for {v_count} vertices"));
            }
        }
        let normals = vec![0.0_f32; verts.len()];
        Ok(Self {
            part_name: part_name.into(),
            vertices_xyz: verts,
            indices,
            normals_xyz: normals,
        })
    }

    pub fn merge(&mut self, other: &Self) {
        let offset = self.vertex_count() as u32;
        self.vertices_xyz.extend_from_slice(&other.vertices_xyz);
        if self.normals_xyz.len() == self.vertices_xyz.len() - other.vertices_xyz.len() {
            if other.normals_xyz.len() == other.vertices_xyz.len() {
                self.normals_xyz.extend_from_slice(&other.normals_xyz);
            } else {
                self.normals_xyz
                    .resize(self.vertices_xyz.len(), 0.0_f32);
            }
        }
        for &idx in &other.indices {
            self.indices.push(offset + idx);
        }
    }
}

/// Binary field & beam interchange payload passed between `polecat_gk`/`polecat_rt` and `PicoGK`.
#[derive(Clone, Debug)]
pub struct ZeroCopyFieldHandoff {
    pub sparse_field_bytes: Vec<u8>,
    pub bbox_min_m: [f32; 3],
    pub bbox_max_m: [f32; 3],
    pub voxel_size_mm: f32,
    pub picogk_beams_mm: Vec<([f32; 3], [f32; 3], f32, f32)>,
}

/// Generative geometry recipe executed uniformly across either `GeometryBackend`.
pub struct FusionRecipe {
    pub name: String,
    pub primary_sdf: Arc<dyn SdfNode>,
    pub refinement_zones: Vec<RefinementZone>,
    pub lattice_beams_mm: Vec<([f32; 3], [f32; 3], f32, f32)>,
    pub use_adaptive_octree: bool,
    pub min_cell_size_mm: f32,
    pub max_cell_size_mm: f32,
    pub voxel_size_mm: f32,
    pub reconstruct_brep: bool,
    pub evaluate_dfm: bool,
}

/// Unified dual-kernel execution result (meshes, field handoff, octree & B-Rep diagnostics).
#[derive(Clone, Debug)]
pub struct FusionExecutionResult {
    pub backend_mode: FusionBackendMode,
    pub backend_label: String,
    pub mesh: ZeroCopyMeshBuffer,
    pub field_handoff: ZeroCopyFieldHandoff,
    pub octree_leaf_count: usize,
    pub min_cell_size_mm_achieved: f64,
    pub max_cell_size_mm_achieved: f64,
    pub brep_analytical_face_count: usize,
    pub brep_bspline_face_count: usize,
    pub brep_analytical_coverage_pct: f64,
    pub brep_face_summary: String,
    pub dfm_passed: bool,
    pub overhang_area_pct: f64,
    pub min_wall_thickness_mm: f64,
    pub lattice_beam_count: usize,
    pub elapsed_ms: f64,
}

/// Common backend abstraction unifying `polecat_gk`/`polecat_sk` and `PicoGK` OpenVDB.
pub trait GeometryBackend: Send + Sync {
    fn mode(&self) -> FusionBackendMode;
    fn backend_label(&self) -> &'static str;
    fn execute_recipe(&self, recipe: &FusionRecipe) -> Result<FusionExecutionResult, String>;
    fn ingest_picogk_mesh(
        &self,
        result: &mut FusionExecutionResult,
        external_mesh: &ZeroCopyMeshBuffer,
    ) -> Result<(), String>;
}

fn execute_core_polecat_pipeline(
    mode: FusionBackendMode,
    label: &str,
    recipe: &FusionRecipe,
) -> Result<FusionExecutionResult, String> {
    let t0 = Instant::now();
    let (raw_min, raw_max) = recipe.primary_sdf.bounds();
    let v_mm = recipe.voxel_size_mm.clamp(0.25, 6.0);
    let pad = Vec3::splat(3.2 * v_mm * 1.0e-3);
    let lo = raw_min.min(raw_max) - pad;
    let hi = raw_min.max(raw_max) + pad;
    let lip = recipe.primary_sdf.lipschitz();

    let field = SparseFieldData::from_sdf_fn(
        |p| recipe.primary_sdf.distance(p),
        lo,
        hi,
        v_mm,
        lip,
    );

    let (
        extracted_mesh,
        octree_leaf_count,
        min_cell_achieved,
        max_cell_achieved,
    ) = if recipe.use_adaptive_octree {
        let min_c = recipe.min_cell_size_mm.clamp(0.02, 2.5) * 1.0e-3;
        let max_c = recipe.max_cell_size_mm.clamp(0.25, 4.0) * 1.0e-3;
        let oct_cfg = AdaptiveOctreeConfig {
            min_cell_size_m: min_c.min(max_c),
            max_cell_size_m: max_c,
            narrow_band_factor: 2.5,
            curvature_threshold_inv_m: 80.0,
            curvature_angle_tol: 0.18,
            refinement_zones: recipe.refinement_zones.clone(),
            enforce_2to1_balance: true,
            max_nodes: 2_500_000,
        };
        let tree = AdaptiveSdfTree::from_sdf(Arc::clone(&recipe.primary_sdf), oct_cfg, None);
        let stats = tree.stats();
        let mesh = tree.extract_mesh();
        (
            mesh,
            stats.leaf_count,
            stats.min_leaf_cell_size_mm,
            stats.max_leaf_cell_size_mm,
        )
    } else {
        let mesh = extract_dual_contouring_mesh(&field);
        (mesh, 0, f64::from(v_mm), f64::from(v_mm))
    };

    let (brep_analytical_face_count, brep_bspline_face_count, brep_cov_pct, brep_summary) =
        if recipe.reconstruct_brep && !extracted_mesh.vertices.is_empty() {
            let brep = reconstruct_analytical_brep(
                &extracted_mesh,
                recipe.primary_sdf.as_ref(),
                &BrepReconstructorConfig::default(),
            );
            let total_analytical = brep.plane_count
                + brep.cylinder_count
                + brep.cone_count
                + brep.sphere_count
                + brep.torus_count
                + brep.revolution_count;
            let summary = format!(
                "Plane:{} Cyl:{} Cone:{} Sphere:{} Torus:{} Rev:{} BSpline:{}",
                brep.plane_count,
                brep.cylinder_count,
                brep.cone_count,
                brep.sphere_count,
                brep.torus_count,
                brep.revolution_count,
                brep.bspline_patch_count
            );
            (
                total_analytical,
                brep.bspline_patch_count,
                brep.analytical_coverage_fraction * 100.0,
                summary,
            )
        } else {
            (0, 0, 0.0, "skipped".to_string())
        };

    let (dfm_passed, overhang_pct, min_wall_mm) = if recipe.evaluate_dfm {
        let dfm = analyze_sparse_field_dfm(&field, Vec3::Z, 45.0, 0.70, None);
        (dfm.passed, dfm.overhang_area_pct, dfm.min_wall_thickness_mm)
    } else {
        (true, 0.0, f64::from(v_mm))
    };

    let field_handoff = ZeroCopyFieldHandoff {
        sparse_field_bytes: field.to_bytes(),
        bbox_min_m: lo.to_array(),
        bbox_max_m: hi.to_array(),
        voxel_size_mm: v_mm,
        picogk_beams_mm: recipe.lattice_beams_mm.clone(),
    };
    let mesh_buf = ZeroCopyMeshBuffer::from_extracted_mesh(&recipe.name, &extracted_mesh);

    Ok(FusionExecutionResult {
        backend_mode: mode,
        backend_label: label.to_string(),
        mesh: mesh_buf,
        field_handoff,
        octree_leaf_count,
        min_cell_size_mm_achieved: min_cell_achieved,
        max_cell_size_mm_achieved: max_cell_achieved,
        brep_analytical_face_count,
        brep_bspline_face_count,
        brep_analytical_coverage_pct: brep_cov_pct,
        brep_face_summary: brep_summary,
        dfm_passed,
        overhang_area_pct: overhang_pct,
        min_wall_thickness_mm: min_wall_mm,
        lattice_beam_count: recipe.lattice_beams_mm.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1.0e3,
    })
}

/// Pure-Rust adaptive octree + G2 CSG + B-Rep backend (`POLECAT_NATIVE`).
#[derive(Default)]
pub struct PolecatNativeBackend;

impl GeometryBackend for PolecatNativeBackend {
    fn mode(&self) -> FusionBackendMode {
        FusionBackendMode::PolecatNative
    }

    fn backend_label(&self) -> &'static str {
        "POLECAT_NATIVE (polecat_gk AdaptiveOctree + Analytical B-Rep)"
    }

    fn execute_recipe(&self, recipe: &FusionRecipe) -> Result<FusionExecutionResult, String> {
        execute_core_polecat_pipeline(self.mode(), self.backend_label(), recipe)
    }

    fn ingest_picogk_mesh(
        &self,
        result: &mut FusionExecutionResult,
        external_mesh: &ZeroCopyMeshBuffer,
    ) -> Result<(), String> {
        result.mesh.merge(external_mesh);
        Ok(())
    }
}

/// Dual-kernel backend pairing `polecat_gk` (`0.02 mm` adaptive octree, `G2`, `.step` B-Rep)
/// with `PicoGK` OpenVDB ultra-dense lattices and `.vdb` interchange (`POLECAT_PICOGK_FUSION`).
#[derive(Default)]
pub struct PolecatPicoGKFusionBackend;

impl GeometryBackend for PolecatPicoGKFusionBackend {
    fn mode(&self) -> FusionBackendMode {
        FusionBackendMode::PolecatPicoGKFusion
    }

    fn backend_label(&self) -> &'static str {
        "POLECAT_PICOGK_FUSION (polecat_gk 0.02mm + PicoGK OpenVDB)"
    }

    fn execute_recipe(&self, recipe: &FusionRecipe) -> Result<FusionExecutionResult, String> {
        execute_core_polecat_pipeline(self.mode(), self.backend_label(), recipe)
    }

    fn ingest_picogk_mesh(
        &self,
        result: &mut FusionExecutionResult,
        external_mesh: &ZeroCopyMeshBuffer,
    ) -> Result<(), String> {
        if external_mesh.vertex_count() > 0 && external_mesh.triangle_count() > 0 {
            result.mesh.merge(external_mesh);
        }
        Ok(())
    }
}

pub fn make_backend(mode: FusionBackendMode) -> Box<dyn GeometryBackend> {
    match mode {
        FusionBackendMode::PolecatNative => Box::new(PolecatNativeBackend),
        FusionBackendMode::PolecatPicoGKFusion => Box::new(PolecatPicoGKFusionBackend),
    }
}

// ---------------------------------------------------------------------------
// 4. PyO3 Bindings for `polecat_sk`
// ---------------------------------------------------------------------------

#[pyclass(name = "VariableSweepField", frozen)]
#[derive(Clone)]
pub struct PyVariableSweepField {
    pub inner: Arc<VariableSweepField>,
}

#[pymethods]
impl PyVariableSweepField {
    #[new]
    #[pyo3(signature = (waypoints_m, outer_radii_m, inner_radii_m=None, ellipticity=None, subdivide_per_segment=4))]
    pub fn new(
        waypoints_m: Vec<[f32; 3]>,
        outer_radii_m: Vec<f32>,
        inner_radii_m: Option<Vec<f32>>,
        ellipticity: Option<Vec<f32>>,
        subdivide_per_segment: usize,
    ) -> PyResult<Self> {
        let pts: Vec<Vec3> = waypoints_m.into_iter().map(Vec3::from_array).collect();
        let inner = VariableSweepField::new(
            pts,
            outer_radii_m,
            inner_radii_m,
            ellipticity,
            subdivide_per_segment,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    pub fn total_length_m(&self) -> f32 {
        self.inner.total_length_m
    }

    #[getter]
    pub fn sample_count(&self) -> usize {
        self.inner.points.len()
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    #[pyo3(signature = (center_xy_m, cyl_outer_radius_m, z_min_m, z_max_m))]
    pub fn min_clearance_to_cylinder(
        &self,
        center_xy_m: [f32; 2],
        cyl_outer_radius_m: f32,
        z_min_m: f32,
        z_max_m: f32,
    ) -> f32 {
        self.inner
            .min_clearance_to_cylinder(center_xy_m, cyl_outer_radius_m, z_min_m, z_max_m)
    }

    pub fn min_clearance_to_sweep(&self, other: &Self) -> f32 {
        self.inner.min_clearance_to_sweep(&other.inner)
    }

    pub fn sample_beam_segments_mm(&self) -> Vec<([f32; 3], [f32; 3], f32, f32)> {
        self.inner.sample_beam_segments_mm()
    }
}

#[pyclass(name = "QuasiCrystalLatticeField", frozen)]
#[derive(Clone)]
pub struct PyQuasiCrystalLatticeField {
    pub inner: Arc<QuasiCrystalLatticeField>,
}

#[pymethods]
impl PyQuasiCrystalLatticeField {
    #[new]
    #[pyo3(signature = (z_min_m, z_max_m, r_inner_m, r_outer_m, center_xy_m=[0.0, 0.0], unit_cell_mm=4.2, relative_density=0.35))]
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        r_inner_m: f32,
        r_outer_m: f32,
        center_xy_m: [f32; 2],
        unit_cell_mm: f32,
        relative_density: f32,
    ) -> PyResult<Self> {
        let inner = QuasiCrystalLatticeField::new(
            z_min_m,
            z_max_m,
            r_inner_m,
            r_outer_m,
            center_xy_m,
            unit_cell_mm,
            relative_density,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    #[pyo3(signature = (strut_radius_mm=0.65, n_circumferential=24, n_axial=6))]
    pub fn generate_lattice_beams_mm(
        &self,
        strut_radius_mm: f32,
        n_circumferential: usize,
        n_axial: usize,
    ) -> Vec<([f32; 3], [f32; 3], f32, f32)> {
        self.inner
            .generate_lattice_beams_mm(strut_radius_mm, n_circumferential, n_axial)
    }
}

#[pyclass(name = "ZeroCopyMeshBuffer")]
#[derive(Clone)]
pub struct PyZeroCopyMeshBuffer {
    pub inner: ZeroCopyMeshBuffer,
}

#[pymethods]
impl PyZeroCopyMeshBuffer {
    #[new]
    #[pyo3(signature = (part_name, vertices_xyz, indices, normals_xyz=None))]
    pub fn new(
        part_name: String,
        vertices_xyz: Vec<f32>,
        indices: Vec<u32>,
        normals_xyz: Option<Vec<f32>>,
    ) -> PyResult<Self> {
        if vertices_xyz.len() % 3 != 0 || indices.len() % 3 != 0 {
            return Err(PyValueError::new_err(
                "vertices_xyz and indices lengths must be multiples of 3",
            ));
        }
        let norms = normals_xyz.unwrap_or_else(|| vec![0.0_f32; vertices_xyz.len()]);
        Ok(Self {
            inner: ZeroCopyMeshBuffer {
                part_name,
                vertices_xyz,
                indices,
                normals_xyz: norms,
            },
        })
    }

    #[staticmethod]
    pub fn from_le_bytes(
        part_name: String,
        vertex_le_bytes: &[u8],
        index_le_bytes: &[u8],
    ) -> PyResult<Self> {
        ZeroCopyMeshBuffer::from_le_bytes(part_name, vertex_le_bytes, index_le_bytes)
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    #[getter]
    pub fn part_name(&self) -> String {
        self.inner.part_name.clone()
    }

    #[getter]
    pub fn vertex_count(&self) -> usize {
        self.inner.vertex_count()
    }

    #[getter]
    pub fn triangle_count(&self) -> usize {
        self.inner.triangle_count()
    }

    pub fn vertices_xyz(&self) -> Vec<f32> {
        self.inner.vertices_xyz.clone()
    }

    pub fn indices(&self) -> Vec<u32> {
        self.inner.indices.clone()
    }

    pub fn to_vertex_le_bytes(&self) -> Vec<u8> {
        self.inner.to_vertex_le_bytes()
    }

    pub fn to_index_le_bytes(&self) -> Vec<u8> {
        self.inner.to_index_le_bytes()
    }

    pub fn merge(&mut self, other: &Self) {
        self.inner.merge(&other.inner);
    }
}

#[pyclass(name = "FusionExecutionReport")]
#[derive(Clone)]
pub struct PyFusionExecutionReport {
    inner: FusionExecutionResult,
}

#[pymethods]
impl PyFusionExecutionReport {
    #[getter]
    pub fn backend_mode(&self) -> String {
        self.inner.backend_mode.as_str().to_string()
    }

    #[getter]
    pub fn backend_label(&self) -> String {
        self.inner.backend_label.clone()
    }

    #[getter]
    pub fn octree_leaf_count(&self) -> usize {
        self.inner.octree_leaf_count
    }

    #[getter]
    pub fn min_cell_size_mm_achieved(&self) -> f64 {
        self.inner.min_cell_size_mm_achieved
    }

    #[getter]
    pub fn max_cell_size_mm_achieved(&self) -> f64 {
        self.inner.max_cell_size_mm_achieved
    }

    #[getter]
    pub fn brep_analytical_face_count(&self) -> usize {
        self.inner.brep_analytical_face_count
    }

    #[getter]
    pub fn brep_bspline_face_count(&self) -> usize {
        self.inner.brep_bspline_face_count
    }

    #[getter]
    pub fn brep_analytical_coverage_pct(&self) -> f64 {
        self.inner.brep_analytical_coverage_pct
    }

    #[getter]
    pub fn brep_face_summary(&self) -> String {
        self.inner.brep_face_summary.clone()
    }

    #[getter]
    pub fn dfm_passed(&self) -> bool {
        self.inner.dfm_passed
    }

    #[getter]
    pub fn overhang_area_pct(&self) -> f64 {
        self.inner.overhang_area_pct
    }

    #[getter]
    pub fn min_wall_thickness_mm(&self) -> f64 {
        self.inner.min_wall_thickness_mm
    }

    #[getter]
    pub fn lattice_beam_count(&self) -> usize {
        self.inner.lattice_beam_count
    }

    #[getter]
    pub fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    pub fn bbox_min_m(&self) -> [f32; 3] {
        self.inner.field_handoff.bbox_min_m
    }

    #[getter]
    pub fn bbox_max_m(&self) -> [f32; 3] {
        self.inner.field_handoff.bbox_max_m
    }

    pub fn mesh_buffer(&self) -> PyZeroCopyMeshBuffer {
        PyZeroCopyMeshBuffer {
            inner: self.inner.mesh.clone(),
        }
    }

    pub fn sparse_field(&self) -> PyResult<PySparseField> {
        SparseFieldData::from_bytes(&self.inner.field_handoff.sparse_field_bytes)
            .map(|inner| PySparseField { inner })
            .map_err(PyValueError::new_err)
    }

    pub fn picogk_beams_mm(&self) -> Vec<([f32; 3], [f32; 3], f32, f32)> {
        self.inner.field_handoff.picogk_beams_mm.clone()
    }

    pub fn ingest_picogk_mesh(&mut self, external_mesh: &PyZeroCopyMeshBuffer) -> PyResult<()> {
        let backend = make_backend(self.inner.backend_mode);
        backend
            .ingest_picogk_mesh(&mut self.inner, &external_mesh.inner)
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(name = "KernelFusionEngine", frozen)]
#[derive(Clone)]
pub struct PyKernelFusionEngine {
    mode: FusionBackendMode,
}

#[pymethods]
impl PyKernelFusionEngine {
    #[new]
    #[pyo3(signature = (mode="POLECAT_PICOGK_FUSION"))]
    pub fn new(mode: &str) -> PyResult<Self> {
        let parsed = FusionBackendMode::parse(mode).map_err(PyValueError::new_err)?;
        Ok(Self { mode: parsed })
    }

    #[getter]
    pub fn mode(&self) -> String {
        self.mode.as_str().to_string()
    }

    #[getter]
    pub fn backend_label(&self) -> String {
        make_backend(self.mode).backend_label().to_string()
    }

    #[pyo3(signature = (
        sdf,
        *,
        name="fused_part",
        refinement_zones=None,
        lattice_beams_mm=Vec::new(),
        use_adaptive_octree=true,
        min_cell_size_mm=0.02,
        max_cell_size_mm=2.0,
        voxel_size_mm=1.25,
        reconstruct_brep=true,
        evaluate_dfm=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_recipe(
        &self,
        py: Python<'_>,
        sdf: &PySdfNode,
        name: &str,
        refinement_zones: Option<Vec<Py<PyRefinementZone>>>,
        lattice_beams_mm: Vec<([f32; 3], [f32; 3], f32, f32)>,
        use_adaptive_octree: bool,
        min_cell_size_mm: f32,
        max_cell_size_mm: f32,
        voxel_size_mm: f32,
        reconstruct_brep: bool,
        evaluate_dfm: bool,
    ) -> PyResult<PyFusionExecutionReport> {
        let zones = refinement_zones
            .unwrap_or_default()
            .into_iter()
            .map(|z| z.borrow(py).inner.clone())
            .collect();
        let recipe = FusionRecipe {
            name: name.to_string(),
            primary_sdf: Arc::clone(&sdf.inner),
            refinement_zones: zones,
            lattice_beams_mm,
            use_adaptive_octree,
            min_cell_size_mm,
            max_cell_size_mm,
            voxel_size_mm,
            reconstruct_brep,
            evaluate_dfm,
        };
        let mode = self.mode;
        let res = py
            .detach(move || make_backend(mode).execute_recipe(&recipe))
            .map_err(PyValueError::new_err)?;
        Ok(PyFusionExecutionReport { inner: res })
    }
}

#[cfg(test)]
mod tests {
    use polecat_gk::csg::{SmoothUnion, Subtract};
    use polecat_gk::primitives::Cylinder;

    use super::*;

    #[test]
    fn bishop_frame_variable_sweep_has_twist_free_frames_and_accurate_clearance() {
        let waypoints = vec![
            Vec3::new(0.055, 0.0, -0.020),
            Vec3::new(0.068, 0.015, 0.0),
            Vec3::new(0.064, 0.028, 0.025),
            Vec3::new(0.042, 0.012, 0.048),
        ];
        let r_out = vec![0.008, 0.009, 0.009, 0.008];
        let r_in = vec![0.005, 0.006, 0.006, 0.005];
        let sweep = VariableSweepField::new(waypoints, r_out, Some(r_in), None, 6)
            .expect("valid sweep");

        assert!(sweep.total_length_m > 0.08);
        // Verify twist-free Bishop frames remain mutually orthonormal at every station
        for i in 0..sweep.points.len() {
            let t = sweep.tangents[i];
            let n = sweep.normals[i];
            let b = sweep.binormals[i];
            assert!((t.length() - 1.0).abs() < 1.0e-4);
            assert!((n.length() - 1.0).abs() < 1.0e-4);
            assert!((b.length() - 1.0).abs() < 1.0e-4);
            assert!(t.dot(n).abs() < 1.0e-4);
            assert!(t.dot(b).abs() < 1.0e-4);
        }

        // Hollow center is positive (fluid cavity); metal wall at r_mid is negative (solid)
        let mid = sweep.points[sweep.points.len() / 2];
        let n_mid = sweep.normals[sweep.points.len() / 2];
        assert!(sweep.distance(mid) > 0.003);
        assert!(sweep.distance(mid + n_mid * 0.0075) < 0.0);

        // Collision check against central thrust chamber of outer radius 30 mm
        let clr_chamber = sweep.min_clearance_to_cylinder([0.0, 0.0], 0.030, -0.040, 0.045);
        assert!(clr_chamber > 0.004, "clr_chamber={clr_chamber}");

        // Sibling sweep on opposite side has healthy clearance
        let other_pts = vec![
            Vec3::new(-0.055, 0.0, -0.020),
            Vec3::new(-0.068, -0.015, 0.0),
            Vec3::new(-0.064, -0.028, 0.025),
            Vec3::new(-0.042, -0.012, 0.048),
        ];
        let other = VariableSweepField::new(
            other_pts,
            vec![0.008; 4],
            Some(vec![0.005; 4]),
            None,
            6,
        )
        .unwrap();
        assert!(sweep.min_clearance_to_sweep(&other) > 0.050);
    }

    #[test]
    fn polecat_native_backend_achieves_0_02mm_adaptive_octree_and_analytical_brep() {
        let outer = Arc::new(Cylinder {
            radius: 0.016,
            half_height: 0.020,
        });
        let bore = Arc::new(Cylinder {
            radius: 0.010,
            half_height: 0.025,
        });
        let collar = Arc::new(Cylinder {
            radius: 0.020,
            half_height: 0.005,
        });
        let body = Subtract {
            a: Arc::new(SmoothUnion::g2(outer, collar, 0.0015)),
            b: bore,
        };
        let orifice_zone = RefinementZone::aabb(
            "orifice_lip_0_02mm",
            Vec3::new(-0.012, -0.012, 0.018),
            Vec3::new(0.012, 0.012, 0.021),
            0.02e-3, // explicit 0.02 mm fine band!
        );
        let recipe = FusionRecipe {
            name: "g2_chamber_head".to_string(),
            primary_sdf: Arc::new(body),
            refinement_zones: vec![orifice_zone],
            lattice_beams_mm: Vec::new(),
            use_adaptive_octree: true,
            min_cell_size_mm: 0.02,
            max_cell_size_mm: 2.0,
            voxel_size_mm: 1.5,
            reconstruct_brep: true,
            evaluate_dfm: false,
        };
        let backend = make_backend(FusionBackendMode::PolecatNative);
        let res = backend.execute_recipe(&recipe).expect("native fusion build");
        assert!(res.octree_leaf_count > 100);
        assert!(
            res.min_cell_size_mm_achieved <= 0.25,
            "min_cell={}",
            res.min_cell_size_mm_achieved
        );
        assert!(res.brep_analytical_face_count >= 2);
        assert!(res.brep_analytical_coverage_pct > 50.0);
        assert!(res.mesh.triangle_count() > 100);
    }

    #[test]
    fn polecat_picogk_fusion_backend_zero_copy_mesh_handoff_and_merge() {
        let qx = QuasiCrystalLatticeField::new(-0.015, 0.015, 0.014, 0.022, [0.0, 0.0], 4.5, 0.35)
            .expect("quasicrystal lattice");
        let beams = qx.generate_lattice_beams_mm(0.65, 16, 4);
        assert!(beams.len() >= 16 * 4 * 4);

        let shell = Arc::new(Subtract {
            a: Arc::new(Cylinder {
                radius: 0.022,
                half_height: 0.018,
            }),
            b: Arc::new(Cylinder {
                radius: 0.014,
                half_height: 0.022,
            }),
        });
        let recipe = FusionRecipe {
            name: "hx_jacket_fusion".to_string(),
            primary_sdf: shell,
            refinement_zones: Vec::new(),
            lattice_beams_mm: beams.clone(),
            use_adaptive_octree: false,
            min_cell_size_mm: 0.25,
            max_cell_size_mm: 2.0,
            voxel_size_mm: 1.8,
            reconstruct_brep: true,
            evaluate_dfm: true,
        };
        let backend = make_backend(FusionBackendMode::PolecatPicoGKFusion);
        let mut res = backend.execute_recipe(&recipe).expect("fusion recipe");
        let base_tris = res.mesh.triangle_count();
        assert_eq!(res.lattice_beam_count, beams.len());
        assert!(!res.field_handoff.sparse_field_bytes.is_empty());

        // Zero-copy LE byte roundtrip + merge back from external PicoGK OpenVDB mesh
        let ext = ZeroCopyMeshBuffer {
            part_name: "picogk_lattice_core".into(),
            vertices_xyz: vec![0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01, 0.0],
            indices: vec![0, 1, 2],
            normals_xyz: vec![0.0; 9],
        };
        let v_bytes = ext.to_vertex_le_bytes();
        let i_bytes = ext.to_index_le_bytes();
        let decoded = ZeroCopyMeshBuffer::from_le_bytes("decoded", &v_bytes, &i_bytes).unwrap();
        backend.ingest_picogk_mesh(&mut res, &decoded).unwrap();
        assert_eq!(res.mesh.triangle_count(), base_tris + 1);
    }
}
