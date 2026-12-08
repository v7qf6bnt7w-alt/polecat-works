use std::collections::VecDeque;
use std::time::Instant;

use glam::Vec3;
use rayon::prelude::*;

use crate::curvatures::evaluate_curvature_metrics;
use crate::dual_contour::ExtractedMeshData;
use crate::primitives::SdfNode;

/// Analytical CAD surface type classified by `reconstruct_analytical_brep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalyticalFaceKind {
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    SurfaceOfRevolution,
    BsplinePatch,
}

impl AnalyticalFaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plane => "Plane",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
            Self::Sphere => "Sphere",
            Self::Torus => "Torus",
            Self::SurfaceOfRevolution => "SurfaceOfRevolution",
            Self::BsplinePatch => "BsplinePatch",
        }
    }
}

/// Fitted geometric parameters (in SI meters / radians) for an analytical B-Rep face.
#[derive(Clone, Debug)]
pub enum SurfaceParams {
    Plane {
        origin: [f32; 3],
        normal: [f32; 3],
        u_axis: [f32; 3],
        v_axis: [f32; 3],
        u_min: f32,
        u_max: f32,
        v_min: f32,
        v_max: f32,
    },
    Cylinder {
        axis_origin: [f32; 3],
        axis_dir: [f32; 3],
        radius_m: f32,
        z_min_m: f32,
        z_max_m: f32,
        is_internal_bore: bool,
    },
    Cone {
        apex: [f32; 3],
        axis_dir: [f32; 3],
        half_angle_rad: f32,
        z_min_m: f32,
        z_max_m: f32,
        r_at_z_min_m: f32,
        r_at_z_max_m: f32,
        is_internal: bool,
    },
    Sphere {
        center: [f32; 3],
        radius_m: f32,
        is_internal: bool,
    },
    Torus {
        center: [f32; 3],
        axis_dir: [f32; 3],
        major_radius_m: f32,
        minor_radius_m: f32,
        is_internal: bool,
    },
    SurfaceOfRevolution {
        axis_origin: [f32; 3],
        axis_dir: [f32; 3],
        profile_zr_m: Vec<[f32; 2]>,
        is_internal: bool,
    },
    BsplinePatch {
        grid_u: usize,
        grid_v: usize,
        control_points_m: Vec<[f32; 3]>,
    },
}

/// Single segmented surface face ready for OpenCascade AP214 `.step` reconstruction.
#[derive(Clone, Debug)]
pub struct AnalyticalBrepFace {
    pub face_id: usize,
    pub kind: AnalyticalFaceKind,
    pub params: SurfaceParams,
    pub vertex_indices: Vec<u32>,
    pub inlier_count: usize,
    pub area_m2: f64,
    pub rms_error_m: f64,
    pub max_error_m: f64,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
}

/// Controls curvature clustering, parallel RANSAC segmentation, and B-spline patch fallback.
#[derive(Clone, Copy, Debug)]
pub struct BrepReconstructorConfig {
    pub dist_tol_m: f32,
    pub normal_tol_deg: f32,
    pub min_inliers: usize,
    pub ransac_iterations: usize,
    pub seed: u64,
    pub bspline_grid_dim: usize,
}

impl Default for BrepReconstructorConfig {
    fn default() -> Self {
        Self {
            dist_tol_m: 0.25e-3,
            normal_tol_deg: 14.0,
            min_inliers: 18,
            ransac_iterations: 96,
            seed: 0x504F_4C45_4341_5434,
            bspline_grid_dim: 6,
        }
    }
}

/// Complete segmentation report classifying surface regions into analytical B-Rep faces.
#[derive(Clone, Debug)]
pub struct BrepReconstructionReport {
    pub faces: Vec<AnalyticalBrepFace>,
    pub plane_count: usize,
    pub cylinder_count: usize,
    pub cone_count: usize,
    pub sphere_count: usize,
    pub torus_count: usize,
    pub revolution_count: usize,
    pub bspline_patch_count: usize,
    pub total_vertices: usize,
    pub analytical_vertex_count: usize,
    pub analytical_coverage_fraction: f64,
    pub mean_rms_error_mm: f64,
    pub max_fit_error_mm: f64,
    pub dominant_axis: [f32; 3],
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CurvatureRegime {
    Planar,
    Developable,
    Spherical,
    DoublyCurved,
}

#[derive(Clone, Copy, Debug)]
struct VertexSample {
    pos: Vec3,
    normal: Vec3,
    area_m2: f64,
    regime: CurvatureRegime,
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn pick(&mut self, len: usize) -> usize {
        (self.next_u64() as usize) % len
    }
}

#[inline]
fn eval_exact_sdf_normal(sdf: &dyn SdfNode, p: Vec3, fallback: Vec3) -> Vec3 {
    let e = 1.0e-4_f32;
    let inv = 0.5 / f64::from(e);
    let gx = f64::from(sdf.distance(p + Vec3::new(e, 0.0, 0.0)) - sdf.distance(p - Vec3::new(e, 0.0, 0.0))) * inv;
    let gy = f64::from(sdf.distance(p + Vec3::new(0.0, e, 0.0)) - sdf.distance(p - Vec3::new(0.0, e, 0.0))) * inv;
    let gz = f64::from(sdf.distance(p + Vec3::new(0.0, 0.0, e)) - sdf.distance(p - Vec3::new(0.0, 0.0, e))) * inv;
    let len_sq = gx * gx + gy * gy + gz * gz;
    if len_sq > 1.0e-10 {
        let len = len_sq.sqrt();
        Vec3::new((gx / len) as f32, (gy / len) as f32, (gz / len) as f32)
    } else if fallback.length_squared() > 1.0e-12 {
        fallback.normalize()
    } else {
        Vec3::Z
    }
}

#[inline]
fn ortho_basis(axis: Vec3) -> (Vec3, Vec3, Vec3) {
    let a = if axis.length_squared() > 1.0e-12 {
        axis.normalize()
    } else {
        Vec3::Z
    };
    let helper = if a.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    let u = a.cross(helper).normalize();
    let v = a.cross(u).normalize();
    (u, v, a)
}

#[inline]
fn canonical_axis(a: Vec3) -> Vec3 {
    let n = if a.length_squared() > 1.0e-12 {
        a.normalize()
    } else {
        return Vec3::Z;
    };
    if (n.z.abs() >= n.x.abs() && n.z.abs() >= n.y.abs() && n.z < 0.0)
        || (n.y.abs() > n.x.abs() && n.y.abs() > n.z.abs() && n.y < 0.0)
        || (n.x.abs() >= n.y.abs() && n.x.abs() > n.z.abs() && n.x < 0.0)
    {
        -n
    } else {
        n
    }
}

/// Symmetric 3x3 Jacobi eigendecomposition returning `(eigenvalues, columns_as_eigenvectors)`.
fn jacobi_sym_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [Vec3; 3]) {
    let mut v = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut best = a[0][1].abs();
        if a[0][2].abs() > best {
            best = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > best {
            best = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if best < 1.0e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let vals = [a[0][0], a[1][1], a[2][2]];
    let vecs = [
        Vec3::new(v[0][0] as f32, v[1][0] as f32, v[2][0] as f32),
        Vec3::new(v[0][1] as f32, v[1][1] as f32, v[2][1] as f32),
        Vec3::new(v[0][2] as f32, v[1][2] as f32, v[2][2] as f32),
    ];
    (vals, vecs)
}

/// Closed-form 3x3 linear solve via Cramer's rule in `f64`.
fn solve_linear_3x3(m: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1.0e-18 {
        return None;
    }
    let inv = 1.0 / det;
    let dx = rhs[0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (rhs[1] * m[2][2] - m[1][2] * rhs[2])
        + m[0][2] * (rhs[1] * m[2][1] - m[1][1] * rhs[2]);
    let dy = m[0][0] * (rhs[1] * m[2][2] - m[1][2] * rhs[2])
        - rhs[0] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * rhs[2] - rhs[1] * m[2][0]);
    let dz = m[0][0] * (m[1][1] * rhs[2] - rhs[1] * m[2][1])
        - m[0][1] * (m[1][0] * rhs[2] - rhs[1] * m[2][0])
        + rhs[0] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    Some([dx * inv, dy * inv, dz * inv])
}

/// 4x4 Gauss-Jordan linear solver in `f64` for Kasa sphere fitting.
fn solve_linear_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > max_v {
                max_v = row[i].abs();
                piv = r;
            }
        }
        if max_v < 1.0e-18 {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let inv_diag = 1.0 / a[i][i];
        for val in a[i].iter_mut().skip(i) {
            *val *= inv_diag;
        }
        b[i] *= inv_diag;
        for r in 0..4 {
            if r == i {
                continue;
            }
            let factor = a[r][i];
            if factor.abs() < 1.0e-22 {
                continue;
            }
            for k in i..4 {
                a[r][k] -= factor * a[i][k];
            }
            b[r] -= factor * b[i];
        }
    }
    Some(b)
}

/// Fit 2D circle `(cx, cy, r)` to `(x, y)` points via algebraic Kasa least squares.
fn fit_circle_2d_kasa(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for &(x, y) in pts {
        mx += x;
        my += y;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    mx *= inv_n;
    my *= inv_n;

    let mut m = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for &(x, y) in pts {
        let u = x - mx;
        let v = y - my;
        let r2 = -(u * u + v * v);
        m[0][0] += u * u;
        m[0][1] += u * v;
        m[0][2] += u;
        m[1][1] += v * v;
        m[1][2] += v;
        m[2][2] += 1.0;
        rhs[0] += u * r2;
        rhs[1] += v * r2;
        rhs[2] += r2;
    }
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];

    let sol = solve_linear_3x3(m, rhs)?;
    let cx_rel = -0.5 * sol[0];
    let cy_rel = -0.5 * sol[1];
    let rad_sq = cx_rel * cx_rel + cy_rel * cy_rel - sol[2];
    if rad_sq <= 1.0e-14 || !rad_sq.is_finite() {
        return None;
    }
    Some((mx + cx_rel, my + cy_rel, rad_sq.sqrt()))
}

fn fit_sphere_kasa(pts: &[Vec3]) -> Option<(Vec3, f32)> {
    if pts.len() < 4 {
        return None;
    }
    let mut mean = Vec3::ZERO;
    for &p in pts {
        mean += p;
    }
    mean /= pts.len() as f32;

    let mut a = [[0.0_f64; 4]; 4];
    let mut b = [0.0_f64; 4];
    for &p in pts {
        let q = p - mean;
        let x = f64::from(q.x);
        let y = f64::from(q.y);
        let z = f64::from(q.z);
        let r2 = -(x * x + y * y + z * z);
        let row = [x, y, z, 1.0];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] += row[r] * row[c];
            }
            b[r] += row[r] * r2;
        }
    }
    let sol = solve_linear_4x4(a, b)?;
    let cx = -0.5 * sol[0];
    let cy = -0.5 * sol[1];
    let cz = -0.5 * sol[2];
    let r2 = cx * cx + cy * cy + cz * cz - sol[3];
    if r2 <= 1.0e-12 || !r2.is_finite() {
        return None;
    }
    let center = mean + Vec3::new(cx as f32, cy as f32, cz as f32);
    Some((center, r2.sqrt() as f32))
}

fn split_connected_components(
    inliers: &[u32],
    adj: &[Vec<u32>],
    n_verts: usize,
    min_component_size: usize,
) -> Vec<Vec<u32>> {
    let mut in_set = vec![false; n_verts];
    for &vi in inliers {
        in_set[vi as usize] = true;
    }
    let mut visited = vec![false; n_verts];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();

    for &seed in inliers {
        let s = seed as usize;
        if visited[s] {
            continue;
        }
        visited[s] = true;
        queue.push_back(seed);
        let mut comp = Vec::new();
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            for &nbr in &adj[cur as usize] {
                let ni = nbr as usize;
                if in_set[ni] && !visited[ni] {
                    visited[ni] = true;
                    queue.push_back(nbr);
                }
            }
        }
        if comp.len() >= min_component_size {
            components.push(comp);
        }
    }
    components
}

fn compute_bbox_and_errors(
    verts: &[VertexSample],
    indices: &[u32],
    dist_fn: impl Fn(Vec3) -> f32,
) -> (f64, f64, f64, [f32; 3], [f32; 3]) {
    let mut area = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut max_err = 0.0_f64;
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    for &vi in indices {
        let v = &verts[vi as usize];
        area += v.area_m2;
        let err = f64::from(dist_fn(v.pos).abs());
        sq_sum += err * err;
        if err > max_err {
            max_err = err;
        }
        bmin = bmin.min(v.pos);
        bmax = bmax.max(v.pos);
    }
    let rms = (sq_sum / (indices.len().max(1) as f64)).sqrt();
    (area, rms, max_err, bmin.to_array(), bmax.to_array())
}

#[derive(Clone)]
enum BestCandidate {
    Plane {
        origin: Vec3,
        normal: Vec3,
        inliers: Vec<u32>,
        score: f64,
    },
    Cylinder {
        origin: Vec3,
        axis: Vec3,
        radius: f32,
        is_internal: bool,
        inliers: Vec<u32>,
        score: f64,
    },
    Cone {
        apex: Vec3,
        axis: Vec3,
        half_angle: f32,
        is_internal: bool,
        inliers: Vec<u32>,
        score: f64,
    },
    Sphere {
        center: Vec3,
        radius: f32,
        is_internal: bool,
        inliers: Vec<u32>,
        score: f64,
    },
    Torus {
        center: Vec3,
        axis: Vec3,
        major_r: f32,
        minor_r: f32,
        is_internal: bool,
        inliers: Vec<u32>,
        score: f64,
    },
}

impl BestCandidate {
    fn score(&self) -> f64 {
        match self {
            Self::Plane { score, .. }
            | Self::Cylinder { score, .. }
            | Self::Cone { score, .. }
            | Self::Sphere { score, .. }
            | Self::Torus { score, .. } => *score,
        }
    }
}

/// Segment mesh vertices + exact `polecat_gk` SDF gradients via curvature clustering and parallel
/// RANSAC into exact analytical CAD faces (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`,
/// `SurfaceOfRevolution`) with `BsplinePatch` fallback only for freeform regions.
pub fn reconstruct_analytical_brep(
    mesh: &ExtractedMeshData,
    sdf: &dyn SdfNode,
    cfg: &BrepReconstructorConfig,
) -> BrepReconstructionReport {
    let t0 = Instant::now();
    let n_verts = mesh.vertices.len();
    if n_verts == 0 {
        return BrepReconstructionReport {
            faces: Vec::new(),
            plane_count: 0,
            cylinder_count: 0,
            cone_count: 0,
            sphere_count: 0,
            torus_count: 0,
            revolution_count: 0,
            bspline_patch_count: 0,
            total_vertices: 0,
            analytical_vertex_count: 0,
            analytical_coverage_fraction: 0.0,
            mean_rms_error_mm: 0.0,
            max_fit_error_mm: 0.0,
            dominant_axis: [0.0, 0.0, 1.0],
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // 1. Tributary areas & mesh adjacency graph
    let mut vert_areas = vec![0.0_f64; n_verts];
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for &[i0, i1, i2] in &mesh.triangles {
        let p0 = Vec3::from_array(mesh.vertices[i0 as usize]);
        let p1 = Vec3::from_array(mesh.vertices[i1 as usize]);
        let p2 = Vec3::from_array(mesh.vertices[i2 as usize]);
        let a3 = f64::from((p1 - p0).cross(p2 - p0).length()) / 6.0;
        vert_areas[i0 as usize] += a3;
        vert_areas[i1 as usize] += a3;
        vert_areas[i2 as usize] += a3;
        adj[i0 as usize].push(i1);
        adj[i0 as usize].push(i2);
        adj[i1 as usize].push(i0);
        adj[i1 as usize].push(i2);
        adj[i2 as usize].push(i0);
        adj[i2 as usize].push(i1);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    // 2. Parallel gradient & principal curvature annotation
    let verts: Vec<VertexSample> = (0..n_verts)
        .into_par_iter()
        .map(|i| {
            let pos = Vec3::from_array(mesh.vertices[i]);
            let fallback_n = Vec3::from_array(mesh.normals[i]);
            let normal = eval_exact_sdf_normal(sdf, pos, fallback_n);
            let m = evaluate_curvature_metrics(sdf, pos, 3.0e-4);
            let ak1 = m.k1_inv_m.abs();
            let ak2 = m.k2_inv_m.abs();
            let k_max = ak1.max(ak2);
            let k_min = ak1.min(ak2);
            let regime = if k_max < 2.5 {
                CurvatureRegime::Planar
            } else if k_min <= 0.25 * k_max + 2.0 {
                CurvatureRegime::Developable
            } else if (m.k1_inv_m - m.k2_inv_m).abs() <= 0.25 * k_max + 4.0 {
                CurvatureRegime::Spherical
            } else {
                CurvatureRegime::DoublyCurved
            };
            VertexSample {
                pos,
                normal,
                area_m2: vert_areas[i],
                regime,
            }
        })
        .collect();

    let dist_tol = cfg.dist_tol_m.max(2.0e-5);
    let cos_tol = cfg.normal_tol_deg.to_radians().cos();
    let sin_tol = cfg.normal_tol_deg.to_radians().sin();
    let min_inliers = cfg.min_inliers.max(6);

    let mut assigned = vec![false; n_verts];
    let mut faces: Vec<AnalyticalBrepFace> = Vec::new();
    let mut rng = SplitMix64::new(cfg.seed);

    let mut known_axes: Vec<Vec3> = Vec::new();

    // 3. Greedy Multi-Primitive Parallel RANSAC Loop
    for _pass in 0..48 {
        let unassigned: Vec<u32> = (0..n_verts as u32)
            .filter(|&i| !assigned[i as usize])
            .collect();
        if unassigned.len() < min_inliers {
            break;
        }

        let planar_pool: Vec<u32> = unassigned
            .iter()
            .copied()
            .filter(|&i| verts[i as usize].regime == CurvatureRegime::Planar)
            .collect();
        let dev_pool: Vec<u32> = unassigned
            .iter()
            .copied()
            .filter(|&i| verts[i as usize].regime == CurvatureRegime::Developable)
            .collect();
        let sph_pool: Vec<u32> = unassigned
            .iter()
            .copied()
            .filter(|&i| verts[i as usize].regime == CurvatureRegime::Spherical)
            .collect();

        let p_pool = if planar_pool.len() >= min_inliers {
            &planar_pool
        } else {
            &unassigned
        };
        let d_pool = if dev_pool.len() >= min_inliers {
            &dev_pool
        } else {
            &unassigned
        };
        let s_pool = if sph_pool.len() >= min_inliers {
            &sph_pool
        } else {
            &unassigned
        };

        let mut best: Option<BestCandidate> = None;

        // --- A. Plane hypotheses ---
        let mut best_plane: Option<(Vec3, Vec3, usize)> = None;
        for _ in 0..cfg.ransac_iterations.min(p_pool.len() * 2 + 8) {
            let idx = p_pool[rng.pick(p_pool.len())] as usize;
            let o = verts[idx].pos;
            let n = verts[idx].normal;
            let cnt: usize = unassigned
                .par_iter()
                .filter(|&&vi| {
                    let v = &verts[vi as usize];
                    (v.pos - o).dot(n).abs() <= dist_tol && v.normal.dot(n) >= cos_tol
                })
                .count();
            if cnt >= min_inliers && best_plane.is_none_or(|b| cnt > b.2) {
                best_plane = Some((o, n, cnt));
            }
        }
        if let Some((o0, n0, _)) = best_plane {
            let coarse: Vec<u32> = unassigned
                .par_iter()
                .copied()
                .filter(|&vi| {
                    let v = &verts[vi as usize];
                    (v.pos - o0).dot(n0).abs() <= 1.2 * dist_tol && v.normal.dot(n0) >= cos_tol
                })
                .collect();
            let mut mean_p = Vec3::ZERO;
            let mut mean_n = Vec3::ZERO;
            for &vi in &coarse {
                mean_p += verts[vi as usize].pos;
                mean_n += verts[vi as usize].normal;
            }
            if !coarse.is_empty() && mean_n.length_squared() > 1.0e-10 {
                mean_p /= coarse.len() as f32;
                mean_n = mean_n.normalize();
                let refined: Vec<u32> = unassigned
                    .par_iter()
                    .copied()
                    .filter(|&vi| {
                        let v = &verts[vi as usize];
                        (v.pos - mean_p).dot(mean_n).abs() <= dist_tol
                            && v.normal.dot(mean_n) >= cos_tol
                    })
                    .collect();
                if refined.len() >= min_inliers {
                    let score = (refined.len() as f64) * 1.08;
                    best = Some(BestCandidate::Plane {
                        origin: mean_p,
                        normal: mean_n,
                        inliers: refined,
                        score,
                    });
                }
            }
        }

        // --- B. Cylinder hypotheses ---
        let mut best_cyl: Option<(Vec3, Vec3, f32, bool, usize)> = None;
        for _ in 0..cfg.ransac_iterations {
            let i0 = d_pool[rng.pick(d_pool.len())] as usize;
            let i1 = d_pool[rng.pick(d_pool.len())] as usize;
            let n0 = verts[i0].normal;
            let n1 = verts[i1].normal;
            let cross = n0.cross(n1);
            if cross.length() < 0.25 {
                continue;
            }
            let a = canonical_axis(cross);
            let (u, v, _) = ortho_basis(a);
            let p0 = verts[i0].pos;
            let p1 = verts[i1].pos;
            let p0_2 = [p0.dot(u), p0.dot(v)];
            let p1_2 = [p1.dot(u), p1.dot(v)];
            let n0_2 = glam::Vec2::new(n0.dot(u), n0.dot(v));
            let n1_2 = glam::Vec2::new(n1.dot(u), n1.dot(v));
            if n0_2.length_squared() < 0.1 || n1_2.length_squared() < 0.1 {
                continue;
            }
            let nd0 = n0_2.normalize();
            let nd1 = n1_2.normalize();
            let det = f64::from(nd0.x) * f64::from(-nd1.y) - f64::from(-nd1.x) * f64::from(nd0.y);
            if det.abs() < 0.15 {
                continue;
            }
            let rhs_x = f64::from(p1_2[0] - p0_2[0]);
            let rhs_y = f64::from(p1_2[1] - p0_2[1]);
            let t0 = (rhs_x * f64::from(-nd1.y) - rhs_y * f64::from(-nd1.x)) / det;
            let c2_x = f64::from(p0_2[0]) + t0 * f64::from(nd0.x);
            let c2_y = f64::from(p0_2[1]) + t0 * f64::from(nd0.y);
            let r0 = ((f64::from(p0_2[0]) - c2_x).powi(2) + (f64::from(p0_2[1]) - c2_y).powi(2)).sqrt();
            let r1 = ((f64::from(p1_2[0]) - c2_x).powi(2) + (f64::from(p1_2[1]) - c2_y).powi(2)).sqrt();
            let rad = (0.5 * (r0 + r1)) as f32;
            if !(4.0e-4..=3.0).contains(&rad) || (r0 - r1).abs() > 0.25 * (r0 + r1) {
                continue;
            }
            let axis_origin = u * (c2_x as f32) + v * (c2_y as f32);
            let rad_vec0 = p0 - axis_origin - a * (p0 - axis_origin).dot(a);
            let is_internal = rad_vec0.dot(n0) < 0.0;
            let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };

            let cnt = unassigned
                .par_iter()
                .filter(|&&vi| {
                    let vs = &verts[vi as usize];
                    if vs.normal.dot(a).abs() > sin_tol {
                        return false;
                    }
                    let d = vs.pos - axis_origin;
                    let radial = d - a * d.dot(a);
                    let r_cur = radial.length();
                    if (r_cur - rad).abs() > dist_tol || r_cur < 1.0e-6 {
                        return false;
                    }
                    sign * (radial / r_cur).dot(vs.normal) >= cos_tol
                })
                .count();
            if cnt >= min_inliers && best_cyl.is_none_or(|b| cnt > b.4) {
                best_cyl = Some((axis_origin, a, rad, is_internal, cnt));
            }
        }
        if let Some((o0, a0, r0, is_internal, _)) = best_cyl {
            let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
            let coarse: Vec<u32> = unassigned
                .par_iter()
                .copied()
                .filter(|&vi| {
                    let vs = &verts[vi as usize];
                    let d = vs.pos - o0;
                    let radial = d - a0 * d.dot(a0);
                    let rc = radial.length();
                    (rc - r0).abs() <= 1.5 * dist_tol
                        && vs.normal.dot(a0).abs() <= 1.2 * sin_tol
                        && rc > 1.0e-6
                        && sign * (radial / rc).dot(vs.normal) >= cos_tol
                })
                .collect();
            if coarse.len() >= min_inliers {
                // Refine axis direction as smallest eigenvector of normal covariance matrix
                let mut cov = [[0.0_f64; 3]; 3];
                for &vi in &coarse {
                    let n = verts[vi as usize].normal;
                    let nx = f64::from(n.x);
                    let ny = f64::from(n.y);
                    let nz = f64::from(n.z);
                    cov[0][0] += nx * nx;
                    cov[0][1] += nx * ny;
                    cov[0][2] += nx * nz;
                    cov[1][1] += ny * ny;
                    cov[1][2] += ny * nz;
                    cov[2][2] += nz * nz;
                }
                cov[1][0] = cov[0][1];
                cov[2][0] = cov[0][2];
                cov[2][1] = cov[1][2];
                let (evals, evecs) = jacobi_sym_3x3(cov);
                let mut min_k = 0;
                if evals[1] < evals[min_k] {
                    min_k = 1;
                }
                if evals[2] < evals[min_k] {
                    min_k = 2;
                }
                let a_ref = canonical_axis(evecs[min_k]);
                let (u, v, _) = ortho_basis(a_ref);
                let pts_2d: Vec<(f64, f64)> = coarse
                    .iter()
                    .map(|&vi| {
                        let p = verts[vi as usize].pos;
                        (f64::from(p.dot(u)), f64::from(p.dot(v)))
                    })
                    .collect();
                if let Some((cx, cy, r_ref)) = fit_circle_2d_kasa(&pts_2d) {
                    let o_ref = u * (cx as f32) + v * (cy as f32);
                    let rad_ref = r_ref as f32;
                    let refined: Vec<u32> = unassigned
                        .par_iter()
                        .copied()
                        .filter(|&vi| {
                            let vs = &verts[vi as usize];
                            if vs.normal.dot(a_ref).abs() > sin_tol {
                                return false;
                            }
                            let d = vs.pos - o_ref;
                            let radial = d - a_ref * d.dot(a_ref);
                            let rc = radial.length();
                            (rc - rad_ref).abs() <= dist_tol
                                && rc > 1.0e-6
                                && sign * (radial / rc).dot(vs.normal) >= cos_tol
                        })
                        .collect();
                    let score = (refined.len() as f64) * 1.05;
                    if refined.len() >= min_inliers && best.as_ref().is_none_or(|b| score > b.score()) {
                        best = Some(BestCandidate::Cylinder {
                            origin: o_ref,
                            axis: a_ref,
                            radius: rad_ref,
                            is_internal,
                            inliers: refined,
                            score,
                        });
                    }
                }
            }
        }

        // --- C. Sphere hypotheses ---
        if best.as_ref().is_none_or(|b| b.score() < 0.75 * (unassigned.len() as f64)) {
            let mut best_sph: Option<(Vec3, f32, bool, usize)> = None;
            for _ in 0..(cfg.ransac_iterations / 2).max(16) {
                let i0 = s_pool[rng.pick(s_pool.len())] as usize;
                let i1 = s_pool[rng.pick(s_pool.len())] as usize;
                let p0 = verts[i0].pos;
                let n0 = verts[i0].normal;
                let p1 = verts[i1].pos;
                let n1 = verts[i1].normal;
                if n0.cross(n1).length() < 0.25 {
                    continue;
                }
                let dp = p0 - p1;
                let a = 1.0_f32;
                let b = n0.dot(n1);
                let c = 1.0_f32;
                let d = n0.dot(dp);
                let e = n1.dot(dp);
                let denom = a * c - b * b;
                if denom.abs() < 1.0e-5 {
                    continue;
                }
                let t = (b * e - c * d) / denom;
                let s = (a * e - b * d) / denom;
                let center = 0.5 * ((p0 + n0 * t) + (p1 + n1 * s));
                let r0 = (p0 - center).length();
                let r1 = (p1 - center).length();
                let rad = 0.5 * (r0 + r1);
                if !(4.0e-4..=3.0).contains(&rad) || (r0 - r1).abs() > 0.20 * rad {
                    continue;
                }
                let is_internal = (p0 - center).dot(n0) < 0.0;
                let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                let cnt = unassigned
                    .par_iter()
                    .filter(|&&vi| {
                        let vs = &verts[vi as usize];
                        let dvec = vs.pos - center;
                        let dl = dvec.length();
                        (dl - rad).abs() <= dist_tol
                            && dl > 1.0e-6
                            && sign * (dvec / dl).dot(vs.normal) >= cos_tol
                    })
                    .count();
                if cnt >= min_inliers && best_sph.is_none_or(|x| cnt > x.3) {
                    best_sph = Some((center, rad, is_internal, cnt));
                }
            }
            if let Some((c0, r0, is_internal, _)) = best_sph {
                let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                let coarse_pts: Vec<Vec3> = unassigned
                    .iter()
                    .filter_map(|&vi| {
                        let vs = &verts[vi as usize];
                        let dvec = vs.pos - c0;
                        let dl = dvec.length();
                        if (dl - r0).abs() <= 1.5 * dist_tol
                            && dl > 1.0e-6
                            && sign * (dvec / dl).dot(vs.normal) >= cos_tol
                        {
                            Some(vs.pos)
                        } else {
                            None
                        }
                    })
                    .collect();
                let (c_ref, r_ref) = fit_sphere_kasa(&coarse_pts).unwrap_or((c0, r0));
                let refined: Vec<u32> = unassigned
                    .par_iter()
                    .copied()
                    .filter(|&vi| {
                        let vs = &verts[vi as usize];
                        let dvec = vs.pos - c_ref;
                        let dl = dvec.length();
                        (dl - r_ref).abs() <= dist_tol
                            && dl > 1.0e-6
                            && sign * (dvec / dl).dot(vs.normal) >= cos_tol
                    })
                    .collect();
                let score = (refined.len() as f64) * 1.03;
                if refined.len() >= min_inliers && best.as_ref().is_none_or(|b| score > b.score()) {
                    best = Some(BestCandidate::Sphere {
                        center: c_ref,
                        radius: r_ref,
                        is_internal,
                        inliers: refined,
                        score,
                    });
                }
            }
        }

        // --- D. Cone hypotheses ---
        if best.as_ref().is_none_or(|b| b.score() < 0.75 * (unassigned.len() as f64)) {
            let mut best_cone: Option<(Vec3, Vec3, f32, bool, usize)> = None;
            for _ in 0..(cfg.ransac_iterations / 2).max(24) {
                let i0 = d_pool[rng.pick(d_pool.len())] as usize;
                let i1 = d_pool[rng.pick(d_pool.len())] as usize;
                let i2 = d_pool[rng.pick(d_pool.len())] as usize;
                let n0 = verts[i0].normal;
                let n1 = verts[i1].normal;
                let n2 = verts[i2].normal;
                let ax_raw = (n0 - n1).cross(n1 - n2);
                if ax_raw.length() < 0.05 {
                    continue;
                }
                let mat = [
                    [f64::from(n0.x), f64::from(n0.y), f64::from(n0.z)],
                    [f64::from(n1.x), f64::from(n1.y), f64::from(n1.z)],
                    [f64::from(n2.x), f64::from(n2.y), f64::from(n2.z)],
                ];
                let rhs = [
                    f64::from(n0.dot(verts[i0].pos)),
                    f64::from(n1.dot(verts[i1].pos)),
                    f64::from(n2.dot(verts[i2].pos)),
                ];
                let Some(ap) = solve_linear_3x3(mat, rhs) else {
                    continue;
                };
                let apex = Vec3::new(ap[0] as f32, ap[1] as f32, ap[2] as f32);
                if apex.length() > 10.0 {
                    continue;
                }
                let mut axis = ax_raw.normalize();
                let d0 = verts[i0].pos - apex;
                if d0.dot(axis) < 0.0 {
                    axis = -axis;
                }
                let sin_alpha = (axis.dot(n0)).abs().clamp(0.02, 0.96);
                let alpha = sin_alpha.asin();
                if alpha < 0.02 || alpha > 1.45 {
                    continue;
                }
                let r_vec0 = d0 - axis * d0.dot(axis);
                let is_internal = r_vec0.dot(n0) < 0.0;
                let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                let cos_a = alpha.cos();
                let sin_a = alpha.sin();

                let cnt = unassigned
                    .par_iter()
                    .filter(|&&vi| {
                        let vs = &verts[vi as usize];
                        let dv = vs.pos - apex;
                        let z_ax = dv.dot(axis);
                        if z_ax <= 1.0e-5 {
                            return false;
                        }
                        let r_vec = dv - axis * z_ax;
                        let r_len = r_vec.length();
                        if r_len < 1.0e-5 {
                            return false;
                        }
                        let dist = (r_len * cos_a - z_ax * sin_a).abs();
                        if dist > dist_tol {
                            return false;
                        }
                        let exp_n = sign * ((r_vec / r_len) * cos_a - axis * sin_a);
                        exp_n.dot(vs.normal) >= cos_tol
                    })
                    .count();
                if cnt >= min_inliers && best_cone.is_none_or(|b| cnt > b.4) {
                    best_cone = Some((apex, axis, alpha, is_internal, cnt));
                }
            }
            if let Some((apex, axis, alpha, is_internal, _)) = best_cone {
                let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                let cos_a = alpha.cos();
                let sin_a = alpha.sin();
                let refined: Vec<u32> = unassigned
                    .par_iter()
                    .copied()
                    .filter(|&vi| {
                        let vs = &verts[vi as usize];
                        let dv = vs.pos - apex;
                        let z_ax = dv.dot(axis);
                        let r_vec = dv - axis * z_ax;
                        let r_len = r_vec.length();
                        if z_ax <= 1.0e-5 || r_len < 1.0e-5 {
                            return false;
                        }
                        let dist = (r_len * cos_a - z_ax * sin_a).abs();
                        if dist > dist_tol {
                            return false;
                        }
                        let exp_n = sign * ((r_vec / r_len) * cos_a - axis * sin_a);
                        exp_n.dot(vs.normal) >= cos_tol
                    })
                    .collect();
                let score = refined.len() as f64;
                if refined.len() >= min_inliers && best.as_ref().is_none_or(|b| score > b.score()) {
                    best = Some(BestCandidate::Cone {
                        apex,
                        axis,
                        half_angle: alpha,
                        is_internal,
                        inliers: refined,
                        score,
                    });
                }
            }
        }

        // --- E. Torus hypotheses along candidate axes ---
        if best.as_ref().is_none_or(|b| b.score() < 0.70 * (unassigned.len() as f64)) {
            let mut axes_to_try = known_axes.clone();
            for basis in [Vec3::Z, Vec3::X, Vec3::Y] {
                if axes_to_try.iter().all(|&a| a.cross(basis).length() > 0.05) {
                    axes_to_try.push(basis);
                }
            }
            let tor_pool: Vec<u32> = unassigned
                .iter()
                .copied()
                .filter(|&i| verts[i as usize].regime == CurvatureRegime::DoublyCurved)
                .collect();
            let t_pool = if tor_pool.len() >= min_inliers {
                &tor_pool
            } else {
                &unassigned
            };

            let mut best_tor: Option<(Vec3, Vec3, f32, f32, bool, usize)> = None;
            for &axis in axes_to_try.iter().take(4) {
                for _ in 0..32 {
                    let i0 = t_pool[rng.pick(t_pool.len())] as usize;
                    let i1 = t_pool[rng.pick(t_pool.len())] as usize;
                    let proj_rz = |vs: &VertexSample| -> Option<(f32, f32, f32, f32)> {
                        let z = vs.pos.dot(axis);
                        let r_vec = vs.pos - axis * z;
                        let r = r_vec.length();
                        if r < 1.0e-5 {
                            return None;
                        }
                        let e_r = r_vec / r;
                        Some((r, z, vs.normal.dot(e_r), vs.normal.dot(axis)))
                    };
                    let (Some((r0, z0, nr0, nz0)), Some((r1, z1, nr1, nz1))) =
                        (proj_rz(&verts[i0]), proj_rz(&verts[i1]))
                    else {
                        continue;
                    };
                    let n2_0 = glam::Vec2::new(nr0, nz0);
                    let n2_1 = glam::Vec2::new(nr1, nz1);
                    if n2_0.length_squared() < 0.25 || n2_1.length_squared() < 0.25 {
                        continue;
                    }
                    let nd0 = n2_0.normalize();
                    let nd1 = n2_1.normalize();
                    let det = f64::from(nd0.x) * f64::from(-nd1.y)
                        - f64::from(-nd1.x) * f64::from(nd0.y);
                    if det.abs() < 0.20 {
                        continue;
                    }
                    let t0 = (f64::from(r1 - r0) * f64::from(-nd1.y)
                        - f64::from(z1 - z0) * f64::from(-nd1.x))
                        / det;
                    let big_r = (f64::from(r0) + t0 * f64::from(nd0.x)) as f32;
                    let zc = (f64::from(z0) + t0 * f64::from(nd0.y)) as f32;
                    let mr0 = (r0 - big_r).hypot(z0 - zc);
                    let mr1 = (r1 - big_r).hypot(z1 - zc);
                    let minor_r = 0.5 * (mr0 + mr1);
                    if big_r < minor_r * 1.05 || minor_r < 3.0e-4 || (mr0 - mr1).abs() > 0.2 * minor_r
                    {
                        continue;
                    }
                    let is_internal = (r0 - big_r) * nr0 + (z0 - zc) * nz0 < 0.0;
                    let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                    let cnt = unassigned
                        .par_iter()
                        .filter(|&&vi| {
                            let vs = &verts[vi as usize];
                            let z = vs.pos.dot(axis);
                            let r_vec = vs.pos - axis * z;
                            let r = r_vec.length();
                            if r < 1.0e-5 {
                                return false;
                            }
                            let dr = r - big_r;
                            let dz = z - zc;
                            let q = dr.hypot(dz);
                            if (q - minor_r).abs() > dist_tol || q < 1.0e-6 {
                                return false;
                            }
                            let exp_n = sign * ((r_vec / r) * (dr / q) + axis * (dz / q));
                            exp_n.dot(vs.normal) >= cos_tol
                        })
                        .count();
                    if cnt >= min_inliers && best_tor.is_none_or(|b| cnt > b.5) {
                        best_tor = Some((axis * zc, axis, big_r, minor_r, is_internal, cnt));
                    }
                }
            }
            if let Some((center, axis, big_r, minor_r, is_internal, _)) = best_tor {
                let zc = center.dot(axis);
                let sign = if is_internal { -1.0_f32 } else { 1.0_f32 };
                let coarse: Vec<u32> = unassigned
                    .iter()
                    .copied()
                    .filter(|&vi| {
                        let vs = &verts[vi as usize];
                        let z = vs.pos.dot(axis);
                        let r_vec = vs.pos - axis * z;
                        let r = r_vec.length();
                        if r < 1.0e-5 {
                            return false;
                        }
                        let q = (r - big_r).hypot(z - zc);
                        q > 1.0e-6 && (q - minor_r).abs() <= 1.5 * dist_tol
                    })
                    .collect();
                let rz_pts: Vec<(f64, f64)> = coarse
                    .iter()
                    .map(|&vi| {
                        let vs = &verts[vi as usize];
                        let z = vs.pos.dot(axis);
                        let r = (vs.pos - axis * z).length();
                        (f64::from(r), f64::from(z))
                    })
                    .collect();
                let (ref_r, ref_zc, ref_mr) =
                    if let Some((r_f, z_f, mr_f)) = fit_circle_2d_kasa(&rz_pts) {
                        (r_f as f32, z_f as f32, mr_f as f32)
                    } else {
                        (big_r, zc, minor_r)
                    };
                let refined: Vec<u32> = unassigned
                    .par_iter()
                    .copied()
                    .filter(|&vi| {
                        let vs = &verts[vi as usize];
                        let z = vs.pos.dot(axis);
                        let r_vec = vs.pos - axis * z;
                        let r = r_vec.length();
                        if r < 1.0e-5 {
                            return false;
                        }
                        let dr = r - ref_r;
                        let dz = z - ref_zc;
                        let q = dr.hypot(dz);
                        if (q - ref_mr).abs() > dist_tol || q < 1.0e-6 {
                            return false;
                        }
                        let exp_n = sign * ((r_vec / r) * (dr / q) + axis * (dz / q));
                        exp_n.dot(vs.normal) >= cos_tol
                    })
                    .collect();
                let score = refined.len() as f64;
                if refined.len() >= min_inliers && best.as_ref().is_none_or(|b| score > b.score()) {
                    best = Some(BestCandidate::Torus {
                        center: axis * ref_zc,
                        axis,
                        major_r: ref_r,
                        minor_r: ref_mr,
                        is_internal,
                        inliers: refined,
                        score,
                    });
                }
            }
        }

        let Some(winner) = best else {
            break;
        };

        // Split winning inliers by mesh connected components & emit AnalyticalBrepFace(s)
        let mut added_any = false;
        match winner {
            BestCandidate::Plane {
                origin,
                normal,
                inliers,
                ..
            } => {
                let comps = split_connected_components(&inliers, &adj, n_verts, min_inliers);
                if known_axes.iter().all(|&ax| ax.cross(normal).length() > 0.05) {
                    known_axes.push(canonical_axis(normal));
                }
                for comp in comps {
                    added_any = true;
                    for &vi in &comp {
                        assigned[vi as usize] = true;
                    }
                    let (u, v_ax, _) = ortho_basis(normal);
                    let mut u_min = f32::INFINITY;
                    let mut u_max = f32::NEG_INFINITY;
                    let mut v_min = f32::INFINITY;
                    let mut v_max = f32::NEG_INFINITY;
                    let mut c_origin = Vec3::ZERO;
                    for &vi in &comp {
                        let p = verts[vi as usize].pos;
                        c_origin += p;
                        let pu = (p - origin).dot(u);
                        let pv = (p - origin).dot(v_ax);
                        u_min = u_min.min(pu);
                        u_max = u_max.max(pu);
                        v_min = v_min.min(pv);
                        v_max = v_max.max(pv);
                    }
                    c_origin /= comp.len() as f32;
                    let cu = (c_origin - origin).dot(u);
                    let cv = (c_origin - origin).dot(v_ax);
                    let (area, rms, max_e, bmin, bmax) =
                        compute_bbox_and_errors(&verts, &comp, |p| (p - origin).dot(normal));
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::Plane,
                        params: SurfaceParams::Plane {
                            origin: c_origin.to_array(),
                            normal: normal.to_array(),
                            u_axis: u.to_array(),
                            v_axis: v_ax.to_array(),
                            u_min: u_min - cu,
                            u_max: u_max - cu,
                            v_min: v_min - cv,
                            v_max: v_max - cv,
                        },
                        inlier_count: comp.len(),
                        vertex_indices: comp,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
            BestCandidate::Cylinder {
                origin,
                axis,
                radius,
                is_internal,
                inliers,
                ..
            } => {
                if known_axes.iter().all(|&ax| ax.cross(axis).length() > 0.05) {
                    known_axes.push(axis);
                }
                for comp in split_connected_components(&inliers, &adj, n_verts, min_inliers) {
                    added_any = true;
                    for &vi in &comp {
                        assigned[vi as usize] = true;
                    }
                    let mut z_min = f32::INFINITY;
                    let mut z_max = f32::NEG_INFINITY;
                    for &vi in &comp {
                        let z = verts[vi as usize].pos.dot(axis);
                        z_min = z_min.min(z);
                        z_max = z_max.max(z);
                    }
                    let (area, rms, max_e, bmin, bmax) = compute_bbox_and_errors(&verts, &comp, |p| {
                        let d = p - origin;
                        let r = (d - axis * d.dot(axis)).length();
                        r - radius
                    });
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::Cylinder,
                        params: SurfaceParams::Cylinder {
                            axis_origin: origin.to_array(),
                            axis_dir: axis.to_array(),
                            radius_m: radius,
                            z_min_m: z_min,
                            z_max_m: z_max,
                            is_internal_bore: is_internal,
                        },
                        inlier_count: comp.len(),
                        vertex_indices: comp,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
            BestCandidate::Cone {
                apex,
                axis,
                half_angle,
                is_internal,
                inliers,
                ..
            } => {
                if known_axes.iter().all(|&ax| ax.cross(axis).length() > 0.05) {
                    known_axes.push(canonical_axis(axis));
                }
                let cos_a = half_angle.cos();
                let sin_a = half_angle.sin();
                for comp in split_connected_components(&inliers, &adj, n_verts, min_inliers) {
                    added_any = true;
                    for &vi in &comp {
                        assigned[vi as usize] = true;
                    }
                    let mut z_min = f32::INFINITY;
                    let mut z_max = f32::NEG_INFINITY;
                    for &vi in &comp {
                        let z = (verts[vi as usize].pos - apex).dot(axis);
                        z_min = z_min.min(z);
                        z_max = z_max.max(z);
                    }
                    let tan_a = half_angle.tan();
                    let (area, rms, max_e, bmin, bmax) = compute_bbox_and_errors(&verts, &comp, |p| {
                        let dv = p - apex;
                        let z = dv.dot(axis);
                        let r = (dv - axis * z).length();
                        r * cos_a - z * sin_a
                    });
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::Cone,
                        params: SurfaceParams::Cone {
                            apex: apex.to_array(),
                            axis_dir: axis.to_array(),
                            half_angle_rad: half_angle,
                            z_min_m: z_min,
                            z_max_m: z_max,
                            r_at_z_min_m: (z_min * tan_a).max(0.0),
                            r_at_z_max_m: (z_max * tan_a).max(0.0),
                            is_internal,
                        },
                        inlier_count: comp.len(),
                        vertex_indices: comp,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
            BestCandidate::Sphere {
                center,
                radius,
                is_internal,
                inliers,
                ..
            } => {
                for comp in split_connected_components(&inliers, &adj, n_verts, min_inliers) {
                    added_any = true;
                    for &vi in &comp {
                        assigned[vi as usize] = true;
                    }
                    let (area, rms, max_e, bmin, bmax) =
                        compute_bbox_and_errors(&verts, &comp, |p| (p - center).length() - radius);
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::Sphere,
                        params: SurfaceParams::Sphere {
                            center: center.to_array(),
                            radius_m: radius,
                            is_internal,
                        },
                        inlier_count: comp.len(),
                        vertex_indices: comp,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
            BestCandidate::Torus {
                center,
                axis,
                major_r,
                minor_r,
                is_internal,
                inliers,
                ..
            } => {
                let zc = center.dot(axis);
                for comp in split_connected_components(&inliers, &adj, n_verts, min_inliers) {
                    added_any = true;
                    for &vi in &comp {
                        assigned[vi as usize] = true;
                    }
                    let (area, rms, max_e, bmin, bmax) = compute_bbox_and_errors(&verts, &comp, |p| {
                        let z = p.dot(axis);
                        let r = (p - axis * z).length();
                        (r - major_r).hypot(z - zc) - minor_r
                    });
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::Torus,
                        params: SurfaceParams::Torus {
                            center: center.to_array(),
                            axis_dir: axis.to_array(),
                            major_radius_m: major_r,
                            minor_radius_m: minor_r,
                            is_internal,
                        },
                        inlier_count: comp.len(),
                        vertex_indices: comp,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
        }

        if !added_any {
            break;
        }
    }

    // 4. Determine dominant symmetry axis (from fitted cylinders/planes or Z fallback)
    let dominant_axis = if !known_axes.is_empty() {
        let mut best_ax = known_axes[0];
        let mut best_score = 0.0_f64;
        for &cand in &known_axes {
            let mut w = 0.0_f64;
            for f in &faces {
                let f_ax = match f.params {
                    SurfaceParams::Cylinder { axis_dir, .. } => Vec3::from_array(axis_dir),
                    SurfaceParams::Plane { normal, .. } => Vec3::from_array(normal),
                    SurfaceParams::Cone { axis_dir, .. } => Vec3::from_array(axis_dir),
                    SurfaceParams::Torus { axis_dir, .. } => Vec3::from_array(axis_dir),
                    _ => continue,
                };
                if f_ax.dot(cand).abs() > 0.98 {
                    w += f.area_m2;
                }
            }
            if w > best_score {
                best_score = w;
                best_ax = cand;
            }
        }
        canonical_axis(best_ax)
    } else {
        Vec3::Z
    };

    // 5. Fit exact SurfaceOfRevolution meridian profiles on remaining axisymmetric regions
    let rem_indices: Vec<u32> = (0..n_verts as u32)
        .filter(|&i| !assigned[i as usize])
        .collect();
    if rem_indices.len() >= min_inliers {
        let mut axis_choices = vec![dominant_axis];
        for cand in [Vec3::Z, Vec3::X] {
            if axis_choices.iter().all(|&a| a.cross(cand).length() > 0.10) {
                axis_choices.push(cand);
            }
        }
        for ax in axis_choices {
            let comps = split_connected_components(
                &(0..n_verts as u32)
                    .filter(|&i| !assigned[i as usize])
                    .collect::<Vec<_>>(),
                &adj,
                n_verts,
                min_inliers,
            );
            for comp in comps {
                // Separate inner/outer or single axisymmetric component
                let axi_verts: Vec<u32> = comp
                    .iter()
                    .copied()
                    .filter(|&vi| {
                        let vs = &verts[vi as usize];
                        let z = vs.pos.dot(ax);
                        let radial = vs.pos - ax * z;
                        let rl = radial.length();
                        if rl < 1.0e-5 {
                            return false;
                        }
                        let e_r = radial / rl;
                        let e_phi = ax.cross(e_r);
                        vs.normal.dot(e_phi).abs() <= 1.25 * sin_tol
                    })
                    .collect();
                if axi_verts.len() < min_inliers || axi_verts.len() * 10 < comp.len() * 8 {
                    continue;
                }

                // Bin along axis to verify single-valued smooth meridian r(z)
                let mut z_min = f32::INFINITY;
                let mut z_max = f32::NEG_INFINITY;
                for &vi in &axi_verts {
                    let z = verts[vi as usize].pos.dot(ax);
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                }
                let span = (z_max - z_min).max(1.0e-4);
                let n_bins = (axi_verts.len() / 18).clamp(8, 40);
                let mut bins: Vec<Vec<(f32, f32)>> = vec![Vec::new(); n_bins];
                let mut n_r_sum = 0.0_f32;
                for &vi in &axi_verts {
                    let vs = &verts[vi as usize];
                    let z = vs.pos.dot(ax);
                    let radial = vs.pos - ax * z;
                    let r = radial.length();
                    n_r_sum += vs.normal.dot(radial / r.max(1.0e-6));
                    let bi = (((z - z_min) / span) * (n_bins as f32))
                        .floor()
                        .clamp(0.0, (n_bins - 1) as f32) as usize;
                    bins[bi].push((z, r));
                }

                let mut profile: Vec<[f32; 2]> = Vec::with_capacity(n_bins);
                let mut consistent_bins = 0_usize;
                let mut nonempty_bins = 0_usize;
                for bin in &bins {
                    if bin.is_empty() {
                        continue;
                    }
                    nonempty_bins += 1;
                    let mut sz = 0.0_f64;
                    let mut sr = 0.0_f64;
                    for &(z, r) in bin {
                        sz += f64::from(z);
                        sr += f64::from(r);
                    }
                    let inv = 1.0 / (bin.len() as f64);
                    let mz = (sz * inv) as f32;
                    let mr = (sr * inv) as f32;
                    let mut var_r = 0.0_f64;
                    for &(_, r) in bin {
                        let dr = f64::from(r - mr);
                        var_r += dr * dr;
                    }
                    let std_r = (var_r * inv).sqrt() as f32;
                    if std_r <= 4.0 * dist_tol {
                        consistent_bins += 1;
                    }
                    profile.push([mz, mr]);
                }

                if nonempty_bins >= 4 && consistent_bins * 10 >= nonempty_bins * 8 {
                    let is_internal = n_r_sum < 0.0;
                    for &vi in &axi_verts {
                        assigned[vi as usize] = true;
                    }
                    let sample_r = |z_q: f32| -> f32 {
                        if profile.len() == 1 {
                            return profile[0][1];
                        }
                        if z_q <= profile[0][0] {
                            return profile[0][1];
                        }
                        for w in profile.windows(2) {
                            if z_q <= w[1][0] {
                                let t = (z_q - w[0][0]) / (w[1][0] - w[0][0]).max(1.0e-9);
                                return w[0][1] + t * (w[1][1] - w[0][1]);
                            }
                        }
                        profile[profile.len() - 1][1]
                    };
                    let (area, rms, max_e, bmin, bmax) =
                        compute_bbox_and_errors(&verts, &axi_verts, |p| {
                            let z = p.dot(ax);
                            let r = (p - ax * z).length();
                            r - sample_r(z)
                        });
                    faces.push(AnalyticalBrepFace {
                        face_id: faces.len(),
                        kind: AnalyticalFaceKind::SurfaceOfRevolution,
                        params: SurfaceParams::SurfaceOfRevolution {
                            axis_origin: [0.0, 0.0, 0.0],
                            axis_dir: ax.to_array(),
                            profile_zr_m: profile,
                            is_internal,
                        },
                        inlier_count: axi_verts.len(),
                        vertex_indices: axi_verts,
                        area_m2: area,
                        rms_error_m: rms,
                        max_error_m: max_e,
                        bbox_min: bmin,
                        bbox_max: bmax,
                    });
                }
            }
        }
    }

    // 6. Count purely analytical vertices before freeform B-spline patch fitting
    let analytical_vertex_count = assigned.iter().filter(|&&b| b).count();

    // 7. Fit smooth NURBS/B-spline height-field control grids ONLY to remaining freeform patches
    let rem_freeform: Vec<u32> = (0..n_verts as u32)
        .filter(|&i| !assigned[i as usize])
        .collect();
    if rem_freeform.len() >= min_inliers {
        let gdim = cfg.bspline_grid_dim.clamp(4, 16);
        for comp in split_connected_components(&rem_freeform, &adj, n_verts, min_inliers) {
            // Skip narrow axisymmetric sharp-edge bevel rings between fitted analytical faces
            // so pure bodies of revolution / turned nozzles emit zero spurious B-spline patches.
            let mut axi_seam_cnt = 0_usize;
            let mut z_lo_s = f32::INFINITY;
            let mut z_hi_s = f32::NEG_INFINITY;
            for &vi in &comp {
                let vs = &verts[vi as usize];
                let z = vs.pos.dot(dominant_axis);
                z_lo_s = z_lo_s.min(z);
                z_hi_s = z_hi_s.max(z);
                let rad = vs.pos - dominant_axis * z;
                let rl = rad.length();
                if rl > 1.0e-5 {
                    let e_phi = dominant_axis.cross(rad / rl);
                    if vs.normal.dot(e_phi).abs() <= 1.75 * sin_tol {
                        axi_seam_cnt += 1;
                    }
                }
            }
            if axi_seam_cnt * 10 >= comp.len() * 8 && (z_hi_s - z_lo_s) <= 6.0 * dist_tol {
                for &vi in &comp {
                    assigned[vi as usize] = true;
                }
                continue;
            }

            for &vi in &comp {
                assigned[vi as usize] = true;
            }
            let mut mean_p = Vec3::ZERO;
            let mut mean_n = Vec3::ZERO;
            for &vi in &comp {
                mean_p += verts[vi as usize].pos;
                mean_n += verts[vi as usize].normal;
            }
            mean_p /= comp.len() as f32;
            let n_patch = if mean_n.length_squared() > 1.0e-10 {
                mean_n.normalize()
            } else {
                Vec3::Z
            };
            let (u_ax, v_ax, _) = ortho_basis(n_patch);
            let mut u_lo = f32::INFINITY;
            let mut u_hi = f32::NEG_INFINITY;
            let mut v_lo = f32::INFINITY;
            let mut v_hi = f32::NEG_INFINITY;
            let uvh: Vec<(f32, f32, f32)> = comp
                .iter()
                .map(|&vi| {
                    let d = verts[vi as usize].pos - mean_p;
                    let u = d.dot(u_ax);
                    let v = d.dot(v_ax);
                    let h = d.dot(n_patch);
                    u_lo = u_lo.min(u);
                    u_hi = u_hi.max(u);
                    v_lo = v_lo.min(v);
                    v_hi = v_hi.max(v);
                    (u, v, h)
                })
                .collect();
            let u_span = (u_hi - u_lo).max(1.0e-4);
            let v_span = (v_hi - v_lo).max(1.0e-4);
            let mut ctrl_pts = Vec::with_capacity(gdim * gdim);
            let sigma2 = ((u_span / (gdim as f32)).max(v_span / (gdim as f32))).powi(2).max(1.0e-8);
            for iu in 0..gdim {
                let uq = u_lo + u_span * (iu as f32) / ((gdim - 1) as f32);
                for iv in 0..gdim {
                    let vq = v_lo + v_span * (iv as f32) / ((gdim - 1) as f32);
                    let mut w_sum = 0.0_f64;
                    let mut h_sum = 0.0_f64;
                    for &(u, v, h) in &uvh {
                        let d2 = f64::from((u - uq) * (u - uq) + (v - vq) * (v - vq));
                        let w = (-d2 / f64::from(sigma2)).exp() + 1.0e-6;
                        w_sum += w;
                        h_sum += w * f64::from(h);
                    }
                    let h_fit = (h_sum / w_sum.max(1.0e-12)) as f32;
                    let pt = mean_p + u_ax * uq + v_ax * vq + n_patch * h_fit;
                    ctrl_pts.push(pt.to_array());
                }
            }
            let (area, rms, max_e, bmin, bmax) =
                compute_bbox_and_errors(&verts, &comp, |p| (p - mean_p).dot(n_patch));
            faces.push(AnalyticalBrepFace {
                face_id: faces.len(),
                kind: AnalyticalFaceKind::BsplinePatch,
                params: SurfaceParams::BsplinePatch {
                    grid_u: gdim,
                    grid_v: gdim,
                    control_points_m: ctrl_pts,
                },
                inlier_count: comp.len(),
                vertex_indices: comp,
                area_m2: area,
                rms_error_m: rms,
                max_error_m: max_e,
                bbox_min: bmin,
                bbox_max: bmax,
            });
        }
    }

    let mut plane_count = 0;
    let mut cylinder_count = 0;
    let mut cone_count = 0;
    let mut sphere_count = 0;
    let mut torus_count = 0;
    let mut revolution_count = 0;
    let mut bspline_patch_count = 0;
    let mut rms_weighted = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    let mut max_fit_error_mm = 0.0_f64;

    for f in &faces {
        match f.kind {
            AnalyticalFaceKind::Plane => plane_count += 1,
            AnalyticalFaceKind::Cylinder => cylinder_count += 1,
            AnalyticalFaceKind::Cone => cone_count += 1,
            AnalyticalFaceKind::Sphere => sphere_count += 1,
            AnalyticalFaceKind::Torus => torus_count += 1,
            AnalyticalFaceKind::SurfaceOfRevolution => revolution_count += 1,
            AnalyticalFaceKind::BsplinePatch => bspline_patch_count += 1,
        }
        let w = f.inlier_count as f64;
        rms_weighted += f.rms_error_m * 1.0e3 * w;
        weight_sum += w;
        max_fit_error_mm = max_fit_error_mm.max(f.max_error_m * 1.0e3);
    }

    let analytical_coverage_fraction = (analytical_vertex_count as f64) / (n_verts.max(1) as f64);
    let mean_rms_error_mm = if weight_sum > 0.0 {
        rms_weighted / weight_sum
    } else {
        0.0
    };

    BrepReconstructionReport {
        faces,
        plane_count,
        cylinder_count,
        cone_count,
        sphere_count,
        torus_count,
        revolution_count,
        bspline_patch_count,
        total_vertices: n_verts,
        analytical_vertex_count,
        analytical_coverage_fraction,
        mean_rms_error_mm,
        max_fit_error_mm,
        dominant_axis: dominant_axis.to_array(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::adaptive_octree::{AdaptiveOctreeConfig, AdaptiveSdfTree};
    use crate::csg::{Subtract, Union};
    use crate::primitives::{
        ConeFrustum, Cylinder, ProfileInterpolation, RevolvedProfile, Sphere, Torus,
        TransformedSdf,
    };

    #[test]
    fn flanged_hollow_casing_reconstructs_exact_planes_and_cylinders() {
        let casing: Arc<dyn SdfNode> = Arc::new(Cylinder {
            radius: 0.032,
            half_height: 0.035,
        });
        let flange: Arc<dyn SdfNode> = Arc::new(TransformedSdf::new(
            Arc::new(Cylinder {
                radius: 0.044,
                half_height: 0.006,
            }),
            glam::Mat4::from_translation(Vec3::new(0.0, 0.0, 0.029)),
        ));
        let body: Arc<dyn SdfNode> = Arc::new(Union { a: casing, b: flange });
        let bore: Arc<dyn SdfNode> = Arc::new(Cylinder {
            radius: 0.024,
            half_height: 0.050,
        });
        let solid: Arc<dyn SdfNode> = Arc::new(Subtract { a: body, b: bore });

        let tree = AdaptiveSdfTree::from_sdf(
            Arc::clone(&solid),
            AdaptiveOctreeConfig {
                min_cell_size_m: 1.0e-3,
                max_cell_size_m: 2.0e-3,
                ..Default::default()
            },
            None,
        );
        let mesh = tree.extract_mesh();
        assert!(mesh.is_watertight);

        let report =
            reconstruct_analytical_brep(&mesh, solid.as_ref(), &BrepReconstructorConfig::default());
        assert!(report.plane_count >= 3, "planes={}", report.plane_count);
        assert!(report.cylinder_count >= 3, "cyls={}", report.cylinder_count);
        assert!(
            report.analytical_coverage_fraction >= 0.85,
            "cov={}",
            report.analytical_coverage_fraction
        );
        assert!(
            report.mean_rms_error_mm < 0.25,
            "rms={}",
            report.mean_rms_error_mm
        );
    }

    #[test]
    fn sphere_torus_and_cone_primitives_are_recognized_analytically() {
        // Sphere
        let sph: Arc<dyn SdfNode> = Arc::new(Sphere { radius: 0.025 });
        let t_sph = AdaptiveSdfTree::from_sdf(
            Arc::clone(&sph),
            AdaptiveOctreeConfig {
                min_cell_size_m: 1.2e-3,
                max_cell_size_m: 2.4e-3,
                ..Default::default()
            },
            None,
        );
        let r_sph = reconstruct_analytical_brep(
            &t_sph.extract_mesh(),
            sph.as_ref(),
            &BrepReconstructorConfig::default(),
        );
        assert_eq!(r_sph.sphere_count, 1);
        assert!(r_sph.analytical_coverage_fraction > 0.98);

        // Torus
        let tor: Arc<dyn SdfNode> = Arc::new(Torus {
            major_radius: 0.028,
            minor_radius: 0.008,
        });
        let t_tor = AdaptiveSdfTree::from_sdf(
            Arc::clone(&tor),
            AdaptiveOctreeConfig {
                min_cell_size_m: 1.0e-3,
                max_cell_size_m: 2.0e-3,
                ..Default::default()
            },
            None,
        );
        let r_tor = reconstruct_analytical_brep(
            &t_tor.extract_mesh(),
            tor.as_ref(),
            &BrepReconstructorConfig::default(),
        );
        assert!(r_tor.torus_count >= 1, "torus_count={}", r_tor.torus_count);

        // Cone frustum + planar end caps
        let cone: Arc<dyn SdfNode> = Arc::new(ConeFrustum {
            r_bottom: 0.030,
            r_top: 0.014,
            half_height: 0.025,
        });
        let t_cone = AdaptiveSdfTree::from_sdf(
            Arc::clone(&cone),
            AdaptiveOctreeConfig {
                min_cell_size_m: 1.0e-3,
                max_cell_size_m: 2.0e-3,
                ..Default::default()
            },
            None,
        );
        let r_cone = reconstruct_analytical_brep(
            &t_cone.extract_mesh(),
            cone.as_ref(),
            &BrepReconstructorConfig::default(),
        );
        assert!(r_cone.cone_count >= 1, "cone_count={}", r_cone.cone_count);
        assert!(r_cone.plane_count >= 2, "plane_count={}", r_cone.plane_count);
    }

    #[test]
    fn revolved_nozzle_contour_detects_surface_of_revolution() {
        let zs = vec![0.0_f32, 0.020, 0.040, 0.060, 0.080];
        let rs = vec![0.028_f32, 0.015, 0.012, 0.021, 0.026];
        let nozzle: Arc<dyn SdfNode> = Arc::new(RevolvedProfile::new(
            &zs,
            &rs,
            None,
            ProfileInterpolation::CubicSpline,
            false,
        ));
        let t_noz = AdaptiveSdfTree::from_sdf(
            Arc::clone(&nozzle),
            AdaptiveOctreeConfig {
                min_cell_size_m: 1.0e-3,
                max_cell_size_m: 2.0e-3,
                ..Default::default()
            },
            None,
        );
        let r_noz = reconstruct_analytical_brep(
            &t_noz.extract_mesh(),
            nozzle.as_ref(),
            &BrepReconstructorConfig::default(),
        );
        assert!(
            r_noz.revolution_count >= 1,
            "revolution_count={} planes={} cyls={} cov={}",
            r_noz.revolution_count,
            r_noz.plane_count,
            r_noz.cylinder_count,
            r_noz.analytical_coverage_fraction
        );
        assert_eq!(r_noz.bspline_patch_count, 0);
    }
}
