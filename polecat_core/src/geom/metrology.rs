use glam::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use super::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use super::eikonal::reinitialize_eikonal;
use super::sparse_grid::{BRICK_DIM, BRICK_VOXELS, SparseFieldData, linear_idx};

#[derive(Clone, Copy, Debug)]
pub struct ORingGlandInput {
    pub z_center_m: f32,
    #[allow(dead_code)]
    pub nominal_depth_mm: f32,
    pub nominal_width_mm: f32,
    pub tolerance_mm: f32,
}

#[derive(Clone, Debug)]
pub struct MetrologyReportData {
    pub icp_iterations: usize,
    pub icp_converged: bool,
    pub point_count: usize,
    pub rotation_matrix: [[f64; 3]; 3],
    pub translation_m: [f64; 3],
    pub rms_deviation_mm: f64,
    pub mean_signed_deviation_mm: f64,
    pub max_positive_deviation_mm: f64,
    pub max_negative_deviation_mm: f64,
    pub max_abs_deviation_mm: f64,
    pub print_distortion_mm: f64,
    pub min_as_built_wall_mm: f64,
    pub mean_as_built_wall_mm: f64,
    pub max_as_built_wall_mm: f64,
    pub oring_glands_compliant: bool,
    pub oring_max_deviation_mm: f64,
    pub aligned_points_m: Vec<[f32; 3]>,
    pub point_deviations_mm: Vec<f32>,
    pub point_wall_thickness_mm: Vec<f32>,
    pub mesh: ExtractedMeshData,
    pub vertex_deviation_mm: Vec<f32>,
    pub tolerance_mm: f32,
    pub color_scale_mm: f32,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy)]
struct TriEntry {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    centroid: Vec3,
}

#[derive(Clone)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    left: u32,
    right: u32,
    tri_start: u32,
    tri_count: u32,
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    tris: Vec<TriEntry>,
}

impl TriBvh {
    fn from_mesh(mesh: &ExtractedMeshData) -> Self {
        let mut tris = Vec::with_capacity(mesh.triangles.len());
        for &[i0, i1, i2] in &mesh.triangles {
            let a = Vec3::from_array(mesh.vertices[i0 as usize]);
            let b = Vec3::from_array(mesh.vertices[i1 as usize]);
            let c = Vec3::from_array(mesh.vertices[i2 as usize]);
            let raw_n = (b - a).cross(c - a);
            let normal = if raw_n.length_squared() > 1.0e-18 {
                raw_n.normalize()
            } else {
                Vec3::Z
            };
            tris.push(TriEntry {
                a,
                b,
                c,
                normal,
                bmin: a.min(b).min(c),
                bmax: a.max(b).max(c),
                centroid: (a + b + c) * (1.0 / 3.0),
            });
        }
        let mut bvh = Self {
            nodes: Vec::with_capacity(tris.len().max(1)),
            tris,
        };
        if !bvh.tris.is_empty() {
            let len = bvh.tris.len();
            bvh.build_node(0, len);
        }
        bvh
    }

    fn build_node(&mut self, start: usize, end: usize) -> u32 {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for t in &self.tris[start..end] {
            bmin = bmin.min(t.bmin);
            bmax = bmax.max(t.bmax);
            cmin = cmin.min(t.centroid);
            cmax = cmax.max(t.centroid);
        }
        let count = end - start;
        let node_idx = self.nodes.len() as u32;
        if count <= 8 {
            self.nodes.push(BvhNode {
                bmin,
                bmax,
                left: u32::MAX,
                right: u32::MAX,
                tri_start: start as u32,
                tri_count: count as u32,
            });
            return node_idx;
        }

        let extent = cmax - cmin;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        self.tris[start..end].sort_unstable_by(|u, v| {
            u.centroid[axis]
                .partial_cmp(&v.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mid = start + count / 2;
        self.nodes.push(BvhNode {
            bmin,
            bmax,
            left: 0,
            right: 0,
            tri_start: 0,
            tri_count: 0,
        });
        let left = self.build_node(start, mid);
        let right = self.build_node(mid, end);
        self.nodes[node_idx as usize].left = left;
        self.nodes[node_idx as usize].right = right;
        node_idx
    }

    fn nearest_point_and_normal(&self, p: Vec3) -> (Vec3, Vec3, f32) {
        if self.nodes.is_empty() {
            return (p, Vec3::Z, 0.0);
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_pt = p;
        let mut best_n = Vec3::Z;
        let mut stack = [0_u32; 64];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if aabb_dist_sq(p, n.bmin, n.bmax) >= best_d2 {
                continue;
            }
            if n.tri_count > 0 {
                let end = (n.tri_start + n.tri_count) as usize;
                for t in &self.tris[n.tri_start as usize..end] {
                    if aabb_dist_sq(p, t.bmin, t.bmax) >= best_d2 {
                        continue;
                    }
                    let (q, d2) = closest_point_on_triangle(p, t.a, t.b, t.c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        best_n = t.normal;
                    }
                }
            } else {
                let d_left = aabb_dist_sq(
                    p,
                    self.nodes[n.left as usize].bmin,
                    self.nodes[n.left as usize].bmax,
                );
                let d_right = aabb_dist_sq(
                    p,
                    self.nodes[n.right as usize].bmin,
                    self.nodes[n.right as usize].bmax,
                );
                if d_left < d_right {
                    if d_right < best_d2 && sp < 64 {
                        stack[sp] = n.right;
                        sp += 1;
                    }
                    if d_left < best_d2 && sp < 64 {
                        stack[sp] = n.left;
                        sp += 1;
                    }
                } else {
                    if d_left < best_d2 && sp < 64 {
                        stack[sp] = n.left;
                        sp += 1;
                    }
                    if d_right < best_d2 && sp < 64 {
                        stack[sp] = n.right;
                        sp += 1;
                    }
                }
            }
        }
        (best_pt, best_n, best_d2.sqrt())
    }
}

#[inline]
fn aabb_dist_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let clamped = p.clamp(bmin, bmax);
    (p - clamped).length_squared()
}

#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, (p - a).length_squared());
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, (p - b).length_squared());
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return (q, (p - q).length_squared());
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, (p - c).length_squared());
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return (q, (p - q).length_squared());
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return (q, (p - q).length_squared());
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = a + ab * v + ac * w;
    (q, (p - q).length_squared())
}

fn dedup_points(pts: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    let mut seen: FxHashSet<[i32; 3]> = FxHashSet::default();
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let key = [
            (p[0] * 1.0e5).round() as i32,
            (p[1] * 1.0e5).round() as i32,
            (p[2] * 1.0e5).round() as i32,
        ];
        if seen.insert(key) {
            out.push(p);
        }
    }
    out
}

/// Load 3D scan point cloud or triangle vertices from `.xyz`, `.txt`, `.csv`, `.ply`, or `.stl`.
pub fn load_scan_points_from_file(path: &Path, scale: f32) -> Result<Vec<[f32; 3]>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read scan file '{}': {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let s = if scale > 0.0 { scale } else { 1.0 };

    if ext == "stl" {
        return parse_stl_points(&bytes, s);
    }
    if ext == "ply" {
        return parse_ply_points(&bytes, s);
    }
    parse_xyz_points(&bytes, s)
}

fn parse_xyz_points(bytes: &[u8], scale: f32) -> Result<Vec<[f32; 3]>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "Point cloud text file contains invalid UTF-8".to_string())?;
    let mut pts = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let tokens: Vec<&str> = trimmed
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.len() < 3 {
            continue;
        }
        let Ok(x) = tokens[0].parse::<f32>() else {
            continue;
        };
        let Ok(y) = tokens[1].parse::<f32>() else {
            continue;
        };
        let Ok(z) = tokens[2].parse::<f32>() else {
            continue;
        };
        if x.is_finite() && y.is_finite() && z.is_finite() {
            pts.push([x * scale, y * scale, z * scale]);
        }
    }
    if pts.is_empty() {
        return Err("No valid XYZ coordinates parsed from point cloud file".to_string());
    }
    Ok(pts)
}

fn parse_stl_points(bytes: &[u8], scale: f32) -> Result<Vec<[f32; 3]>, String> {
    // Try ASCII STL if it starts with "solid" and contains "facet normal"
    if let Ok(text) = std::str::from_utf8(bytes)
        && text.trim_start().starts_with("solid")
        && text.contains("facet")
        && text.contains("vertex")
    {
        let mut pts = Vec::new();
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("vertex") {
                let coords: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|tok| tok.parse::<f32>().ok())
                    .collect();
                if coords.len() >= 3 {
                    pts.push([coords[0] * scale, coords[1] * scale, coords[2] * scale]);
                }
            }
        }
        if !pts.is_empty() {
            return Ok(dedup_points(pts));
        }
    }

    if bytes.len() < 84 {
        return Err("Binary STL shorter than 84-byte header".to_string());
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    if bytes.len() < 84 + tri_count * 50 {
        return Err("Binary STL truncated before declared triangle count".to_string());
    }
    let mut pts = Vec::with_capacity(tri_count * 3);
    for t in 0..tri_count {
        let base = 84 + t * 50 + 12; // skip facet normal
        for v in 0..3 {
            let vo = base + v * 12;
            let x = f32::from_le_bytes([bytes[vo], bytes[vo + 1], bytes[vo + 2], bytes[vo + 3]]);
            let y =
                f32::from_le_bytes([bytes[vo + 4], bytes[vo + 5], bytes[vo + 6], bytes[vo + 7]]);
            let z = f32::from_le_bytes([
                bytes[vo + 8],
                bytes[vo + 9],
                bytes[vo + 10],
                bytes[vo + 11],
            ]);
            if x.is_finite() && y.is_finite() && z.is_finite() {
                pts.push([x * scale, y * scale, z * scale]);
            }
        }
    }
    Ok(dedup_points(pts))
}

fn parse_ply_points(bytes: &[u8], scale: f32) -> Result<Vec<[f32; 3]>, String> {
    let header_end = bytes
        .windows(b"end_header\n".len())
        .position(|w| w == b"end_header\n")
        .map(|p| (p, p + b"end_header\n".len()))
        .or_else(|| {
            bytes
                .windows(b"end_header\r\n".len())
                .position(|w| w == b"end_header\r\n")
                .map(|p| (p, p + b"end_header\r\n".len()))
        })
        .ok_or_else(|| "PLY missing end_header marker".to_string())?;

    let header = std::str::from_utf8(&bytes[..header_end.0])
        .map_err(|_| "PLY header contains invalid UTF-8".to_string())?;
    let mut is_ascii = false;
    let mut is_binary_le = false;
    let mut vertex_count: usize = 0;
    let mut in_vertex_elem = false;
    let mut prop_sizes: Vec<usize> = Vec::new();
    let mut x_off: Option<(usize, usize)> = None;
    let mut y_off: Option<(usize, usize)> = None;
    let mut z_off: Option<(usize, usize)> = None;
    let mut cur_off: usize = 0;

    for raw_line in header.lines() {
        let line = raw_line.trim();
        if line.starts_with("format ascii") {
            is_ascii = true;
        } else if line.starts_with("format binary_little_endian") {
            is_binary_le = true;
        } else if let Some(rest) = line.strip_prefix("element ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 2 && parts[0] == "vertex" {
                in_vertex_elem = true;
                vertex_count = parts[1].parse::<usize>().unwrap_or(0);
                cur_off = 0;
            } else {
                in_vertex_elem = false;
            }
        } else if in_vertex_elem && let Some(rest) = line.strip_prefix("property ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 2 && parts[0] != "list" {
                let sz = match parts[0] {
                    "char" | "int8" | "uchar" | "uint8" => 1,
                    "short" | "int16" | "ushort" | "uint16" => 2,
                    "int" | "int32" | "uint" | "uint32" | "float" | "float32" => 4,
                    "double" | "float64" => 8,
                    _ => 4,
                };
                match parts[1] {
                    "x" => x_off = Some((cur_off, sz)),
                    "y" => y_off = Some((cur_off, sz)),
                    "z" => z_off = Some((cur_off, sz)),
                    _ => {}
                }
                prop_sizes.push(sz);
                cur_off += sz;
            }
        }
    }

    if vertex_count == 0 {
        return Err("PLY declares zero vertices".to_string());
    }

    let body = &bytes[header_end.1..];
    if is_ascii {
        let text = std::str::from_utf8(body)
            .map_err(|_| "ASCII PLY vertex body contains invalid UTF-8".to_string())?;
        let mut pts = Vec::with_capacity(vertex_count);
        for line in text.lines().take(vertex_count) {
            let vals: Vec<f32> = line
                .split_whitespace()
                .take(3)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if vals.len() == 3 {
                pts.push([vals[0] * scale, vals[1] * scale, vals[2] * scale]);
            }
        }
        return Ok(pts);
    }

    if is_binary_le {
        let stride = cur_off.max(12);
        let (ox, sx) = x_off.unwrap_or((0, 4));
        let (oy, sy) = y_off.unwrap_or((4, 4));
        let (oz, sz) = z_off.unwrap_or((8, 4));
        if body.len() < vertex_count * stride {
            return Err("Binary PLY body truncated".to_string());
        }
        let read_val = |slice: &[u8], off: usize, size: usize| -> f32 {
            if size == 8 {
                f64::from_le_bytes([
                    slice[off],
                    slice[off + 1],
                    slice[off + 2],
                    slice[off + 3],
                    slice[off + 4],
                    slice[off + 5],
                    slice[off + 6],
                    slice[off + 7],
                ]) as f32
            } else {
                f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
            }
        };
        let mut pts = Vec::with_capacity(vertex_count);
        for i in 0..vertex_count {
            let row = &body[i * stride..(i + 1) * stride];
            let x = read_val(row, ox, sx);
            let y = read_val(row, oy, sy);
            let z = read_val(row, oz, sz);
            if x.is_finite() && y.is_finite() && z.is_finite() {
                pts.push([x * scale, y * scale, z * scale]);
            }
        }
        return Ok(pts);
    }

    Err("Unsupported PLY format (expected ascii or binary_little_endian)".to_string())
}

/// Horn's 1987 closed-form unit quaternion ICP rigid-body transform solver (safely zero-allocation).
fn horn_rigid_transform(pairs: &[(Vec3, Vec3)]) -> (Mat3, Vec3) {
    if pairs.is_empty() {
        return (Mat3::IDENTITY, Vec3::ZERO);
    }
    let inv_n = 1.0_f64 / (pairs.len() as f64);
    let mut mean_p = [0.0_f64; 3];
    let mut mean_q = [0.0_f64; 3];
    for (p, q) in pairs {
        mean_p[0] += p.x as f64;
        mean_p[1] += p.y as f64;
        mean_p[2] += p.z as f64;
        mean_q[0] += q.x as f64;
        mean_q[1] += q.y as f64;
        mean_q[2] += q.z as f64;
    }
    for k in 0..3 {
        mean_p[k] *= inv_n;
        mean_q[k] *= inv_n;
    }

    // Cross-covariance S = sum (p_i - mean_p) (q_i - mean_q)^T
    let mut s = [[0.0_f64; 3]; 3];
    for (p, q) in pairs {
        let dp = [
            p.x as f64 - mean_p[0],
            p.y as f64 - mean_p[1],
            p.z as f64 - mean_p[2],
        ];
        let dq = [
            q.x as f64 - mean_q[0],
            q.y as f64 - mean_q[1],
            q.z as f64 - mean_q[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] += dp[r] * dq[c];
            }
        }
    }

    let trace = s[0][0] + s[1][1] + s[2][2];
    let n00 = trace;
    let n01 = s[1][2] - s[2][1];
    let n02 = s[2][0] - s[0][2];
    let n03 = s[0][1] - s[1][0];
    let mut mat = [
        [n00, n01, n02, n03],
        [n01, s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [n02, s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [n03, s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
    ];

    // Cyclic Jacobi eigensolver on symmetric 4x4 matrix
    let mut vecs = [
        [1.0_f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _sweep in 0..24 {
        for p_idx in 0..3 {
            for q_idx in (p_idx + 1)..4 {
                let apq = mat[p_idx][q_idx];
                if apq.abs() < 1.0e-14 {
                    continue;
                }
                let app = mat[p_idx][p_idx];
                let aqq = mat[q_idx][q_idx];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;

                mat[p_idx][p_idx] = app - t * apq;
                mat[q_idx][q_idx] = aqq + t * apq;
                mat[p_idx][q_idx] = 0.0;
                mat[q_idx][p_idx] = 0.0;

                for k in 0..4 {
                    if k == p_idx || k == q_idx {
                        continue;
                    }
                    let akp = mat[k][p_idx];
                    let akq = mat[k][q_idx];
                    mat[k][p_idx] = c * akp - sn * akq;
                    mat[p_idx][k] = mat[k][p_idx];
                    mat[k][q_idx] = sn * akp + c * akq;
                    mat[q_idx][k] = mat[k][q_idx];
                }
                for row in &mut vecs {
                    let vp = row[p_idx];
                    let vq = row[q_idx];
                    row[p_idx] = c * vp - sn * vq;
                    row[q_idx] = sn * vp + c * vq;
                }
            }
        }
    }

    let mut best_col = 0usize;
    let mut best_eig = mat[0][0];
    for (col, row) in mat.iter().enumerate().skip(1) {
        if row[col] > best_eig {
            best_eig = row[col];
            best_col = col;
        }
    }
    let qw = vecs[0][best_col] as f32;
    let qx = vecs[1][best_col] as f32;
    let qy = vecs[2][best_col] as f32;
    let qz = vecs[3][best_col] as f32;
    let quat = Quat::from_xyzw(qx, qy, qz, qw).normalize();
    let rot = Mat3::from_quat(quat);
    let mp = Vec3::new(mean_p[0] as f32, mean_p[1] as f32, mean_p[2] as f32);
    let mq = Vec3::new(mean_q[0] as f32, mean_q[1] as f32, mean_q[2] as f32);
    let trans = mq - rot * mp;
    (rot, trans)
}

#[inline]
fn signed_distance_and_normal(
    field: &SparseFieldData,
    bvh: &TriBvh,
    p: Vec3,
) -> (f32, Vec3, Vec3) {
    let raw_phi = field.sample(p);
    if raw_phi.abs() <= 0.85 * field.narrow_band_m {
        let g = field.gradient(p);
        let n = if g.length_squared() > 1.0e-12 {
            g.normalize()
        } else {
            let (_, tri_n, _) = bvh.nearest_point_and_normal(p);
            tri_n
        };
        let q = p - n * raw_phi;
        return (raw_phi, q, n);
    }
    let (q, bvh_n, dist) = bvh.nearest_point_and_normal(p);
    let sign = if raw_phi < 0.0 {
        -1.0_f32
    } else if raw_phi > 0.0 {
        1.0_f32
    } else if (p - q).dot(bvh_n) < 0.0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let g_q = field.gradient(q);
    let n = if g_q.length_squared() > 1.0e-12 {
        g_q.normalize()
    } else {
        bvh_n
    };
    (sign * dist, q, n)
}

fn measure_nominal_wall_thickness_mm(
    field: &SparseFieldData,
    q_surface: Vec3,
    outward_n: Vec3,
) -> f32 {
    let step = (0.5 * field.voxel_size_m).max(1.0e-4);
    let max_dist = 0.065_f32;
    let dir = -outward_n;
    let mut prev_d = step * 1.5;
    let mut prev_phi = field.sample(q_surface + dir * prev_d);

    // Ensure ray entered the solid wall (phi <= 0); if already outside, try opposite direction once
    if prev_phi > 0.0 {
        let test_phi = field.sample(q_surface - dir * prev_d);
        if test_phi <= 0.0 {
            return measure_nominal_wall_thickness_mm(field, q_surface, -outward_n);
        }
        return (field.voxel_size_mm * 2.0).max(0.4);
    }

    let mut d = prev_d + step;
    while d <= max_dist {
        let phi = field.sample(q_surface + dir * d);
        if phi >= 0.0 {
            let denom = (phi - prev_phi).abs().max(1.0e-8);
            let frac = (-prev_phi / denom).clamp(0.0, 1.0);
            let exact_m = prev_d + frac * (d - prev_d);
            return (exact_m * 1000.0).max(0.2);
        }
        prev_d = d;
        prev_phi = phi;
        d += step;
    }
    (field.voxel_size_mm * 4.0).max(1.5)
}

struct PointGrid {
    inv_cell: f32,
    cells: FxHashMap<[i32; 3], Vec<usize>>,
}

impl PointGrid {
    fn build(points: &[[f32; 3]], cell_size_m: f32) -> Self {
        let inv_cell = 1.0 / cell_size_m.max(1.0e-4);
        let mut cells: FxHashMap<[i32; 3], Vec<usize>> = FxHashMap::default();
        for (i, &p) in points.iter().enumerate() {
            let key = [
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            ];
            cells.entry(key).or_default().push(i);
        }
        Self { inv_cell, cells }
    }

    #[inline]
    fn cell_key(&self, p: Vec3) -> [i32; 3] {
        [
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        ]
    }
}

/// Align a 3D hardware scan onto `nominal_field` using parallel Horn-quaternion ICP,
/// mapping surface deviation, as-built wall thickness, print distortion & O-ring compliance.
#[allow(clippy::too_many_arguments)]
pub fn align_scan_to_sdf_impl(
    nominal_field: &SparseFieldData,
    scan_points: &[[f32; 3]],
    oring_glands: &[ORingGlandInput],
    max_iters: usize,
    trim_fraction: f32,
    initial_centroid_align: bool,
    tolerance_mm: f32,
    color_scale_mm: f32,
) -> Result<MetrologyReportData, String> {
    if scan_points.len() < 6 {
        return Err("At least 6 scan points are required for 3D ICP alignment".to_string());
    }
    let t0 = Instant::now();
    let nominal_mesh = extract_dual_contouring_mesh(nominal_field);
    if nominal_mesh.vertices.is_empty() || nominal_mesh.triangles.is_empty() {
        return Err("Nominal SparseField extracted empty surface mesh".to_string());
    }
    let bvh = TriBvh::from_mesh(&nominal_mesh);

    let scan_vecs: Vec<Vec3> = scan_points.iter().map(|&p| Vec3::from_array(p)).collect();
    let mut rot = Mat3::IDENTITY;
    let mut trans = Vec3::ZERO;

    if initial_centroid_align {
        let scan_sum = scan_vecs.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
        let scan_c = scan_sum / (scan_vecs.len() as f32);
        let nom_sum = nominal_mesh
            .vertices
            .iter()
            .map(|&v| Vec3::from_array(v))
            .fold(Vec3::ZERO, |a, b| a + b);
        let nom_c = nom_sum / (nominal_mesh.vertices.len() as f32);
        trans = nom_c - scan_c;
    }

    let n_pts = scan_vecs.len();
    let trim_frac = trim_fraction.clamp(0.50, 1.0);
    let keep_count = ((n_pts as f32) * trim_frac).ceil().max(6.0) as usize;
    let keep_count = keep_count.min(n_pts);

    let mut converged = false;
    let mut iters_done = 0usize;
    let mut prev_rms = f32::INFINITY;

    for iter in 0..max_iters.max(1) {
        iters_done = iter + 1;
        let mut correspondences: Vec<(usize, Vec3, Vec3, f32)> = scan_vecs
            .par_iter()
            .enumerate()
            .map(|(idx, &sp)| {
                let p = rot * sp + trans;
                let (phi, q, _) = signed_distance_and_normal(nominal_field, &bvh, p);
                (idx, p, q, phi * phi)
            })
            .collect();

        correspondences.sort_unstable_by(|a, b| {
            a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal)
        });
        let trimmed: Vec<(Vec3, Vec3)> = correspondences[..keep_count]
            .iter()
            .map(|&(_, p, q, _)| (p, q))
            .collect();

        let mse: f32 = correspondences[..keep_count]
            .iter()
            .map(|c| c.3)
            .sum::<f32>()
            / (keep_count as f32);
        let rms = mse.sqrt();

        let (d_rot, d_trans) = horn_rigid_transform(&trimmed);
        rot = d_rot * rot;
        trans = d_rot * trans + d_trans;

        let rot_trace = (d_rot.x_axis.x + d_rot.y_axis.y + d_rot.z_axis.z - 1.0) * 0.5;
        let angle_step = rot_trace.clamp(-1.0, 1.0).acos();
        let trans_step = d_trans.length();

        if (trans_step < 1.0e-5 && angle_step < 1.0e-4) || ((prev_rms - rms).abs() < 1.0e-6 && iter >= 4) {
            converged = true;
            break;
        }
        prev_rms = rms;
    }

    // Re-orthonormalize rotation matrix cleanly
    let q_clean = Quat::from_mat3(&rot).normalize();
    rot = Mat3::from_quat(q_clean);

    // Parallel final evaluation of aligned scan points, deviations, and as-built wall thicknesses
    let eval_rows: Vec<([f32; 3], f32, f32)> = scan_vecs
        .par_iter()
        .map(|&sp| {
            let p = rot * sp + trans;
            let (phi, q, n) = signed_distance_and_normal(nominal_field, &bvh, p);
            let dev_mm = phi * 1000.0;
            let t_nom_mm = measure_nominal_wall_thickness_mm(nominal_field, q, n);
            let t_as_built_mm = (t_nom_mm + dev_mm).max(0.05);
            (p.to_array(), dev_mm, t_as_built_mm)
        })
        .collect();

    let mut aligned_points_m = Vec::with_capacity(n_pts);
    let mut point_deviations_mm = Vec::with_capacity(n_pts);
    let mut point_wall_thickness_mm = Vec::with_capacity(n_pts);

    let mut sum_sq_mm = 0.0_f64;
    let mut sum_dev_mm = 0.0_f64;
    let mut max_pos_mm = 0.0_f64;
    let mut max_neg_mm = 0.0_f64;
    let mut max_abs_mm = 0.0_f64;
    let mut min_wall_mm = f64::INFINITY;
    let mut sum_wall_mm = 0.0_f64;
    let mut max_wall_mm = 0.0_f64;

    for (pt, dev, wall) in eval_rows {
        aligned_points_m.push(pt);
        point_deviations_mm.push(dev);
        point_wall_thickness_mm.push(wall);
        let d64 = dev as f64;
        let w64 = wall as f64;
        sum_sq_mm += d64 * d64;
        sum_dev_mm += d64;
        if d64 > max_pos_mm {
            max_pos_mm = d64;
        }
        if d64 < max_neg_mm {
            max_neg_mm = d64;
        }
        max_abs_mm = max_abs_mm.max(d64.abs());
        min_wall_mm = min_wall_mm.min(w64);
        max_wall_mm = max_wall_mm.max(w64);
        sum_wall_mm += w64;
    }

    let rms_deviation_mm = (sum_sq_mm / (n_pts as f64)).sqrt();
    let mean_signed_deviation_mm = sum_dev_mm / (n_pts as f64);
    let mean_as_built_wall_mm = sum_wall_mm / (n_pts as f64);
    if !min_wall_mm.is_finite() {
        min_wall_mm = 0.0;
    }

    let mut sorted_devs = point_deviations_mm.clone();
    sorted_devs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p05_idx = ((sorted_devs.len() as f32) * 0.05) as usize;
    let p95_idx = (((sorted_devs.len() as f32) * 0.95) as usize).min(sorted_devs.len() - 1);
    let print_distortion_mm = (sorted_devs[p95_idx] - sorted_devs[p05_idx]).max(0.0) as f64;

    // Evaluate O-ring gland dimensional compliance using trimmed 90th percentile + band mean
    // so sub-voxel mesh jitter on clean nominal scans does not trigger false O-ring rejections.
    let mut oring_ok = true;
    let mut oring_max_dev = 0.0_f64;
    for gland in oring_glands {
        let half_w_m = 0.65 * gland.nominal_width_mm.max(1.0) * 1.0e-3;
        let mut band_abs: Vec<f64> = aligned_points_m
            .iter()
            .zip(point_deviations_mm.iter())
            .filter(|&(pt, _)| (pt[2] - gland.z_center_m).abs() <= half_w_m)
            .map(|(_, &dev)| (dev as f64).abs())
            .collect();
        if band_abs.is_empty() {
            continue;
        }
        band_abs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_abs = band_abs.iter().sum::<f64>() / (band_abs.len() as f64);
        let p90_idx = (((band_abs.len() as f64) * 0.90) as usize).min(band_abs.len() - 1);
        let p90_abs = band_abs[p90_idx];
        oring_max_dev = oring_max_dev.max(p90_abs).max(mean_abs);
        let tol = gland.tolerance_mm.max(0.01) as f64;
        if mean_abs > tol || p90_abs > 2.0 * tol {
            oring_ok = false;
        }
    }

    // Project scan deviations onto nominal mesh vertices in parallel using spatial PointGrid
    let influence_r_m = (nominal_field.voxel_size_m * 10.0).max(0.012);
    let r2_limit = influence_r_m * influence_r_m;
    let point_grid = PointGrid::build(&aligned_points_m, influence_r_m);
    let vertex_deviation_mm: Vec<f32> = nominal_mesh
        .vertices
        .par_iter()
        .map(|&v| {
            let vp = Vec3::from_array(v);
            let ck = point_grid.cell_key(vp);
            let mut w_sum = 0.0_f32;
            let mut dw_sum = 0.0_f32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = point_grid.cells.get(&[ck[0] + dx, ck[1] + dy, ck[2] + dz]) {
                            for &si in bucket {
                                let d2 = (vp - Vec3::from_array(aligned_points_m[si])).length_squared();
                                if d2 <= r2_limit {
                                    let w = 1.0 / (d2 + 1.0e-8);
                                    w_sum += w;
                                    dw_sum += w * point_deviations_mm[si];
                                }
                            }
                        }
                    }
                }
            }
            if w_sum > 0.0 { dw_sum / w_sum } else { 0.0 }
        })
        .collect();

    let rot_cols = rot.to_cols_array_2d();
    let rot_f64 = [
        [rot_cols[0][0] as f64, rot_cols[1][0] as f64, rot_cols[2][0] as f64],
        [rot_cols[0][1] as f64, rot_cols[1][1] as f64, rot_cols[2][1] as f64],
        [rot_cols[0][2] as f64, rot_cols[1][2] as f64, rot_cols[2][2] as f64],
    ];
    let t_arr = trans.to_array();

    Ok(MetrologyReportData {
        icp_iterations: iters_done,
        icp_converged: converged,
        point_count: n_pts,
        rotation_matrix: rot_f64,
        translation_m: [t_arr[0] as f64, t_arr[1] as f64, t_arr[2] as f64],
        rms_deviation_mm,
        mean_signed_deviation_mm,
        max_positive_deviation_mm: max_pos_mm,
        max_negative_deviation_mm: max_neg_mm,
        max_abs_deviation_mm: max_abs_mm,
        print_distortion_mm,
        min_as_built_wall_mm: min_wall_mm,
        mean_as_built_wall_mm,
        max_as_built_wall_mm: max_wall_mm,
        oring_glands_compliant: oring_ok,
        oring_max_deviation_mm: oring_max_dev,
        aligned_points_m,
        point_deviations_mm,
        point_wall_thickness_mm,
        mesh: nominal_mesh,
        vertex_deviation_mm,
        tolerance_mm: tolerance_mm.max(0.005),
        color_scale_mm: color_scale_mm.max(0.05),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Perturb `nominal_field` using measured aligned scan points + signed surface deviations,
/// then run parallel Fast-Sweeping Eikonal re-initialization to produce a watertight as-built `SparseFieldData`.
pub fn build_as_built_sparse_field(
    nominal_field: &SparseFieldData,
    aligned_points_m: &[[f32; 3]],
    signed_deviations_mm: &[f32],
    influence_radius_mm: f32,
    reinit_iters: usize,
) -> Result<SparseFieldData, String> {
    if aligned_points_m.is_empty() || aligned_points_m.len() != signed_deviations_mm.len() {
        return Err("aligned_points_m and signed_deviations_mm must be non-empty and match in length".to_string());
    }
    let h = nominal_field.voxel_size_m;
    let r_inf_m = (influence_radius_mm.max(1.0) * 1.0e-3).max(2.0 * h);
    let r2_max = r_inf_m * r_inf_m;
    let eps = (0.5 * h) * (0.5 * h);

    let pts_m: Vec<(Vec3, f32)> = aligned_points_m
        .iter()
        .zip(signed_deviations_mm.iter())
        .map(|(&p, &dev_mm)| (Vec3::from_array(p), dev_mm * 1.0e-3))
        .collect();
    let grid = PointGrid::build(aligned_points_m, r_inf_m);

    let updated_bricks: BTreeMap<[i32; 3], Box<[f32; BRICK_VOXELS]>> = nominal_field
        .bricks
        .par_iter()
        .map(|(&coord, brick)| {
            let mut next = Box::new([0.0_f32; BRICK_VOXELS]);
            let b_origin = Vec3::new(
                (coord[0] * (BRICK_DIM as i32)) as f32 * h,
                (coord[1] * (BRICK_DIM as i32)) as f32 * h,
                (coord[2] * (BRICK_DIM as i32)) as f32 * h,
            );
            let b_center = b_origin + Vec3::splat(0.5 * (BRICK_DIM as f32) * h);
            let center_key = grid.cell_key(b_center);
            let search_span = ((r_inf_m + (BRICK_DIM as f32) * h) * grid.inv_cell).ceil() as i32;
            let mut local_indices: Vec<usize> = Vec::new();
            for dx in -search_span..=search_span {
                for dy in -search_span..=search_span {
                    for dz in -search_span..=search_span {
                        if let Some(bucket) = grid.cells.get(&[
                            center_key[0] + dx,
                            center_key[1] + dy,
                            center_key[2] + dz,
                        ]) {
                            local_indices.extend_from_slice(bucket);
                        }
                    }
                }
            }

            for lx in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lz in 0..BRICK_DIM {
                        let idx = linear_idx(lx, ly, lz);
                        let phi_nom = brick[idx];
                        if local_indices.is_empty() {
                            next[idx] = phi_nom;
                            continue;
                        }
                        let pos = b_origin
                            + Vec3::new(lx as f32 + 0.5, ly as f32 + 0.5, lz as f32 + 0.5) * h;

                        let mut w_sum = 0.0_f32;
                        let mut d_sum = 0.0_f32;
                        let mut best_w = 0.0_f32;
                        for &si in &local_indices {
                            let (sp, dev_m) = pts_m[si];
                            let d2 = (pos - sp).length_squared();
                            if d2 < r2_max {
                                let t = 1.0 - (d2 / r2_max);
                                let w = (t * t) / (d2 + eps);
                                w_sum += w;
                                d_sum += w * dev_m;
                                best_w = best_w.max(t * t);
                            }
                        }
                        let shift_m = if w_sum > 0.0 {
                            (d_sum / w_sum) * best_w.clamp(0.25, 1.0)
                        } else {
                            0.0
                        };
                        next[idx] = phi_nom - shift_m;
                    }
                }
            }
            (coord, next)
        })
        .collect();

    let mut perturbed = SparseFieldData {
        voxel_size_mm: nominal_field.voxel_size_mm,
        voxel_size_m: nominal_field.voxel_size_m,
        narrow_band_m: nominal_field.narrow_band_m,
        bbox_min_m: nominal_field.bbox_min_m,
        bbox_max_m: nominal_field.bbox_max_m,
        bricks: updated_bricks.into_iter().collect(),
        interior_bricks: nominal_field.interior_bricks.clone(),
        interior_brick_count: nominal_field.interior_brick_count,
        total_domain_bricks: nominal_field.total_domain_bricks,
        build_elapsed_ms: nominal_field.build_elapsed_ms,
    };

    if reinit_iters > 0 {
        perturbed = reinitialize_eikonal(&perturbed, reinit_iters);
    }
    Ok(perturbed)
}

fn heatmap_rgba(val_mm: f32, scale_mm: f32) -> [f32; 4] {
    let s = scale_mm.max(0.05);
    let norm = (val_mm / s).clamp(-1.0, 1.0);
    if norm < -0.1 {
        let t = (-norm - 0.1) / 0.9;
        [0.58 - 0.43 * t, 0.64 - 0.25 * t, 0.72 + 0.26 * t, 1.0] // slate -> blue (thin/undercut)
    } else if norm > 0.1 {
        let t = (norm - 0.1) / 0.9;
        [0.58 + 0.36 * t, 0.64 - 0.37 * t, 0.72 - 0.58 * t, 1.0] // slate -> amber/red (excess/distortion)
    } else {
        [0.58, 0.64, 0.72, 1.0]
    }
}

impl MetrologyReportData {
    /// Export the scan-vs-CAD deviation mesh as a glTF 2.0 `.glb` with `COLOR_0` and `_AS_BUILT_DEV_MM`.
    pub fn to_glb_bytes(&self) -> Vec<u8> {
        let v_count = self.mesh.vertices.len();
        let i_count = self.mesh.triangles.len() * 3;
        let pos_bytes_len = v_count * 12;
        let norm_bytes_len = v_count * 12;
        let color_bytes_len = v_count * 16;
        let dev_bytes_len = v_count * 4;
        let idx_bytes_len = i_count * 4;

        let raw_bin_len =
            pos_bytes_len + norm_bytes_len + color_bytes_len + dev_bytes_len + idx_bytes_len;
        let bin_pad = (4 - (raw_bin_len % 4)) % 4;
        let padded_bin_len = raw_bin_len + bin_pad;

        let (mut min_pos, mut max_pos, mut min_d, mut max_d) = if v_count == 0 {
            ([0.0_f32; 3], [0.0_f32; 3], 0.0_f32, 0.0_f32)
        } else {
            (
                [f32::INFINITY; 3],
                [f32::NEG_INFINITY; 3],
                f32::INFINITY,
                f32::NEG_INFINITY,
            )
        };
        for (vi, v) in self.mesh.vertices.iter().enumerate() {
            for ax in 0..3 {
                min_pos[ax] = min_pos[ax].min(v[ax]);
                max_pos[ax] = max_pos[ax].max(v[ax]);
            }
            let d = self.vertex_deviation_mm.get(vi).copied().unwrap_or(0.0);
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }

        let off_norm = pos_bytes_len;
        let off_color = off_norm + norm_bytes_len;
        let off_dev = off_color + color_bytes_len;
        let off_idx = off_dev + dev_bytes_len;

        let json_str = format!(
            concat!(
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"Polecat Works Metrology\"}},",
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
                "\"nodes\":[{{\"mesh\":0,\"name\":\"polecat_as_built_metrology\"}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":",
                "{{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2,\"_AS_BUILT_DEV_MM\":3}},",
                "\"indices\":4,\"mode\":4}}]}}],",
                "\"buffers\":[{{\"byteLength\":{}}}],",
                "\"bufferViews\":[",
                "{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
                "],",
                "\"accessors\":[",
                "{{\"bufferView\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}},",
                "{{\"bufferView\":1,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},",
                "{{\"bufferView\":2,\"componentType\":5126,\"count\":{},\"type\":\"VEC4\"}},",
                "{{\"bufferView\":3,\"componentType\":5126,\"count\":{},\"type\":\"SCALAR\",\"min\":[{}],\"max\":[{}]}},",
                "{{\"bufferView\":4,\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
                "]}}"
            ),
            padded_bin_len,
            pos_bytes_len,
            off_norm,
            norm_bytes_len,
            off_color,
            color_bytes_len,
            off_dev,
            dev_bytes_len,
            off_idx,
            idx_bytes_len,
            v_count,
            min_pos[0],
            min_pos[1],
            min_pos[2],
            max_pos[0],
            max_pos[1],
            max_pos[2],
            v_count,
            v_count,
            v_count,
            min_d,
            max_d,
            i_count,
        );

        let mut json_bytes = json_str.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let json_len = json_bytes.len();
        let total_len = 12 + 8 + json_len + 8 + padded_bin_len;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        out.extend_from_slice(&(json_len as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        out.extend_from_slice(&json_bytes);

        out.extend_from_slice(&(padded_bin_len as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes());

        for v in &self.mesh.vertices {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for n in &self.mesh.normals {
            for c in n {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0..v_count {
            let d = self.vertex_deviation_mm.get(i).copied().unwrap_or(0.0);
            for c in heatmap_rgba(d, self.color_scale_mm) {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0..v_count {
            let d = self.vertex_deviation_mm.get(i).copied().unwrap_or(0.0);
            out.extend_from_slice(&d.to_le_bytes());
        }
        for tri in &self.mesh.triangles {
            for &idx in tri {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out.extend(std::iter::repeat_n(0x00, bin_pad));
        out
    }

    pub fn export_glb(&self, path: &Path) -> std::io::Result<usize> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = self.to_glb_bytes();
        let n = bytes.len();
        std::fs::write(path, bytes)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::primitives::{Cylinder, SdfNode};
    use glam::EulerRot;

    fn hollow_cylinder_field(r_in: f32, r_out: f32, height: f32) -> SparseFieldData {
        let outer = Cylinder {
            radius: r_out,
            half_height: 0.5 * height,
        };
        let inner = Cylinder {
            radius: r_in,
            half_height: 0.5 * (height + 0.02),
        };
        let half_ext = Vec3::new(r_out + 0.008, r_out + 0.008, 0.5 * height + 0.008);
        SparseFieldData::from_sdf_fn(
            |p| outer.distance(p).max(-inner.distance(p)),
            -half_ext,
            half_ext,
            0.85,
            1.0,
        )
    }

    #[test]
    fn icp_recovers_rigid_transform_on_hollow_casing() {
        let field = hollow_cylinder_field(0.018, 0.022, 0.060);
        let nom_mesh = extract_dual_contouring_mesh(&field);
        let rot = Mat3::from_euler(EulerRot::XYZ, 0.10, -0.07, 0.15);
        let trans = Vec3::new(0.009, -0.006, 0.014);
        let inv_rot = rot.transpose();

        let scan: Vec<[f32; 3]> = nom_mesh
            .vertices
            .iter()
            .step_by(3)
            .map(|&v| (inv_rot * (Vec3::from_array(v) - trans)).to_array())
            .collect();

        let rep = align_scan_to_sdf_impl(&field, &scan, &[], 40, 0.95, true, 0.05, 0.5)
            .expect("ICP should converge");
        assert!(rep.rms_deviation_mm < 0.20, "RMS={}", rep.rms_deviation_mm);
        let radial_walls: Vec<f32> = rep
            .aligned_points_m
            .iter()
            .zip(rep.point_wall_thickness_mm.iter())
            .filter(|&(pt, _)| pt[2].abs() < 0.025)
            .map(|(_, &w)| w)
            .collect();
        let radial_mean = radial_walls.iter().copied().sum::<f32>() / (radial_walls.len() as f32);
        assert!(radial_mean > 3.2 && radial_mean < 4.8, "radial_mean={radial_mean}");
        assert!(rep.to_glb_bytes().starts_with(b"glTF"));
    }

    #[test]
    fn detects_wall_thinning_oring_violation_and_perturbs_sdf() {
        let field = hollow_cylinder_field(0.018, 0.023, 0.060); // 5.0 mm nominal wall
        let nom_mesh = extract_dual_contouring_mesh(&field);
        // Simulate -0.8 mm thinned outer wall (radial pull inward on outer points)
        let mut scan = Vec::new();
        for &v in nom_mesh.vertices.iter().step_by(2) {
            let p = Vec3::from_array(v);
            let r = (p.x * p.x + p.y * p.y).sqrt();
            if r > 0.0205 && p.z.abs() < 0.027 {
                let scale = (r - 0.0008) / r;
                scan.push([p.x * scale, p.y * scale, p.z]);
            } else {
                scan.push(v);
            }
        }
        let glands = [ORingGlandInput {
            z_center_m: 0.010,
            nominal_depth_mm: 1.5,
            nominal_width_mm: 3.0,
            tolerance_mm: 0.05,
        }];
        let rep = align_scan_to_sdf_impl(&field, &scan, &glands, 35, 0.90, false, 0.05, 1.0)
            .expect("metrology report");
        assert!(!rep.oring_glands_compliant);
        assert!(rep.min_as_built_wall_mm < 4.5, "min_wall={}", rep.min_as_built_wall_mm);

        let perturbed = build_as_built_sparse_field(
            &field,
            &rep.aligned_points_m,
            &rep.point_deviations_mm,
            8.0,
            3,
        )
        .expect("perturbed SDF");
        let vol_nom = field.estimate_volume_m3();
        let vol_as_built = perturbed.estimate_volume_m3();
        assert!(vol_as_built < vol_nom, "vol_as_built={vol_as_built} vol_nom={vol_nom}");
    }
}
