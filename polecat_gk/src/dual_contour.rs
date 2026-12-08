use glam::{Vec3, Vec3A};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::path::Path;
use std::time::Instant;

use super::adaptive_octree::{AdaptiveSdfTree, corner_world_pos};
use super::primitives::SdfNode;
use super::sparse_grid::{BRICK_DIM, SparseFieldData, linear_idx};

#[derive(Clone, Copy, Debug)]
struct ActiveEdge {
    axis: u8,
    origin: [i32; 3],
    flip: bool,
    p_cross: Vec3,
    n_cross: Vec3,
}

#[derive(Clone, Copy, Debug, Default)]
struct CellQefAccum {
    // Symmetric upper-triangular entries of A = sum(n_i n_i^T):
    // [a00, a01, a02, a11, a12, a22]
    ata: [f64; 6],
    // b_rel = sum(n_i * (n_i . (p_i - c_center)))
    atq: [f64; 3],
    // sum(p_i - c_center)
    q_sum: [f64; 3],
    count: u32,
}

impl CellQefAccum {
    #[inline]
    fn add(&mut self, p_rel: Vec3, n: Vec3) {
        let nx = f64::from(n.x);
        let ny = f64::from(n.y);
        let nz = f64::from(n.z);
        let qx = f64::from(p_rel.x);
        let qy = f64::from(p_rel.y);
        let qz = f64::from(p_rel.z);

        let proj = nx * qx + ny * qy + nz * qz;
        self.ata[0] += nx * nx;
        self.ata[1] += nx * ny;
        self.ata[2] += nx * nz;
        self.ata[3] += ny * ny;
        self.ata[4] += ny * nz;
        self.ata[5] += nz * nz;

        self.atq[0] += nx * proj;
        self.atq[1] += ny * proj;
        self.atq[2] += nz * proj;

        self.q_sum[0] += qx;
        self.q_sum[1] += qy;
        self.q_sum[2] += qz;
        self.count += 1;
    }
}

/// Extracted sharp-featured surface mesh from Dual Contouring with topological diagnostics.
#[derive(Clone, Debug)]
pub struct ExtractedMeshData {
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub quads: Vec<[u32; 4]>,
    pub boundary_edge_count: usize,
    pub non_manifold_edge_count: usize,
    pub euler_characteristic: i64,
    pub is_watertight: bool,
    pub volume_m3: f64,
    pub surface_area_m2: f64,
    pub extract_elapsed_ms: f64,
}

impl ExtractedMeshData {
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    pub fn quad_count(&self) -> usize {
        self.quads.len()
    }

    /// Encode mesh as IEEE-754 little-endian binary `.stl` (`84 + 50 * tri_count` bytes).
    pub fn to_stl_bytes(&self) -> Vec<u8> {
        let tri_count = self.triangles.len();
        let mut out = Vec::with_capacity(84 + tri_count * 50);

        let mut header = [0_u8; 80];
        let tag = b"Polecat Works Dual Contouring Binary STL (meters)";
        let n_copy = tag.len().min(80);
        header[..n_copy].copy_from_slice(&tag[..n_copy]);
        out.extend_from_slice(&header);
        out.extend_from_slice(&(tri_count as u32).to_le_bytes());

        for tri in &self.triangles {
            let v0 = Vec3::from_array(self.vertices[tri[0] as usize]);
            let v1 = Vec3::from_array(self.vertices[tri[1] as usize]);
            let v2 = Vec3::from_array(self.vertices[tri[2] as usize]);
            let normal = (v1 - v0).cross(v2 - v0).normalize_or_zero();

            for c in normal.to_array() {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for v in [v0, v1, v2] {
                for c in v.to_array() {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            out.extend_from_slice(&0_u16.to_le_bytes());
        }

        out
    }

    /// Encode mesh as self-contained glTF 2.0 binary (`.glb`) with POSITION, NORMAL, and INDICES.
    pub fn to_glb_bytes(&self) -> Vec<u8> {
        let v_count = self.vertices.len();
        let i_count = self.triangles.len() * 3;

        let pos_bytes_len = v_count * 12;
        let norm_bytes_len = v_count * 12;
        let idx_bytes_len = i_count * 4;
        let raw_bin_len = pos_bytes_len + norm_bytes_len + idx_bytes_len;
        let bin_pad = (4 - (raw_bin_len % 4)) % 4;
        let padded_bin_len = raw_bin_len + bin_pad;

        let mut min_pos = [f32::INFINITY; 3];
        let mut max_pos = [f32::NEG_INFINITY; 3];
        if v_count == 0 {
            min_pos = [0.0, 0.0, 0.0];
            max_pos = [0.0, 0.0, 0.0];
        } else {
            for v in &self.vertices {
                for axis in 0..3 {
                    if v[axis] < min_pos[axis] {
                        min_pos[axis] = v[axis];
                    }
                    if v[axis] > max_pos[axis] {
                        max_pos[axis] = v[axis];
                    }
                }
            }
        }

        let json_str = format!(
            concat!(
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"Polecat Works Dual Contouring\"}},",
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
                "\"nodes\":[{{\"mesh\":0,\"name\":\"polecat_sdf_mesh\"}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1}},\"indices\":2,\"mode\":4}}]}}],",
                "\"buffers\":[{{\"byteLength\":{}}}],",
                "\"bufferViews\":[",
                "{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},",
                "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
                "],",
                "\"accessors\":[",
                "{{\"bufferView\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}},",
                "{{\"bufferView\":1,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},",
                "{{\"bufferView\":2,\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
                "]}}"
            ),
            raw_bin_len,
            pos_bytes_len,
            pos_bytes_len,
            norm_bytes_len,
            pos_bytes_len + norm_bytes_len,
            idx_bytes_len,
            v_count,
            min_pos[0],
            min_pos[1],
            min_pos[2],
            max_pos[0],
            max_pos[1],
            max_pos[2],
            v_count,
            i_count,
        );

        let mut json_bytes = json_str.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let json_len = json_bytes.len();
        let total_len = 12 + 8 + json_len + 8 + padded_bin_len;

        let mut out = Vec::with_capacity(total_len);
        // GLB Header (12 bytes)
        out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // "glTF"
        out.extend_from_slice(&2_u32.to_le_bytes()); // version 2
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        // JSON Chunk
        out.extend_from_slice(&(json_len as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
        out.extend_from_slice(&json_bytes);

        // BIN Chunk
        out.extend_from_slice(&(padded_bin_len as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"
        for v in &self.vertices {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for n in &self.normals {
            for c in n {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for tri in &self.triangles {
            for &idx in tri {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out.extend(std::iter::repeat_n(0x00, bin_pad));

        out
    }

    pub fn export_stl(&self, path: &Path) -> std::io::Result<usize> {
        let bytes = self.to_stl_bytes();
        let n = bytes.len();
        std::fs::write(path, bytes)?;
        Ok(n)
    }

    pub fn export_glb(&self, path: &Path) -> std::io::Result<usize> {
        let bytes = self.to_glb_bytes();
        let n = bytes.len();
        std::fs::write(path, bytes)?;
        Ok(n)
    }

    /// Map normalized overhang severity `[0..1]` to RGBA heat-map color:
    /// slate (`#64748B`) -> amber (`#F59E0B`) -> crimson (`#EF4444`).
    #[inline]
    fn severity_rgba(s: f32) -> [f32; 4] {
        let t = s.clamp(0.0, 1.0);
        let safe = [0.392_f32, 0.455, 0.545, 1.0];
        let warn = [0.961_f32, 0.620, 0.043, 1.0];
        let crit = [0.937_f32, 0.267, 0.267, 1.0];
        if t <= 0.4 {
            let u = t / 0.4;
            [
                safe[0] + u * (warn[0] - safe[0]),
                safe[1] + u * (warn[1] - safe[1]),
                safe[2] + u * (warn[2] - safe[2]),
                1.0,
            ]
        } else {
            let u = (t - 0.4) / 0.6;
            [
                warn[0] + u * (crit[0] - warn[0]),
                warn[1] + u * (crit[1] - warn[1]),
                warn[2] + u * (crit[2] - warn[2]),
                1.0,
            ]
        }
    }

    /// Encode glTF 2.0 `.glb` carrying `POSITION`, `NORMAL`, `COLOR_0`, and `_OVERHANG_SEVERITY`.
    pub fn to_overhang_glb_bytes(&self, severities: &[f32]) -> Vec<u8> {
        let v_count = self.vertices.len();
        let i_count = self.triangles.len() * 3;

        let pos_bytes_len = v_count * 12;
        let norm_bytes_len = v_count * 12;
        let color_bytes_len = v_count * 16;
        let sev_bytes_len = v_count * 4;
        let idx_bytes_len = i_count * 4;

        let raw_bin_len =
            pos_bytes_len + norm_bytes_len + color_bytes_len + sev_bytes_len + idx_bytes_len;
        let bin_pad = (4 - (raw_bin_len % 4)) % 4;
        let padded_bin_len = raw_bin_len + bin_pad;

        let mut min_pos = [f32::INFINITY; 3];
        let mut max_pos = [f32::NEG_INFINITY; 3];
        if v_count == 0 {
            min_pos = [0.0, 0.0, 0.0];
            max_pos = [0.0, 0.0, 0.0];
        } else {
            for v in &self.vertices {
                for axis in 0..3 {
                    min_pos[axis] = min_pos[axis].min(v[axis]);
                    max_pos[axis] = max_pos[axis].max(v[axis]);
                }
            }
        }

        let mut min_sev = f32::INFINITY;
        let mut max_sev = f32::NEG_INFINITY;
        if v_count == 0 {
            min_sev = 0.0;
            max_sev = 0.0;
        } else {
            for i in 0..v_count {
                let s = severities.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                min_sev = min_sev.min(s);
                max_sev = max_sev.max(s);
            }
        }

        let off_norm = pos_bytes_len;
        let off_color = off_norm + norm_bytes_len;
        let off_sev = off_color + color_bytes_len;
        let off_idx = off_sev + sev_bytes_len;

        let json_str = format!(
            concat!(
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"Polecat Works SDF DFM\"}},",
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
                "\"nodes\":[{{\"mesh\":0,\"name\":\"polecat_sdf_overhang\"}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":",
                "{{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2,\"_OVERHANG_SEVERITY\":3}},",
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
            raw_bin_len,
            pos_bytes_len,
            off_norm,
            norm_bytes_len,
            off_color,
            color_bytes_len,
            off_sev,
            sev_bytes_len,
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
            min_sev,
            max_sev,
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
        for v in &self.vertices {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for n in &self.normals {
            for c in n {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0..v_count {
            let s = severities.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            for c in Self::severity_rgba(s) {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0..v_count {
            let s = severities.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            out.extend_from_slice(&s.to_le_bytes());
        }
        for tri in &self.triangles {
            for &idx in tri {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out.extend(std::iter::repeat_n(0x00, bin_pad));
        out
    }

    pub fn export_overhang_glb(&self, path: &Path, severities: &[f32]) -> std::io::Result<usize> {
        let bytes = self.to_overhang_glb_bytes(severities);
        let n = bytes.len();
        std::fs::write(path, bytes)?;
        Ok(n)
    }
}

/// Evaluate surface normal at an edge crossing while preventing finite-difference spillover
/// across sharp machined 90-degree corners or exit lips.
#[inline]
fn edge_crossing_normal(field: &SparseFieldData, p: Vec3) -> Vec3 {
    let h = field.voxel_size_m;
    let eps = 0.25 * h;
    let f0 = field.sample(p);

    let axis_deriv = |dir: Vec3| -> f32 {
        let dm = (f0 - field.sample(p - dir * eps)) / eps;
        let dp = (field.sample(p + dir * eps) - f0) / eps;
        if (dp - dm).abs() < 0.25 {
            0.5 * (dm + dp)
        } else if dm * dp < -1.0e-4 {
            0.0
        } else if dm.abs() <= dp.abs() {
            dm
        } else {
            dp
        }
    };

    let g = Vec3::new(
        axis_deriv(Vec3::X),
        axis_deriv(Vec3::Y),
        axis_deriv(Vec3::Z),
    );
    let len = g.length();
    if len > 1.0e-6 {
        g / len
    } else {
        let fb = field.gradient(p);
        if fb.length_squared() > 1.0e-12 {
            fb.normalize()
        } else {
            Vec3::Z
        }
    }
}

/// Solve 3x3 QEF in local cell coordinates via symmetric Jacobi eigendecomposition +
/// truncated pseudo-inverse, then clamp strictly inside `[cell_min + margin, cell_max - margin]`.
pub fn solve_qef_3x3(
    ata_upper: [f64; 6],
    atq: [f64; 3],
    q_sum: [f64; 3],
    count: u32,
    cell_center: Vec3,
    h: f32,
) -> Vec3 {
    if count == 0 {
        return cell_center;
    }

    let inv_n = 1.0 / f64::from(count);
    let mass_rel = [q_sum[0] * inv_n, q_sum[1] * inv_n, q_sum[2] * inv_n];

    // Symmetric matrix A
    let mut a = [
        [ata_upper[0], ata_upper[1], ata_upper[2]],
        [ata_upper[1], ata_upper[3], ata_upper[4]],
        [ata_upper[2], ata_upper[4], ata_upper[5]],
    ];

    // Shift QEF to mass_rel: rhs = atq - A * mass_rel
    let rhs = [
        atq[0] - (a[0][0] * mass_rel[0] + a[0][1] * mass_rel[1] + a[0][2] * mass_rel[2]),
        atq[1] - (a[1][0] * mass_rel[0] + a[1][1] * mass_rel[1] + a[1][2] * mass_rel[2]),
        atq[2] - (a[2][0] * mass_rel[0] + a[2][1] * mass_rel[1] + a[2][2] * mass_rel[2]),
    ];

    // 3x3 symmetric Jacobi eigendecomposition: A = V * diag(lambda) * V^T
    let mut v = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..20 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1.0e-12 {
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
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let eigvals = [a[0][0], a[1][1], a[2][2]];
    let lambda_max = eigvals[0].max(eigvals[1]).max(eigvals[2]).max(0.0);
    let cutoff = 0.02 * lambda_max;

    let mut dx = [0.0_f64; 3];
    if lambda_max > 1.0e-12 {
        for k in 0..3 {
            let lam = eigvals[k];
            if lam > cutoff {
                let proj = v[0][k] * rhs[0] + v[1][k] * rhs[1] + v[2][k] * rhs[2];
                let scale = proj / lam;
                dx[0] += scale * v[0][k];
                dx[1] += scale * v[1][k];
                dx[2] += scale * v[2][k];
            }
        }
    }

    let mut pos_rel = Vec3::new(
        (mass_rel[0] + dx[0]) as f32,
        (mass_rel[1] + dx[1]) as f32,
        (mass_rel[2] + dx[2]) as f32,
    );

    // Clamp relative coordinates strictly inside [-0.5*h + margin, +0.5*h - margin].
    let half = 0.5 * h;
    let margin = 1.0e-4 * h;
    let bound = (half - margin).max(0.0);
    let mass_v = Vec3::new(mass_rel[0] as f32, mass_rel[1] as f32, mass_rel[2] as f32);

    let max_comp = pos_rel.abs().max_element();
    if max_comp > bound && max_comp > 1.0e-12 {
        // Clip ray from mass_v toward pos_rel onto box [-bound, bound]^3 first so
        // planar/crease solutions stay accurately aligned before hard component clamp.
        let delta = pos_rel - mass_v;
        let mut t_hit = 1.0_f32;
        for axis in 0..3 {
            let d = delta[axis];
            let m = mass_v[axis];
            if d > 1.0e-12 {
                t_hit = t_hit.min((bound - m) / d);
            } else if d < -1.0e-12 {
                t_hit = t_hit.min((-bound - m) / d);
            }
        }
        pos_rel = mass_v + delta * t_hit.clamp(0.0, 1.0);
    }

    pos_rel = pos_rel.clamp(Vec3::splat(-bound), Vec3::splat(bound));
    cell_center + pos_rel
}

const CUBE_EDGE_CORNERS: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

const CUBE_FACES: [([usize; 4], [usize; 4]); 6] = [
    ([0, 2, 6, 4], [4, 10, 6, 8]),
    ([1, 3, 7, 5], [5, 11, 7, 9]),
    ([0, 1, 5, 4], [0, 9, 2, 8]),
    ([2, 3, 7, 6], [1, 11, 3, 10]),
    ([0, 1, 3, 2], [0, 5, 1, 4]),
    ([4, 5, 7, 6], [2, 7, 3, 6]),
];

type FaceKey = (u8, [i32; 3]);

#[inline]
fn cell_face_key(c: [i32; 3], f: usize) -> FaceKey {
    match f {
        0 => (0, c),
        1 => (0, [c[0] + 1, c[1], c[2]]),
        2 => (1, c),
        3 => (1, [c[0], c[1] + 1, c[2]]),
        4 => (2, c),
        _ => (2, [c[0], c[1], c[2] + 1]),
    }
}

#[inline]
fn face_neighbor_cell(c: [i32; 3], f: usize) -> [i32; 3] {
    match f {
        0 => [c[0] - 1, c[1], c[2]],
        1 => [c[0] + 1, c[1], c[2]],
        2 => [c[0], c[1] - 1, c[2]],
        3 => [c[0], c[1] + 1, c[2]],
        4 => [c[0], c[1], c[2] - 1],
        _ => [c[0], c[1], c[2] + 1],
    }
}

/// Compute Manifold Dual Contouring edge component IDs (`0..K`) for each of the 12 cell edges,
/// plus a 6-bit mask of faces with 4 sign-changing corners.
fn cell_edge_components(
    c: [i32; 3],
    phi: [f32; 8],
    face_flips: &rustc_hash::FxHashSet<FaceKey>,
) -> ([u8; 12], u8) {
    let mut parent = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let mut active = [false; 12];
    let mut saddle_mask = 0_u8;

    for (e, &(u, v)) in CUBE_EDGE_CORNERS.iter().enumerate() {
        active[e] = (phi[u] < 0.0) != (phi[v] < 0.0);
    }

    let find = |p: &mut [u8; 12], mut x: u8| -> u8 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    };
    let union = |p: &mut [u8; 12], a: usize, b: usize| {
        let ra = find(p, a as u8);
        let rb = find(p, b as u8);
        if ra != rb {
            let lo = ra.min(rb);
            let hi = ra.max(rb);
            p[hi as usize] = lo;
        }
    };

    for (f, &(corners, edges)) in CUBE_FACES.iter().enumerate() {
        let act = [
            active[edges[0]],
            active[edges[1]],
            active[edges[2]],
            active[edges[3]],
        ];
        let count = act.iter().filter(|&&b| b).count();
        if count == 2 {
            let mut pair = [0_usize; 2];
            let mut pi = 0_usize;
            for idx in 0..4 {
                if act[idx] {
                    pair[pi] = edges[idx];
                    pi += 1;
                }
            }
            union(&mut parent, pair[0], pair[1]);
        } else if count == 4 {
            saddle_mask |= 1_u8 << f;
            let p0 = phi[corners[0]];
            let p1 = phi[corners[1]];
            let p2 = phi[corners[2]];
            let p3 = phi[corners[3]];
            let det = p0 * p2 - p1 * p3;
            let mut pair_01 = det > 0.0 || (det == 0.0 && p0 >= 0.0);
            if !face_flips.is_empty() && face_flips.contains(&cell_face_key(c, f)) {
                pair_01 = !pair_01;
            }
            if pair_01 {
                union(&mut parent, edges[0], edges[1]);
                union(&mut parent, edges[2], edges[3]);
            } else {
                union(&mut parent, edges[3], edges[0]);
                union(&mut parent, edges[1], edges[2]);
            }
        }
    }

    let mut comp_map = [255_u8; 12];
    let mut next_id = 0_u8;
    let mut out = [0_u8; 12];
    for e in 0..12 {
        if !active[e] {
            continue;
        }
        let r = find(&mut parent, e as u8) as usize;
        if comp_map[r] == 255 {
            comp_map[r] = next_id;
            next_id += 1;
        }
        out[e] = comp_map[r];
    }
    (out, saddle_mask)
}

/// Return the 4 `(cell_coord, local_edge_id)` pairs surrounding an edge `(axis, origin)`
/// in CCW order for outward normal along `+axis` (reversed if `flip` is true).
#[inline]
fn quad_cells_for_edge(edge: &ActiveEdge) -> [([i32; 3], u8); 4] {
    let [gx, gy, gz] = edge.origin;
    let mut cells = match edge.axis {
        0 => [
            // +X outward: Y x Z = +X
            ([gx, gy - 1, gz - 1], 3),
            ([gx, gy, gz - 1], 2),
            ([gx, gy, gz], 0),
            ([gx, gy - 1, gz], 1),
        ],
        1 => [
            // +Y outward: Z x X = +Y
            ([gx - 1, gy, gz - 1], 7),
            ([gx - 1, gy, gz], 5),
            ([gx, gy, gz], 4),
            ([gx, gy, gz - 1], 6),
        ],
        _ => [
            // +Z outward: X x Y = +Z
            ([gx - 1, gy - 1, gz], 11),
            ([gx, gy - 1, gz], 10),
            ([gx, gy, gz], 8),
            ([gx - 1, gy, gz], 9),
        ],
    };
    if edge.flip {
        cells.swap(1, 3);
    }
    cells
}

/// Extract a watertight sharp-feature-preserving surface mesh from `SparseFieldData`
/// using parallel gradient-aware Dual Contouring.
pub fn extract_dual_contouring_mesh(field: &SparseFieldData) -> ExtractedMeshData {
    let t0 = Instant::now();
    let h = field.voxel_size_m;
    let dim = BRICK_DIM as i32;

    // Step 1: Collect all sign-changing voxel edges in parallel across active bricks.
    let edge_batches: Vec<Vec<ActiveEdge>> = field
        .bricks
        .par_iter()
        .map(|(&coord, brick)| {
            let mut local_edges = Vec::new();
            let base_x = coord[0] * dim;
            let base_y = coord[1] * dim;
            let base_z = coord[2] * dim;

            let mut maybe_push_edge = |axis: u8, u: [i32; 3], phi_u: f32, v: [i32; 3], phi_v: f32| {
                let u_in = phi_u < 0.0;
                let v_in = phi_v < 0.0;
                if u_in == v_in {
                    return;
                }
                let t = (phi_u.abs() / (phi_u.abs() + phi_v.abs()).max(1.0e-12))
                    .clamp(1.0e-5, 1.0 - 1.0e-5);
                let pu = Vec3::new(
                    (u[0] as f32 + 0.5) * h,
                    (u[1] as f32 + 0.5) * h,
                    (u[2] as f32 + 0.5) * h,
                );
                let pv = Vec3::new(
                    (v[0] as f32 + 0.5) * h,
                    (v[1] as f32 + 0.5) * h,
                    (v[2] as f32 + 0.5) * h,
                );
                let p_cross = pu.lerp(pv, t);
                let n_cross = edge_crossing_normal(field, p_cross);
                local_edges.push(ActiveEdge {
                    axis,
                    origin: u,
                    flip: !u_in, // u >= 0 (outside), v < 0 (inside) -> outward is -axis
                    p_cross,
                    n_cross,
                });
            };

            let nbr_x_neg_active = field.bricks.contains_key(&[coord[0] - 1, coord[1], coord[2]]);
            let nbr_y_neg_active = field.bricks.contains_key(&[coord[0], coord[1] - 1, coord[2]]);
            let nbr_z_neg_active = field.bricks.contains_key(&[coord[0], coord[1], coord[2] - 1]);

            for lx in 0..BRICK_DIM {
                let gx = base_x + (lx as i32);
                for ly in 0..BRICK_DIM {
                    let gy = base_y + (ly as i32);
                    for lz in 0..BRICK_DIM {
                        let gz = base_z + (lz as i32);
                        let phi_u = brick[linear_idx(lx, ly, lz)];

                        // +X
                        let phi_px = if lx + 1 < BRICK_DIM {
                            brick[linear_idx(lx + 1, ly, lz)]
                        } else {
                            field.voxel_value(gx + 1, gy, gz)
                        };
                        maybe_push_edge(0, [gx, gy, gz], phi_u, [gx + 1, gy, gz], phi_px);

                        // +Y
                        let phi_py = if ly + 1 < BRICK_DIM {
                            brick[linear_idx(lx, ly + 1, lz)]
                        } else {
                            field.voxel_value(gx, gy + 1, gz)
                        };
                        maybe_push_edge(1, [gx, gy, gz], phi_u, [gx, gy + 1, gz], phi_py);

                        // +Z
                        let phi_pz = if lz + 1 < BRICK_DIM {
                            brick[linear_idx(lx, ly, lz + 1)]
                        } else {
                            field.voxel_value(gx, gy, gz + 1)
                        };
                        maybe_push_edge(2, [gx, gy, gz], phi_u, [gx, gy, gz + 1], phi_pz);

                        // Negative brick boundary faces if adjacent brick is inactive
                        if lx == 0 && !nbr_x_neg_active {
                            let phi_nx = field.voxel_value(gx - 1, gy, gz);
                            maybe_push_edge(0, [gx - 1, gy, gz], phi_nx, [gx, gy, gz], phi_u);
                        }
                        if ly == 0 && !nbr_y_neg_active {
                            let phi_ny = field.voxel_value(gx, gy - 1, gz);
                            maybe_push_edge(1, [gx, gy - 1, gz], phi_ny, [gx, gy, gz], phi_u);
                        }
                        if lz == 0 && !nbr_z_neg_active {
                            let phi_nz = field.voxel_value(gx, gy, gz - 1);
                            maybe_push_edge(2, [gx, gy, gz - 1], phi_nz, [gx, gy, gz], phi_u);
                        }
                    }
                }
            }

            local_edges
        })
        .collect();

    let total_edges: usize = edge_batches.iter().map(|b| b.len()).sum();
    let mut active_edges = Vec::with_capacity(total_edges);
    for mut batch in edge_batches {
        active_edges.append(&mut batch);
    }

    // Step 2: Compute topological edge components for each active cell in parallel and accumulate QEFs.
    let mut cell_coords_set: rustc_hash::FxHashSet<[i32; 3]> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(total_edges, Default::default());
    for edge in &active_edges {
        for (c, _) in quad_cells_for_edge(edge) {
            cell_coords_set.insert(c);
        }
    }
    type CellCompSample = ([i32; 3], [u8; 12], u8, [f32; 8]);
    let unique_cells: Vec<[i32; 3]> = cell_coords_set.into_iter().collect();
    let empty_flips = FxHashSet::default();
    let comp_pairs: Vec<CellCompSample> = unique_cells
        .into_par_iter()
        .map(|c| {
            let phi = [
                field.voxel_value(c[0], c[1], c[2]),
                field.voxel_value(c[0] + 1, c[1], c[2]),
                field.voxel_value(c[0], c[1] + 1, c[2]),
                field.voxel_value(c[0] + 1, c[1] + 1, c[2]),
                field.voxel_value(c[0], c[1], c[2] + 1),
                field.voxel_value(c[0] + 1, c[1], c[2] + 1),
                field.voxel_value(c[0], c[1] + 1, c[2] + 1),
                field.voxel_value(c[0] + 1, c[1] + 1, c[2] + 1),
            ];
            let (comps, mask) = cell_edge_components(c, phi, &empty_flips);
            (c, comps, mask, phi)
        })
        .collect();
    let mut cell_components: FxHashMap<[i32; 3], [u8; 12]> =
        FxHashMap::with_capacity_and_hasher(comp_pairs.len(), Default::default());
    let mut saddle_cells: FxHashMap<[i32; 3], (u8, [f32; 8])> = FxHashMap::default();
    for (c, comps, mask, phi) in comp_pairs {
        cell_components.insert(c, comps);
        if mask != 0 {
            saddle_cells.insert(c, (mask, phi));
        }
    }

    if !saddle_cells.is_empty() {
        let mut face_flips: rustc_hash::FxHashSet<FaceKey> = FxHashSet::default();
        let saddle_list: Vec<[i32; 3]> = saddle_cells.keys().copied().collect();
        for _pass in 0..6 {
            let mut dirty_cells = Vec::new();
            for &c in &saddle_list {
                let (mask, _) = saddle_cells[&c];
                let comps_c = cell_components[&c];
                for f in [1_usize, 3, 5] {
                    if (mask & (1_u8 << f)) == 0 {
                        continue;
                    }
                    let nbr = face_neighbor_cell(c, f);
                    let Some(&comps_nbr) = cell_components.get(&nbr) else {
                        continue;
                    };
                    let e0 = CUBE_FACES[f].1[0];
                    let e2 = CUBE_FACES[f].1[2];
                    let en0 = CUBE_FACES[f ^ 1].1[0];
                    let en2 = CUBE_FACES[f ^ 1].1[2];
                    if comps_c[e0] == comps_c[e2] && comps_nbr[en0] == comps_nbr[en2] {
                        let fkey = cell_face_key(c, f);
                        if face_flips.insert(fkey) {
                            dirty_cells.push(c);
                            dirty_cells.push(nbr);
                        }
                    }
                }
            }
            if dirty_cells.is_empty() {
                break;
            }
            for dc in dirty_cells {
                if let Some(&(_, phi)) = saddle_cells.get(&dc) {
                    let (new_comps, _) = cell_edge_components(dc, phi, &face_flips);
                    cell_components.insert(dc, new_comps);
                }
            }
        }
    }

    let mut cell_qefs: FxHashMap<([i32; 3], u8), CellQefAccum> =
        FxHashMap::with_capacity_and_hasher(total_edges, Default::default());

    for edge in &active_edges {
        for (c, local_edge) in quad_cells_for_edge(edge) {
            let comp_id = cell_components[&c][local_edge as usize];
            let cell_center = Vec3::new(
                (c[0] as f32 + 1.0) * h,
                (c[1] as f32 + 1.0) * h,
                (c[2] as f32 + 1.0) * h,
            );
            let qef = cell_qefs.entry((c, comp_id)).or_default();
            qef.add(edge.p_cross - cell_center, edge.n_cross);
        }
    }

    // Assign stable topological indices ((cell, comp_id) -> vertex index) and solve QEFs in parallel.
    let mut cell_entries: Vec<(([i32; 3], u8), CellQefAccum)> = cell_qefs.into_iter().collect();
    cell_entries.sort_unstable_by_key(|entry| entry.0);

    let mut cell_to_idx: FxHashMap<([i32; 3], u8), u32> =
        FxHashMap::with_capacity_and_hasher(cell_entries.len(), Default::default());
    for (idx, (key, _)) in cell_entries.iter().enumerate() {
        cell_to_idx.insert(*key, idx as u32);
    }

    let vertices: Vec<[f32; 3]> = cell_entries
        .into_par_iter()
        .map(|((c, _comp), qef)| {
            let cell_center = Vec3::new(
                (c[0] as f32 + 1.0) * h,
                (c[1] as f32 + 1.0) * h,
                (c[2] as f32 + 1.0) * h,
            );
            solve_qef_3x3(qef.ata, qef.atq, qef.q_sum, qef.count, cell_center, h).to_array()
        })
        .collect();

    // Step 3: Emit oriented quads and short-diagonal triangles.
    let mut quads = Vec::with_capacity(active_edges.len());
    let mut triangles = Vec::with_capacity(active_edges.len() * 2);

    for edge in &active_edges {
        let cells = quad_cells_for_edge(edge);
        let k0 = (cells[0].0, cell_components[&cells[0].0][cells[0].1 as usize]);
        let k1 = (cells[1].0, cell_components[&cells[1].0][cells[1].1 as usize]);
        let k2 = (cells[2].0, cell_components[&cells[2].0][cells[2].1 as usize]);
        let k3 = (cells[3].0, cell_components[&cells[3].0][cells[3].1 as usize]);
        let i0 = cell_to_idx[&k0];
        let i1 = cell_to_idx[&k1];
        let i2 = cell_to_idx[&k2];
        let i3 = cell_to_idx[&k3];
        quads.push([i0, i1, i2, i3]);

        let p0 = Vec3::from_array(vertices[i0 as usize]);
        let p1 = Vec3::from_array(vertices[i1 as usize]);
        let p2 = Vec3::from_array(vertices[i2 as usize]);
        let p3 = Vec3::from_array(vertices[i3 as usize]);

        if p0.distance_squared(p2) <= p1.distance_squared(p3) {
            triangles.push([i0, i1, i2]);
            triangles.push([i0, i2, i3]);
        } else {
            triangles.push([i1, i2, i3]);
            triangles.push([i1, i3, i0]);
        }
    }

    // Step 4: Compute smooth area-weighted vertex normals, volume, surface area, and topology.
    finalize_extracted_mesh(vertices, quads, triangles, t0)
}

fn finalize_extracted_mesh(
    vertices: Vec<[f32; 3]>,
    quads: Vec<[u32; 4]>,
    triangles: Vec<[u32; 3]>,
    t0: Instant,
) -> ExtractedMeshData {
    let mut normal_acc = vec![Vec3A::ZERO; vertices.len()];
    let mut edge_counts: FxHashMap<(u32, u32), u32> =
        FxHashMap::with_capacity_and_hasher(triangles.len() * 2, Default::default());
    let mut signed_vol_x6 = 0.0_f64;
    let mut total_area_x2 = 0.0_f64;

    for &[i0, i1, i2] in &triangles {
        let v0 = Vec3A::from_array(vertices[i0 as usize]);
        let v1 = Vec3A::from_array(vertices[i1 as usize]);
        let v2 = Vec3A::from_array(vertices[i2 as usize]);
        let cross = (v1 - v0).cross(v2 - v0);

        normal_acc[i0 as usize] += cross;
        normal_acc[i1 as usize] += cross;
        normal_acc[i2 as usize] += cross;

        total_area_x2 += f64::from(cross.length());

        // Signed volume contribution: dot(v0, cross(v1, v2)) in f64
        let v0x = f64::from(v0.x);
        let v0y = f64::from(v0.y);
        let v0z = f64::from(v0.z);
        let v1x = f64::from(v1.x);
        let v1y = f64::from(v1.y);
        let v1z = f64::from(v1.z);
        let v2x = f64::from(v2.x);
        let v2y = f64::from(v2.y);
        let v2z = f64::from(v2.z);

        let cx = v1y * v2z - v1z * v2y;
        let cy = v1z * v2x - v1x * v2z;
        let cz = v1x * v2y - v1y * v2x;
        signed_vol_x6 += v0x * cx + v0y * cy + v0z * cz;

        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let normals: Vec<[f32; 3]> = normal_acc
        .into_par_iter()
        .map(|n| {
            let len = n.length();
            if len > 1.0e-12 {
                (n / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    let mut boundary_edge_count = 0_usize;
    let mut non_manifold_edge_count = 0_usize;
    for &cnt in edge_counts.values() {
        if cnt == 1 {
            boundary_edge_count += 1;
        } else if cnt > 2 {
            non_manifold_edge_count += 1;
        }
    }

    let v_count = vertices.len() as i64;
    let e_count = edge_counts.len() as i64;
    let f_count = triangles.len() as i64;
    let euler_characteristic = v_count - e_count + f_count;
    let is_watertight =
        !triangles.is_empty() && boundary_edge_count == 0 && non_manifold_edge_count == 0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    ExtractedMeshData {
        vertices,
        normals,
        triangles,
        quads,
        boundary_edge_count,
        non_manifold_edge_count,
        euler_characteristic,
        is_watertight,
        volume_m3: signed_vol_x6 / 6.0,
        surface_area_m2: total_area_x2 * 0.5,
        extract_elapsed_ms: elapsed_ms,
    }
}

/// Edge-crossing normal evaluated on the analytic SDF with sharp-corner spillover guard.
#[inline]
fn analytic_crossing_normal(sdf: &dyn SdfNode, p: Vec3, cell_size_m: f32) -> Vec3 {
    let eps = (0.20 * cell_size_m).clamp(1.0e-6, 5.0e-4);
    let f0 = sdf.distance(p);

    let axis_deriv = |dir: Vec3| -> f32 {
        let dm = (f0 - sdf.distance(p - dir * eps)) / eps;
        let dp = (sdf.distance(p + dir * eps) - f0) / eps;
        if (dp - dm).abs() < 0.25 {
            0.5 * (dm + dp)
        } else if dm * dp < -1.0e-4 {
            0.0
        } else if dm.abs() <= dp.abs() {
            dm
        } else {
            dp
        }
    };

    let g = Vec3::new(
        axis_deriv(Vec3::X),
        axis_deriv(Vec3::Y),
        axis_deriv(Vec3::Z),
    );
    let len = g.length();
    if len > 1.0e-6 {
        g / len
    } else {
        let eps_c = (0.5 * cell_size_m).clamp(2.0e-6, 5.0e-4);
        let fb = Vec3::new(
            sdf.distance(p + Vec3::X * eps_c) - sdf.distance(p - Vec3::X * eps_c),
            sdf.distance(p + Vec3::Y * eps_c) - sdf.distance(p - Vec3::Y * eps_c),
            sdf.distance(p + Vec3::Z * eps_c) - sdf.distance(p - Vec3::Z * eps_c),
        );
        if fb.length_squared() > 1.0e-12 {
            fb.normalize()
        } else {
            Vec3::Z
        }
    }
}

/// Subcells/corners touching the shared edge along `axis` for each of the 4 CCW cells `k = 0..4`.
const EDGE_SUB_AND_CORNERS: [[(usize, usize); 4]; 3] = [
    [(6, 7), (4, 5), (0, 1), (2, 3)], // axis 0 (+X)
    [(5, 7), (1, 3), (0, 2), (4, 6)], // axis 1 (+Y)
    [(3, 7), (2, 6), (0, 4), (1, 5)], // axis 2 (+Z)
];

#[derive(Clone, Debug)]
struct AdaptiveEdgeSpec {
    poly_leaves: [usize; 4],
    poly_len: u8,
    p0: Vec3,
    p1: Vec3,
    phi0: f32,
    phi1: f32,
    cell_size: f32,
}

fn dc_cell_proc(tree: &AdaptiveSdfTree, n: usize, out: &mut Vec<AdaptiveEdgeSpec>) {
    let node = &tree.nodes[n];
    if node.is_leaf() {
        return;
    }
    let fc = node.first_child as usize;
    for c in 0..8 {
        dc_cell_proc(tree, fc + c, out);
    }

    const FACE_PAIRS: [(usize, usize, u8); 12] = [
        (0, 1, 0),
        (2, 3, 0),
        (4, 5, 0),
        (6, 7, 0),
        (0, 2, 1),
        (1, 3, 1),
        (4, 6, 1),
        (5, 7, 1),
        (0, 4, 2),
        (1, 5, 2),
        (2, 6, 2),
        (3, 7, 2),
    ];
    for (c0, c1, axis) in FACE_PAIRS {
        dc_face_proc(tree, fc + c0, fc + c1, axis, out);
    }

    const EDGE_QUADS: [(u8, [usize; 4]); 6] = [
        (0, [0, 2, 6, 4]),
        (0, [1, 3, 7, 5]),
        (1, [0, 4, 5, 1]),
        (1, [2, 6, 7, 3]),
        (2, [0, 1, 3, 2]),
        (2, [4, 5, 7, 6]),
    ];
    for (axis, [c0, c1, c2, c3]) in EDGE_QUADS {
        dc_edge_proc(tree, [fc + c0, fc + c1, fc + c2, fc + c3], axis, out);
    }
}

fn dc_face_proc(tree: &AdaptiveSdfTree, n0: usize, n1: usize, axis: u8, out: &mut Vec<AdaptiveEdgeSpec>) {
    let node0 = &tree.nodes[n0];
    let node1 = &tree.nodes[n1];
    if node0.is_leaf() && node1.is_leaf() {
        return;
    }

    let (a_idx, b_idx) = match axis {
        0 => ([1_usize, 3, 5, 7], [0_usize, 2, 4, 6]),
        1 => ([2_usize, 3, 6, 7], [0_usize, 1, 4, 5]),
        _ => ([4_usize, 5, 6, 7], [0_usize, 1, 2, 3]),
    };

    let a: [usize; 4] = if node0.is_leaf() {
        [n0; 4]
    } else {
        let fc = node0.first_child as usize;
        [fc + a_idx[0], fc + a_idx[1], fc + a_idx[2], fc + a_idx[3]]
    };
    let b: [usize; 4] = if node1.is_leaf() {
        [n1; 4]
    } else {
        let fc = node1.first_child as usize;
        [fc + b_idx[0], fc + b_idx[1], fc + b_idx[2], fc + b_idx[3]]
    };

    for i in 0..4 {
        dc_face_proc(tree, a[i], b[i], axis, out);
    }

    match axis {
        0 => {
            // +Y edges separating z=0 and z=1
            dc_edge_proc(tree, [a[0], a[2], b[2], b[0]], 1, out);
            dc_edge_proc(tree, [a[1], a[3], b[3], b[1]], 1, out);
            // +Z edges separating y=0 and y=1
            dc_edge_proc(tree, [a[0], b[0], b[1], a[1]], 2, out);
            dc_edge_proc(tree, [a[2], b[2], b[3], a[3]], 2, out);
        }
        1 => {
            // +X edges separating z=0 and z=1
            dc_edge_proc(tree, [a[0], b[0], b[2], a[2]], 0, out);
            dc_edge_proc(tree, [a[1], b[1], b[3], a[3]], 0, out);
            // +Z edges separating x=0 and x=1
            dc_edge_proc(tree, [a[0], a[1], b[1], b[0]], 2, out);
            dc_edge_proc(tree, [a[2], a[3], b[3], b[2]], 2, out);
        }
        _ => {
            // +X edges separating y=0 and y=1
            dc_edge_proc(tree, [a[0], a[2], b[2], b[0]], 0, out);
            dc_edge_proc(tree, [a[1], a[3], b[3], b[1]], 0, out);
            // +Y edges separating x=0 and x=1
            dc_edge_proc(tree, [a[0], b[0], b[1], a[1]], 1, out);
            dc_edge_proc(tree, [a[2], b[2], b[3], a[3]], 1, out);
        }
    }
}

fn dc_edge_proc(tree: &AdaptiveSdfTree, nodes: [usize; 4], axis: u8, out: &mut Vec<AdaptiveEdgeSpec>) {
    let all_leaves = nodes.iter().all(|&idx| tree.nodes[idx].is_leaf());
    let corner_table = &EDGE_SUB_AND_CORNERS[axis as usize];

    if all_leaves {
        // Sample the minimal edge of the deepest (smallest) leaf touching this octree edge.
        let mut k_deep = 0_usize;
        let mut max_d = tree.nodes[nodes[0]].depth;
        for (k, &n_idx) in nodes.iter().enumerate().skip(1) {
            if tree.nodes[n_idx].depth > max_d {
                max_d = tree.nodes[n_idx].depth;
                k_deep = k;
            }
        }
        let deep = &tree.nodes[nodes[k_deep]];
        let (c0, c1) = corner_table[k_deep];
        let phi0 = deep.corner_phi[c0];
        let phi1 = deep.corner_phi[c1];
        if (phi0 < 0.0) == (phi1 < 0.0) {
            return;
        }

        let mut poly = nodes;
        if phi0 >= 0.0 {
            // Flip polygon winding so outward normal opposes +axis when start >= 0 (outside) and end < 0 (inside)
            poly.swap(1, 3);
        }

        // Collapse adjacent duplicate leaf indices (yielding 3-gons across coarse-to-fine T-transitions)
        let mut dedup = [0_usize; 4];
        let mut dlen = 0_usize;
        for &cand in &poly {
            if dlen == 0 || dedup[dlen - 1] != cand {
                dedup[dlen] = cand;
                dlen += 1;
            }
        }
        if dlen > 1 && dedup[dlen - 1] == dedup[0] {
            dlen -= 1;
        }
        if dlen < 3 {
            return;
        }

        let step_deep = 1_u32 << (tree.max_depth - deep.depth);
        let p0 = corner_world_pos(tree.root_origin, tree.unit_size, deep.coord, step_deep, c0);
        let p1 = corner_world_pos(tree.root_origin, tree.unit_size, deep.coord, step_deep, c1);
        out.push(AdaptiveEdgeSpec {
            poly_leaves: dedup,
            poly_len: dlen as u8,
            p0,
            p1,
            phi0,
            phi1,
            cell_size: tree.cell_size_for_depth(deep.depth),
        });
        return;
    }

    for half in 0..2 {
        let next = std::array::from_fn(|k| {
            let n_idx = nodes[k];
            let node = &tree.nodes[n_idx];
            if node.is_leaf() {
                n_idx
            } else {
                let c_sub = if half == 0 {
                    corner_table[k].0
                } else {
                    corner_table[k].1
                };
                node.first_child as usize + c_sub
            }
        });
        dc_edge_proc(tree, next, axis, out);
    }
}

/// Extract a watertight crack-free triangle/quad mesh from `AdaptiveSdfTree` using
/// minimal-edge recursive Dual Contouring across arbitrary coarse-to-fine octree transitions.
pub fn extract_adaptive_dual_contouring_mesh(tree: &AdaptiveSdfTree) -> ExtractedMeshData {
    let t0 = Instant::now();
    if tree.nodes.is_empty() {
        return finalize_extracted_mesh(Vec::new(), Vec::new(), Vec::new(), t0);
    }

    let mut edge_specs = Vec::with_capacity(tree.nodes.len() / 2);
    dc_cell_proc(tree, 0, &mut edge_specs);
    if edge_specs.is_empty() {
        return finalize_extracted_mesh(Vec::new(), Vec::new(), Vec::new(), t0);
    }

    // Refine exact edge zero crossings & compute analytic surface normals in parallel.
    let hermite: Vec<(Vec3, Vec3)> = edge_specs
        .par_iter()
        .map(|spec| {
            let mut a_p = spec.p0;
            let mut b_p = spec.p1;
            let mut fa = spec.phi0;
            let mut fb = spec.phi1;
            let mut t = (fa.abs() / (fa.abs() + fb.abs()).max(1.0e-12)).clamp(1.0e-5, 1.0 - 1.0e-5);
            let sdf = tree.sdf.as_ref();
            for _ in 0..3 {
                let mid = a_p.lerp(b_p, t);
                let fm = sdf.distance(mid);
                if (fm < 0.0) == (fa < 0.0) {
                    a_p = mid;
                    fa = fm;
                } else {
                    b_p = mid;
                    fb = fm;
                }
                t = (fa.abs() / (fa.abs() + fb.abs()).max(1.0e-12)).clamp(1.0e-5, 1.0 - 1.0e-5);
            }
            let p_cross = a_p.lerp(b_p, t);
            let n_cross = analytic_crossing_normal(sdf, p_cross, spec.cell_size);
            (p_cross, n_cross)
        })
        .collect();

    let mut leaf_qefs: FxHashMap<usize, CellQefAccum> =
        FxHashMap::with_capacity_and_hasher(edge_specs.len(), Default::default());
    for (spec, &(p_cross, n_cross)) in edge_specs.iter().zip(&hermite) {
        for &leaf_idx in spec.poly_leaves.iter().take(spec.poly_len as usize) {
            let center = tree.node_center(leaf_idx);
            let qef = leaf_qefs.entry(leaf_idx).or_default();
            qef.add(p_cross - center, n_cross);
        }
    }

    let mut entries: Vec<(usize, CellQefAccum)> = leaf_qefs.into_iter().collect();
    entries.sort_unstable_by_key(|e| e.0);

    let mut leaf_to_vidx: FxHashMap<usize, u32> =
        FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
    for (v_idx, &(leaf_idx, _)) in entries.iter().enumerate() {
        leaf_to_vidx.insert(leaf_idx, v_idx as u32);
    }

    let vertices: Vec<[f32; 3]> = entries
        .into_par_iter()
        .map(|(leaf_idx, qef)| {
            let center = tree.node_center(leaf_idx);
            let h = tree.cell_size_for_depth(tree.nodes[leaf_idx].depth);
            solve_qef_3x3(qef.ata, qef.atq, qef.q_sum, qef.count, center, h).to_array()
        })
        .collect();

    let mut quads = Vec::with_capacity(edge_specs.len());
    let mut triangles = Vec::with_capacity(edge_specs.len() * 2);

    for spec in &edge_specs {
        if spec.poly_len == 3 {
            let i0 = leaf_to_vidx[&spec.poly_leaves[0]];
            let i1 = leaf_to_vidx[&spec.poly_leaves[1]];
            let i2 = leaf_to_vidx[&spec.poly_leaves[2]];
            triangles.push([i0, i1, i2]);
        } else {
            let i0 = leaf_to_vidx[&spec.poly_leaves[0]];
            let i1 = leaf_to_vidx[&spec.poly_leaves[1]];
            let i2 = leaf_to_vidx[&spec.poly_leaves[2]];
            let i3 = leaf_to_vidx[&spec.poly_leaves[3]];
            quads.push([i0, i1, i2, i3]);

            let p0 = Vec3::from_array(vertices[i0 as usize]);
            let p1 = Vec3::from_array(vertices[i1 as usize]);
            let p2 = Vec3::from_array(vertices[i2 as usize]);
            let p3 = Vec3::from_array(vertices[i3 as usize]);
            if p0.distance_squared(p2) <= p1.distance_squared(p3) {
                triangles.push([i0, i1, i2]);
                triangles.push([i0, i2, i3]);
            } else {
                triangles.push([i1, i2, i3]);
                triangles.push([i1, i3, i0]);
            }
        }
    }

    finalize_extracted_mesh(vertices, quads, triangles, t0)
}
