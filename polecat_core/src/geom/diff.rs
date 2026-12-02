use glam::Vec3;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

use super::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use super::sparse_grid::SparseFieldData;

/// Spatial 3D Signed Distance Field revision comparison report (`field_rev_b - field_rev_a`).
///
/// Follows Polecat SDF sign convention (`phi < 0` inside solid, `phi > 0` exterior):
/// - `delta_phi_mm < 0` -> material added / wall thickened (amber/red)
/// - `delta_phi_mm > 0` -> material removed / lightweighted (blue)
/// - `|delta_phi_mm| <= tolerance_mm` -> unchanged (neutral slate)
#[derive(Clone, Debug)]
pub struct SdfDiffReportData {
    pub max_added_material_mm: f64,
    pub max_removed_material_mm: f64,
    pub rms_surface_deviation_mm: f64,
    pub mean_signed_deviation_mm: f64,
    pub volume_a_cm3: f64,
    pub volume_b_cm3: f64,
    pub volume_delta_cm3: f64,
    pub unchanged_area_pct: f64,
    pub added_area_pct: f64,
    pub removed_area_pct: f64,
    pub tolerance_mm: f32,
    pub color_scale_mm: f32,
    pub mesh: ExtractedMeshData,
    pub vertex_delta_phi_mm: Vec<f32>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy)]
struct TriEntry {
    a: Vec3,
    b: Vec3,
    c: Vec3,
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
            let bmin = a.min(b).min(c);
            let bmax = a.max(b).max(c);
            let centroid = (a + b + c) * (1.0 / 3.0);
            tris.push(TriEntry {
                a,
                b,
                c,
                bmin,
                bmax,
                centroid,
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

    fn nearest_distance_m(&self, p: Vec3) -> f32 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut best_d2 = f32::INFINITY;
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
                    let d2 = point_triangle_dist_sq(p, t.a, t.b, t.c);
                    if d2 < best_d2 {
                        best_d2 = d2;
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
                    if d_right < best_d2 && sp < stack.len() {
                        stack[sp] = n.right;
                        sp += 1;
                    }
                    if d_left < best_d2 && sp < stack.len() {
                        stack[sp] = n.left;
                        sp += 1;
                    }
                } else {
                    if d_left < best_d2 && sp < stack.len() {
                        stack[sp] = n.left;
                        sp += 1;
                    }
                    if d_right < best_d2 && sp < stack.len() {
                        stack[sp] = n.right;
                        sp += 1;
                    }
                }
            }
        }
        best_d2.max(0.0).sqrt()
    }
}

#[inline]
fn aabb_dist_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let clamped = p.clamp(bmin, bmax);
    (p - clamped).length_squared()
}

/// Exact Euclidean squared distance from `p` to triangle `(a, b, c)` (Ericson closest-point).
#[inline]
fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1.0e-18);
        return (ap - ab * v).length_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1.0e-18);
        return (ap - ac * w).length_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1.0e-18);
        let bc = c - b;
        return (bp - bc * w).length_squared();
    }

    let denom = 1.0 / (va + vb + vc).max(1.0e-18);
    let v = vb * denom;
    let w = vc * denom;
    let closest = a + ab * v + ac * w;
    (p - closest).length_squared()
}

#[inline]
fn exact_signed_distance_m(field: &SparseFieldData, bvh: &TriBvh, p: Vec3) -> f32 {
    let s = field.sample(p);
    if s.abs() < 0.80 * field.narrow_band_m || bvh.nodes.is_empty() {
        s
    } else {
        let d = bvh.nearest_distance_m(p);
        if s < 0.0 { -d } else { d }
    }
}

/// Diverging RGBA colormap for `delta_phi_mm = phi_b(x) - phi_a(x)`:
/// - `delta_phi_mm < 0` (added/thickened): slate `#94A3B8` -> amber `#F59E0B` -> crimson `#EF4444`
/// - `delta_phi_mm > 0` (removed/lightweighted): slate `#94A3B8` -> sky `#38BDF8` -> cobalt `#2563EB`
#[inline]
pub fn diff_rgba(delta_phi_mm: f32, scale_mm: f32) -> [f32; 4] {
    let denom = scale_mm.max(0.05);
    let neutral = [0.580_f32, 0.639, 0.722, 1.0];
    let amber = [0.961_f32, 0.620, 0.043, 1.0];
    let crimson = [0.937_f32, 0.267, 0.267, 1.0];
    let sky = [0.220_f32, 0.741, 0.973, 1.0];
    let cobalt = [0.145_f32, 0.388, 0.922, 1.0];

    let mag = (delta_phi_mm.abs() / denom).clamp(0.0, 1.0);
    if mag <= 0.01 {
        return neutral;
    }
    if delta_phi_mm < 0.0 {
        if mag <= 0.5 {
            let u = mag * 2.0;
            [
                neutral[0] + u * (amber[0] - neutral[0]),
                neutral[1] + u * (amber[1] - neutral[1]),
                neutral[2] + u * (amber[2] - neutral[2]),
                1.0,
            ]
        } else {
            let u = (mag - 0.5) * 2.0;
            [
                amber[0] + u * (crimson[0] - amber[0]),
                amber[1] + u * (crimson[1] - amber[1]),
                amber[2] + u * (crimson[2] - amber[2]),
                1.0,
            ]
        }
    } else if mag <= 0.5 {
        let u = mag * 2.0;
        [
            neutral[0] + u * (sky[0] - neutral[0]),
            neutral[1] + u * (sky[1] - neutral[1]),
            neutral[2] + u * (sky[2] - neutral[2]),
            1.0,
        ]
    } else {
        let u = (mag - 0.5) * 2.0;
        [
            sky[0] + u * (cobalt[0] - sky[0]),
            sky[1] + u * (cobalt[1] - sky[1]),
            sky[2] + u * (cobalt[2] - sky[2]),
            1.0,
        ]
    }
}

/// Compare two sparse narrow-band SDF revisions (`field_rev_b` relative to `field_rev_a`)
/// in parallel using Rayon.
pub fn compute_sdf_diff(
    field_rev_a: &SparseFieldData,
    field_rev_b: &SparseFieldData,
    tolerance_mm: f32,
    color_scale_mm: Option<f32>,
) -> SdfDiffReportData {
    let t0 = Instant::now();
    let tol_mm = tolerance_mm.max(1.0e-4);

    let (mesh_a, mesh_b) = rayon::join(
        || extract_dual_contouring_mesh(field_rev_a),
        || extract_dual_contouring_mesh(field_rev_b),
    );
    let (bvh_a, bvh_b) = rayon::join(|| TriBvh::from_mesh(&mesh_a), || TriBvh::from_mesh(&mesh_b));

    // Evaluate delta_phi_mm on every surface vertex of Rev B (0 - phi_a(v_b))
    let vertex_delta_phi_mm: Vec<f32> = mesh_b
        .vertices
        .par_iter()
        .map(|&v| -exact_signed_distance_m(field_rev_a, &bvh_a, Vec3::from_array(v)) * 1.0e3)
        .collect();

    // Evaluate symmetric deviation on every surface vertex of Rev A (phi_b(v_a) - 0)
    let vertex_delta_on_a_mm: Vec<f32> = mesh_a
        .vertices
        .par_iter()
        .map(|&v| exact_signed_distance_m(field_rev_b, &bvh_b, Vec3::from_array(v)) * 1.0e3)
        .collect();

    let (max_added_b, max_removed_b, sq_sum_b, signed_sum_b) = vertex_delta_phi_mm
        .par_iter()
        .map(|&d| {
            let d64 = f64::from(d);
            ((-d64).max(0.0), d64.max(0.0), d64 * d64, d64)
        })
        .reduce(
            || (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
            |x, y| (x.0.max(y.0), x.1.max(y.1), x.2 + y.2, x.3 + y.3),
        );

    let (max_added_a, max_removed_a, sq_sum_a) = vertex_delta_on_a_mm
        .par_iter()
        .map(|&d| {
            let d64 = f64::from(d);
            ((-d64).max(0.0), d64.max(0.0), d64 * d64)
        })
        .reduce(
            || (0.0_f64, 0.0_f64, 0.0_f64),
            |x, y| (x.0.max(y.0), x.1.max(y.1), x.2 + y.2),
        );

    let max_added_material_mm = max_added_b.max(max_added_a);
    let max_removed_material_mm = max_removed_b.max(max_removed_a);
    let total_samples = (vertex_delta_phi_mm.len() + vertex_delta_on_a_mm.len()).max(1) as f64;
    let rms_surface_deviation_mm = ((sq_sum_b + sq_sum_a) / total_samples).sqrt();
    let mean_signed_deviation_mm = signed_sum_b / (vertex_delta_phi_mm.len().max(1) as f64);

    let (total_area, added_area, removed_area, unchanged_area) = mesh_b
        .triangles
        .par_iter()
        .map(|&[i0, i1, i2]| {
            let p0 = Vec3::from_array(mesh_b.vertices[i0 as usize]);
            let p1 = Vec3::from_array(mesh_b.vertices[i1 as usize]);
            let p2 = Vec3::from_array(mesh_b.vertices[i2 as usize]);
            let area = 0.5 * f64::from((p1 - p0).cross(p2 - p0).length());
            let d_avg = (vertex_delta_phi_mm[i0 as usize]
                + vertex_delta_phi_mm[i1 as usize]
                + vertex_delta_phi_mm[i2 as usize])
                / 3.0;
            if d_avg < -tol_mm {
                (area, area, 0.0_f64, 0.0_f64)
            } else if d_avg > tol_mm {
                (area, 0.0_f64, area, 0.0_f64)
            } else {
                (area, 0.0_f64, 0.0_f64, area)
            }
        })
        .reduce(
            || (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
        );

    let (unchanged_area_pct, added_area_pct, removed_area_pct) = if total_area > 0.0 {
        (
            100.0 * unchanged_area / total_area,
            100.0 * added_area / total_area,
            100.0 * removed_area / total_area,
        )
    } else {
        (100.0, 0.0, 0.0)
    };

    let (vol_a_m3, vol_b_m3) = rayon::join(
        || field_rev_a.estimate_volume_m3(),
        || field_rev_b.estimate_volume_m3(),
    );
    let volume_a_cm3 = vol_a_m3 * 1.0e6;
    let volume_b_cm3 = vol_b_m3 * 1.0e6;
    let volume_delta_cm3 = volume_b_cm3 - volume_a_cm3;

    let auto_scale = (max_added_material_mm.max(max_removed_material_mm) as f32).max(tol_mm * 2.0);
    let resolved_scale = color_scale_mm.unwrap_or(auto_scale).max(0.05);

    SdfDiffReportData {
        max_added_material_mm,
        max_removed_material_mm,
        rms_surface_deviation_mm,
        mean_signed_deviation_mm,
        volume_a_cm3,
        volume_b_cm3,
        volume_delta_cm3,
        unchanged_area_pct,
        added_area_pct,
        removed_area_pct,
        tolerance_mm: tol_mm,
        color_scale_mm: resolved_scale,
        mesh: mesh_b,
        vertex_delta_phi_mm,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1.0e3,
    }
}

impl SdfDiffReportData {
    /// Encode the comparison mesh as glTF 2.0 `.glb` carrying diverging `COLOR_0`
    /// (`#38BDF8`/`#2563EB` blue = removed, `#94A3B8` = unchanged, `#F59E0B`/`#EF4444` = added)
    /// and custom scalar attribute `_DELTA_PHI_MM`.
    pub fn to_glb_bytes(&self) -> Vec<u8> {
        let v_count = self.mesh.vertices.len();
        let i_count = self.mesh.triangles.len() * 3;

        let pos_bytes_len = v_count * 12;
        let norm_bytes_len = v_count * 12;
        let color_bytes_len = v_count * 16;
        let delta_bytes_len = v_count * 4;
        let idx_bytes_len = i_count * 4;

        let raw_bin_len =
            pos_bytes_len + norm_bytes_len + color_bytes_len + delta_bytes_len + idx_bytes_len;
        let bin_pad = (4 - (raw_bin_len % 4)) % 4;
        let padded_bin_len = raw_bin_len + bin_pad;

        let mut min_pos = [f32::INFINITY; 3];
        let mut max_pos = [f32::NEG_INFINITY; 3];
        let mut min_d = f32::INFINITY;
        let mut max_d = f32::NEG_INFINITY;

        if v_count == 0 {
            min_pos = [0.0, 0.0, 0.0];
            max_pos = [0.0, 0.0, 0.0];
            min_d = 0.0;
            max_d = 0.0;
        } else {
            for (vi, v) in self.mesh.vertices.iter().enumerate() {
                for axis in 0..3 {
                    min_pos[axis] = min_pos[axis].min(v[axis]);
                    max_pos[axis] = max_pos[axis].max(v[axis]);
                }
                let d = self.vertex_delta_phi_mm.get(vi).copied().unwrap_or(0.0);
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            }
        }

        let off_norm = pos_bytes_len;
        let off_color = off_norm + norm_bytes_len;
        let off_delta = off_color + color_bytes_len;
        let off_idx = off_delta + delta_bytes_len;

        let json_str = format!(
            concat!(
                "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"Polecat Works SDF Diff\"}},",
                "\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],",
                "\"nodes\":[{{\"mesh\":0,\"name\":\"polecat_sdf_diff\"}}],",
                "\"meshes\":[{{\"primitives\":[{{\"attributes\":",
                "{{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2,\"_DELTA_PHI_MM\":3}},",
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
            off_delta,
            delta_bytes_len,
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
        out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // "glTF"
        out.extend_from_slice(&2_u32.to_le_bytes()); // v2
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        out.extend_from_slice(&(json_len as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
        out.extend_from_slice(&json_bytes);

        out.extend_from_slice(&(padded_bin_len as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"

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
            let d = self.vertex_delta_phi_mm.get(i).copied().unwrap_or(0.0);
            for c in diff_rgba(d, self.color_scale_mm) {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in 0..v_count {
            let d = self.vertex_delta_phi_mm.get(i).copied().unwrap_or(0.0);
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
