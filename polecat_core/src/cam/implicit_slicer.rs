use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::time::Instant;

use crate::geom::sparse_grid::{BRICK_DIM, SparseFieldData};

/// Configuration for zero-tessellation LPBF direct implicit slicing on `SparseField`.
#[derive(Clone, Debug)]
pub struct LpbfSliceConfig {
    pub layer_height_mm: f32,
    pub hatch_spacing_mm: f32,
    pub beam_offset_mm: f32,
    pub contour_count: usize,
    pub hatch_rotation_deg: f32,
    pub grid_step_mm: Option<f32>,
    pub z_min_mm: Option<f32>,
    pub z_max_mm: Option<f32>,
    pub max_layers: Option<usize>,
}

/// Single sliced Z-layer with closed outer/inner polylines & rotated hatch vectors `[mm]`.
#[derive(Clone, Debug)]
pub struct LpbfLayerData {
    pub layer_index: usize,
    pub z_mm: f32,
    pub hatch_angle_deg: f32,
    pub outer_contours_mm: Vec<Vec<[f32; 2]>>,
    pub inner_contours_mm: Vec<Vec<[f32; 2]>>,
    pub secondary_contours_mm: Vec<Vec<[f32; 2]>>,
    pub hatches_mm: Vec<[[f32; 2]; 2]>,
    pub contour_length_mm: f64,
    pub hatch_length_mm: f64,
}

/// Full stack of sliced LPBF layers generated directly from `SparseFieldData`.
#[derive(Clone, Debug)]
pub struct LpbfSliceStackData {
    pub layer_height_mm: f32,
    pub hatch_spacing_mm: f32,
    pub beam_offset_mm: f32,
    pub x_min_mm: f32,
    pub x_max_mm: f32,
    pub y_min_mm: f32,
    pub y_max_mm: f32,
    pub z_min_mm: f32,
    pub z_max_mm: f32,
    pub total_domain_layers: usize,
    pub layers: Vec<LpbfLayerData>,
    pub slice_elapsed_ms: f64,
}

#[derive(Clone, Copy)]
struct Seg2D {
    p0: [f32; 2],
    p1: [f32; 2],
    k0: (i32, i32, u8),
    k1: (i32, i32, u8),
}

#[inline]
fn lerp_pt(a: [f32; 2], b: [f32; 2], va: f32, vb: f32, iso: f32) -> [f32; 2] {
    let denom = vb - va;
    let t = if denom.abs() > 1.0e-12 {
        ((iso - va) / denom).clamp(1.0e-5, 1.0 - 1.0e-5)
    } else {
        0.5
    };
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

#[inline]
fn signed_area_2d(pts: &[[f32; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        sum += f64::from(pts[i][0]) * f64::from(pts[j][1])
            - f64::from(pts[j][0]) * f64::from(pts[i][1]);
    }
    0.5 * sum
}

type PolylinePair2D = (Vec<Vec<[f32; 2]>>, Vec<Vec<[f32; 2]>>);

/// Extract closed polylines `(outer_ccw, inner_cw)` directly from a 2D scalar grid using
/// exact Marching Squares at threshold `iso_m` (solid = `phi <= iso_m`).
fn marching_squares_contours(
    vals: &[f32],
    nx: usize,
    ny: usize,
    x0_mm: f32,
    y0_mm: f32,
    step_mm: f32,
    iso_m: f32,
) -> PolylinePair2D {
    if nx < 2 || ny < 2 {
        return (Vec::new(), Vec::new());
    }

    let mut segs: Vec<Seg2D> = Vec::with_capacity(nx + ny);

    for ix in 0..(nx - 1) {
        let px0 = x0_mm + (ix as f32) * step_mm;
        let px1 = px0 + step_mm;
        for iy in 0..(ny - 1) {
            let py0 = y0_mm + (iy as f32) * step_mm;
            let py1 = py0 + step_mm;

            let v00 = vals[ix * ny + iy];
            let v10 = vals[(ix + 1) * ny + iy];
            let v11 = vals[(ix + 1) * ny + iy + 1];
            let v01 = vals[ix * ny + iy + 1];

            let b00 = v00 <= iso_m;
            let b10 = v10 <= iso_m;
            let b11 = v11 <= iso_m;
            let b01 = v01 <= iso_m;

            let mask = (u8::from(b00))
                | (u8::from(b10) << 1)
                | (u8::from(b11) << 2)
                | (u8::from(b01) << 3);
            if mask == 0 || mask == 15 {
                continue;
            }

            let i32x = ix as i32;
            let i32y = iy as i32;

            // Edge midpoints:
            // 0 = bottom (00-10), 1 = right (10-11), 2 = top (01-11), 3 = left (00-01)
            let p_e0 = lerp_pt([px0, py0], [px1, py0], v00, v10, iso_m);
            let p_e1 = lerp_pt([px1, py0], [px1, py1], v10, v11, iso_m);
            let p_e2 = lerp_pt([px0, py1], [px1, py1], v01, v11, iso_m);
            let p_e3 = lerp_pt([px0, py0], [px0, py1], v00, v01, iso_m);

            let k_e0 = (i32x, i32y, 0_u8);
            let k_e1 = (i32x + 1, i32y, 1_u8);
            let k_e2 = (i32x, i32y + 1, 0_u8);
            let k_e3 = (i32x, i32y, 1_u8);

            let pts_e = [p_e0, p_e1, p_e2, p_e3];
            let keys_e = [k_e0, k_e1, k_e2, k_e3];

            let mut push_edge = |a: usize, b: usize| {
                segs.push(Seg2D {
                    p0: pts_e[a],
                    p1: pts_e[b],
                    k0: keys_e[a],
                    k1: keys_e[b],
                });
            };

            // Emit directed segments keeping solid (`v <= iso`) strictly on the LEFT.
            match mask {
                1 => push_edge(0, 3),
                2 => push_edge(1, 0),
                3 => push_edge(1, 3),
                4 => push_edge(2, 1),
                5 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center <= iso_m {
                        push_edge(0, 1);
                        push_edge(2, 3);
                    } else {
                        push_edge(0, 3);
                        push_edge(2, 1);
                    }
                }
                6 => push_edge(2, 0),
                7 => push_edge(2, 3),
                8 => push_edge(3, 2),
                9 => push_edge(0, 2),
                10 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center <= iso_m {
                        push_edge(1, 2);
                        push_edge(3, 0);
                    } else {
                        push_edge(1, 0);
                        push_edge(3, 2);
                    }
                }
                11 => push_edge(1, 2),
                12 => push_edge(3, 1),
                13 => push_edge(0, 1),
                14 => push_edge(3, 0),
                _ => {}
            }
        }
    }

    if segs.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Chain directed segments into closed polylines using exact topological edge keys.
    let mut start_map: FxHashMap<(i32, i32, u8), Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(segs.len(), Default::default());
    for (i, s) in segs.iter().enumerate() {
        start_map.entry(s.k0).or_default().push(i);
    }

    let mut used = vec![false; segs.len()];
    let mut outer = Vec::new();
    let mut inner = Vec::new();

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let first_key = segs[i].k0;
        let mut cur_key = segs[i].k1;
        let mut poly = vec![segs[i].p0, segs[i].p1];

        while cur_key != first_key {
            let Some(candidates) = start_map.get(&cur_key) else {
                break;
            };
            let next_idx = candidates.iter().copied().find(|&ci| !used[ci]);
            let Some(ni) = next_idx else {
                break;
            };
            used[ni] = true;
            cur_key = segs[ni].k1;
            if cur_key != first_key {
                poly.push(segs[ni].p1);
            }
        }

        if poly.len() < 3 {
            continue;
        }
        let area = signed_area_2d(&poly);
        if area.abs() < 1.0e-4 {
            continue;
        }
        if area > 0.0 {
            outer.push(poly);
        } else {
            inner.push(poly);
        }
    }

    (outer, inner)
}

/// Sample rotated boustrophedon LPBF hatch scan vectors directly against `SparseFieldData`
/// at build elevation `z_m`, splitting automatically across internal cooling channels & voids.
fn generate_rotated_hatches(
    field: &SparseFieldData,
    z_m: f32,
    center_mm: [f32; 2],
    half_diag_mm: f32,
    angle_deg: f32,
    hatch_spacing_mm: f32,
    hatch_inset_m: f32,
) -> Vec<[[f32; 2]; 2]> {
    let [cx_mm, cy_mm] = center_mm;
    let spacing = hatch_spacing_mm.max(0.05);
    let sample_step_mm = (0.5 * field.voxel_size_mm).clamp(0.06, 0.25);
    let theta = angle_deg.to_radians();
    let dir = [theta.cos(), theta.sin()];
    let ortho = [-theta.sin(), theta.cos()];

    let n_lines = ((2.0 * half_diag_mm) / spacing).ceil() as i32;
    let n_steps = ((2.0 * half_diag_mm) / sample_step_mm).ceil() as usize;

    let mut hatches = Vec::new();
    for line_idx in 0..=n_lines {
        let v_off = -half_diag_mm + (line_idx as f32) * spacing;
        let ox = cx_mm + ortho[0] * v_off;
        let oy = cy_mm + ortho[1] * v_off;

        let mut line_segs: Vec<[[f32; 2]; 2]> = Vec::new();
        let mut inside = false;
        let mut start_pt = [0.0_f32; 2];
        let mut prev_pt = [0.0_f32; 2];
        let mut prev_phi = f32::INFINITY;

        for s in 0..=n_steps {
            let u = -half_diag_mm + (s as f32) * sample_step_mm;
            let px = ox + dir[0] * u;
            let py = oy + dir[1] * u;
            let phi = field.sample(Vec3::new(px * 1.0e-3, py * 1.0e-3, z_m)) + hatch_inset_m;
            let pt = [px, py];

            if !inside && phi <= 0.0 {
                inside = true;
                start_pt = if s == 0 {
                    pt
                } else {
                    lerp_pt(prev_pt, pt, prev_phi, phi, 0.0)
                };
            } else if inside && phi > 0.0 {
                let end_pt = lerp_pt(prev_pt, pt, prev_phi, phi, 0.0);
                let seg_len = (end_pt[0] - start_pt[0]).hypot(end_pt[1] - start_pt[1]);
                if seg_len >= 0.15 {
                    line_segs.push([start_pt, end_pt]);
                }
                inside = false;
            }
            prev_pt = pt;
            prev_phi = phi;
        }
        if inside {
            let seg_len = (prev_pt[0] - start_pt[0]).hypot(prev_pt[1] - start_pt[1]);
            if seg_len >= 0.15 {
                line_segs.push([start_pt, prev_pt]);
            }
        }

        // Boustrophedon alternating scan direction on odd lines
        if line_idx % 2 == 1 {
            line_segs.reverse();
            for seg in &mut line_segs {
                seg.swap(0, 1);
            }
        }
        hatches.extend(line_segs);
    }

    hatches
}

/// Slice `SparseFieldData` directly along `Z` build planes via parallel `rayon` marching squares,
/// producing contour perimeters, inner cooling-channel walls, and rotated hatch vectors.
pub fn slice_sparse_field_lpbf(
    field: &SparseFieldData,
    cfg: &LpbfSliceConfig,
) -> LpbfSliceStackData {
    let t0 = Instant::now();
    let h = field.voxel_size_m;
    let dim = BRICK_DIM as i32;

    // Compute exact solid AABB in mm across active & interior bricks.
    let mut bmin_m = field.bbox_max_m;
    let mut bmax_m = field.bbox_min_m;
    let mut any_solid = false;

    for (&coord, arr) in &field.bricks {
        for lx in 0..BRICK_DIM {
            let x = ((coord[0] * dim + lx as i32) as f32 + 0.5) * h;
            for ly in 0..BRICK_DIM {
                let y = ((coord[1] * dim + ly as i32) as f32 + 0.5) * h;
                for lz in 0..BRICK_DIM {
                    let phi = arr[(lx << 6) | (ly << 3) | lz];
                    if phi <= 0.0 {
                        let z = ((coord[2] * dim + lz as i32) as f32 + 0.5) * h;
                        let p = Vec3::new(x, y, z);
                        bmin_m = bmin_m.min(p);
                        bmax_m = bmax_m.max(p);
                        any_solid = true;
                    }
                }
            }
        }
    }

    let (x0_mm, x1_mm, y0_mm, y1_mm, z_lo_mm, z_hi_mm) = if any_solid {
        let pad_mm = 2.0 * field.voxel_size_mm;
        (
            bmin_m.x * 1000.0 - pad_mm,
            bmax_m.x * 1000.0 + pad_mm,
            bmin_m.y * 1000.0 - pad_mm,
            bmax_m.y * 1000.0 + pad_mm,
            cfg.z_min_mm.unwrap_or(bmin_m.z * 1000.0 + 0.05),
            cfg.z_max_mm.unwrap_or(bmax_m.z * 1000.0 - 0.05),
        )
    } else {
        (
            field.bbox_min_m.x * 1000.0,
            field.bbox_max_m.x * 1000.0,
            field.bbox_min_m.y * 1000.0,
            field.bbox_max_m.y * 1000.0,
            cfg.z_min_mm.unwrap_or(field.bbox_min_m.z * 1000.0),
            cfg.z_max_mm.unwrap_or(field.bbox_max_m.z * 1000.0),
        )
    };

    let dz_mm = cfg.layer_height_mm.clamp(0.02, 2.0);
    let span_z = (z_hi_mm - z_lo_mm).max(dz_mm);
    let total_domain_layers = ((span_z / dz_mm).floor() as usize + 1).max(1);

    let step_mm = cfg
        .grid_step_mm
        .unwrap_or_else(|| (0.5 * field.voxel_size_mm).clamp(0.10, 0.30))
        .clamp(0.04, 1.0);
    let nx = (((x1_mm - x0_mm) / step_mm).ceil() as usize + 1).clamp(4, 1024);
    let ny = (((y1_mm - y0_mm) / step_mm).ceil() as usize + 1).clamp(4, 1024);

    // Select slice indices: all layers if <= max_layers, otherwise uniformly subsampled through Z.
    let selected_indices: Vec<usize> = match cfg.max_layers {
        Some(cap) if cap > 0 && total_domain_layers > cap => {
            if cap == 1 {
                vec![total_domain_layers / 2]
            } else {
                (0..cap)
                    .map(|k| (k * (total_domain_layers - 1)) / (cap - 1))
                    .collect()
            }
        }
        _ => (0..total_domain_layers).collect(),
    };

    let iso_primary_m = -cfg.beam_offset_mm.max(0.0) * 1.0e-3;
    let iso_secondary_m = -(cfg.beam_offset_mm.max(0.0) + cfg.hatch_spacing_mm.max(0.05)) * 1.0e-3;
    let hatch_inset_m = if cfg.contour_count >= 2 {
        (cfg.beam_offset_mm.max(0.0) + 1.5 * cfg.hatch_spacing_mm.max(0.05)) * 1.0e-3
    } else {
        (cfg.beam_offset_mm.max(0.0) + 0.5 * cfg.hatch_spacing_mm.max(0.05)) * 1.0e-3
    };

    let cx_mm = 0.5 * (x0_mm + x1_mm);
    let cy_mm = 0.5 * (y0_mm + y1_mm);
    let half_diag_mm = 0.5 * (x1_mm - x0_mm).hypot(y1_mm - y0_mm);

    let layers: Vec<LpbfLayerData> = selected_indices
        .into_par_iter()
        .map(|layer_idx| {
            let z_mm = (z_lo_mm + (layer_idx as f32) * dz_mm).min(z_hi_mm);
            let z_m = z_mm * 1.0e-3;
            let hatch_angle = ((layer_idx as f32) * cfg.hatch_rotation_deg).rem_euclid(180.0);

            let mut vals = Vec::with_capacity(nx * ny);
            for ix in 0..nx {
                let px_m = (x0_mm + (ix as f32) * step_mm) * 1.0e-3;
                for iy in 0..ny {
                    let py_m = (y0_mm + (iy as f32) * step_mm) * 1.0e-3;
                    vals.push(field.sample(Vec3::new(px_m, py_m, z_m)));
                }
            }

            let (outer_c, inner_c) =
                marching_squares_contours(&vals, nx, ny, x0_mm, y0_mm, step_mm, iso_primary_m);

            let mut sec_c = Vec::new();
            if cfg.contour_count >= 2 {
                let (sec_out, sec_in) = marching_squares_contours(
                    &vals,
                    nx,
                    ny,
                    x0_mm,
                    y0_mm,
                    step_mm,
                    iso_secondary_m,
                );
                sec_c.extend(sec_out);
                sec_c.extend(sec_in);
            }

            let hatches = generate_rotated_hatches(
                field,
                z_m,
                [cx_mm, cy_mm],
                half_diag_mm,
                hatch_angle,
                cfg.hatch_spacing_mm,
                hatch_inset_m,
            );

            let mut contour_len = 0.0_f64;
            for poly in outer_c.iter().chain(inner_c.iter()).chain(sec_c.iter()) {
                for i in 0..poly.len() {
                    let j = (i + 1) % poly.len();
                    contour_len += f64::from((poly[j][0] - poly[i][0]).hypot(poly[j][1] - poly[i][1]));
                }
            }
            let mut hatch_len = 0.0_f64;
            for seg in &hatches {
                hatch_len += f64::from((seg[1][0] - seg[0][0]).hypot(seg[1][1] - seg[0][1]));
            }

            LpbfLayerData {
                layer_index: layer_idx,
                z_mm,
                hatch_angle_deg: hatch_angle,
                outer_contours_mm: outer_c,
                inner_contours_mm: inner_c,
                secondary_contours_mm: sec_c,
                hatches_mm: hatches,
                contour_length_mm: contour_len,
                hatch_length_mm: hatch_len,
            }
        })
        .collect();

    LpbfSliceStackData {
        layer_height_mm: dz_mm,
        hatch_spacing_mm: cfg.hatch_spacing_mm,
        beam_offset_mm: cfg.beam_offset_mm,
        x_min_mm: x0_mm,
        x_max_mm: x1_mm,
        y_min_mm: y0_mm,
        y_max_mm: y1_mm,
        z_min_mm: z_lo_mm,
        z_max_mm: z_hi_mm,
        total_domain_layers,
        layers,
        slice_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

impl LpbfSliceStackData {
    /// Encode all sliced layers in ASCII Common Layer Interface (`.cli` v2.00) format.
    pub fn to_cli_string(&self) -> String {
        let mut lines = Vec::with_capacity(self.layers.len() * 8 + 16);
        lines.push("$$HEADERSTART".to_owned());
        lines.push("$$ASCII".to_owned());
        lines.push("$$UNITS/1.0000".to_owned());
        lines.push("$$VERSION/200".to_owned());
        lines.push("$$LABEL/1,polecat_sdf_lpbf".to_owned());
        lines.push(format!("$$LAYERS/{}", self.layers.len()));
        lines.push(format!(
            "$$DIMENSION/{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            self.x_min_mm, self.y_min_mm, self.z_min_mm, self.x_max_mm, self.y_max_mm, self.z_max_mm
        ));
        lines.push("$$HEADEREND".to_owned());
        lines.push("$$GEOMETRYSTART".to_owned());

        let emit_poly = |out: &mut Vec<String>, dir: u8, pts: &[[f32; 2]]| {
            let n = pts.len() + 1;
            let mut coords = Vec::with_capacity(n * 2);
            for p in pts {
                coords.push(format!("{:.4},{:.4}", p[0], p[1]));
            }
            coords.push(format!("{:.4},{:.4}", pts[0][0], pts[0][1]));
            out.push(format!("$$POLYLINE/1,{},{},{}", dir, n, coords.join(",")));
        };

        for layer in &self.layers {
            lines.push(format!("$$LAYER/{:.4}", layer.z_mm));
            for poly in &layer.outer_contours_mm {
                emit_poly(&mut lines, 1, poly);
            }
            for poly in &layer.inner_contours_mm {
                emit_poly(&mut lines, 0, poly);
            }
            for poly in &layer.secondary_contours_mm {
                emit_poly(&mut lines, 2, poly);
            }
            if !layer.hatches_mm.is_empty() {
                let mut flat = Vec::with_capacity(layer.hatches_mm.len() * 4);
                for seg in &layer.hatches_mm {
                    flat.push(format!(
                        "{:.4},{:.4},{:.4},{:.4}",
                        seg[0][0], seg[0][1], seg[1][0], seg[1][1]
                    ));
                }
                lines.push(format!(
                    "$$HATCHES/1,{},{}",
                    layer.hatches_mm.len(),
                    flat.join(",")
                ));
            }
        }

        lines.push("$$GEOMETRYEND".to_owned());
        lines.join("\n") + "\n"
    }

    /// Render a single sliced Z-layer as an `.svg` vector preview for CAM inspection.
    pub fn layer_to_svg(&self, layer_index: usize) -> Result<String, String> {
        let Some(layer) = self.layers.get(layer_index) else {
            return Err(format!(
                "Layer index {layer_index} out of range (len={})",
                self.layers.len()
            ));
        };

        let w = (self.x_max_mm - self.x_min_mm).max(5.0);
        let h = (self.y_max_mm - self.y_min_mm).max(5.0);
        let pad = 2.0_f32;
        let vb_x = self.x_min_mm - pad;
        let vb_y = self.y_min_mm - pad;
        let vb_w = w + 2.0 * pad;
        let vb_h = h + 2.0 * pad;

        let mut s = String::with_capacity(8192);
        s.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        s.push_str(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{:.3} {:.3} {:.3} {:.3}\" width=\"900\" height=\"900\">\n",
            vb_x, vb_y, vb_w, vb_h
        ));
        s.push_str(&format!(
            "  <rect x=\"{:.3}\" y=\"{:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"#0A0A0A\"/>\n",
            vb_x, vb_y, vb_w, vb_h
        ));
        s.push_str(&format!(
            "  <g id=\"layer_{}\" data-z-mm=\"{:.4}\" data-hatch-deg=\"{:.2}\">\n",
            layer.layer_index, layer.z_mm, layer.hatch_angle_deg
        ));

        for seg in &layer.hatches_mm {
            s.push_str(&format!(
                "    <line x1=\"{:.3}\" y1=\"{:.3}\" x2=\"{:.3}\" y2=\"{:.3}\" stroke=\"#EF4444\" stroke-width=\"0.08\" stroke-opacity=\"0.8\"/>\n",
                seg[0][0], seg[0][1], seg[1][0], seg[1][1]
            ));
        }

        let poly_str = |pts: &[[f32; 2]]| -> String {
            pts.iter()
                .map(|p| format!("{:.3},{:.3}", p[0], p[1]))
                .collect::<Vec<String>>()
                .join(" ")
        };

        for poly in &layer.secondary_contours_mm {
            s.push_str(&format!(
                "    <polygon points=\"{}\" fill=\"none\" stroke=\"#F59E0B\" stroke-width=\"0.10\"/>\n",
                poly_str(poly)
            ));
        }
        for poly in &layer.inner_contours_mm {
            s.push_str(&format!(
                "    <polygon points=\"{}\" fill=\"none\" stroke=\"#38BDF8\" stroke-width=\"0.14\"/>\n",
                poly_str(poly)
            ));
        }
        for poly in &layer.outer_contours_mm {
            s.push_str(&format!(
                "    <polygon points=\"{}\" fill=\"none\" stroke=\"#10B981\" stroke-width=\"0.16\"/>\n",
                poly_str(poly)
            ));
        }
        s.push_str("  </g>\n</svg>\n");
        Ok(s)
    }

    /// Export 3D polyline/hatch segments in coherent SI meters for Viewport 3D overlay.
    pub fn to_3d_segments_m(&self) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let mut contour_segs = Vec::new();
        let mut hatch_segs = Vec::new();

        for layer in &self.layers {
            let z_m = layer.z_mm * 1.0e-3;
            for poly in layer
                .outer_contours_mm
                .iter()
                .chain(layer.inner_contours_mm.iter())
                .chain(layer.secondary_contours_mm.iter())
            {
                for i in 0..poly.len() {
                    let j = (i + 1) % poly.len();
                    contour_segs.push([poly[i][0] * 1.0e-3, poly[i][1] * 1.0e-3, z_m]);
                    contour_segs.push([poly[j][0] * 1.0e-3, poly[j][1] * 1.0e-3, z_m]);
                }
            }
            for seg in &layer.hatches_mm {
                hatch_segs.push([seg[0][0] * 1.0e-3, seg[0][1] * 1.0e-3, z_m]);
                hatch_segs.push([seg[1][0] * 1.0e-3, seg[1][1] * 1.0e-3, z_m]);
            }
        }
        (contour_segs, hatch_segs)
    }
}
