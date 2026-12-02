use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;

use super::sparse_grid::{BRICK_DIM, BRICK_VOXELS, SparseFieldData, linear_idx};

type FloatBrickMap = FxHashMap<[i32; 3], Box<[f32; BRICK_VOXELS]>>;
type MaskBrickMap = FxHashMap<[i32; 3], Box<[u8; BRICK_VOXELS]>>;

struct ExpandedEikonal {
    bricks: FloatBrickMap,
    interior_bricks: FxHashSet<[i32; 3]>,
    bbox_min_m: Vec3,
    bbox_max_m: Vec3,
}

const SWEEP_SIGNS: [(i32, i32, i32); 8] = [
    (1, 1, 1),
    (-1, 1, 1),
    (1, -1, 1),
    (-1, -1, 1),
    (1, 1, -1),
    (-1, 1, -1),
    (1, -1, -1),
    (-1, -1, -1),
];

const NBR_OFFSETS: [(i32, i32, i32); 6] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
];

/// Exact 3D Godunov upwind quadratic update for the Eikonal equation |grad(phi)| = 1.
#[inline]
pub fn solve_godunov_3d(a_in: f32, b_in: f32, c_in: f32, h: f32) -> f32 {
    let mut vals = [a_in, b_in, c_in];
    if vals[0] > vals[1] {
        vals.swap(0, 1);
    }
    if vals[1] > vals[2] {
        vals.swap(1, 2);
    }
    if vals[0] > vals[1] {
        vals.swap(0, 1);
    }
    let a = vals[0];
    let b = vals[1];
    let c = vals[2];

    let d1 = a + h;
    if d1 <= b {
        return d1;
    }

    let diff_ab = a - b;
    let disc2 = (2.0 * h * h - diff_ab * diff_ab).max(0.0);
    let d2 = 0.5 * (a + b + disc2.sqrt());
    if d2 <= c {
        return d2;
    }

    let sum3 = a + b + c;
    let sq_diffs = (a - b) * (a - b) + (b - c) * (b - c) + (c - a) * (c - a);
    let disc3 = (3.0 * h * h - sq_diffs).max(0.0);
    (sum3 + disc3.sqrt()) / 3.0
}

#[inline]
fn read_voxel_with_inf(
    bricks: &FxHashMap<[i32; 3], Box<[f32; BRICK_VOXELS]>>,
    interior_bricks: &FxHashSet<[i32; 3]>,
    gx: i32,
    gy: i32,
    gz: i32,
    inf_dist: f32,
) -> f32 {
    let dim = BRICK_DIM as i32;
    let coord = [gx.div_euclid(dim), gy.div_euclid(dim), gz.div_euclid(dim)];
    if let Some(arr) = bricks.get(&coord) {
        let lx = gx.rem_euclid(dim) as usize;
        let ly = gy.rem_euclid(dim) as usize;
        let lz = gz.rem_euclid(dim) as usize;
        arr[linear_idx(lx, ly, lz)]
    } else if interior_bricks.contains(&coord) {
        -inf_dist
    } else {
        inf_dist
    }
}

#[inline]
fn axis_indices(dir: i32) -> [usize; BRICK_DIM] {
    if dir >= 0 {
        [0, 1, 2, 3, 4, 5, 6, 7]
    } else {
        [7, 6, 5, 4, 3, 2, 1, 0]
    }
}

/// Build sub-voxel frozen zero-crossing anchors and initial signed distance buffers.
fn init_anchors_and_distances(
    bricks: &FloatBrickMap,
    interior_bricks: &FxHashSet<[i32; 3]>,
    h: f32,
    inf_dist: f32,
) -> (FloatBrickMap, MaskBrickMap) {
    type AnchorBrick = ([i32; 3], Box<[f32; BRICK_VOXELS]>, Box<[u8; BRICK_VOXELS]>);
    let dim = BRICK_DIM as i32;
    let results: Vec<AnchorBrick> = bricks
        .par_iter()
        .map(|(&coord, raw)| {
            let mut dist = Box::new([inf_dist; BRICK_VOXELS]);
            let mut frozen = Box::new([0_u8; BRICK_VOXELS]);

            for lx in 0..BRICK_DIM {
                let gx = coord[0] * dim + (lx as i32);
                for ly in 0..BRICK_DIM {
                    let gy = coord[1] * dim + (ly as i32);
                    for lz in 0..BRICK_DIM {
                        let gz = coord[2] * dim + (lz as i32);
                        let idx = linear_idx(lx, ly, lz);
                        let phi0 = raw[idx];
                        let sign = if phi0 < 0.0 { -1.0_f32 } else { 1.0_f32 };

                        let mut inv_d2 = 0.0_f32;
                        let mut is_anchor = false;

                        for &(ox, oy, oz) in &NBR_OFFSETS {
                            let nx = gx + ox;
                            let ny = gy + oy;
                            let nz = gz + oz;
                            let nbx = nx.div_euclid(dim);
                            let nby = ny.div_euclid(dim);
                            let nbz = nz.div_euclid(dim);
                            let n_coord = [nbx, nby, nbz];

                            let phi_n = if n_coord == coord {
                                raw[linear_idx(
                                    nx.rem_euclid(dim) as usize,
                                    ny.rem_euclid(dim) as usize,
                                    nz.rem_euclid(dim) as usize,
                                )]
                            } else {
                                read_voxel_with_inf(
                                    bricks,
                                    interior_bricks,
                                    nx,
                                    ny,
                                    nz,
                                    inf_dist,
                                )
                            };

                            if (phi0 < 0.0) != (phi_n < 0.0) || phi0 == 0.0 {
                                is_anchor = true;
                                if phi0 == 0.0 {
                                    inv_d2 = f32::INFINITY;
                                    break;
                                }
                                let denom = (phi0.abs() + phi_n.abs()).max(1.0e-12);
                                let d_axis = (h * (phi0.abs() / denom)).clamp(1.0e-6 * h, h);
                                inv_d2 += 1.0 / (d_axis * d_axis);
                            }
                        }

                        if is_anchor {
                            frozen[idx] = 1;
                            let d_sub = if inv_d2.is_infinite() {
                                0.0
                            } else {
                                (1.0 / inv_d2.sqrt()).min(h)
                            };
                            dist[idx] = sign * d_sub;
                        } else {
                            dist[idx] = sign * inf_dist;
                        }
                    }
                }
            }

            (coord, dist, frozen)
        })
        .collect();

    let mut out_dist = FxHashMap::with_capacity_and_hasher(results.len(), Default::default());
    let mut out_frozen = FxHashMap::with_capacity_and_hasher(results.len(), Default::default());
    for (coord, dist, frozen) in results {
        out_dist.insert(coord, dist);
        out_frozen.insert(coord, frozen);
    }
    (out_dist, out_frozen)
}

/// Run parallel Fast Sweeping iterations over `dist` using diagonal brick hyperplanes.
fn run_fast_sweeping(
    dist: &mut FxHashMap<[i32; 3], Box<[f32; BRICK_VOXELS]>>,
    frozen: &FxHashMap<[i32; 3], Box<[u8; BRICK_VOXELS]>>,
    interior_bricks: &FxHashSet<[i32; 3]>,
    h: f32,
    inf_dist: f32,
    max_iters: usize,
) {
    let dim = BRICK_DIM as i32;
    let all_coords: Vec<[i32; 3]> = dist.keys().copied().collect();
    let tol = 1.0e-5 * h;

    for _iter in 0..max_iters {
        let mut max_delta = 0.0_f32;

        for &(sx, sy, sz) in &SWEEP_SIGNS {
            let mut hyperplanes: BTreeMap<i32, Vec<[i32; 3]>> = BTreeMap::new();
            for &coord in &all_coords {
                let key = sx * coord[0] + sy * coord[1] + sz * coord[2];
                hyperplanes.entry(key).or_default().push(coord);
            }

            let ix_order = axis_indices(sx);
            let iy_order = axis_indices(sy);
            let iz_order = axis_indices(sz);

            for (_plane_key, plane_coords) in hyperplanes {
                type PlaneBrick<'a> = ([i32; 3], Box<[f32; BRICK_VOXELS]>, &'a [u8; BRICK_VOXELS]);
                let mut extracted: Vec<PlaneBrick<'_>> =
                    Vec::with_capacity(plane_coords.len());

                for coord in plane_coords {
                    if let (Some(b), Some(f)) = (dist.remove(&coord), frozen.get(&coord)) {
                        extracted.push((coord, b, f.as_ref()));
                    }
                }

                let updated: Vec<([i32; 3], Box<[f32; BRICK_VOXELS]>, f32)> = extracted
                    .into_par_iter()
                    .map(|(coord, mut brick, fmask)| {
                        let mut local_max_delta = 0.0_f32;

                        let sample_local_or_global =
                            |b_self: &[f32; BRICK_VOXELS], gx: i32, gy: i32, gz: i32| -> f32 {
                                let bx = gx.div_euclid(dim);
                                let by = gy.div_euclid(dim);
                                let bz = gz.div_euclid(dim);
                                if [bx, by, bz] == coord {
                                    let lx = gx.rem_euclid(dim) as usize;
                                    let ly = gy.rem_euclid(dim) as usize;
                                    let lz = gz.rem_euclid(dim) as usize;
                                    b_self[linear_idx(lx, ly, lz)]
                                } else {
                                    read_voxel_with_inf(
                                        dist,
                                        interior_bricks,
                                        gx,
                                        gy,
                                        gz,
                                        inf_dist,
                                    )
                                }
                            };

                        for &lx in &ix_order {
                            let gx = coord[0] * dim + (lx as i32);
                            for &ly in &iy_order {
                                let gy = coord[1] * dim + (ly as i32);
                                for &lz in &iz_order {
                                    let idx = linear_idx(lx, ly, lz);
                                    if fmask[idx] != 0 {
                                        continue;
                                    }
                                    let gz = coord[2] * dim + (lz as i32);
                                    let cur = brick[idx];
                                    let sign = if cur < 0.0 { -1.0_f32 } else { 1.0_f32 };

                                    let xm = sample_local_or_global(&brick, gx - 1, gy, gz).abs();
                                    let xp = sample_local_or_global(&brick, gx + 1, gy, gz).abs();
                                    let ym = sample_local_or_global(&brick, gx, gy - 1, gz).abs();
                                    let yp = sample_local_or_global(&brick, gx, gy + 1, gz).abs();
                                    let zm = sample_local_or_global(&brick, gx, gy, gz - 1).abs();
                                    let zp = sample_local_or_global(&brick, gx, gy, gz + 1).abs();

                                    let ax = xm.min(xp);
                                    let ay = ym.min(yp);
                                    let az = zm.min(zp);

                                    let cand = solve_godunov_3d(ax, ay, az, h);
                                    if cand < cur.abs() {
                                        let delta = (cur.abs() - cand).abs();
                                        if delta > local_max_delta {
                                            local_max_delta = delta;
                                        }
                                        brick[idx] = sign * cand;
                                    }
                                }
                            }
                        }

                        (coord, brick, local_max_delta)
                    })
                    .collect();

                for (coord, brick, delta) in updated {
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    dist.insert(coord, brick);
                }
            }
        }

        if max_delta < tol {
            break;
        }
    }
}

/// Re-initialize an existing `SparseFieldData` in-place (returning a new field) using the
/// parallel 3D Godunov Fast Sweeping solver so `|grad(phi)| -> 1.0` across the narrow band.
pub fn reinitialize_eikonal(field: &SparseFieldData, max_iters: usize) -> SparseFieldData {
    let h = field.voxel_size_m;
    let inf_dist = (field.bbox_max_m - field.bbox_min_m).length().max(10.0 * h) + 8.0 * h;
    let (mut dist, frozen) =
        init_anchors_and_distances(&field.bricks, &field.interior_bricks, h, inf_dist);

    run_fast_sweeping(
        &mut dist,
        &frozen,
        &field.interior_bricks,
        h,
        inf_dist,
        max_iters.max(1),
    );

    // Clamp values far from interface softly to preserve finite narrow-band behavior.
    let clamp_lim = field.narrow_band_m * 2.0;
    dist.par_iter_mut().for_each(|(_, brick)| {
        for v in brick.iter_mut() {
            *v = v.clamp(-clamp_lim, clamp_lim);
        }
    });

    SparseFieldData {
        voxel_size_mm: field.voxel_size_mm,
        voxel_size_m: field.voxel_size_m,
        narrow_band_m: field.narrow_band_m,
        bbox_min_m: field.bbox_min_m,
        bbox_max_m: field.bbox_max_m,
        bricks: dist,
        interior_bricks: field.interior_bricks.clone(),
        interior_brick_count: field.interior_brick_count,
        total_domain_bricks: field.total_domain_bricks,
        build_elapsed_ms: field.build_elapsed_ms,
    }
}

/// Compute the mean unnormalized finite-difference gradient norm `|grad(phi)|` across
/// near-surface active voxels whose 6-neighbors are all present in active bricks.
pub fn mean_surface_gradient_norm(field: &SparseFieldData) -> f64 {
    let dim = BRICK_DIM as i32;
    let h = field.voxel_size_m;
    let band = 1.5 * h;

    let (sum, count): (f64, usize) = field
        .bricks
        .par_iter()
        .map(|(&coord, brick)| {
            let mut local_sum = 0.0_f64;
            let mut local_count = 0_usize;

            for lx in 0..BRICK_DIM {
                let gx = coord[0] * dim + (lx as i32);
                for ly in 0..BRICK_DIM {
                    let gy = coord[1] * dim + (ly as i32);
                    for lz in 0..BRICK_DIM {
                        let gz = coord[2] * dim + (lz as i32);
                        let phi = brick[linear_idx(lx, ly, lz)];
                        if phi.abs() > band {
                            continue;
                        }

                        // Require all 6 axial neighbors to live in active bricks for valid CD.
                        let check_active = |nx: i32, ny: i32, nz: i32| -> Option<f32> {
                            let nc = [nx.div_euclid(dim), ny.div_euclid(dim), nz.div_euclid(dim)];
                            field.bricks.get(&nc).map(|arr| {
                                arr[linear_idx(
                                    nx.rem_euclid(dim) as usize,
                                    ny.rem_euclid(dim) as usize,
                                    nz.rem_euclid(dim) as usize,
                                )]
                            })
                        };

                        if let (
                            Some(xp),
                            Some(xm),
                            Some(yp),
                            Some(ym),
                            Some(zp),
                            Some(zm),
                        ) = (
                            check_active(gx + 1, gy, gz),
                            check_active(gx - 1, gy, gz),
                            check_active(gx, gy + 1, gz),
                            check_active(gx, gy - 1, gz),
                            check_active(gx, gy, gz + 1),
                            check_active(gx, gy, gz - 1),
                        ) {
                            let inv_2h = 0.5 / h;
                            let gx_d = (xp - xm) * inv_2h;
                            let gy_d = (yp - ym) * inv_2h;
                            let gz_d = (zp - zm) * inv_2h;
                            let norm = (gx_d * gx_d + gy_d * gy_d + gz_d * gz_d).sqrt();
                            local_sum += f64::from(norm);
                            local_count += 1;
                        }
                    }
                }
            }

            (local_sum, local_count)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}

/// Expand the sparse brick band outward/inward from the zero isosurface and run Fast Sweeping
/// so Eikonal distances are valid over `[min_depth_m, max_height_m]`.
fn expand_and_solve_eikonal(
    field: &SparseFieldData,
    expand_outward_m: f32,
    expand_inward_m: f32,
    max_iters: usize,
) -> ExpandedEikonal {
    let h = field.voxel_size_m;
    let brick_span = (BRICK_DIM as f32) * h;
    let inf_dist = (field.bbox_max_m - field.bbox_min_m).length()
        + expand_outward_m.max(0.0)
        + expand_inward_m.max(0.0)
        + 10.0 * brick_span;

    let (mut dist, mut frozen) =
        init_anchors_and_distances(&field.bricks, &field.interior_bricks, h, inf_dist);

    let out_shells = if expand_outward_m > 0.0 {
        ((expand_outward_m + field.narrow_band_m) / brick_span).ceil() as i32 + 1
    } else {
        0
    };
    let in_shells = if expand_inward_m > 0.0 {
        ((expand_inward_m + field.narrow_band_m) / brick_span).ceil() as i32 + 1
    } else {
        0
    };

    let active_seeds: Vec<[i32; 3]> = dist.keys().copied().collect();
    let mut interior = field.interior_bricks.clone();

    // Dilate into exterior bricks if expanding outward.
    if out_shells > 0 {
        let mut frontier: FxHashSet<[i32; 3]> = active_seeds.iter().copied().collect();
        for _ in 0..out_shells {
            let mut next_frontier = FxHashSet::default();
            for c in &frontier {
                for &(ox, oy, oz) in &NBR_OFFSETS {
                    let nc = [c[0] + ox, c[1] + oy, c[2] + oz];
                    if !dist.contains_key(&nc) && !interior.contains(&nc) {
                        dist.insert(nc, Box::new([inf_dist; BRICK_VOXELS]));
                        frozen.insert(nc, Box::new([0_u8; BRICK_VOXELS]));
                        next_frontier.insert(nc);
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
    }

    // Dilate into interior bricks if moving inward.
    if in_shells > 0 {
        let mut frontier: FxHashSet<[i32; 3]> = active_seeds.iter().copied().collect();
        for _ in 0..in_shells {
            let mut next_frontier = FxHashSet::default();
            for c in &frontier {
                for &(ox, oy, oz) in &NBR_OFFSETS {
                    let nc = [c[0] + ox, c[1] + oy, c[2] + oz];
                    if interior.remove(&nc) && !dist.contains_key(&nc) {
                        dist.insert(nc, Box::new([-inf_dist; BRICK_VOXELS]));
                        frozen.insert(nc, Box::new([0_u8; BRICK_VOXELS]));
                        next_frontier.insert(nc);
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
    }

    run_fast_sweeping(
        &mut dist,
        &frozen,
        &interior,
        h,
        inf_dist,
        max_iters.max(4),
    );

    let pad = expand_outward_m.max(0.0);
    let new_min = field.bbox_min_m - Vec3::splat(pad);
    let new_max = field.bbox_max_m + Vec3::splat(pad);

    ExpandedEikonal {
        bricks: dist,
        interior_bricks: interior,
        bbox_min_m: new_min,
        bbox_max_m: new_max,
    }
}

/// Prune swept distance bricks relative to the zero isosurface, retaining any brick within the
/// narrow band or adjacent to a sign change across a brick boundary.
fn prune_to_narrow_band(
    template: &SparseFieldData,
    mut candidate_bricks: FloatBrickMap,
    mut interior_bricks: FxHashSet<[i32; 3]>,
    bbox_min_m: Vec3,
    bbox_max_m: Vec3,
) -> SparseFieldData {
    let narrow_band_m = template.narrow_band_m;
    // Classify each candidate brick first in parallel.
    let classified: Vec<([i32; 3], bool, bool)> = candidate_bricks
        .par_iter()
        .map(|(&coord, brick)| {
            let mut has_neg = false;
            let mut has_pos = false;
            let mut min_abs = f32::INFINITY;
            let mut min_val = f32::INFINITY;

            for &v in brick.iter() {
                if v < 0.0 {
                    has_neg = true;
                } else {
                    has_pos = true;
                }
                let av = v.abs();
                if av < min_abs {
                    min_abs = av;
                }
                if v < min_val {
                    min_val = v;
                }
            }

            let keep_active = (has_neg && has_pos) || min_abs <= narrow_band_m;
            let is_deep_interior = !keep_active && min_val < 0.0;
            (coord, keep_active, is_deep_interior)
        })
        .collect();

    // Preserve any brick bordering a sign change at a brick face so Dual Contouring never cuts
    // across missing bricks.
    let mut keep_set: FxHashSet<[i32; 3]> = FxHashSet::default();
    let mut deep_interior_set: FxHashSet<[i32; 3]> = FxHashSet::default();
    for (coord, keep_active, is_deep_int) in classified {
        if keep_active {
            keep_set.insert(coord);
        } else if is_deep_int {
            deep_interior_set.insert(coord);
        }
    }

    let mut active_bricks =
        FxHashMap::with_capacity_and_hasher(keep_set.len(), Default::default());
    for coord in keep_set {
        if let Some(b) = candidate_bricks.remove(&coord) {
            active_bricks.insert(coord, b);
        }
    }
    for coord in deep_interior_set {
        interior_bricks.insert(coord);
    }

    let voxel_size_m = template.voxel_size_m;
    let brick_span = (BRICK_DIM as f32) * voxel_size_m;
    let total_domain_bricks = if brick_span > 0.0 {
        let nx = ((bbox_max_m.x - bbox_min_m.x) / brick_span).ceil().max(1.0) as usize;
        let ny = ((bbox_max_m.y - bbox_min_m.y) / brick_span).ceil().max(1.0) as usize;
        let nz = ((bbox_max_m.z - bbox_min_m.z) / brick_span).ceil().max(1.0) as usize;
        nx * ny * nz
    } else {
        1
    };

    let interior_brick_count = interior_bricks.len();
    SparseFieldData {
        voxel_size_mm: template.voxel_size_mm,
        voxel_size_m,
        narrow_band_m,
        bbox_min_m,
        bbox_max_m,
        bricks: active_bricks,
        interior_bricks,
        interior_brick_count,
        total_domain_bricks,
        build_elapsed_ms: template.build_elapsed_ms,
    }
}

/// Apply an exact morphological wall offset `delta_mm` (`> 0` expands outward, `< 0` erodes inward)
/// by Eikonal re-initialization and signed distance shifting `phi_new = phi_eikonal - delta_m`.
pub fn offset_shell(field: &SparseFieldData, delta_mm: f32) -> SparseFieldData {
    let delta_m = delta_mm * 1.0e-3;
    if delta_m.abs() < 1.0e-9 {
        return reinitialize_eikonal(field, 4);
    }

    let expand_out = if delta_m > 0.0 { delta_m } else { 0.0 };
    let expand_in = if delta_m < 0.0 { -delta_m } else { 0.0 };

    let mut solved = expand_and_solve_eikonal(field, expand_out, expand_in, 4);

    solved.bricks.par_iter_mut().for_each(|(_, brick)| {
        for v in brick.iter_mut() {
            *v -= delta_m;
        }
    });

    prune_to_narrow_band(
        field,
        solved.bricks,
        solved.interior_bricks,
        solved.bbox_min_m,
        solved.bbox_max_m,
    )
}

/// Carve an exact hollow pressure-bearing shell of thickness `wall_thickness_mm` from a solid SDF:
/// keeps outer wall at `phi = 0` and creates inner cavity at `phi = -wall_thickness_m` via
/// `phi_hollow = max(phi_eikonal, -(phi_eikonal + wall_thickness_m))`.
pub fn hollow_body(field: &SparseFieldData, wall_thickness_mm: f32) -> SparseFieldData {
    let t_m = wall_thickness_mm.max(0.05) * 1.0e-3;

    // Need valid Eikonal distances from outer surface inward past `wall_thickness_m + narrow_band`.
    let mut solved = expand_and_solve_eikonal(field, 0.0, t_m, 4);

    solved.bricks.par_iter_mut().for_each(|(_, brick)| {
        for v in brick.iter_mut() {
            let phi_outer = *v;
            let phi_inner = -(phi_outer + t_m);
            *v = phi_outer.max(phi_inner);
        }
    });

    // Any brick that remained unexpanded in `interior` is deeper than `t_m + narrow_band`
    // inside the original solid — i.e., inside the hollow EMPTY cavity (`phi > 0`), NOT solid!
    let empty_interior_set = FxHashSet::default();

    prune_to_narrow_band(
        field,
        solved.bricks,
        empty_interior_set,
        solved.bbox_min_m,
        solved.bbox_max_m,
    )
}
