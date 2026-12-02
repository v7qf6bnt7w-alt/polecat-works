use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::collections::VecDeque;
use std::time::Instant;

use super::dual_contour::ExtractedMeshData;
use super::sparse_grid::{BRICK_DIM, BRICK_VOXELS, SparseFieldData, linear_idx};

const VOXEL_UNVISITED_EMPTY: u8 = 0;
const VOXEL_REACHABLE_EMPTY: u8 = 1;
const VOXEL_SOLID: u8 = 2;

const BRICK_EMPTY_UNVISITED: u8 = 0;
const BRICK_EMPTY_REACHABLE: u8 = 1;
const BRICK_DEEP_SOLID: u8 = 2;
const BRICK_ACTIVE: u8 = 3;

/// Comprehensive printability & manufacturability diagnostics computed directly from `SparseField`.
#[derive(Clone, Debug)]
pub struct SdfDfmReportData {
    pub overhang_area_pct: f64,
    pub total_surface_area_mm2: f64,
    pub overhang_area_mm2: f64,
    pub max_overhang_angle_deg_observed: f64,
    pub overhang_threshold_deg: f32,
    pub min_wall_thickness_mm: f64,
    pub p01_wall_thickness_mm: f64,
    pub thin_wall_area_pct: f64,
    pub min_wall_threshold_mm: f32,
    pub min_wall_location_m: [f32; 3],
    pub wall_samples_evaluated: usize,
    pub has_trapped_powder: bool,
    pub trapped_pocket_count: usize,
    pub trapped_void_voxel_count: usize,
    pub trapped_void_volume_mm3: f64,
    pub exterior_reachable_void_fraction: f64,
    pub trapped_pocket_centroids_m: Vec<[f32; 3]>,
    pub passed: bool,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug)]
struct SurfaceEdgeSample {
    pos: Vec3,
    normal: Vec3,
    area_m2: f64,
    build_proj: f32,
}

#[inline]
fn voxel_pos(gx: i32, gy: i32, gz: i32, h: f32) -> Vec3 {
    Vec3::new(
        (gx as f32 + 0.5) * h,
        (gy as f32 + 0.5) * h,
        (gz as f32 + 0.5) * h,
    )
}

/// Collect sign-changing zero-crossing surface samples with Cauchy-Crofton area weights in parallel.
fn collect_surface_samples(field: &SparseFieldData, build_dir: Vec3) -> Vec<SurfaceEdgeSample> {
    let h = field.voxel_size_m;
    let h2 = f64::from(h) * f64::from(h);
    let dim = BRICK_DIM as i32;

    let batches: Vec<Vec<SurfaceEdgeSample>> = field
        .bricks
        .par_iter()
        .map(|(&coord, brick)| {
            let mut local = Vec::new();
            let base_x = coord[0] * dim;
            let base_y = coord[1] * dim;
            let base_z = coord[2] * dim;

            let mut maybe_add = |u: [i32; 3], phi_u: f32, v: [i32; 3], phi_v: f32| {
                if (phi_u < 0.0) == (phi_v < 0.0) {
                    return;
                }
                let t = (phi_u.abs() / (phi_u.abs() + phi_v.abs()).max(1.0e-12))
                    .clamp(1.0e-5, 1.0 - 1.0e-5);
                let pu = voxel_pos(u[0], u[1], u[2], h);
                let pv = voxel_pos(v[0], v[1], v[2], h);
                let p_cross = pu.lerp(pv, t);
                let g = field.gradient(p_cross);
                let glen = g.length();
                if glen <= 1.0e-6 {
                    return;
                }
                let n = g / glen;
                let l1 = f64::from(n.x.abs() + n.y.abs() + n.z.abs()).max(1.0);
                local.push(SurfaceEdgeSample {
                    pos: p_cross,
                    normal: n,
                    area_m2: h2 / l1,
                    build_proj: p_cross.dot(build_dir),
                });
            };

            let nbr_x_neg = field.bricks.contains_key(&[coord[0] - 1, coord[1], coord[2]]);
            let nbr_y_neg = field.bricks.contains_key(&[coord[0], coord[1] - 1, coord[2]]);
            let nbr_z_neg = field.bricks.contains_key(&[coord[0], coord[1], coord[2] - 1]);

            for lx in 0..BRICK_DIM {
                let gx = base_x + (lx as i32);
                for ly in 0..BRICK_DIM {
                    let gy = base_y + (ly as i32);
                    for lz in 0..BRICK_DIM {
                        let gz = base_z + (lz as i32);
                        let phi_u = brick[linear_idx(lx, ly, lz)];

                        let phi_px = if lx + 1 < BRICK_DIM {
                            brick[linear_idx(lx + 1, ly, lz)]
                        } else {
                            field.voxel_value(gx + 1, gy, gz)
                        };
                        maybe_add([gx, gy, gz], phi_u, [gx + 1, gy, gz], phi_px);

                        let phi_py = if ly + 1 < BRICK_DIM {
                            brick[linear_idx(lx, ly + 1, lz)]
                        } else {
                            field.voxel_value(gx, gy + 1, gz)
                        };
                        maybe_add([gx, gy, gz], phi_u, [gx, gy + 1, gz], phi_py);

                        let phi_pz = if lz + 1 < BRICK_DIM {
                            brick[linear_idx(lx, ly, lz + 1)]
                        } else {
                            field.voxel_value(gx, gy, gz + 1)
                        };
                        maybe_add([gx, gy, gz], phi_u, [gx, gy, gz + 1], phi_pz);

                        if lx == 0 && !nbr_x_neg {
                            let phi_nx = field.voxel_value(gx - 1, gy, gz);
                            maybe_add([gx - 1, gy, gz], phi_nx, [gx, gy, gz], phi_u);
                        }
                        if ly == 0 && !nbr_y_neg {
                            let phi_ny = field.voxel_value(gx, gy - 1, gz);
                            maybe_add([gx, gy - 1, gz], phi_ny, [gx, gy, gz], phi_u);
                        }
                        if lz == 0 && !nbr_z_neg {
                            let phi_nz = field.voxel_value(gx, gy, gz - 1);
                            maybe_add([gx, gy, gz - 1], phi_nz, [gx, gy, gz], phi_u);
                        }
                    }
                }
            }
            local
        })
        .collect();

    let total: usize = batches.iter().map(|b| b.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut b in batches {
        all.append(&mut b);
    }
    all
}

/// Evaluate LPBF build-angle overhang violations on `samples` relative to `build_dir`.
fn evaluate_overhang_from_samples(
    samples: &[SurfaceEdgeSample],
    build_dir: Vec3,
    max_overhang_angle_deg: f32,
    ignore_bottom_m: f32,
) -> (f64, f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let z_min = samples
        .par_iter()
        .map(|s| s.build_proj)
        .reduce(|| f32::INFINITY, f32::min);
    let base_cutoff = z_min + ignore_bottom_m.max(0.0);

    let (total_area_m2, overhang_area_m2, max_angle) = samples
        .par_iter()
        .map(|s| {
            let down = (-s.normal.dot(build_dir)).clamp(0.0, 1.0);
            let angle_deg = f64::from(down.asin().to_degrees());
            let mut oh_area = 0.0_f64;
            let mut obs_angle = 0.0_f64;
            if s.build_proj > base_cutoff && down > 1.0e-5 {
                obs_angle = angle_deg;
                if angle_deg >= f64::from(max_overhang_angle_deg) {
                    oh_area = s.area_m2;
                }
            }
            (s.area_m2, oh_area, obs_angle)
        })
        .reduce(
            || (0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2)),
        );

    let pct = if total_area_m2 > 1.0e-18 {
        (overhang_area_m2 / total_area_m2) * 100.0
    } else {
        0.0
    };
    (
        pct,
        total_area_m2 * 1.0e6,
        overhang_area_m2 * 1.0e6,
        max_angle,
    )
}

/// Ray-march inward along `-n` across walls/ribs to measure minimum opposing-face thickness.
fn evaluate_wall_thickness(
    field: &SparseFieldData,
    samples: &[SurfaceEdgeSample],
    min_wall_mm: f32,
) -> (f64, f64, f64, [f32; 3], usize) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, [0.0, 0.0, 0.0], 0);
    }

    let h = field.voxel_size_m;
    let max_ray_m = ((min_wall_mm * 1.0e-3) * 12.0).max(0.015);
    let step_max = (0.75 * field.narrow_band_m).max(0.5 * h);
    let step_min = 0.25 * h;

    let stride = (samples.len() / 24_000).max(1);
    let hits: Vec<(f32, f64, [f32; 3])> = samples
        .par_iter()
        .enumerate()
        .filter(|(idx, _)| idx % stride == 0)
        .filter_map(|(_, s)| {
            let dir = -s.normal;
            // Verify we enter solid when stepping inward cleanly past zero-crossing jitter.
            let mut t = 0.45 * h;
            let mut phi = field.sample(s.pos + dir * t);

            let t_hit = if phi >= 0.0 {
                // Ultra-thin sub-voxel wall (< 0.45*h): verify solid exists at 0.20*h first.
                let phi_tiny = field.sample(s.pos + dir * (0.20 * h));
                if phi_tiny >= 0.0 {
                    return None;
                }
                let mut lo = 0.20 * h;
                let mut hi = t;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    if field.sample(s.pos + dir * mid) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            } else {
                let mut t_prev = t;
                let mut exited = false;
                for _ in 0..160 {
                    let step = (-phi).clamp(step_min, step_max);
                    t_prev = t;
                    t += step;
                    if t > max_ray_m {
                        break;
                    }
                    phi = field.sample(s.pos + dir * t);
                    if phi >= 0.0 {
                        exited = true;
                        break;
                    }
                }
                if !exited {
                    return None;
                }
                let mut lo = t_prev;
                let mut hi = t;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    if field.sample(s.pos + dir * mid) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };

            let p_opp = s.pos + dir * t_hit;
            let n_opp = field.gradient(p_opp);
            // Filter out convex corners/grazing exits; keep true opposing-wall hits (>= 120 deg).
            if s.normal.dot(n_opp) > -0.50 {
                return None;
            }
            Some((t_hit * 1.0e3, s.area_m2, s.pos.to_array()))
        })
        .collect();

    if hits.is_empty() {
        return (
            f64::from(max_ray_m * 1.0e3),
            f64::from(max_ray_m * 1.0e3),
            0.0,
            [0.0, 0.0, 0.0],
            0,
        );
    }

    let mut min_t_mm = f32::INFINITY;
    let mut min_loc = [0.0_f32; 3];
    let mut total_w = 0.0_f64;
    let mut thin_w = 0.0_f64;
    let mut dists = Vec::with_capacity(hits.len());

    for &(t_mm, w, pos) in &hits {
        if t_mm < min_t_mm {
            min_t_mm = t_mm;
            min_loc = pos;
        }
        total_w += w;
        if t_mm < min_wall_mm {
            thin_w += w;
        }
        dists.push(t_mm);
    }

    dists.sort_unstable_by(|a, b| a.total_cmp(b));
    let p01_idx = ((dists.len() as f64) * 0.01) as usize;
    let p01_mm = f64::from(dists[p01_idx.min(dists.len() - 1)]);
    let thin_pct = if total_w > 1.0e-18 {
        (thin_w / total_w) * 100.0
    } else {
        0.0
    };

    (
        f64::from(min_t_mm),
        p01_mm,
        thin_pct,
        min_loc,
        hits.len(),
    )
}

#[derive(Default)]
struct BrickDomain {
    b0: [i32; 3],
    dims: [usize; 3],
    kinds: Vec<u8>,
    active_idx: Vec<usize>,
    active_coords: Vec<[i32; 3]>,
    active_states: Vec<[u8; BRICK_VOXELS]>,
}

impl BrickDomain {
    #[inline]
    fn idx(&self, bx: i32, by: i32, bz: i32) -> usize {
        let ix = (bx - self.b0[0]) as usize;
        let iy = (by - self.b0[1]) as usize;
        let iz = (bz - self.b0[2]) as usize;
        (ix * self.dims[1] + iy) * self.dims[2] + iz
    }

    #[inline]
    fn in_bounds(&self, bx: i32, by: i32, bz: i32) -> bool {
        bx >= self.b0[0]
            && by >= self.b0[1]
            && bz >= self.b0[2]
            && ((bx - self.b0[0]) as usize) < self.dims[0]
            && ((by - self.b0[1]) as usize) < self.dims[1]
            && ((bz - self.b0[2]) as usize) < self.dims[2]
    }
}

fn build_flood_domain(field: &SparseFieldData) -> Option<BrickDomain> {
    if field.bricks.is_empty() && field.interior_bricks.is_empty() {
        return None;
    }
    let mut bmin = [i32::MAX; 3];
    let mut bmax = [i32::MIN; 3];
    for c in field.bricks.keys().chain(field.interior_bricks.iter()) {
        for a in 0..3 {
            bmin[a] = bmin[a].min(c[a]);
            bmax[a] = bmax[a].max(c[a]);
        }
    }
    let b0 = [bmin[0] - 1, bmin[1] - 1, bmin[2] - 1];
    let dims = [
        (bmax[0] - bmin[0] + 3) as usize,
        (bmax[1] - bmin[1] + 3) as usize,
        (bmax[2] - bmin[2] + 3) as usize,
    ];
    let total = dims[0] * dims[1] * dims[2];
    let mut kinds = vec![BRICK_EMPTY_UNVISITED; total];
    let mut active_idx = vec![usize::MAX; total];
    let mut active_coords = Vec::with_capacity(field.bricks.len());
    let mut active_states = Vec::with_capacity(field.bricks.len());

    let idx_fn = |bx: i32, by: i32, bz: i32| -> usize {
        let ix = (bx - b0[0]) as usize;
        let iy = (by - b0[1]) as usize;
        let iz = (bz - b0[2]) as usize;
        (ix * dims[1] + iy) * dims[2] + iz
    };

    for &c in &field.interior_bricks {
        let gi = idx_fn(c[0], c[1], c[2]);
        kinds[gi] = BRICK_DEEP_SOLID;
    }

    // Initialize active brick voxel states in parallel.
    let active_built: Vec<([i32; 3], [u8; BRICK_VOXELS])> = field
        .bricks
        .par_iter()
        .map(|(&c, arr)| {
            let mut st = [VOXEL_SOLID; BRICK_VOXELS];
            for (i, &phi) in arr.iter().enumerate() {
                if phi > 0.0 {
                    st[i] = VOXEL_UNVISITED_EMPTY;
                }
            }
            (c, st)
        })
        .collect();

    for (a_id, (c, st)) in active_built.into_iter().enumerate() {
        let gi = idx_fn(c[0], c[1], c[2]);
        kinds[gi] = BRICK_ACTIVE;
        active_idx[gi] = a_id;
        active_coords.push(c);
        active_states.push(st);
    }

    Some(BrickDomain {
        b0,
        dims,
        kinds,
        active_idx,
        active_coords,
        active_states,
    })
}

#[inline]
fn mark_active_face_from_empty(state: &mut [u8; BRICK_VOXELS], axis: usize, fixed_val: usize) -> bool {
    let mut changed = false;
    for a in 0..BRICK_DIM {
        for b in 0..BRICK_DIM {
            let idx = match axis {
                0 => linear_idx(fixed_val, a, b),
                1 => linear_idx(a, fixed_val, b),
                _ => linear_idx(a, b, fixed_val),
            };
            if state[idx] == VOXEL_UNVISITED_EMPTY {
                state[idx] = VOXEL_REACHABLE_EMPTY;
                changed = true;
            }
        }
    }
    changed
}

/// Run 6-connected BFS inside a single dirty active brick and collect face exports to neighbors.
fn flood_active_brick(
    coord: [i32; 3],
    state: &mut [u8; BRICK_VOXELS],
) -> Vec<([i32; 3], usize)> {
    let mut q = [0_u16; BRICK_VOXELS];
    let mut head = 0_usize;
    let mut tail = 0_usize;
    let mut exports = Vec::new();

    for lx in 0..BRICK_DIM {
        for ly in 0..BRICK_DIM {
            for lz in 0..BRICK_DIM {
                let idx = linear_idx(lx, ly, lz);
                if state[idx] == VOXEL_REACHABLE_EMPTY {
                    q[tail] = idx as u16;
                    tail += 1;
                }
            }
        }
    }

    while head < tail {
        let idx = q[head] as usize;
        head += 1;
        let lx = idx >> 6;
        let ly = (idx >> 3) & 7;
        let lz = idx & 7;

        if lx > 0 {
            let ni = linear_idx(lx - 1, ly, lz);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0] - 1, coord[1], coord[2]], linear_idx(7, ly, lz)));
        }
        if lx + 1 < BRICK_DIM {
            let ni = linear_idx(lx + 1, ly, lz);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0] + 1, coord[1], coord[2]], linear_idx(0, ly, lz)));
        }

        if ly > 0 {
            let ni = linear_idx(lx, ly - 1, lz);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0], coord[1] - 1, coord[2]], linear_idx(lx, 7, lz)));
        }
        if ly + 1 < BRICK_DIM {
            let ni = linear_idx(lx, ly + 1, lz);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0], coord[1] + 1, coord[2]], linear_idx(lx, 0, lz)));
        }

        if lz > 0 {
            let ni = linear_idx(lx, ly, lz - 1);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0], coord[1], coord[2] - 1], linear_idx(lx, ly, 7)));
        }
        if lz + 1 < BRICK_DIM {
            let ni = linear_idx(lx, ly, lz + 1);
            if state[ni] == VOXEL_UNVISITED_EMPTY {
                state[ni] = VOXEL_REACHABLE_EMPTY;
                q[tail] = ni as u16;
                tail += 1;
            }
        } else {
            exports.push(([coord[0], coord[1], coord[2] + 1], linear_idx(lx, ly, 0)));
        }
    }

    exports
}

/// Flood-fill exterior empty space (`phi > 0`) to detect disconnected trapped powder pockets.
fn check_trapped_powder_connectivity(
    field: &SparseFieldData,
) -> (bool, usize, usize, f64, f64, Vec<[f32; 3]>) {
    let Some(mut dom) = build_flood_domain(field) else {
        return (false, 0, 0, 0.0, 1.0, Vec::new());
    };

    let [nx, ny, nz] = dom.dims;
    let [bx0, by0, bz0] = dom.b0;
    let mut empty_q: VecDeque<[i32; 3]> = VecDeque::new();
    let mut dirty_active: FxHashSet<usize> = FxHashSet::default();

    // Seed all boundary halo empty bricks around the padded bounding box.
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                if ix != 0 && ix + 1 != nx && iy != 0 && iy + 1 != ny && iz != 0 && iz + 1 != nz {
                    continue;
                }
                let gi = (ix * ny + iy) * nz + iz;
                if dom.kinds[gi] == BRICK_EMPTY_UNVISITED {
                    dom.kinds[gi] = BRICK_EMPTY_REACHABLE;
                    empty_q.push_back([bx0 + ix as i32, by0 + iy as i32, bz0 + iz as i32]);
                }
            }
        }
    }

    let dirs: [([i32; 3], usize, usize); 6] = [
        ([-1, 0, 0], 0, 7),
        ([1, 0, 0], 0, 0),
        ([0, -1, 0], 1, 7),
        ([0, 1, 0], 1, 0),
        ([0, 0, -1], 2, 7),
        ([0, 0, 1], 2, 0),
    ];

    while !empty_q.is_empty() || !dirty_active.is_empty() {
        while let Some(bc) = empty_q.pop_front() {
            for &(step, axis, face_coord) in &dirs {
                let nc = [bc[0] + step[0], bc[1] + step[1], bc[2] + step[2]];
                if !dom.in_bounds(nc[0], nc[1], nc[2]) {
                    continue;
                }
                let gi = dom.idx(nc[0], nc[1], nc[2]);
                match dom.kinds[gi] {
                    BRICK_EMPTY_UNVISITED => {
                        dom.kinds[gi] = BRICK_EMPTY_REACHABLE;
                        empty_q.push_back(nc);
                    }
                    BRICK_ACTIVE => {
                        let a_id = dom.active_idx[gi];
                        if mark_active_face_from_empty(&mut dom.active_states[a_id], axis, face_coord) {
                            dirty_active.insert(a_id);
                        }
                    }
                    _ => {}
                }
            }
        }

        if dirty_active.is_empty() {
            break;
        }

        let batch_ids: Vec<usize> = dirty_active.drain().collect();
        let extracted: Vec<(usize, [i32; 3], [u8; BRICK_VOXELS])> = batch_ids
            .iter()
            .map(|&a_id| (a_id, dom.active_coords[a_id], dom.active_states[a_id]))
            .collect();

        type SolvedBrickFlood = (usize, [u8; BRICK_VOXELS], Vec<([i32; 3], usize)>);
        let solved: Vec<SolvedBrickFlood> = extracted
            .into_par_iter()
            .map(|(a_id, coord, mut st)| {
                let exports = flood_active_brick(coord, &mut st);
                (a_id, st, exports)
            })
            .collect();

        for &(a_id, ref st, _) in &solved {
            dom.active_states[a_id] = *st;
        }
        for (_, _, exports) in solved {
            for (nc, v_idx) in exports {
                if !dom.in_bounds(nc[0], nc[1], nc[2]) {
                    continue;
                }
                let gi = dom.idx(nc[0], nc[1], nc[2]);
                match dom.kinds[gi] {
                    BRICK_EMPTY_UNVISITED => {
                        dom.kinds[gi] = BRICK_EMPTY_REACHABLE;
                        empty_q.push_back(nc);
                    }
                    BRICK_ACTIVE => {
                        let nbr_a = dom.active_idx[gi];
                        let nbr_st = &mut dom.active_states[nbr_a];
                        if nbr_st[v_idx] == VOXEL_UNVISITED_EMPTY {
                            nbr_st[v_idx] = VOXEL_REACHABLE_EMPTY;
                            dirty_active.insert(nbr_a);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Count reachable vs trapped void voxels and cluster connected trapped pockets.
    let mut reachable_voxels = 0_usize;
    let mut unvisited_active_voxels = 0_usize;
    let mut unvisited_empty_bricks = 0_usize;

    for &k in &dom.kinds {
        if k == BRICK_EMPTY_REACHABLE {
            reachable_voxels += BRICK_VOXELS;
        } else if k == BRICK_EMPTY_UNVISITED {
            unvisited_empty_bricks += 1;
        }
    }

    // Collect trapped component clusters over unvisited empty bricks + unvisited active voxels.
    let mut seen_active: Vec<Vec<bool>> = dom
        .active_states
        .iter()
        .map(|st| {
            let mut flags = vec![false; BRICK_VOXELS];
            for (i, &v) in st.iter().enumerate() {
                if v == VOXEL_REACHABLE_EMPTY {
                    reachable_voxels += 1;
                    flags[i] = true;
                } else if v == VOXEL_SOLID {
                    flags[i] = true;
                } else {
                    unvisited_active_voxels += 1;
                }
            }
            flags
        })
        .collect();

    let total_unvisited_voxels = unvisited_active_voxels + unvisited_empty_bricks * BRICK_VOXELS;
    let mut pocket_counts: Vec<usize> = Vec::new();
    let mut pocket_centroids: Vec<[f32; 3]> = Vec::new();

    if total_unvisited_voxels > 0 {
        let h = field.voxel_size_m;
        let dim = BRICK_DIM as i32;
        let mut seen_empty_brick = vec![false; dom.kinds.len()];
        let mut q_vox: VecDeque<(i32, i32, i32)> = VecDeque::new();
        let mut q_brick: VecDeque<[i32; 3]> = VecDeque::new();

        // Cluster unvisited empty bricks + connected unvisited active voxels first.
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let gi = (ix * ny + iy) * nz + iz;
                    if dom.kinds[gi] == BRICK_EMPTY_UNVISITED && !seen_empty_brick[gi] {
                        seen_empty_brick[gi] = true;
                        q_brick.push_back([bx0 + ix as i32, by0 + iy as i32, bz0 + iz as i32]);
                        let mut c_vox = 0_usize;
                        let mut sum_pos = glam::DVec3::ZERO;

                        while !q_brick.is_empty() || !q_vox.is_empty() {
                            while let Some(bc) = q_brick.pop_front() {
                                c_vox += BRICK_VOXELS;
                                let center = Vec3::new(
                                    ((bc[0] * dim) as f32 + 4.0) * h,
                                    ((bc[1] * dim) as f32 + 4.0) * h,
                                    ((bc[2] * dim) as f32 + 4.0) * h,
                                );
                                sum_pos += center.as_dvec3() * (BRICK_VOXELS as f64);

                                for &(step, axis, face_coord) in &dirs {
                                    let nc = [bc[0] + step[0], bc[1] + step[1], bc[2] + step[2]];
                                    if !dom.in_bounds(nc[0], nc[1], nc[2]) {
                                        continue;
                                    }
                                    let ngi = dom.idx(nc[0], nc[1], nc[2]);
                                    if dom.kinds[ngi] == BRICK_EMPTY_UNVISITED
                                        && !seen_empty_brick[ngi]
                                    {
                                        seen_empty_brick[ngi] = true;
                                        q_brick.push_back(nc);
                                    } else if dom.kinds[ngi] == BRICK_ACTIVE {
                                        let na = dom.active_idx[ngi];
                                        for a in 0..BRICK_DIM {
                                            for b in 0..BRICK_DIM {
                                                let (lx, ly, lz) = match axis {
                                                    0 => (face_coord, a, b),
                                                    1 => (a, face_coord, b),
                                                    _ => (a, b, face_coord),
                                                };
                                                let lidx = linear_idx(lx, ly, lz);
                                                if !seen_active[na][lidx] {
                                                    seen_active[na][lidx] = true;
                                                    q_vox.push_back((
                                                        nc[0] * dim + lx as i32,
                                                        nc[1] * dim + ly as i32,
                                                        nc[2] * dim + lz as i32,
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            while let Some((gx, gy, gz)) = q_vox.pop_front() {
                                c_vox += 1;
                                sum_pos += voxel_pos(gx, gy, gz, h).as_dvec3();
                                for &(dx, dy, dz) in &[
                                    (-1, 0, 0),
                                    (1, 0, 0),
                                    (0, -1, 0),
                                    (0, 1, 0),
                                    (0, 0, -1),
                                    (0, 0, 1),
                                ] {
                                    let nx_g = gx + dx;
                                    let ny_g = gy + dy;
                                    let nz_g = gz + dz;
                                    let nbc = [
                                        nx_g.div_euclid(dim),
                                        ny_g.div_euclid(dim),
                                        nz_g.div_euclid(dim),
                                    ];
                                    if !dom.in_bounds(nbc[0], nbc[1], nbc[2]) {
                                        continue;
                                    }
                                    let ngi = dom.idx(nbc[0], nbc[1], nbc[2]);
                                    if dom.kinds[ngi] == BRICK_EMPTY_UNVISITED
                                        && !seen_empty_brick[ngi]
                                    {
                                        seen_empty_brick[ngi] = true;
                                        q_brick.push_back(nbc);
                                    } else if dom.kinds[ngi] == BRICK_ACTIVE {
                                        let na = dom.active_idx[ngi];
                                        let lidx = linear_idx(
                                            nx_g.rem_euclid(dim) as usize,
                                            ny_g.rem_euclid(dim) as usize,
                                            nz_g.rem_euclid(dim) as usize,
                                        );
                                        if !seen_active[na][lidx] {
                                            seen_active[na][lidx] = true;
                                            q_vox.push_back((nx_g, ny_g, nz_g));
                                        }
                                    }
                                }
                            }
                        }

                        if c_vox >= 8 {
                            pocket_counts.push(c_vox);
                            let cent = (sum_pos / (c_vox as f64)).as_vec3();
                            pocket_centroids.push(cent.to_array());
                        }
                    }
                }
            }
        }

        // Also check any small trapped pockets wholly enclosed within active bricks.
        for a_id in 0..dom.active_coords.len() {
            let bc = dom.active_coords[a_id];
            for idx in 0..BRICK_VOXELS {
                if !seen_active[a_id][idx] {
                    seen_active[a_id][idx] = true;
                    let lx0 = (idx >> 6) as i32;
                    let ly0 = ((idx >> 3) & 7) as i32;
                    let lz0 = (idx & 7) as i32;
                    q_vox.push_back((bc[0] * dim + lx0, bc[1] * dim + ly0, bc[2] * dim + lz0));
                    let mut c_vox = 0_usize;
                    let mut sum_pos = glam::DVec3::ZERO;

                    while let Some((gx, gy, gz)) = q_vox.pop_front() {
                        c_vox += 1;
                        sum_pos += voxel_pos(gx, gy, gz, h).as_dvec3();
                        for &(dx, dy, dz) in &[
                            (-1, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ] {
                            let nx_g = gx + dx;
                            let ny_g = gy + dy;
                            let nz_g = gz + dz;
                            let nbc = [
                                nx_g.div_euclid(dim),
                                ny_g.div_euclid(dim),
                                nz_g.div_euclid(dim),
                            ];
                            if !dom.in_bounds(nbc[0], nbc[1], nbc[2]) {
                                continue;
                            }
                            let ngi = dom.idx(nbc[0], nbc[1], nbc[2]);
                            if dom.kinds[ngi] == BRICK_ACTIVE {
                                let na = dom.active_idx[ngi];
                                let lidx = linear_idx(
                                    nx_g.rem_euclid(dim) as usize,
                                    ny_g.rem_euclid(dim) as usize,
                                    nz_g.rem_euclid(dim) as usize,
                                );
                                if !seen_active[na][lidx] {
                                    seen_active[na][lidx] = true;
                                    q_vox.push_back((nx_g, ny_g, nz_g));
                                }
                            }
                        }
                    }

                    if c_vox >= 8 {
                        pocket_counts.push(c_vox);
                        let cent = (sum_pos / (c_vox as f64)).as_vec3();
                        pocket_centroids.push(cent.to_array());
                    }
                }
            }
        }
    }

    let trapped_voxels: usize = pocket_counts.iter().sum();
    let v_mm3 = f64::from(field.voxel_size_mm).powi(3);
    let total_void = (reachable_voxels + trapped_voxels).max(1);
    let reach_frac = (reachable_voxels as f64) / (total_void as f64);

    (
        !pocket_counts.is_empty(),
        pocket_counts.len(),
        trapped_voxels,
        (trapped_voxels as f64) * v_mm3,
        reach_frac,
        pocket_centroids,
    )
}

/// Run the full native Stage 30 SDF DFM audit on a `SparseFieldData` without requiring a mesh.
pub fn analyze_sparse_field_dfm(
    field: &SparseFieldData,
    build_dir: Vec3,
    max_overhang_angle_deg: f32,
    min_wall_mm: f32,
    ignore_bottom_mm: Option<f32>,
) -> SdfDfmReportData {
    let t0 = Instant::now();
    let bdir = if build_dir.length_squared() > 1.0e-12 {
        build_dir.normalize()
    } else {
        Vec3::Z
    };
    let ignore_m = ignore_bottom_mm
        .map(|mm| mm * 1.0e-3)
        .unwrap_or(2.0 * field.voxel_size_m);

    let samples = collect_surface_samples(field, bdir);
    let (oh_pct, tot_area_mm2, oh_area_mm2, max_oh_deg) =
        evaluate_overhang_from_samples(&samples, bdir, max_overhang_angle_deg, ignore_m);
    let (min_wall, p01_wall, thin_pct, min_loc, n_wall) =
        evaluate_wall_thickness(field, &samples, min_wall_mm);
    let (has_trapped, pocket_cnt, trapped_vox, trapped_vol_mm3, reach_frac, centroids) =
        check_trapped_powder_connectivity(field);

    let passed =
        oh_pct <= 2.0 && p01_wall >= f64::from(min_wall_mm) * 0.90 && !has_trapped;

    SdfDfmReportData {
        overhang_area_pct: oh_pct,
        total_surface_area_mm2: tot_area_mm2,
        overhang_area_mm2: oh_area_mm2,
        max_overhang_angle_deg_observed: max_oh_deg,
        overhang_threshold_deg: max_overhang_angle_deg,
        min_wall_thickness_mm: min_wall,
        p01_wall_thickness_mm: p01_wall,
        thin_wall_area_pct: thin_pct,
        min_wall_threshold_mm: min_wall_mm,
        min_wall_location_m: min_loc,
        wall_samples_evaluated: n_wall,
        has_trapped_powder: has_trapped,
        trapped_pocket_count: pocket_cnt,
        trapped_void_voxel_count: trapped_vox,
        trapped_void_volume_mm3: trapped_vol_mm3,
        exterior_reachable_void_fraction: reach_frac,
        trapped_pocket_centroids_m: centroids,
        passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Compute per-vertex overhang severity scalar in `[0.0, 1.0]` for visualization & `.glb` export.
pub fn compute_vertex_overhang_severity(
    mesh: &ExtractedMeshData,
    build_dir: Vec3,
    max_overhang_angle_deg: f32,
    ignore_bottom_mm: f32,
) -> Vec<f32> {
    if mesh.vertices.is_empty() {
        return Vec::new();
    }
    let bdir = if build_dir.length_squared() > 1.0e-12 {
        build_dir.normalize()
    } else {
        Vec3::Z
    };
    let z_min = mesh
        .vertices
        .par_iter()
        .map(|v| Vec3::from_array(*v).dot(bdir))
        .reduce(|| f32::INFINITY, f32::min);
    let cutoff = z_min + ignore_bottom_mm.max(0.0) * 1.0e-3;
    let thresh = max_overhang_angle_deg.clamp(1.0, 89.0);
    let inv_span = 1.0 / (90.0 - thresh).max(1.0);

    mesh.vertices
        .par_iter()
        .zip(mesh.normals.par_iter())
        .map(|(v, n)| {
            let pos = Vec3::from_array(*v);
            if pos.dot(bdir) <= cutoff {
                return 0.0_f32;
            }
            let norm = Vec3::from_array(*n).normalize_or_zero();
            let down = (-norm.dot(bdir)).clamp(0.0, 1.0);
            if down <= 1.0e-5 {
                return 0.0_f32;
            }
            let angle_deg = down.asin().to_degrees();
            if angle_deg < thresh {
                0.0_f32
            } else {
                ((angle_deg - thresh) * inv_span).clamp(0.0, 1.0)
            }
        })
        .collect()
}
