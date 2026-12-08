use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::curvatures::div_unit_normal;
use crate::dual_contour::{ExtractedMeshData, extract_adaptive_dual_contouring_mesh};
use crate::primitives::SdfNode;

/// Geometric shape of an explicit octree `RefinementZone` (all units in meters).
#[derive(Clone, Debug)]
pub enum RefinementShape {
    Aabb {
        min: Vec3,
        max: Vec3,
    },
    Cylinder {
        center_xy: [f32; 2],
        z_min: f32,
        z_max: f32,
        r_inner: f32,
        r_outer: f32,
    },
}

/// Explicit bounding volume forcing fine octree cell sizes (e.g. threads, O-rings, orifices).
#[derive(Clone, Debug)]
pub struct RefinementZone {
    pub name: String,
    pub shape: RefinementShape,
    pub target_cell_size_m: f32,
}

impl RefinementZone {
    pub fn aabb(name: impl Into<String>, min: Vec3, max: Vec3, target_cell_size_m: f32) -> Self {
        let lo = min.min(max);
        let hi = min.max(max);
        Self {
            name: name.into(),
            shape: RefinementShape::Aabb { min: lo, max: hi },
            target_cell_size_m: target_cell_size_m.clamp(1.0e-5, 0.05),
        }
    }

    pub fn cylinder(
        name: impl Into<String>,
        center_xy: [f32; 2],
        z_min: f32,
        z_max: f32,
        r_inner: f32,
        r_outer: f32,
        target_cell_size_m: f32,
    ) -> Self {
        Self {
            name: name.into(),
            shape: RefinementShape::Cylinder {
                center_xy,
                z_min: z_min.min(z_max),
                z_max: z_min.max(z_max),
                r_inner: r_inner.max(0.0),
                r_outer: r_outer.max(r_inner.max(0.0) + 1.0e-5),
            },
            target_cell_size_m: target_cell_size_m.clamp(1.0e-5, 0.05),
        }
    }

    /// Conservative AABB-vs-zone intersection test.
    #[inline]
    pub fn intersects_aabb(&self, bmin: Vec3, bmax: Vec3) -> bool {
        match self.shape {
            RefinementShape::Aabb { min, max } => {
                bmax.x >= min.x
                    && bmin.x <= max.x
                    && bmax.y >= min.y
                    && bmin.y <= max.y
                    && bmax.z >= min.z
                    && bmin.z <= max.z
            }
            RefinementShape::Cylinder {
                center_xy,
                z_min,
                z_max,
                r_inner,
                r_outer,
            } => {
                if bmax.z < z_min || bmin.z > z_max {
                    return false;
                }
                let cx = center_xy[0];
                let cy = center_xy[1];
                let nearest_x = cx.clamp(bmin.x, bmax.x);
                let nearest_y = cy.clamp(bmin.y, bmax.y);
                let dx_min = nearest_x - cx;
                let dy_min = nearest_y - cy;
                let d_min_sq = dx_min * dx_min + dy_min * dy_min;
                if d_min_sq > r_outer * r_outer {
                    return false;
                }
                let far_x = if (bmin.x - cx).abs() > (bmax.x - cx).abs() {
                    bmin.x - cx
                } else {
                    bmax.x - cx
                };
                let far_y = if (bmin.y - cy).abs() > (bmax.y - cy).abs() {
                    bmin.y - cy
                } else {
                    bmax.y - cy
                };
                let d_max_sq = far_x * far_x + far_y * far_y;
                d_max_sq >= r_inner * r_inner
            }
        }
    }
}

/// Configuration parameters for `AdaptiveSdfTree` multiresolution construction.
#[derive(Clone, Debug)]
pub struct AdaptiveOctreeConfig {
    /// Finest leaf cell size [m] (default `0.02e-3` = `0.02 mm`).
    pub min_cell_size_m: f32,
    /// Coarsest surface/bulk leaf cell size [m] (default `2.5e-3` = `2.5 mm`).
    pub max_cell_size_m: f32,
    /// Narrow-band multiplier: split when `|phi| < narrow_band_factor * cell_size` (default `2.5`).
    pub narrow_band_factor: f32,
    /// Mean/total curvature `|div(n)|` threshold [1/m] triggering finer subdivision (default `80.0`).
    pub curvature_threshold_inv_m: f32,
    /// Surface turning angle criterion `cell_size * |div(n)| > tol` [rad] (default `0.15`; `0.0` disables).
    pub curvature_angle_tol: f32,
    /// Explicit local refinement bounding volumes (closures, O-rings, injector orifices).
    pub refinement_zones: Vec<RefinementZone>,
    /// Optional 2:1 graded octree balancing pass across active narrow-band neighbors (default `true`).
    pub enforce_2to1_balance: bool,
    /// Memory safety ceiling on total octree nodes (default `4_000_000`).
    pub max_nodes: usize,
}

impl Default for AdaptiveOctreeConfig {
    fn default() -> Self {
        Self {
            min_cell_size_m: 0.02e-3,
            max_cell_size_m: 2.5e-3,
            narrow_band_factor: 2.5,
            curvature_threshold_inv_m: 80.0,
            curvature_angle_tol: 0.15,
            refinement_zones: Vec::new(),
            enforce_2to1_balance: true,
            max_nodes: 4_000_000,
        }
    }
}

/// Single node inside `AdaptiveSdfTree` stored in contiguous BFS order.
#[derive(Clone, Debug)]
pub struct OctreeNode {
    /// Grid origin coordinates in finest-level (`max_depth`) integer grid units.
    pub coord: [u32; 3],
    pub depth: u8,
    /// Index of child 0 (`u32::MAX` for leaves; children `0..8` occupy `first_child..first_child+8`).
    pub first_child: u32,
    pub center_phi: f32,
    pub mean_curvature_inv_m: f32,
    /// SDF samples at the 8 corners ordered by `cx | (cy << 1) | (cz << 2)`.
    pub corner_phi: [f32; 8],
    pub in_narrow_band: bool,
}

impl OctreeNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.first_child == u32::MAX
    }
}

/// Summary telemetry describing multiresolution refinement & compression vs a uniform grid.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveOctreeStats {
    pub total_nodes: usize,
    pub leaf_count: usize,
    pub active_surface_leaf_count: usize,
    pub min_leaf_cell_size_mm: f64,
    pub max_leaf_cell_size_mm: f64,
    pub max_depth_reached: u8,
    pub memory_bytes: usize,
    pub equivalent_uniform_voxel_count: u64,
    pub build_elapsed_ms: f64,
}

#[inline]
pub(crate) fn corner_world_pos(
    root_origin: Vec3,
    unit_size: f32,
    coord: [u32; 3],
    step_units: u32,
    corner: usize,
) -> Vec3 {
    let cx = (corner & 1) as u32;
    let cy = ((corner >> 1) & 1) as u32;
    let cz = ((corner >> 2) & 1) as u32;
    root_origin
        + Vec3::new(
            (coord[0] + cx * step_units) as f32,
            (coord[1] + cy * step_units) as f32,
            (coord[2] + cz * step_units) as f32,
        ) * unit_size
}

#[inline]
fn corners_have_sign_change(phi: &[f32; 8]) -> bool {
    let first = phi[0] < 0.0;
    phi.iter().skip(1).any(|&v| (v < 0.0) != first)
}

#[inline]
fn has_saddle_or_multi_component(phi: &[f32; 8]) -> bool {
    const FACES: [[usize; 4]; 6] = [
        [0, 2, 6, 4],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 1, 3, 2],
        [4, 5, 7, 6],
    ];
    for [c0, c1, c2, c3] in FACES {
        let s0 = phi[c0] < 0.0;
        let s1 = phi[c1] < 0.0;
        let s2 = phi[c2] < 0.0;
        let s3 = phi[c3] < 0.0;
        if s0 == s2 && s1 == s3 && s0 != s1 {
            return true;
        }
    }
    false
}

/// Parallel adaptive multiresolution SDF octree supporting feature sizes from `0.02 mm` to `2.5 mm`.
pub struct AdaptiveSdfTree {
    pub sdf: Arc<dyn SdfNode>,
    pub root_origin: Vec3,
    pub root_size: f32,
    pub unit_size: f32,
    pub coarse_depth: u8,
    pub max_depth: u8,
    pub nodes: Vec<OctreeNode>,
    pub config: AdaptiveOctreeConfig,
    pub build_elapsed_ms: f64,
}

impl AdaptiveSdfTree {
    /// Build a parallel multiresolution `AdaptiveSdfTree` from an analytic `SdfNode` AST.
    pub fn from_sdf(
        sdf: Arc<dyn SdfNode>,
        config: AdaptiveOctreeConfig,
        bounds_override: Option<(Vec3, Vec3)>,
    ) -> Self {
        let t0 = Instant::now();
        let (raw_min, raw_max) = bounds_override.unwrap_or_else(|| sdf.bounds());
        let max_cell = config.max_cell_size_m.max(1.0e-4);
        let min_cell = config.min_cell_size_m.clamp(1.0e-5, max_cell);

        // Pad domain bounds generously so zero-isosurface stays strictly interior to root boundary.
        let pad = Vec3::splat(3.5 * max_cell);
        let bmin = raw_min.min(raw_max) - pad;
        let bmax = raw_min.max(raw_max) + pad;
        let extent = (bmax - bmin).max_element().max(2.0 * max_cell);

        let n_coarse = (extent / max_cell).ceil().max(2.0) as u32;
        let coarse_pow2 = n_coarse.next_power_of_two();
        let coarse_depth = (coarse_pow2.trailing_zeros() as u8).clamp(1, 10);

        let ratio = (max_cell / min_cell).max(1.0);
        let levels_span = (ratio.log2().ceil() as u8).min(18_u8.saturating_sub(coarse_depth));
        let max_depth = coarse_depth + levels_span;

        let root_size = max_cell * (coarse_pow2 as f32);
        let unit_size = root_size / ((1_u32 << max_depth) as f32);
        let root_origin = 0.5 * (bmin + bmax) - Vec3::splat(0.5 * root_size);

        let sdf_bounds = sdf.bounds();
        let sdf_bmin = sdf_bounds.0.min(sdf_bounds.1);
        let sdf_bmax = sdf_bounds.0.max(sdf_bounds.1);
        let lipschitz = sdf.lipschitz().max(1.0);

        let root_node = Self::make_node(
            sdf.as_ref(),
            root_origin,
            unit_size,
            max_depth,
            [0, 0, 0],
            0,
            config.narrow_band_factor,
        );
        let mut nodes = Vec::with_capacity(4096);
        nodes.push(root_node);

        let mut frontier: Vec<usize> = vec![0];

        for depth in 0..max_depth {
            if frontier.is_empty() || nodes.len() + 8 > config.max_nodes {
                break;
            }
            let step_units = 1_u32 << (max_depth - depth);
            let cell_size = (step_units as f32) * unit_size;
            let is_coarse_pass = depth < coarse_depth;

            // Parallel split decision & curvature evaluation across current depth frontier.
            let decisions: Vec<(usize, bool, f32)> = frontier
                .par_iter()
                .map(|&idx| {
                    let node = &nodes[idx];
                    let node_min =
                        root_origin + Vec3::new(node.coord[0] as f32, node.coord[1] as f32, node.coord[2] as f32) * unit_size;
                    let node_max = node_min + Vec3::splat(cell_size);
                    let center = node_min + Vec3::splat(0.5 * cell_size);

                    if is_coarse_pass {
                        let diag_reach = (0.866_025_4 * lipschitz + 0.5) * cell_size
                            + config.narrow_band_factor * max_cell;
                        let overlaps_sdf_bounds = node_max.x >= sdf_bmin.x - max_cell
                            && node_min.x <= sdf_bmax.x + max_cell
                            && node_max.y >= sdf_bmin.y - max_cell
                            && node_min.y <= sdf_bmax.y + max_cell
                            && node_max.z >= sdf_bmin.z - max_cell
                            && node_min.z <= sdf_bmax.z + max_cell;
                        let overlaps_zone = config
                            .refinement_zones
                            .iter()
                            .any(|z| z.intersects_aabb(node_min, node_max));
                        let near_band = node.center_phi.abs() <= diag_reach
                            || corners_have_sign_change(&node.corner_phi)
                            || (overlaps_sdf_bounds && cell_size > 0.20 * extent)
                            || overlaps_zone;
                        return (idx, near_band, 0.0_f32);
                    }

                    // At or below coarse_depth: compute surface narrow-band membership and split rule.
                    let max_zone_target = config
                        .refinement_zones
                        .iter()
                        .filter(|z| {
                            z.target_cell_size_m < cell_size * 0.99
                                && z.intersects_aabb(node_min, node_max)
                        })
                        .map(|z| z.target_cell_size_m)
                        .reduce(f32::min);

                    let sign_change = corners_have_sign_change(&node.corner_phi);
                    let in_band = sign_change
                        || node.center_phi.abs() <= config.narrow_band_factor * cell_size;

                    let inside_zone_needing_split = if let Some(z_target) = max_zone_target {
                        let reach = (0.92 * lipschitz) * cell_size + 2.0 * z_target;
                        sign_change || node.center_phi.abs() <= reach
                    } else {
                        false
                    };

                    if !in_band && !inside_zone_needing_split {
                        return (idx, false, 0.0_f32);
                    }

                    // Evaluate local curvature `div(grad(phi) / |grad(phi)|)` for active narrow-band cells
                    let div_n = if in_band {
                        let eps = (0.30 * cell_size).clamp(1.5e-5, 1.0e-3);
                        div_unit_normal(sdf.as_ref(), center, eps).abs()
                    } else {
                        0.0
                    };

                    let curvature_split = div_n > config.curvature_threshold_inv_m
                        && (config.curvature_angle_tol <= 0.0
                            || cell_size * div_n > config.curvature_angle_tol);

                    let saddle_split = sign_change && has_saddle_or_multi_component(&node.corner_phi);

                    let should_split =
                        inside_zone_needing_split || curvature_split || saddle_split;
                    (idx, should_split, div_n)
                })
                .collect();

            let mut split_indices = Vec::new();
            for (idx, should_split, div_n) in decisions {
                nodes[idx].mean_curvature_inv_m = div_n;
                if should_split {
                    split_indices.push(idx);
                }
            }
            if split_indices.is_empty() {
                break;
            }

            let available_slots = config.max_nodes.saturating_sub(nodes.len()) / 8;
            if available_slots == 0 {
                break;
            }
            if split_indices.len() > available_slots {
                split_indices.truncate(available_slots);
            }

            let child_step = step_units >> 1;
            let parent_infos: Vec<(usize, [u32; 3])> = split_indices
                .iter()
                .map(|&idx| (idx, nodes[idx].coord))
                .collect();

            let child_batches: Vec<[OctreeNode; 8]> = parent_infos
                .par_iter()
                .map(|&(_, p_coord)| {
                    std::array::from_fn(|c| {
                        let cx = (c as u32) & 1;
                        let cy = ((c as u32) >> 1) & 1;
                        let cz = ((c as u32) >> 2) & 1;
                        let c_coord = [
                            p_coord[0] + cx * child_step,
                            p_coord[1] + cy * child_step,
                            p_coord[2] + cz * child_step,
                        ];
                        Self::make_node(
                            sdf.as_ref(),
                            root_origin,
                            unit_size,
                            max_depth,
                            c_coord,
                            depth + 1,
                            config.narrow_band_factor,
                        )
                    })
                })
                .collect();

            let mut next_frontier = Vec::with_capacity(child_batches.len() * 8);
            for ((parent_idx, _), children) in parent_infos.into_iter().zip(child_batches) {
                let first_child = nodes.len() as u32;
                nodes[parent_idx].first_child = first_child;
                for c_idx in 0..8 {
                    next_frontier.push(nodes.len() + c_idx);
                }
                nodes.extend(children);
            }
            frontier = next_frontier;
        }

        if config.enforce_2to1_balance && max_depth >= coarse_depth + 2 {
            Self::balance_2to1(
                sdf.as_ref(),
                root_origin,
                unit_size,
                coarse_depth,
                max_depth,
                &config,
                &mut nodes,
            );
        }

        let build_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Self {
            sdf,
            root_origin,
            root_size,
            unit_size,
            coarse_depth,
            max_depth,
            nodes,
            config,
            build_elapsed_ms,
        }
    }

    fn make_node(
        sdf: &dyn SdfNode,
        root_origin: Vec3,
        unit_size: f32,
        max_depth: u8,
        coord: [u32; 3],
        depth: u8,
        band_factor: f32,
    ) -> OctreeNode {
        let step_units = 1_u32 << (max_depth - depth);
        let cell_size = (step_units as f32) * unit_size;
        let center = root_origin
            + Vec3::new(
                (coord[0] as f32 + 0.5 * step_units as f32) * unit_size,
                (coord[1] as f32 + 0.5 * step_units as f32) * unit_size,
                (coord[2] as f32 + 0.5 * step_units as f32) * unit_size,
            );
        let center_phi = sdf.distance(center);
        let corner_phi = std::array::from_fn(|c| {
            let p = corner_world_pos(root_origin, unit_size, coord, step_units, c);
            sdf.distance(p)
        });
        let in_narrow_band =
            corners_have_sign_change(&corner_phi) || center_phi.abs() <= band_factor * cell_size;

        OctreeNode {
            coord,
            depth,
            first_child: u32::MAX,
            center_phi,
            mean_curvature_inv_m: 0.0,
            corner_phi,
            in_narrow_band,
        }
    }

    fn balance_2to1(
        sdf: &dyn SdfNode,
        root_origin: Vec3,
        unit_size: f32,
        coarse_depth: u8,
        max_depth: u8,
        config: &AdaptiveOctreeConfig,
        nodes: &mut Vec<OctreeNode>,
    ) {
        let grid_extent = 1_i64 << max_depth;
        for d in (coarse_depth + 2..=max_depth).rev() {
            let step = (1_u32 << (max_depth - d)) as i64;
            let mut to_split: FxHashSet<usize> = FxHashSet::default();
            for node_idx in 0..nodes.len() {
                let node = &nodes[node_idx];
                if !node.is_leaf() || node.depth != d || !node.in_narrow_band {
                    continue;
                }
                let cx = i64::from(node.coord[0]) + step / 2;
                let cy = i64::from(node.coord[1]) + step / 2;
                let cz = i64::from(node.coord[2]) + step / 2;

                const OFFSETS: [[i64; 3]; 18] = [
                    [-1, 0, 0],
                    [1, 0, 0],
                    [0, -1, 0],
                    [0, 1, 0],
                    [0, 0, -1],
                    [0, 0, 1],
                    [-1, -1, 0],
                    [-1, 1, 0],
                    [1, -1, 0],
                    [1, 1, 0],
                    [-1, 0, -1],
                    [-1, 0, 1],
                    [1, 0, -1],
                    [1, 0, 1],
                    [0, -1, -1],
                    [0, -1, 1],
                    [0, 1, -1],
                    [0, 1, 1],
                ];
                for [ox, oy, oz] in OFFSETS {
                    let nx = cx + ox * step;
                    let ny = cy + oy * step;
                    let nz = cz + oz * step;
                    if nx < 0
                        || ny < 0
                        || nz < 0
                        || nx >= grid_extent
                        || ny >= grid_extent
                        || nz >= grid_extent
                    {
                        continue;
                    }
                    let nbr_idx = Self::find_leaf_idx_in_nodes(
                        nodes,
                        max_depth,
                        [nx as u32, ny as u32, nz as u32],
                    );
                    if nodes[nbr_idx].depth + 1 < d {
                        to_split.insert(nbr_idx);
                    }
                }
            }

            if to_split.is_empty() {
                break;
            }
            let available = config.max_nodes.saturating_sub(nodes.len()) / 8;
            if available == 0 {
                break;
            }
            let mut split_list: Vec<usize> = to_split.into_iter().collect();
            split_list.sort_unstable();
            if split_list.len() > available {
                split_list.truncate(available);
            }

            let parent_infos: Vec<(usize, [u32; 3], u8, u32)> = split_list
                .into_iter()
                .map(|idx| {
                    let n = &nodes[idx];
                    let child_step = 1_u32 << (max_depth - (n.depth + 1));
                    (idx, n.coord, n.depth + 1, child_step)
                })
                .collect();

            let batches: Vec<[OctreeNode; 8]> = parent_infos
                .par_iter()
                .map(|&(_, p_coord, c_depth, child_step)| {
                    std::array::from_fn(|c| {
                        let cx = (c as u32) & 1;
                        let cy = ((c as u32) >> 1) & 1;
                        let cz = ((c as u32) >> 2) & 1;
                        Self::make_node(
                            sdf,
                            root_origin,
                            unit_size,
                            max_depth,
                            [
                                p_coord[0] + cx * child_step,
                                p_coord[1] + cy * child_step,
                                p_coord[2] + cz * child_step,
                            ],
                            c_depth,
                            config.narrow_band_factor,
                        )
                    })
                })
                .collect();

            for ((p_idx, _, _, _), children) in parent_infos.into_iter().zip(batches) {
                let first_child = nodes.len() as u32;
                nodes[p_idx].first_child = first_child;
                nodes.extend(children);
            }
        }
    }

    #[inline]
    fn find_leaf_idx_in_nodes(nodes: &[OctreeNode], max_depth: u8, gp: [u32; 3]) -> usize {
        let mut idx = 0_usize;
        loop {
            let node = &nodes[idx];
            if node.is_leaf() {
                return idx;
            }
            let shift = max_depth - node.depth - 1;
            let cx = ((gp[0] >> shift) & 1) as usize;
            let cy = ((gp[1] >> shift) & 1) as usize;
            let cz = ((gp[2] >> shift) & 1) as usize;
            let child_offset = cx | (cy << 1) | (cz << 2);
            idx = node.first_child as usize + child_offset;
        }
    }

    #[inline]
    pub fn cell_size_for_depth(&self, depth: u8) -> f32 {
        (1_u32 << (self.max_depth - depth)) as f32 * self.unit_size
    }

    /// World-space center of node `idx` in meters.
    #[inline]
    pub fn node_center(&self, idx: usize) -> Vec3 {
        let node = &self.nodes[idx];
        let step = 1_u32 << (self.max_depth - node.depth);
        self.root_origin
            + Vec3::new(
                node.coord[0] as f32 + 0.5 * step as f32,
                node.coord[1] as f32 + 0.5 * step as f32,
                node.coord[2] as f32 + 0.5 * step as f32,
            ) * self.unit_size
    }

    /// Locate the octree leaf containing world point `p` (or `None` if outside root bounds).
    pub fn leaf_at(&self, p: Vec3) -> Option<&OctreeNode> {
        let rel = p - self.root_origin;
        if rel.x < 0.0
            || rel.y < 0.0
            || rel.z < 0.0
            || rel.x >= self.root_size
            || rel.y >= self.root_size
            || rel.z >= self.root_size
        {
            return None;
        }
        let max_coord = (1_u32 << self.max_depth) - 1;
        let gp = [
            ((rel.x / self.unit_size).floor() as u32).min(max_coord),
            ((rel.y / self.unit_size).floor() as u32).min(max_coord),
            ((rel.z / self.unit_size).floor() as u32).min(max_coord),
        ];
        Some(&self.nodes[Self::find_leaf_idx_in_nodes(&self.nodes, self.max_depth, gp)])
    }

    /// Leaf cell width [m] at world point `p`.
    pub fn leaf_cell_size_at(&self, p: Vec3) -> Option<f32> {
        self.leaf_at(p).map(|n| self.cell_size_for_depth(n.depth))
    }

    /// Sample the SDF via octree leaf trilinear interpolation (falling back to analytic `sdf` outside).
    pub fn sample(&self, p: Vec3) -> f32 {
        let Some(leaf) = self.leaf_at(p) else {
            return self.sdf.distance(p);
        };
        let h = self.cell_size_for_depth(leaf.depth);
        let origin = self.root_origin
            + Vec3::new(
                leaf.coord[0] as f32,
                leaf.coord[1] as f32,
                leaf.coord[2] as f32,
            ) * self.unit_size;
        let u = ((p - origin) / h).clamp(Vec3::ZERO, Vec3::ONE);
        let c = &leaf.corner_phi;
        let c00 = c[0] + u.x * (c[1] - c[0]);
        let c10 = c[2] + u.x * (c[3] - c[2]);
        let c01 = c[4] + u.x * (c[5] - c[4]);
        let c11 = c[6] + u.x * (c[7] - c[6]);
        let c0 = c00 + u.y * (c10 - c00);
        let c1 = c01 + u.y * (c11 - c01);
        c0 + u.z * (c1 - c0)
    }

    /// Compute multiresolution node, leaf, feature-scale, and memory compression statistics.
    pub fn stats(&self) -> AdaptiveOctreeStats {
        let mut leaf_count = 0_usize;
        let mut active_surface_leaf_count = 0_usize;
        let mut min_depth = u8::MAX;
        let mut max_depth_reached = 0_u8;

        for node in &self.nodes {
            if !node.is_leaf() {
                continue;
            }
            leaf_count += 1;
            if node.in_narrow_band {
                active_surface_leaf_count += 1;
            }
            if node.depth < min_depth {
                min_depth = node.depth;
            }
            if node.depth > max_depth_reached {
                max_depth_reached = node.depth;
            }
        }
        if min_depth == u8::MAX {
            min_depth = 0;
        }
        let min_leaf_cell_size_mm = f64::from(self.cell_size_for_depth(max_depth_reached)) * 1.0e3;
        let max_leaf_cell_size_mm = f64::from(self.cell_size_for_depth(min_depth)) * 1.0e3;
        let finest_n = 1_u64 << max_depth_reached;
        AdaptiveOctreeStats {
            total_nodes: self.nodes.len(),
            leaf_count,
            active_surface_leaf_count,
            min_leaf_cell_size_mm,
            max_leaf_cell_size_mm,
            max_depth_reached,
            memory_bytes: self.nodes.len() * std::mem::size_of::<OctreeNode>(),
            equivalent_uniform_voxel_count: finest_n * finest_n * finest_n,
            build_elapsed_ms: self.build_elapsed_ms,
        }
    }

    /// Extract a crack-free watertight triangle/quad surface mesh using adaptive Dual Contouring.
    pub fn extract_mesh(&self) -> ExtractedMeshData {
        extract_adaptive_dual_contouring_mesh(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csg::Subtract;
    use crate::primitives::{Cylinder, Sphere, Torus};

    #[test]
    fn sphere_with_asymmetric_refinement_zone_produces_watertight_adaptive_mesh() {
        let r = 0.024_f32;
        let sphere: Arc<dyn SdfNode> = Arc::new(Sphere { radius: r });
        let zone = RefinementZone::aabb(
            "fine_plus_x",
            Vec3::new(0.0, -0.030, -0.030),
            Vec3::new(0.030, 0.030, 0.030),
            0.30e-3,
        );
        let cfg = AdaptiveOctreeConfig {
            min_cell_size_m: 0.30e-3,
            max_cell_size_m: 2.40e-3,
            curvature_threshold_inv_m: 100.0,
            refinement_zones: vec![zone],
            enforce_2to1_balance: true,
            ..Default::default()
        };
        let tree = AdaptiveSdfTree::from_sdf(sphere, cfg, None);
        let fine_leaf_mm = tree
            .leaf_cell_size_at(Vec3::new(r, 0.0, 0.0))
            .expect("point inside octree")
            * 1.0e3;
        let coarse_leaf_mm = tree
            .leaf_cell_size_at(Vec3::new(-r, 0.0, 0.0))
            .expect("point inside octree")
            * 1.0e3;
        assert!(fine_leaf_mm <= 0.35, "fine_leaf_mm={fine_leaf_mm}");
        assert!(coarse_leaf_mm >= 1.20, "coarse_leaf_mm={coarse_leaf_mm}");

        let mesh = tree.extract_mesh();
        assert!(
            mesh.is_watertight,
            "mesh not watertight: boundary={}, non_manifold={}, tris={}",
            mesh.boundary_edge_count,
            mesh.non_manifold_edge_count,
            mesh.triangle_count()
        );
        assert_eq!(mesh.boundary_edge_count, 0);
        assert_eq!(mesh.non_manifold_edge_count, 0);
        assert_eq!(mesh.euler_characteristic, 2);

        let exact_vol = (4.0 / 3.0) * std::f64::consts::PI * f64::from(r).powi(3);
        let rel_err = (mesh.volume_m3 - exact_vol).abs() / exact_vol;
        assert!(rel_err < 0.015, "rel_err={rel_err}, vol={}", mesh.volume_m3);
    }

    #[test]
    fn torus_coarse_to_fine_extracts_watertight_stl_and_glb() {
        let torus: Arc<dyn SdfNode> = Arc::new(Torus {
            major_radius: 0.025,
            minor_radius: 0.008,
        });
        let zone = RefinementZone::aabb(
            "half_torus_fine",
            Vec3::new(0.0, -0.04, -0.02),
            Vec3::new(0.04, 0.04, 0.02),
            0.30e-3,
        );
        let cfg = AdaptiveOctreeConfig {
            min_cell_size_m: 0.30e-3,
            max_cell_size_m: 2.40e-3,
            curvature_threshold_inv_m: 300.0,
            refinement_zones: vec![zone],
            enforce_2to1_balance: true,
            ..Default::default()
        };
        let tree = AdaptiveSdfTree::from_sdf(torus, cfg, None);
        let mesh = tree.extract_mesh();
        assert!(
            mesh.is_watertight,
            "boundary={} non_manifold={}",
            mesh.boundary_edge_count,
            mesh.non_manifold_edge_count
        );
        assert_eq!(mesh.boundary_edge_count, 0);
        assert_eq!(mesh.non_manifold_edge_count, 0);
        assert_eq!(mesh.euler_characteristic, 0);

        let stl = mesh.to_stl_bytes();
        assert_eq!(stl.len(), 84 + mesh.triangle_count() * 50);
        let glb = mesh.to_glb_bytes();
        assert!(glb.len() > 20);
        assert_eq!(&glb[0..4], b"glTF");
    }

    #[test]
    fn curvature_and_zone_span_0_02mm_to_2_5mm_with_high_compression() {
        let cyl: Arc<dyn SdfNode> = Arc::new(Cylinder {
            radius: 0.028,
            half_height: 0.025,
        });
        let groove: Arc<dyn SdfNode> = Arc::new(Torus {
            major_radius: 0.028,
            minor_radius: 0.00025,
        });
        let grooved: Arc<dyn SdfNode> = Arc::new(Subtract { a: cyl, b: groove });
        let zone = RefinementZone::aabb(
            "micro_oring_gland_sector",
            Vec3::new(0.0265, -0.003, -0.0005),
            Vec3::new(0.0295, 0.003, 0.0005),
            0.02e-3,
        );
        let cfg = AdaptiveOctreeConfig {
            min_cell_size_m: 0.02e-3,
            max_cell_size_m: 2.5e-3,
            curvature_threshold_inv_m: 120.0,
            curvature_angle_tol: 0.25,
            refinement_zones: vec![zone],
            enforce_2to1_balance: false,
            max_nodes: 1_500_000,
            ..Default::default()
        };
        let tree = AdaptiveSdfTree::from_sdf(grooved, cfg, None);
        let stats = tree.stats();
        assert!(
            stats.min_leaf_cell_size_mm <= 0.035,
            "min_leaf_mm={}",
            stats.min_leaf_cell_size_mm
        );
        assert!(
            stats.max_leaf_cell_size_mm >= 1.25,
            "max_leaf_mm={}",
            stats.max_leaf_cell_size_mm
        );
        assert!(
            stats.equivalent_uniform_voxel_count / (stats.leaf_count as u64).max(1) > 100,
            "compression too low: eq={} leaves={}",
            stats.equivalent_uniform_voxel_count,
            stats.leaf_count
        );
    }
}
