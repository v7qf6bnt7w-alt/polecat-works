use glam::{Vec2, Vec3, Vec3Swizzles};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use polecat_gk::csg::smin_poly;
use polecat_gk::primitives::{ProfileInterpolation, SdfNode, sample_1d_profile};

const HELIX_LUT_SAMPLES: usize = 256;

#[derive(Clone, Copy, Debug)]
struct HelixStationSample {
    r_inner: f32,
    r_mid: f32,
    cos_slope: f32,
    half_w: f32,
    half_h: f32,
    cos_alpha: f32,
    theta_twist: f32,
    t_liner: f32,
}

/// Configuration for [`HelicalChannelField`].
#[derive(Clone, Debug)]
pub struct HelicalChannelConfig {
    pub axial_coords_m: Vec<f32>,
    pub r_inner_m: Vec<f32>,
    pub n_channels: usize,
    pub channel_width_m: Vec<f32>,
    pub channel_height_m: Vec<f32>,
    pub inner_liner_thickness_m: Vec<f32>,
    pub helix_angle_deg: Vec<f32>,
    pub inlet_manifold_width_m: f32,
    pub inlet_manifold_height_m: f32,
    pub outlet_manifold_width_m: f32,
    pub outlet_manifold_height_m: f32,
    pub manifold_blend_m: f32,
    pub channel_fillet_m: f32,
    pub interpolation: ProfileInterpolation,
    pub axis_is_x: bool,
}

/// Closed-form variable-pitch helical regenerative cooling channels + annular manifolds.
///
/// Positive outside channels and negative inside coolant passages, so subtracting this field
/// from an outer jacket shell carves leak-free channels and inlet/outlet plenums.
pub struct HelicalChannelField {
    pub n_channels: usize,
    pub axis_is_x: bool,
    pub x_min: f32,
    pub x_max: f32,
    pub r_max: f32,
    x_ch_min: f32,
    x_ch_max: f32,
    inlet_manifold_width_m: f32,
    inlet_manifold_height_m: f32,
    inlet_r_center_m: f32,
    inlet_x_center_m: f32,
    outlet_manifold_width_m: f32,
    outlet_manifold_height_m: f32,
    outlet_r_center_m: f32,
    outlet_x_center_m: f32,
    manifold_blend_m: f32,
    channel_fillet_m: f32,
    lut: Vec<HelixStationSample>,
}

impl HelicalChannelField {
    pub fn new(cfg: HelicalChannelConfig) -> Self {
        let mut indices: Vec<usize> = (0..cfg.axial_coords_m.len()).collect();
        indices.sort_by(|&i, &j| cfg.axial_coords_m[i].total_cmp(&cfg.axial_coords_m[j]));

        let xs: Vec<f32> = indices.iter().map(|&i| cfg.axial_coords_m[i]).collect();
        let rs: Vec<f32> = indices
            .iter()
            .map(|&i| cfg.r_inner_m[i].max(1.0e-4))
            .collect();
        let ws: Vec<f32> = indices
            .iter()
            .map(|&i| cfg.channel_width_m[i].max(1.0e-5))
            .collect();
        let hs: Vec<f32> = indices
            .iter()
            .map(|&i| cfg.channel_height_m[i].max(1.0e-5))
            .collect();
        let tls: Vec<f32> = indices
            .iter()
            .map(|&i| cfg.inner_liner_thickness_m[i].max(0.0))
            .collect();
        let alphas: Vec<f32> = indices
            .iter()
            .map(|&i| cfg.helix_angle_deg[i].clamp(-75.0, 75.0))
            .collect();

        let x_min = xs[0];
        let x_max = xs[xs.len() - 1].max(x_min + 1.0e-5);
        let dx = (x_max - x_min) / ((HELIX_LUT_SAMPLES - 1) as f32);
        let eval_xs: Vec<f32> = (0..HELIX_LUT_SAMPLES)
            .map(|i| x_min + (i as f32) * dx)
            .collect();

        let r_s = sample_1d_profile(&xs, &rs, &eval_xs, cfg.interpolation);
        let w_s = sample_1d_profile(&xs, &ws, &eval_xs, cfg.interpolation);
        let h_s = sample_1d_profile(&xs, &hs, &eval_xs, cfg.interpolation);
        let tl_s = sample_1d_profile(&xs, &tls, &eval_xs, cfg.interpolation);
        let a_s = sample_1d_profile(&xs, &alphas, &eval_xs, cfg.interpolation);

        let mut r_mid = vec![0.0_f32; HELIX_LUT_SAMPLES];
        for i in 0..HELIX_LUT_SAMPLES {
            r_mid[i] = r_s[i].max(1.0e-4) + tl_s[i].max(0.0) + 0.5 * h_s[i].max(1.0e-5);
        }

        let mut dr_dx = vec![0.0_f32; HELIX_LUT_SAMPLES];
        for i in 0..HELIX_LUT_SAMPLES {
            dr_dx[i] = if i == 0 {
                (r_mid[1] - r_mid[0]) / dx
            } else if i + 1 == HELIX_LUT_SAMPLES {
                (r_mid[i] - r_mid[i - 1]) / dx
            } else {
                (r_mid[i + 1] - r_mid[i - 1]) / (2.0 * dx)
            };
        }

        let mut lut = Vec::with_capacity(HELIX_LUT_SAMPLES);
        let mut theta_acc = 0.0_f32;
        let mut r_max = 0.0_f32;

        for i in 0..HELIX_LUT_SAMPLES {
            let slope = (1.0 + dr_dx[i] * dr_dx[i]).sqrt();
            let alpha_rad = a_s[i].clamp(-75.0, 75.0).to_radians();
            let integrand = alpha_rad.tan() * slope / r_mid[i].max(1.0e-4);

            if i > 0 {
                let prev_slope = (1.0 + dr_dx[i - 1] * dr_dx[i - 1]).sqrt();
                let prev_alpha = a_s[i - 1].clamp(-75.0, 75.0).to_radians();
                let prev_int = prev_alpha.tan() * prev_slope / r_mid[i - 1].max(1.0e-4);
                theta_acc += 0.5 * (prev_int + integrand) * dx;
            }

            let half_h = 0.5 * h_s[i].max(1.0e-5);
            let half_w = 0.5 * w_s[i].max(1.0e-5);
            r_max = r_max.max(r_mid[i] + half_h);

            lut.push(HelixStationSample {
                r_inner: r_s[i].max(1.0e-4),
                r_mid: r_mid[i],
                cos_slope: 1.0 / slope,
                half_w,
                half_h,
                cos_alpha: alpha_rad.cos().max(0.1),
                theta_twist: theta_acc,
                t_liner: tl_s[i].max(0.0),
            });
        }

        let in_w = cfg.inlet_manifold_width_m.max(0.0);
        let in_h = cfg.inlet_manifold_height_m.max(0.0);
        let out_w = cfg.outlet_manifold_width_m.max(0.0);
        let out_h = cfg.outlet_manifold_height_m.max(0.0);

        let first = lut[0];
        let last = lut[HELIX_LUT_SAMPLES - 1];
        let in_r_center = first.r_inner + first.t_liner + 0.5 * in_h;
        let out_r_center = last.r_inner + last.t_liner + 0.5 * out_h;
        r_max = r_max
            .max(in_r_center + 0.5 * in_h)
            .max(out_r_center + 0.5 * out_h)
            + cfg.manifold_blend_m.max(0.0);

        let span = x_max - x_min;
        let x_ch_min = x_min + (0.35 * in_w).min(0.25 * span);
        let x_ch_max = x_max - (0.35 * out_w).min(0.25 * span);

        Self {
            n_channels: cfg.n_channels.max(1),
            axis_is_x: cfg.axis_is_x,
            x_min,
            x_max,
            r_max,
            x_ch_min,
            x_ch_max,
            inlet_manifold_width_m: in_w,
            inlet_manifold_height_m: in_h,
            inlet_r_center_m: in_r_center,
            inlet_x_center_m: x_min + 0.5 * in_w,
            outlet_manifold_width_m: out_w,
            outlet_manifold_height_m: out_h,
            outlet_r_center_m: out_r_center,
            outlet_x_center_m: x_max - 0.5 * out_w,
            manifold_blend_m: cfg.manifold_blend_m.max(0.0),
            channel_fillet_m: cfg.channel_fillet_m.max(0.0),
            lut,
        }
    }

    #[inline]
    fn sample_lut(&self, x: f32) -> HelixStationSample {
        let u = ((x - self.x_min) / (self.x_max - self.x_min).max(1.0e-6)).clamp(0.0, 1.0)
            * ((HELIX_LUT_SAMPLES - 1) as f32);
        let i0 = (u.floor() as usize).min(HELIX_LUT_SAMPLES - 2);
        let t = u - (i0 as f32);
        let a = self.lut[i0];
        let b = self.lut[i0 + 1];
        HelixStationSample {
            r_inner: a.r_inner + t * (b.r_inner - a.r_inner),
            r_mid: a.r_mid + t * (b.r_mid - a.r_mid),
            cos_slope: a.cos_slope + t * (b.cos_slope - a.cos_slope),
            half_w: a.half_w + t * (b.half_w - a.half_w),
            half_h: a.half_h + t * (b.half_h - a.half_h),
            cos_alpha: a.cos_alpha + t * (b.cos_alpha - a.cos_alpha),
            theta_twist: a.theta_twist + t * (b.theta_twist - a.theta_twist),
            t_liner: a.t_liner + t * (b.t_liner - a.t_liner),
        }
    }

    /// Return cumulative helical twist angle `[rad]` at axial station `x` `[m]`.
    pub fn helix_twist_at(&self, x: f32) -> f32 {
        self.sample_lut(x).theta_twist
    }

    #[inline]
    fn annular_box_sdf(r: f32, x: f32, r_c: f32, x_c: f32, h: f32, w: f32, fillet: f32) -> f32 {
        let hh = 0.5 * h;
        let hw = 0.5 * w;
        let rf = fillet.min(0.4 * hh).min(0.4 * hw);
        let q = Vec2::new((r - r_c).abs() - (hh - rf).max(0.0), (x - x_c).abs() - (hw - rf).max(0.0));
        q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0) - rf
    }
}

impl SdfNode for HelicalChannelField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let (x, r, theta) = if self.axis_is_x {
            (p.x, p.y.hypot(p.z), p.z.atan2(p.y))
        } else {
            (p.z, p.x.hypot(p.y), p.y.atan2(p.x))
        };

        let st = self.sample_lut(x);
        let d_n = (r - st.r_mid) * st.cos_slope;

        let pitch = TAU / (self.n_channels as f32);
        let dtheta = theta - st.theta_twist;
        let phi = (dtheta + 0.5 * pitch).rem_euclid(pitch) - 0.5 * pitch;
        let d_perp = r.max(0.25 * st.r_mid) * phi * st.cos_alpha;

        let rf = self
            .channel_fillet_m
            .min(0.45 * st.half_w)
            .min(0.45 * st.half_h);
        let q_sec = Vec2::new(
            d_perp.abs() - (st.half_w - rf).max(0.0),
            d_n.abs() - (st.half_h - rf).max(0.0),
        );
        let d_cross = q_sec.max(Vec2::ZERO).length() + q_sec.x.max(q_sec.y).min(0.0) - rf;
        let d_axial = (self.x_ch_min - x).max(x - self.x_ch_max);
        let d_channels =
            Vec2::new(d_cross.max(0.0), d_axial.max(0.0)).length() + d_cross.max(d_axial).min(0.0);

        let mut d_man = f32::INFINITY;
        if self.inlet_manifold_width_m > 0.0 && self.inlet_manifold_height_m > 0.0 {
            d_man = d_man.min(Self::annular_box_sdf(
                r,
                x,
                self.inlet_r_center_m,
                self.inlet_x_center_m,
                self.inlet_manifold_height_m,
                self.inlet_manifold_width_m,
                self.channel_fillet_m,
            ));
        }
        if self.outlet_manifold_width_m > 0.0 && self.outlet_manifold_height_m > 0.0 {
            d_man = d_man.min(Self::annular_box_sdf(
                r,
                x,
                self.outlet_r_center_m,
                self.outlet_x_center_m,
                self.outlet_manifold_height_m,
                self.outlet_manifold_width_m,
                self.channel_fillet_m,
            ));
        }

        if d_man.is_infinite() {
            d_channels
        } else {
            smin_poly(d_channels, d_man, self.manifold_blend_m)
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let pad = self.manifold_blend_m.max(self.channel_fillet_m);
        let x0 = self.x_min - pad;
        let x1 = self.x_max + pad;
        let r = self.r_max + pad;
        if self.axis_is_x {
            (Vec3::new(x0, -r, -r), Vec3::new(x1, r, r))
        } else {
            (Vec3::new(-r, -r, x0), Vec3::new(r, r, x1))
        }
    }

    fn lipschitz(&self) -> f32 {
        1.6
    }
}

/// Spatial lattice primitive inside [`LatticeField`].
#[derive(Clone, Copy, Debug)]
pub enum LatticePrimitive {
    Node { center: Vec3, radius: f32 },
    Strut { a: Vec3, b: Vec3, r_a: f32, r_b: f32 },
}

impl LatticePrimitive {
    #[inline]
    fn aabb(&self) -> (Vec3, Vec3) {
        match *self {
            Self::Node { center, radius } => {
                let r = Vec3::splat(radius);
                (center - r, center + r)
            }
            Self::Strut { a, b, r_a, r_b } => {
                let lo_a = a - Vec3::splat(r_a);
                let lo_b = b - Vec3::splat(r_b);
                let hi_a = a + Vec3::splat(r_a);
                let hi_b = b + Vec3::splat(r_b);
                (lo_a.min(lo_b), hi_a.max(hi_b))
            }
        }
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        match *self {
            Self::Node { center, .. } => center,
            Self::Strut { a, b, .. } => 0.5 * (a + b),
        }
    }

    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        match *self {
            Self::Node { center, radius } => (p - center).length() - radius,
            Self::Strut { a, b, r_a, r_b } => sd_round_cone(p, a, b, r_a, r_b),
        }
    }
}

/// Exact SDF of a linearly tapered round-capped strut (Exact Inigo Quilez RoundCone).
#[inline]
pub fn sd_round_cone(p: Vec3, a: Vec3, b: Vec3, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.dot(ba);
    if l2 <= 1.0e-12 {
        return (p - a).length() - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    if a2 <= 1.0e-12 {
        return if r1 >= r2 {
            (p - a).length() - r1
        } else {
            (p - b).length() - r2
        };
    }

    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x_vec = pa * l2 - ba * y;
    let x2 = x_vec.dot(x_vec);
    let y2 = y * y * l2;
    let z2 = z * z * l2;

    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        (x2 + z2).sqrt() * il2 - r2
    } else if y.signum() * a2 * y2 < k {
        (x2 + y2).sqrt() * il2 - r1
    } else {
        ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
    }
}

#[inline]
fn aabb_distance(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let d = (bmin - p).max(p - bmax).max(Vec3::ZERO);
    d.length()
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    first_or_left: u32,
    count_or_right: u32,
    is_leaf: bool,
}

/// BVH-accelerated node-and-tapered-strut lattice field with smooth-min joint fillets.
pub struct LatticeField {
    pub node_count: usize,
    pub strut_count: usize,
    pub blend_radius_m: f32,
    primitives: Vec<LatticePrimitive>,
    bvh: Vec<BvhNode>,
}

impl LatticeField {
    pub fn new(
        nodes: &[(Vec3, f32)],
        struts: &[(usize, usize, f32, f32)],
        blend_radius_m: f32,
    ) -> Self {
        let mut primitives = Vec::with_capacity(nodes.len() + struts.len());
        for &(center, radius) in nodes {
            primitives.push(LatticePrimitive::Node {
                center,
                radius: radius.max(1.0e-5),
            });
        }
        let mut valid_struts = 0_usize;
        for &(ia, ib, ra, rb) in struts {
            if ia < nodes.len() && ib < nodes.len() {
                primitives.push(LatticePrimitive::Strut {
                    a: nodes[ia].0,
                    b: nodes[ib].0,
                    r_a: ra.max(1.0e-5),
                    r_b: rb.max(1.0e-5),
                });
                valid_struts += 1;
            }
        }

        let mut bvh = Vec::with_capacity(primitives.len().max(1) * 2);
        if !primitives.is_empty() {
            let count = primitives.len();
            Self::build_bvh_recursive(&mut primitives, &mut bvh, 0, count);
        }

        Self {
            node_count: nodes.len(),
            strut_count: valid_struts,
            blend_radius_m: blend_radius_m.max(0.0),
            primitives,
            bvh,
        }
    }

    fn build_bvh_recursive(
        prims: &mut [LatticePrimitive],
        bvh: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);

        for prim in &prims[start..end] {
            let (pmin, pmax) = prim.aabb();
            bmin = bmin.min(pmin);
            bmax = bmax.max(pmax);
            let c = prim.centroid();
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }

        let node_idx = bvh.len() as u32;
        let count = end - start;
        if count <= 4 {
            bvh.push(BvhNode {
                bmin,
                bmax,
                first_or_left: start as u32,
                count_or_right: count as u32,
                is_leaf: true,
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

        let mid = start + count / 2;
        prims[start..end].select_nth_unstable_by(count / 2, |a, b| {
            a.centroid()[axis].total_cmp(&b.centroid()[axis])
        });

        bvh.push(BvhNode {
            bmin,
            bmax,
            first_or_left: 0,
            count_or_right: 0,
            is_leaf: false,
        });
        let left = Self::build_bvh_recursive(prims, bvh, start, mid);
        let right = Self::build_bvh_recursive(prims, bvh, mid, end);
        bvh[node_idx as usize].first_or_left = left;
        bvh[node_idx as usize].count_or_right = right;
        node_idx
    }

    pub fn bvh_node_count(&self) -> usize {
        self.bvh.len()
    }

    #[inline]
    fn fold_sorted_smooth_min(cands: &mut [f32], min_d: f32, k: f32) -> f32 {
        if cands.is_empty() {
            return min_d;
        }
        if k <= 1.0e-9 {
            return min_d;
        }
        cands.sort_unstable_by(|a, b| a.total_cmp(b));
        let limit = min_d + k;
        let mut acc = cands[0];
        for &d in &cands[1..] {
            if d >= limit {
                break;
            }
            acc = smin_poly(acc, d, k);
        }
        acc
    }

    /// Reference unpruned brute-force distance over all nodes and struts.
    pub fn brute_force_distance(&self, p: Vec3) -> f32 {
        if self.primitives.is_empty() {
            return f32::INFINITY;
        }
        let mut min_d = f32::INFINITY;
        let mut dists = Vec::with_capacity(self.primitives.len());
        for prim in &self.primitives {
            let d = prim.distance(p);
            if d < min_d {
                min_d = d;
            }
            dists.push(d);
        }
        Self::fold_sorted_smooth_min(&mut dists, min_d, self.blend_radius_m)
    }
}

impl SdfNode for LatticeField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        if self.bvh.is_empty() {
            return f32::INFINITY;
        }

        let k = self.blend_radius_m;
        let mut best_d = f32::INFINITY;
        let mut candidates = [0.0_f32; 64];
        let mut cand_len = 0_usize;
        let mut overflow_cands: Option<Vec<f32>> = None;

        let mut stack = [(0_u32, 0.0_f32); 64];
        let root = self.bvh[0];
        let root_dist = aabb_distance(p, root.bmin, root.bmax);
        stack[0] = (0, root_dist);
        let mut sp = 1_usize;

        while sp > 0 {
            sp -= 1;
            let (idx, node_lb) = stack[sp];
            if node_lb > 0.0 && node_lb >= best_d + k {
                continue;
            }

            let node = self.bvh[idx as usize];
            if node.is_leaf {
                let s = node.first_or_left as usize;
                let e = s + node.count_or_right as usize;
                for prim in &self.primitives[s..e] {
                    let d = prim.distance(p);
                    if d < best_d {
                        best_d = d;
                    }
                    if k > 1.0e-9 && d < best_d + k {
                        if let Some(ref mut vec) = overflow_cands {
                            vec.push(d);
                        } else if cand_len < candidates.len() {
                            candidates[cand_len] = d;
                            cand_len += 1;
                        } else {
                            let mut vec = candidates.to_vec();
                            vec.push(d);
                            overflow_cands = Some(vec);
                        }
                    }
                }
            } else {
                let li = node.first_or_left;
                let ri = node.count_or_right;
                let dl = aabb_distance(p, self.bvh[li as usize].bmin, self.bvh[li as usize].bmax);
                let dr = aabb_distance(p, self.bvh[ri as usize].bmin, self.bvh[ri as usize].bmax);
                let cutoff = best_d + k;

                // Push farther child first so closer child pops first on LIFO stack.
                if dl <= dr {
                    if (dr == 0.0 || dr < cutoff) && sp < stack.len() {
                        stack[sp] = (ri, dr);
                        sp += 1;
                    }
                    if (dl == 0.0 || dl < cutoff) && sp < stack.len() {
                        stack[sp] = (li, dl);
                        sp += 1;
                    }
                } else {
                    if (dl == 0.0 || dl < cutoff) && sp < stack.len() {
                        stack[sp] = (li, dl);
                        sp += 1;
                    }
                    if (dr == 0.0 || dr < cutoff) && sp < stack.len() {
                        stack[sp] = (ri, dr);
                        sp += 1;
                    }
                }
            }
        }

        if k <= 1.0e-9 {
            return best_d;
        }
        if let Some(mut vec) = overflow_cands {
            Self::fold_sorted_smooth_min(&mut vec, best_d, k)
        } else {
            Self::fold_sorted_smooth_min(&mut candidates[..cand_len], best_d, k)
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        if self.bvh.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let pad = Vec3::splat(self.blend_radius_m);
        (self.bvh[0].bmin - pad, self.bvh[0].bmax + pad)
    }

    fn lipschitz(&self) -> f32 {
        1.2
    }
}

/// Supported Triply Periodic Minimal Surface families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpmsType {
    Gyroid,
    SchwarzD,
    SplitP,
}

/// Configuration for [`TpmsField`].
#[derive(Clone)]
pub struct TpmsConfig {
    pub tpms_type: TpmsType,
    pub cell_size_m: Vec3,
    pub base_thickness_m: f32,
    pub radial_grad_m: f32,
    pub axial_grad_m: f32,
    pub min_thickness_m: f32,
    pub max_thickness_m: f32,
    pub skin_thickness_m: f32,
    pub skin_blend_m: f32,
    pub axis_is_x: bool,
    pub solid_network: bool,
    pub container: Arc<dyn SdfNode>,
}

/// Spatially graded Triply Periodic Minimal Surface field clipped and blended to a skin container.
pub struct TpmsField {
    pub tpms_type: TpmsType,
    pub cell_size_m: Vec3,
    pub base_thickness_m: f32,
    pub radial_grad_m: f32,
    pub axial_grad_m: f32,
    pub min_thickness_m: f32,
    pub max_thickness_m: f32,
    pub skin_thickness_m: f32,
    pub skin_blend_m: f32,
    pub axis_is_x: bool,
    pub solid_network: bool,
    pub container: Arc<dyn SdfNode>,
    r_ref_m: f32,
    x_min_m: f32,
    x_span_m: f32,
}

impl TpmsField {
    pub fn new(cfg: TpmsConfig) -> Self {
        let cell = cfg.cell_size_m.max(Vec3::splat(1.0e-4));
        let (bmin, bmax) = cfg.container.bounds();
        let (r_ref_m, x_min_m, x_span_m) = if cfg.axis_is_x {
            let ry = bmin.y.abs().max(bmax.y.abs());
            let rz = bmin.z.abs().max(bmax.z.abs());
            (
                ry.hypot(rz).max(1.0e-4),
                bmin.x,
                (bmax.x - bmin.x).max(1.0e-4),
            )
        } else {
            let rx = bmin.x.abs().max(bmax.x.abs());
            let ry = bmin.y.abs().max(bmax.y.abs());
            (
                rx.hypot(ry).max(1.0e-4),
                bmin.z,
                (bmax.z - bmin.z).max(1.0e-4),
            )
        };

        let t_lo = cfg.min_thickness_m.max(1.0e-5);
        let t_hi = cfg.max_thickness_m.max(t_lo);

        Self {
            tpms_type: cfg.tpms_type,
            cell_size_m: cell,
            base_thickness_m: cfg.base_thickness_m.max(1.0e-5),
            radial_grad_m: cfg.radial_grad_m,
            axial_grad_m: cfg.axial_grad_m,
            min_thickness_m: t_lo,
            max_thickness_m: t_hi,
            skin_thickness_m: cfg.skin_thickness_m.max(0.0),
            skin_blend_m: cfg.skin_blend_m.max(0.0),
            axis_is_x: cfg.axis_is_x,
            solid_network: cfg.solid_network,
            container: cfg.container,
            r_ref_m,
            x_min_m,
            x_span_m,
        }
    }

    /// Compute Taubin-normalized signed distance to the zero minimal surface `[m]` at point `p`.
    #[inline]
    pub fn surface_distance(&self, p: Vec3) -> f32 {
        let k = Vec3::splat(TAU) / self.cell_size_m;
        let q = p * k;
        let u = q.x;
        let v = q.y;
        let w = q.z;

        let (f, df_dq) = match self.tpms_type {
            TpmsType::Gyroid => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let (sw, cw) = w.sin_cos();
                let f_val = su * cv + sv * cw + sw * cu;
                let g = Vec3::new(cu * cv - sw * su, -su * sv + cv * cw, -sv * sw + cw * cu);
                (f_val, g)
            }
            TpmsType::SchwarzD => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let (sw, cw) = w.sin_cos();
                let f_val = su * sv * sw + su * cv * cw + cu * sv * cw + cu * cv * sw;
                let dfu = cu * sv * sw + cu * cv * cw - su * sv * cw - su * cv * sw;
                let dfv = su * cv * sw - su * sv * cw + cu * cv * cw - cu * sv * sw;
                let dfw = su * sv * cw - su * cv * sw - cu * sv * sw + cu * cv * cw;
                (f_val, Vec3::new(dfu, dfv, dfw))
            }
            TpmsType::SplitP => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let (sw, cw) = w.sin_cos();
                let (s2u, c2u) = (2.0 * u).sin_cos();
                let (s2v, c2v) = (2.0 * v).sin_cos();
                let (s2w, c2w) = (2.0 * w).sin_cos();

                let f_val = 1.1 * (s2u * sw * cv + s2v * su * cw + s2w * sv * cu)
                    - 0.2 * (c2u * c2v + c2v * c2w + c2w * c2u)
                    - 0.4 * (c2u + c2v + c2w);

                let dfu = 1.1 * (2.0 * c2u * sw * cv + s2v * cu * cw - s2w * sv * su)
                    + 0.4 * s2u * (c2v + c2w)
                    + 0.8 * s2u;
                let dfv = 1.1 * (2.0 * c2v * su * cw + s2w * cv * cu - s2u * sw * sv)
                    + 0.4 * s2v * (c2w + c2u)
                    + 0.8 * s2v;
                let dfw = 1.1 * (2.0 * c2w * sv * cu + s2u * cw * cv - s2v * su * sw)
                    + 0.4 * s2w * (c2u + c2v)
                    + 0.8 * s2w;
                (f_val, Vec3::new(dfu, dfv, dfw))
            }
        };

        let grad_len = (df_dq * k).length().max(1.0e-4 * PI);
        f / grad_len
    }

    #[inline]
    pub fn local_thickness(&self, p: Vec3) -> f32 {
        let (r, x) = if self.axis_is_x {
            (p.yz().length(), p.x)
        } else {
            (p.xy().length(), p.z)
        };
        let r_frac = (r / self.r_ref_m).clamp(0.0, 2.0);
        let x_frac = ((x - self.x_min_m) / self.x_span_m).clamp(0.0, 1.0);
        (self.base_thickness_m + self.radial_grad_m * r_frac + self.axial_grad_m * x_frac)
            .clamp(self.min_thickness_m, self.max_thickness_m)
    }
}

impl SdfNode for TpmsField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let d_cont = self.container.distance(p);
        // Fast far-outside bypass before evaluating trig lattice
        let skin_pad = self.skin_thickness_m + self.skin_blend_m + self.max_thickness_m;
        if d_cont > skin_pad {
            return d_cont;
        }

        let d_surf = self.surface_distance(p);
        let t = self.local_thickness(p);
        let d_tpms = if self.solid_network {
            d_surf - 0.5 * t
        } else {
            d_surf.abs() - 0.5 * t
        };

        let d_core = d_tpms.max(d_cont);
        if self.skin_thickness_m <= 1.0e-7 {
            return d_core;
        }

        let d_skin = d_cont.max(-(d_cont + self.skin_thickness_m));
        smin_poly(d_core, d_skin, self.skin_blend_m).max(d_cont)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        self.container.bounds()
    }

    fn lipschitz(&self) -> f32 {
        2.0
    }
}
