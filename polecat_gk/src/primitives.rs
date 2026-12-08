use glam::{Mat4, Vec2, Vec3, Vec3Swizzles};
use std::sync::Arc;

/// Analytical or revolved 3D Signed Distance Field primitive/composite node.
pub trait SdfNode: Send + Sync {
    /// Signed Euclidean distance in meters (`< 0` inside, `0` on surface, `> 0` outside).
    fn distance(&self, p: Vec3) -> f32;

    /// Conservative axis-aligned bounding box `(min_corner, max_corner)` in meters.
    fn bounds(&self) -> (Vec3, Vec3);

    /// Conservative Lipschitz constant (>= 1.0) used for safe brick center culling.
    fn lipschitz(&self) -> f32 {
        1.0
    }
}

/// Interpolation mode for revolved 1D radial contours `r(x)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileInterpolation {
    Linear,
    CubicSpline,
}

/// 3D affine transform wrapper backed by `glam::Mat4`.
pub struct TransformedSdf {
    pub child: Arc<dyn SdfNode>,
    pub transform: Mat4,
    pub inv_transform: Mat4,
    pub min_scale: f32,
    pub max_scale: f32,
}

impl TransformedSdf {
    pub fn new(child: Arc<dyn SdfNode>, transform: Mat4) -> Self {
        let sx = transform.x_axis.truncate().length();
        let sy = transform.y_axis.truncate().length();
        let sz = transform.z_axis.truncate().length();
        let min_scale = sx.min(sy).min(sz).max(1.0e-6);
        let max_scale = sx.max(sy).max(sz).max(1.0e-6);
        Self {
            child,
            transform,
            inv_transform: transform.inverse(),
            min_scale,
            max_scale,
        }
    }
}

impl SdfNode for TransformedSdf {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let q = self.inv_transform.transform_point3(p);
        self.child.distance(q) * self.min_scale
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (bmin, bmax) = self.child.bounds();
        let mut out_min = Vec3::splat(f32::INFINITY);
        let mut out_max = Vec3::splat(f32::NEG_INFINITY);
        for &x in &[bmin.x, bmax.x] {
            for &y in &[bmin.y, bmax.y] {
                for &z in &[bmin.z, bmax.z] {
                    let c = self.transform.transform_point3(Vec3::new(x, y, z));
                    out_min = out_min.min(c);
                    out_max = out_max.max(c);
                }
            }
        }
        (out_min, out_max)
    }

    fn lipschitz(&self) -> f32 {
        self.child.lipschitz() * (self.max_scale / self.min_scale).max(1.0)
    }
}

/// Exact Sphere SDF centered at the origin.
pub struct Sphere {
    pub radius: f32,
}

impl SdfNode for Sphere {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        p.length() - self.radius
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.radius);
        (-r, r)
    }
}

/// Exact Z-aligned capped circular Cylinder SDF centered at the origin.
pub struct Cylinder {
    pub radius: f32,
    pub half_height: f32,
}

impl SdfNode for Cylinder {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let d = Vec2::new(p.xy().length() - self.radius, p.z.abs() - self.half_height);
        d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.radius, -self.radius, -self.half_height),
            Vec3::new(self.radius, self.radius, self.half_height),
        )
    }
}

/// Exact Z-aligned capped Cone Frustum SDF (`z in [-half_height, +half_height]`).
pub struct ConeFrustum {
    pub r_bottom: f32,
    pub r_top: f32,
    pub half_height: f32,
}

impl SdfNode for ConeFrustum {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let r1 = self.r_bottom;
        let r2 = self.r_top;
        let h = self.half_height;
        let q = Vec2::new(p.xy().length(), p.z);
        let k1 = Vec2::new(r2, h);
        let k2 = Vec2::new(r2 - r1, 2.0 * h);
        let ca = Vec2::new(
            q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }),
            q.y.abs() - h,
        );
        let k2_len_sq = k2.length_squared().max(1.0e-12);
        let t = ((k1 - q).dot(k2) / k2_len_sq).clamp(0.0, 1.0);
        let cb = q - k1 + k2 * t;
        let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
        s * ca.length_squared().min(cb.length_squared()).sqrt()
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let rmax = self.r_bottom.max(self.r_top);
        (
            Vec3::new(-rmax, -rmax, -self.half_height),
            Vec3::new(rmax, rmax, self.half_height),
        )
    }
}

/// Exact Torus SDF lying in the XY plane around the Z axis.
pub struct Torus {
    pub major_radius: f32,
    pub minor_radius: f32,
}

impl SdfNode for Torus {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let q = Vec2::new(p.xy().length() - self.major_radius, p.z);
        q.length() - self.minor_radius
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r = self.major_radius + self.minor_radius;
        (
            Vec3::new(-r, -r, -self.minor_radius),
            Vec3::new(r, r, self.minor_radius),
        )
    }
}

/// Exact axis-aligned Box SDF centered at the origin.
pub struct BoxPrimitive {
    pub half_extents: Vec3,
}

impl SdfNode for BoxPrimitive {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let q = p.abs() - self.half_extents;
        q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (-self.half_extents, self.half_extents)
    }
}

/// Exact Capsule SDF between endpoints `a` and `b` with radius `radius`.
pub struct Capsule {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}

impl SdfNode for Capsule {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let pa = p - self.a;
        let ba = self.b - self.a;
        let denom = ba.length_squared().max(1.0e-12);
        let h = (pa.dot(ba) / denom).clamp(0.0, 1.0);
        (pa - ba * h).length() - self.radius
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.radius);
        (self.a.min(self.b) - r, self.a.max(self.b) + r)
    }
}

struct NaturalCubicSpline1D {
    xs: Vec<f64>,
    ys: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl NaturalCubicSpline1D {
    fn fit(xs_in: &[f32], ys_in: &[f32]) -> Self {
        let n = xs_in.len();
        let xs: Vec<f64> = xs_in.iter().map(|&v| f64::from(v)).collect();
        let ys: Vec<f64> = ys_in.iter().map(|&v| f64::from(v)).collect();
        let last = n - 1;
        let mut h = vec![0.0_f64; last];
        for i in 0..last {
            h[i] = (xs[i + 1] - xs[i]).max(1.0e-9);
        }

        let mut alpha = vec![0.0_f64; n];
        for i in 1..last {
            alpha[i] =
                (3.0 / h[i]) * (ys[i + 1] - ys[i]) - (3.0 / h[i - 1]) * (ys[i] - ys[i - 1]);
        }

        let mut l = vec![1.0_f64; n];
        let mut mu = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        for i in 1..last {
            l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        let mut c = vec![0.0_f64; n];
        let mut b = vec![0.0_f64; last];
        let mut d = vec![0.0_f64; last];
        for j in (0..last).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }

        Self { xs, ys, b, c, d }
    }

    fn eval(&self, x: f64) -> f32 {
        let last = self.xs.len() - 1;
        if x <= self.xs[0] {
            return self.ys[0] as f32;
        }
        if x >= self.xs[last] {
            return self.ys[last] as f32;
        }
        let mut seg = 0_usize;
        for i in 0..last {
            if x >= self.xs[i] && x <= self.xs[i + 1] {
                seg = i;
                break;
            }
        }
        let dx = x - self.xs[seg];
        let y = self.ys[seg] + self.b[seg] * dx + self.c[seg] * dx * dx + self.d[seg] * dx * dx * dx;
        y as f32
    }
}

/// Evaluate a sorted 1D curve `(xs, ys)` at arbitrary query coordinates `eval_xs`.
pub fn sample_1d_profile(
    xs: &[f32],
    ys: &[f32],
    eval_xs: &[f32],
    interpolation: ProfileInterpolation,
) -> Vec<f32> {
    if xs.is_empty() || ys.is_empty() {
        return vec![0.0; eval_xs.len()];
    }
    if xs.len() == 1 {
        return vec![ys[0]; eval_xs.len()];
    }

    if interpolation == ProfileInterpolation::CubicSpline && xs.len() >= 3 {
        let spline = NaturalCubicSpline1D::fit(xs, ys);
        return eval_xs.iter().map(|&x| spline.eval(f64::from(x))).collect();
    }

    let last = xs.len() - 1;
    eval_xs
        .iter()
        .map(|&x| {
            if x <= xs[0] {
                return ys[0];
            }
            if x >= xs[last] {
                return ys[last];
            }
            for i in 0..last {
                if x >= xs[i] && x <= xs[i + 1] {
                    let dx = xs[i + 1] - xs[i];
                    let t = if dx.abs() > 1.0e-12 {
                        (x - xs[i]) / dx
                    } else {
                        0.0
                    };
                    return ys[i] + t * (ys[i + 1] - ys[i]);
                }
            }
            ys[last]
        })
        .collect()
}

/// Subdivide `(axial_x, radial_r)` knots into a polyline via natural cubic spline interpolation.
fn build_natural_cubic_polyline(xs: &[f32], rs: &[f32], subdivisions: usize) -> Vec<Vec2> {
    let n = xs.len();
    if n < 3 || subdivisions <= 1 {
        return xs
            .iter()
            .zip(rs.iter())
            .map(|(&x, &r)| Vec2::new(r.max(0.0), x))
            .collect();
    }

    let rs_clamped: Vec<f32> = rs.iter().map(|&v| v.max(0.0)).collect();
    let spline = NaturalCubicSpline1D::fit(xs, &rs_clamped);
    let last = n - 1;
    let mut pts = Vec::with_capacity(last * subdivisions + 1);
    for i in 0..last {
        let h_i = f64::from(xs[i + 1] - xs[i]);
        for s in 0..subdivisions {
            let x_val = f64::from(xs[i]) + (s as f64) / (subdivisions as f64) * h_i;
            pts.push(Vec2::new(spline.eval(x_val).max(0.0), x_val as f32));
        }
    }
    pts.push(Vec2::new(rs[last].max(0.0), xs[last]));
    pts
}

#[inline]
fn point_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let denom = ab.length_squared().max(1.0e-18);
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    (p - (a + ab * t)).length_squared()
}

/// Revolved axisymmetric contour primitive (solid or hollow shell `|d| - t/2`).
///
/// Maps any 1D contour `r(x)` (such as a Rao bell nozzle, chamber barrel, or
/// truncated aerospike plug) into an exact 3D revolved SDF.
pub struct RevolvedProfile {
    /// Polyline vertices in `(radial, axial)` coordinates `[m]`.
    pub points_rx: Vec<Vec2>,
    /// Optional wall thickness `[m]`; `Some(t)` yields shell `d_open - t/2`, `None` yields solid.
    pub wall_thickness_m: Option<f32>,
    /// When `true`, revolution is about the X axis; otherwise about the Z axis.
    pub axis_is_x: bool,
    pub r_max: f32,
    pub x_min: f32,
    pub x_max: f32,
}

impl RevolvedProfile {
    pub fn new(
        axial_coords: &[f32],
        radial_coords: &[f32],
        wall_thickness_m: Option<f32>,
        interpolation: ProfileInterpolation,
        axis_is_x: bool,
    ) -> Self {
        let mut pairs: Vec<(f32, f32)> = axial_coords
            .iter()
            .zip(radial_coords.iter())
            .map(|(&x, &r)| (x, r.max(0.0)))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let sorted_x: Vec<f32> = pairs.iter().map(|&(x, _)| x).collect();
        let sorted_r: Vec<f32> = pairs.iter().map(|&(_, r)| r).collect();

        let points_rx = match interpolation {
            ProfileInterpolation::Linear => sorted_x
                .iter()
                .zip(sorted_r.iter())
                .map(|(&x, &r)| Vec2::new(r, x))
                .collect(),
            ProfileInterpolation::CubicSpline => build_natural_cubic_polyline(&sorted_x, &sorted_r, 8),
        };

        let mut r_max = 0.0_f32;
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        for &pt in &points_rx {
            r_max = r_max.max(pt.x);
            x_min = x_min.min(pt.y);
            x_max = x_max.max(pt.y);
        }
        Self {
            points_rx,
            wall_thickness_m,
            axis_is_x,
            r_max,
            x_min,
            x_max,
        }
    }
}

impl SdfNode for RevolvedProfile {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let q = if self.axis_is_x {
            Vec2::new(p.y.hypot(p.z), p.x)
        } else {
            Vec2::new(p.x.hypot(p.y), p.z)
        };

        // Minimum squared distance to the contour curve segments
        let mut min_d_sq = f32::INFINITY;
        for w in self.points_rx.windows(2) {
            min_d_sq = min_d_sq.min(point_segment_dist_sq(q, w[0], w[1]));
        }

        if let Some(wall_t) = self.wall_thickness_m {
            return min_d_sq.sqrt() - 0.5 * wall_t;
        }

        // Solid axisymmetric body: include end-cap disks at z0 and zn in distance check
        // (omitting the symmetry axis r=0 segment so there is no zero-distance artifact on axis).
        let first = self.points_rx[0];
        let last = self.points_rx[self.points_rx.len() - 1];
        let axis_start = Vec2::new(0.0, first.y);
        let axis_end = Vec2::new(0.0, last.y);
        min_d_sq = min_d_sq.min(point_segment_dist_sq(q, axis_start, first));
        min_d_sq = min_d_sq.min(point_segment_dist_sq(q, last, axis_end));

        // Sign via radial interpolation inside [x_min, x_max]
        let inside = if q.y >= first.y && q.y <= last.y {
            let mut r_wall = -1.0_f32;
            for w in self.points_rx.windows(2) {
                let x0 = w[0].y;
                let x1 = w[1].y;
                if (q.y >= x0 && q.y <= x1) || (q.y >= x1 && q.y <= x0) {
                    let dx = x1 - x0;
                    let t = if dx.abs() > 1.0e-12 {
                        ((q.y - x0) / dx).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    r_wall = r_wall.max(w[0].x + t * (w[1].x - w[0].x));
                }
            }
            q.x <= r_wall
        } else {
            false
        };

        let dist = min_d_sq.sqrt();
        if inside { -dist } else { dist }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let pad = self.wall_thickness_m.unwrap_or(0.0) * 0.5;
        let r = self.r_max + pad;
        let x0 = self.x_min - pad;
        let x1 = self.x_max + pad;
        if self.axis_is_x {
            (Vec3::new(x0, -r, -r), Vec3::new(x1, r, r))
        } else {
            (Vec3::new(-r, -r, x0), Vec3::new(r, r, x1))
        }
    }
}
