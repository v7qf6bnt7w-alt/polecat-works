use std::f32::consts::TAU;
use std::sync::Arc;

use polecat_gk::primitives::{ProfileInterpolation, sample_1d_profile};

/// Functional 1D modulation law ``f(u) -> f32`` over normalized station ``u in [0, 1]``
/// (or explicit domain knots for ``Spline`` / ``PhysicsField``).
#[derive(Clone, Debug)]
pub enum LineModulation {
    Constant(f32),
    Linear {
        start: f32,
        end: f32,
    },
    Spline {
        u_knots: Vec<f32>,
        values: Vec<f32>,
        cubic: bool,
    },
    Harmonic {
        base: f32,
        amplitude: f32,
        cycles: f32,
        phase_rad: f32,
    },
    PhysicsField {
        u_coords: Vec<f32>,
        field_values: Vec<f32>,
        scale: f32,
        bias: f32,
        min_val: f32,
        max_val: f32,
    },
    CompositeAdd(Vec<Arc<LineModulation>>),
    CompositeMul {
        a: Arc<LineModulation>,
        b: Arc<LineModulation>,
    },
}

impl LineModulation {
    pub fn constant(val: f32) -> Self {
        Self::Constant(val)
    }

    pub fn linear(start: f32, end: f32) -> Self {
        Self::Linear { start, end }
    }

    pub fn spline(u_knots: Vec<f32>, values: Vec<f32>, cubic: bool) -> Result<Self, String> {
        if u_knots.len() < 2 || u_knots.len() != values.len() {
            return Err("Spline LineModulation requires >=2 matching u_knots and values".into());
        }
        let mut idx: Vec<usize> = (0..u_knots.len()).collect();
        idx.sort_by(|&i, &j| u_knots[i].total_cmp(&u_knots[j]));
        Ok(Self::Spline {
            u_knots: idx.iter().map(|&i| u_knots[i]).collect(),
            values: idx.iter().map(|&i| values[i]).collect(),
            cubic,
        })
    }

    pub fn from_physics_field(
        x_coords: Vec<f32>,
        field_values: Vec<f32>,
        scale: f32,
        bias: f32,
        min_val: f32,
        max_val: f32,
    ) -> Result<Self, String> {
        if x_coords.len() < 2 || x_coords.len() != field_values.len() {
            return Err(
                "PhysicsField LineModulation requires >=2 matching x_coords and field_values".into(),
            );
        }
        let mut idx: Vec<usize> = (0..x_coords.len()).collect();
        idx.sort_by(|&i, &j| x_coords[i].total_cmp(&x_coords[j]));
        let xs: Vec<f32> = idx.iter().map(|&i| x_coords[i]).collect();
        let x0 = xs[0];
        let span = (xs[xs.len() - 1] - x0).max(1.0e-6);
        let u_coords = xs.into_iter().map(|x| (x - x0) / span).collect();
        let sorted_vals: Vec<f32> = idx.iter().map(|&i| field_values[i]).collect();
        Ok(Self::PhysicsField {
            u_coords,
            field_values: sorted_vals,
            scale,
            bias,
            min_val: min_val.min(max_val),
            max_val: min_val.max(max_val),
        })
    }

    #[inline]
    pub fn eval(&self, u: f32) -> f32 {
        let u_c = u.clamp(0.0, 1.0);
        match self {
            Self::Constant(v) => *v,
            Self::Linear { start, end } => *start + (*end - *start) * u_c,
            Self::Spline {
                u_knots,
                values,
                cubic,
            } => {
                let u_lo = u_knots[0];
                let u_hi = u_knots[u_knots.len() - 1];
                let query = u_lo + (u_hi - u_lo) * u_c;
                let mode = if *cubic {
                    ProfileInterpolation::CubicSpline
                } else {
                    ProfileInterpolation::Linear
                };
                sample_1d_profile(u_knots, values, &[query], mode)[0]
            }
            Self::Harmonic {
                base,
                amplitude,
                cycles,
                phase_rad,
            } => *base + *amplitude * (TAU * *cycles * u_c + *phase_rad).sin(),
            Self::PhysicsField {
                u_coords,
                field_values,
                scale,
                bias,
                min_val,
                max_val,
            } => {
                let raw = sample_1d_profile(
                    u_coords,
                    field_values,
                    &[u_c],
                    ProfileInterpolation::Linear,
                )[0];
                (raw * *scale + *bias).clamp(*min_val, *max_val)
            }
            Self::CompositeAdd(items) => items.iter().map(|m| m.eval(u_c)).sum(),
            Self::CompositeMul { a, b } => a.eval(u_c) * b.eval(u_c),
        }
    }

    pub fn min_max(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..=64 {
            let v = self.eval((i as f32) / 64.0);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    pub fn max_slope_du(&self) -> f32 {
        let h = 1.0_f32 / 64.0;
        let mut m = 0.0_f32;
        let mut prev = self.eval(0.0);
        for i in 1..=64 {
            let cur = self.eval((i as f32) * h);
            m = m.max(((cur - prev) / h).abs());
            prev = cur;
        }
        m
    }
}

/// Functional 2D surface modulation ``f(phi, z_norm) -> f32`` over azimuth ``phi in [0, 2*pi)``
/// and normalized axial station ``z_norm in [0, 1]``.
#[derive(Clone, Debug)]
pub enum SurfaceModulation {
    Constant(f32),
    FromLineZ(LineModulation),
    HarmonicRipple {
        base: f32,
        amplitude: f32,
        n_circ: f32,
        n_axial: f32,
        helix_twist_rad: f32,
        phase_rad: f32,
    },
    GridLookup {
        phi_count: usize,
        z_count: usize,
        values: Vec<f32>,
    },
    HelicalRibs {
        base: f32,
        n_ribs: usize,
        rib_height_m: f32,
        rib_width_rad: f32,
        twist_rad: f32,
        flank_blend_rad: f32,
    },
    CompositeAdd(Vec<Arc<SurfaceModulation>>),
}

impl SurfaceModulation {
    pub fn from_grid(phi_count: usize, z_count: usize, values: Vec<f32>) -> Result<Self, String> {
        if phi_count < 2 || z_count < 2 || values.len() != phi_count * z_count {
            return Err("GridLookup requires phi_count>=2, z_count>=2, len=phi_count*z_count".into());
        }
        Ok(Self::GridLookup {
            phi_count,
            z_count,
            values,
        })
    }

    #[inline]
    pub fn eval(&self, phi_rad: f32, z_norm: f32) -> f32 {
        let phi = phi_rad.rem_euclid(TAU);
        let z = z_norm.clamp(0.0, 1.0);
        match self {
            Self::Constant(v) => *v,
            Self::FromLineZ(line) => line.eval(z),
            Self::HarmonicRipple {
                base,
                amplitude,
                n_circ,
                n_axial,
                helix_twist_rad,
                phase_rad,
            } => {
                let ang = *n_circ * phi + *helix_twist_rad * z + *phase_rad;
                let env = if *n_axial > 1.0e-6 {
                    (TAU * *n_axial * z).cos()
                } else {
                    1.0
                };
                *base + *amplitude * ang.cos() * env
            }
            Self::GridLookup {
                phi_count,
                z_count,
                values,
            } => {
                let u_phi = (phi / TAU) * ((*phi_count - 1) as f32);
                let i0 = (u_phi.floor() as usize).min(*phi_count - 2);
                let tx = u_phi - (i0 as f32);

                let u_z = z * ((*z_count - 1) as f32);
                let j0 = (u_z.floor() as usize).min(*z_count - 2);
                let tz = u_z - (j0 as f32);

                let v00 = values[j0 * *phi_count + i0];
                let v10 = values[j0 * *phi_count + i0 + 1];
                let v01 = values[(j0 + 1) * *phi_count + i0];
                let v11 = values[(j0 + 1) * *phi_count + i0 + 1];
                let a = v00 + (v10 - v00) * tx;
                let b = v01 + (v11 - v01) * tx;
                a + (b - a) * tz
            }
            Self::HelicalRibs {
                base,
                n_ribs,
                rib_height_m,
                rib_width_rad,
                twist_rad,
                flank_blend_rad,
            } => {
                let n = (*n_ribs).max(1) as f32;
                let pitch = TAU / n;
                let center_phase = (phi - *twist_rad * z).rem_euclid(pitch);
                let dist = (center_phase - 0.5 * pitch).abs();
                let half_w = 0.5 * (*rib_width_rad).max(1.0e-4).min(0.85 * pitch);
                let ramp = (*flank_blend_rad).max(1.0e-4);
                let bump = if dist <= half_w {
                    1.0
                } else if dist < half_w + ramp {
                    let s = (dist - half_w) / ramp;
                    let c = 1.0 - s;
                    c * c * (3.0 - 2.0 * c)
                } else {
                    0.0
                };
                *base + *rib_height_m * bump
            }
            Self::CompositeAdd(items) => items.iter().map(|m| m.eval(phi, z)).sum(),
        }
    }

    pub fn min_max(&self) -> (f32, f32) {
        match self {
            Self::Constant(v) => (*v, *v),
            Self::FromLineZ(line) => line.min_max(),
            _ => {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for iz in 0..=24 {
                    let z = (iz as f32) / 24.0;
                    for ip in 0..64 {
                        let phi = TAU * (ip as f32) / 64.0;
                        let v = self.eval(phi, z);
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                (lo, hi)
            }
        }
    }

    pub fn conservative_lipschitz(&self, z_span_m: f32) -> f32 {
        match self {
            Self::Constant(_) => 1.0,
            Self::FromLineZ(line) => {
                let dr_dz = line.max_slope_du() / z_span_m.abs().max(1.0e-4);
                (1.0 + dr_dz * dr_dz).sqrt().clamp(1.0, 4.0)
            }
            _ => 2.5,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_and_physics_field_modulations_evaluate_and_clamp() {
        let sm = LineModulation::spline(
            vec![0.0, 0.5, 1.0],
            vec![0.020, 0.010, 0.028],
            true,
        )
        .expect("valid spline");
        assert!((sm.eval(0.0) - 0.020).abs() < 1.0e-4);
        assert!((sm.eval(0.5) - 0.010).abs() < 1.0e-4);
        assert!((sm.eval(1.0) - 0.028).abs() < 1.0e-4);

        let pm = LineModulation::from_physics_field(
            vec![0.0, 0.1, 0.2],
            vec![2.0e6, 12.0e6, 4.0e6],
            1.0e-10,
            0.001,
            0.001,
            0.004,
        )
        .expect("valid physics lookup");
        assert!((pm.eval(0.5) - 0.0022).abs() < 1.0e-5);
    }

    #[test]
    fn surface_modulation_ripple_and_grid_work() {
        let rip = SurfaceModulation::HarmonicRipple {
            base: 0.030,
            amplitude: 0.002,
            n_circ: 6.0,
            n_axial: 0.0,
            helix_twist_rad: 0.0,
            phase_rad: 0.0,
        };
        assert!((rip.eval(0.0, 0.5) - 0.032).abs() < 1.0e-5);

        let grid = SurfaceModulation::from_grid(2, 2, vec![1.0, 3.0, 5.0, 7.0]).expect("grid");
        assert!((grid.eval(std::f32::consts::PI, 0.5) - 4.0).abs() < 1.0e-5);
    }
}
