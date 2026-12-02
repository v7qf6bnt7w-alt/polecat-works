use pyo3::prelude::*;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::time::Instant;

const G0: f64 = 9.80665;
const SS316L_YOUNGS_MODULUS_PA: f64 = 193.0e9;
const DEFAULT_PIPE_WALL_M: f64 = 1.65e-3;
const DEFAULT_PIPE_ROUGHNESS_M: f64 = 1.5e-5;
const SQRT_3_OVER_2: f64 = 0.866_025_403_784_438_6;

type MonteCarloTuple = (f64, f64, f64, f64, f64, usize, usize, usize, usize, f64);
type MocTuple = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    f64,
    f64,
);
type AcousticsPoint = (f64, f64, f64, f64, f64, f64, f64, f64, f64, bool);
type AcousticsSweepTuple = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
);

/// Stateless SplitMix64 hash step (bit-exact replica of Python fallback).
#[inline]
fn splitmix64_next(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map upper 53 bits to [-1.0, 1.0)
    let unit = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * unit - 1.0
}

#[inline]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Parallel Rayon Monte Carlo manufacturing tolerance perturbation kernel.
///
/// Returns:
/// `(worst_case_fos, p1_margin, p5_margin, p50_margin, mean_fos,
///   structural_failures, thermal_failures, combined_failures, total_failures, elapsed_ms)`
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn run_monte_carlo_tolerance(
    py: Python<'_>,
    n_samples: usize,
    r_inner_m: f64,
    t_wall_m: f64,
    groove_depth_m: f64,
    groove_fillet_m: f64,
    r_throat_m: f64,
    pc_nominal_pa: f64,
    burn_time_s: f64,
    safety_factor_req: f64,
    sigma_y0_pa: f64,
    t_ref_k: f64,
    t_max_service_k: f64,
    beta_t: f64,
    rho_cas_kg_m3: f64,
    cp_cas_j_kgk: f64,
    liner_thickness_m: f64,
    q_conv_nominal_w_m2: f64,
    tol_mm: f64,
    seed: u64,
) -> PyResult<MonteCarloTuple> {
    if n_samples == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "n_samples must be >= 1",
        ));
    }

    let result = py.detach(move || {
        let t0 = Instant::now();
        let tol_m = tol_mm * 1.0e-3;
        let denom_t = (t_max_service_k - t_ref_k).max(20.0);
        let liner_denom = 1.0 + 666.666_666_666_666_6 * liner_thickness_m.max(0.0);

        let per_sample: Vec<(f64, f64, u8)> = (0..n_samples)
            .into_par_iter()
            .map(|i| {
                let mut rng = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let u_ri = splitmix64_next(&mut rng);
                let u_tw = splitmix64_next(&mut rng);
                let u_dg = splitmix64_next(&mut rng);
                let u_rt = splitmix64_next(&mut rng);

                let r_i = (r_inner_m + u_ri * tol_m).max(1.0e-3);
                let t_w = (t_wall_m + u_tw * tol_m).max(3.0e-4);
                let d_g = (groove_depth_m + u_dg * tol_m).max(1.0e-4);
                let r_t = (r_throat_m + u_rt * tol_m).max(5.0e-4);
                let r_f = groove_fillet_m.max(5.0e-5);

                let pc_eff = pc_nominal_pa * (r_throat_m / r_t).powf(2.8);
                let q_eff = q_conv_nominal_w_m2 * (pc_eff / pc_nominal_pa.max(1.0)).powf(0.8);
                let t_wall = 295.0
                    + (0.085 * q_eff * burn_time_s)
                        / (cp_cas_j_kgk.max(100.0)
                            * rho_cas_kg_m3.max(500.0)
                            * t_w
                            * liner_denom);

                let theta = ((t_wall - t_ref_k).max(0.0)) / denom_t;
                let sigma_y_t = sigma_y0_pa * (1.0 - beta_t * theta).clamp(0.15, 1.0);

                let kt = 1.0 + 1.15 * (d_g / r_f).sqrt() * (d_g / t_w).powf(0.35);
                let hoop_pa = (pc_eff * r_i) / t_w;
                let sigma_vm_pa = SQRT_3_OVER_2 * kt * hoop_pa;

                let fos = sigma_y_t / sigma_vm_pa.max(1.0);
                let struct_margin = (fos / safety_factor_req.max(1.0)) - 1.0;
                let thermal_margin = (t_max_service_k / t_wall.max(1.0)) - 1.0;
                let gov_margin = struct_margin.min(thermal_margin);

                let s_fail = u8::from(struct_margin < 0.0);
                let t_fail = u8::from(thermal_margin < 0.0);
                (fos, gov_margin, (s_fail << 1) | t_fail)
            })
            .collect();

        let mut margins: Vec<f64> = Vec::with_capacity(n_samples);
        let mut worst_fos = f64::INFINITY;
        let mut sum_fos = 0.0_f64;
        let mut structural_failures = 0usize;
        let mut thermal_failures = 0usize;
        let mut combined_failures = 0usize;
        let mut total_failures = 0usize;

        for (fos, gov_m, flags) in per_sample {
            if fos < worst_fos {
                worst_fos = fos;
            }
            sum_fos += fos;
            margins.push(gov_m);
            let s = (flags & 2) != 0;
            let t = (flags & 1) != 0;
            if s {
                structural_failures += 1;
            }
            if t {
                thermal_failures += 1;
            }
            if s && t {
                combined_failures += 1;
            }
            if s || t {
                total_failures += 1;
            }
        }

        margins.par_sort_unstable_by(|a, b| a.total_cmp(b));
        let p1 = quantile_sorted(&margins, 0.01);
        let p5 = quantile_sorted(&margins, 0.05);
        let p50 = quantile_sorted(&margins, 0.50);
        let mean_fos = sum_fos / (n_samples as f64);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1.0e3;

        (
            worst_fos,
            p1,
            p5,
            p50,
            mean_fos,
            structural_failures,
            thermal_failures,
            combined_failures,
            total_failures,
            elapsed_ms,
        )
    });

    Ok(result)
}

#[inline]
fn haaland_friction_factor(re: f64, rel_roughness: f64) -> f64 {
    let re_c = re.max(1200.0);
    if re_c < 2300.0 {
        return 64.0 / re_c;
    }
    let term = (rel_roughness / 3.7).powf(1.11) + (6.9 / re_c);
    let inv_sqrt_f = -1.8 * term.max(1.0e-15).log10();
    let f_val = 1.0 / (inv_sqrt_f * inv_sqrt_f);
    f_val.clamp(0.008, 0.08)
}

#[inline]
fn valve_tau(t_val: f64, t_tr: f64, t_hold_end: f64, t_close_end: f64) -> f64 {
    if t_val < t_tr {
        let x = t_val / t_tr;
        x * x * (3.0 - 2.0 * x)
    } else if t_val < t_hold_end {
        1.0
    } else if t_val < t_close_end {
        let x = 1.0 - (t_val - t_hold_end) / t_tr;
        (x * x * (3.0 - 2.0 * x)).max(0.0)
    } else {
        0.0
    }
}

/// High-speed 1D unsteady Method of Characteristics (MOC) water-hammer transient solver.
///
/// Exact numerical match to `feed_network.simulate_valve_moc_transient`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn solve_water_hammer_moc(
    py: Python<'_>,
    density_kg_m3: f64,
    viscosity_pa_s: f64,
    bulk_modulus_pa: f64,
    mdot_steady_kg_s: f64,
    pipe_diameter_m: f64,
    pipe_length_m: f64,
    upstream_pressure_pa: f64,
    downstream_pressure_pa: f64,
    transient_duration_s: f64,
    n_seg: usize,
) -> PyResult<MocTuple> {
    if n_seg < 4 {
        return Err(pyo3::exceptions::PyValueError::new_err("n_seg must be >= 4"));
    }

    let out = py.detach(move || {
        let rho = density_kg_m3;
        let area = 0.25 * PI * pipe_diameter_m * pipe_diameter_m;
        let q_steady = mdot_steady_kg_s / rho;
        let v_steady = q_steady / area.max(1.0e-9);
        let re = (rho * v_steady * pipe_diameter_m) / viscosity_pa_s;
        let f_d = haaland_friction_factor(re, DEFAULT_PIPE_ROUGHNESS_M / pipe_diameter_m);

        let elastic_term =
            (bulk_modulus_pa * pipe_diameter_m) / (SS316L_YOUNGS_MODULUS_PA * DEFAULT_PIPE_WALL_M);
        let a_wave = ((bulk_modulus_pa / rho) / (1.0 + elastic_term))
            .sqrt()
            .clamp(550.0, 1400.0);

        let dx = pipe_length_m / (n_seg as f64);
        let dt = dx / a_wave;
        let b_char = a_wave / (G0 * area);
        let r_fric = (f_d * dx) / (2.0 * G0 * pipe_diameter_m * area * area);

        let h_up = upstream_pressure_pa / (rho * G0);
        let h_down = downstream_pressure_pa / (rho * G0);
        let h_fric_ss = (n_seg as f64) * r_fric * q_steady * q_steady;
        let dh_valve_ss = ((h_up - h_fric_ss) - h_down).max(1.0);
        let c_v_head = (q_steady * q_steady) / dh_valve_ss;

        let t_tr = transient_duration_s.max(0.010);
        let t_hold_end = t_tr + 0.060;
        let t_close_end = t_hold_end + t_tr;
        let t_total = t_close_end + 0.050;
        let n_steps = (t_total / dt).ceil() as usize;

        let mut h_curr = vec![h_up; n_seg + 1];
        let mut q_curr = vec![0.0_f64; n_seg + 1];
        let mut h_next = vec![0.0_f64; n_seg + 1];
        let mut q_next = vec![0.0_f64; n_seg + 1];

        let mut t_all = Vec::with_capacity(n_steps);
        let mut tau_all = Vec::with_capacity(n_steps);
        let mut p_valve_all = Vec::with_capacity(n_steps);
        let mut p_man_all = Vec::with_capacity(n_steps);
        let mut q_valve_all = Vec::with_capacity(n_steps);

        let p_steady_node = (h_up - h_fric_ss) * rho * G0;
        let mut p_peak = f64::NEG_INFINITY;
        let mut i_peak = 0usize;

        for k in 0..n_steps {
            let tk = (k as f64) * dt;
            let tau = valve_tau(tk, t_tr, t_hold_end, t_close_end);

            for i in 1..n_seg {
                let qp = q_curr[i - 1];
                let qm = q_curr[i + 1];
                let c_p = h_curr[i - 1] + qp * (b_char - r_fric * qp.abs());
                let c_m = h_curr[i + 1] - qm * (b_char - r_fric * qm.abs());
                h_next[i] = 0.5 * (c_p + c_m);
                q_next[i] = (c_p - c_m) / (2.0 * b_char);
            }

            let q1 = q_curr[1];
            let c_m0 = h_curr[1] - q1 * (b_char - r_fric * q1.abs());
            h_next[0] = h_up;
            q_next[0] = (h_up - c_m0) / b_char;

            let q_prev_n = q_curr[n_seg - 1];
            let c_pn = h_curr[n_seg - 1] + q_prev_n * (b_char - r_fric * q_prev_n.abs());
            let (q_n, h_n) = if tau <= 1.0e-5 {
                (0.0, c_pn)
            } else {
                let c_val = (tau * tau) * c_v_head;
                let cb = c_val * b_char;
                let qn = if c_pn >= h_down {
                    let disc = (cb * cb + 4.0 * c_val * (c_pn - h_down)).sqrt();
                    0.5 * (-cb + disc)
                } else {
                    let disc = (cb * cb + 4.0 * c_val * (h_down - c_pn)).sqrt();
                    -0.5 * (-cb + disc)
                };
                (qn, c_pn - b_char * qn)
            };
            q_next[n_seg] = q_n;
            h_next[n_seg] = h_n;

            std::mem::swap(&mut h_curr, &mut h_next);
            std::mem::swap(&mut q_curr, &mut q_next);

            let p_v = (h_n * rho * G0).max(0.5e5);
            let p_m = (downstream_pressure_pa + 0.30 * (h_n * rho * G0 - p_steady_node)).max(0.5e5);
            if p_v > p_peak {
                p_peak = p_v;
                i_peak = k;
            }
            t_all.push(tk);
            tau_all.push(tau);
            p_valve_all.push(p_v);
            p_man_all.push(p_m);
            q_valve_all.push(q_n);
        }

        let stride = (n_steps / 160).max(1);
        let mut idxs: Vec<usize> = (0..n_steps).step_by(stride).collect();
        if !idxs.contains(&i_peak) {
            idxs.push(i_peak);
        }
        if n_steps > 0 && !idxs.contains(&(n_steps - 1)) {
            idxs.push(n_steps - 1);
        }
        idxs.sort_unstable();

        let cap = idxs.len();
        let mut t_sub = Vec::with_capacity(cap);
        let mut tau_sub = Vec::with_capacity(cap);
        let mut pv_sub = Vec::with_capacity(cap);
        let mut pm_sub = Vec::with_capacity(cap);
        let mut qv_sub = Vec::with_capacity(cap);
        for &idx in &idxs {
            t_sub.push(t_all[idx]);
            tau_sub.push(tau_all[idx]);
            pv_sub.push(p_valve_all[idx]);
            pm_sub.push(p_man_all[idx]);
            qv_sub.push(q_valve_all[idx]);
        }

        let surge_ratio = p_peak / p_steady_node.max(1.0);
        (
            t_sub,
            tau_sub,
            pv_sub,
            pm_sub,
            qv_sub,
            a_wave,
            p_steady_node,
            p_peak,
            surge_ratio,
        )
    });

    Ok(out)
}

/// Parallel Rayon sweep across `(L_c, R_c)` chamber grids computing 1L/2L/1T/2T/1R acoustic
/// eigenmodes and Helmholtz / Crocco-Cheng chugging stability margins.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sweep_chamber_acoustics(
    py: Python<'_>,
    l_c_grid: Vec<f64>,
    r_c_grid: Vec<f64>,
    a_gas_m_s: f64,
    a_throat_m2: f64,
    c_star_m_s: f64,
    tau_feed_s: f64,
    tau_ig_s: f64,
    injector_stiffness: f64,
    f_excite_hz: f64,
) -> PyResult<AcousticsSweepTuple> {
    let n_l = l_c_grid.len();
    let n_r = r_c_grid.len();
    let total = n_l * n_r;

    let res = py.detach(move || {
        let f_exc = f_excite_hz.max(1.0);
        let a_t = a_throat_m2.max(1.0e-7);
        let c_st = c_star_m_s.max(200.0);

        let points: Vec<AcousticsPoint> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let i_l = idx / n_r;
                let i_r = idx % n_r;
                let l_c = l_c_grid[i_l].max(1.0e-3);
                let r_c = r_c_grid[i_r].max(1.0e-3);

                let f_1l = 0.5 * a_gas_m_s / l_c;
                let f_2l = a_gas_m_s / l_c;
                let coef_r = a_gas_m_s / (2.0 * PI * r_c);
                let f_1t = 1.841_183_78 * coef_r;
                let f_2t = 3.054_236_93 * coef_r;
                let f_1r = 3.831_705_97 * coef_r;

                let vol_c = PI * r_c * r_c * l_c;
                let tau_c = vol_c / (a_t * c_st);
                let l_throat_eff = 2.0 * (a_t / PI).sqrt() + 0.015;
                let f_helmholtz =
                    (a_gas_m_s / (2.0 * PI)) * (a_t / (vol_c * l_throat_eff)).max(1.0e-6).sqrt();

                let f_chug = 1.0 / (2.0 * PI * ((tau_c * (tau_feed_s + tau_ig_s)).max(1.0e-9)).sqrt());
                let dp_crit = 0.08 + 0.14 * (tau_ig_s / tau_c.max(1.0e-5)).clamp(0.0, 2.0);
                let chug_margin = injector_stiffness / dp_crit.max(1.0e-4);

                let freqs = [f_1l, f_2l, f_1t, f_2t, f_1r];
                let mut min_ac_margin = f64::INFINITY;
                for &f_m in &freqs {
                    let ratio = (f_m / f_exc).max(f_exc / f_m.max(1.0));
                    if ratio < min_ac_margin {
                        min_ac_margin = ratio;
                    }
                }
                let stable = chug_margin >= 1.15 && min_ac_margin >= 1.25;

                (
                    f_1l,
                    f_2l,
                    f_1t,
                    f_2t,
                    f_1r,
                    f_helmholtz,
                    f_chug,
                    chug_margin,
                    min_ac_margin,
                    stable,
                )
            })
            .collect();

        let mut v_1l = Vec::with_capacity(total);
        let mut v_2l = Vec::with_capacity(total);
        let mut v_1t = Vec::with_capacity(total);
        let mut v_2t = Vec::with_capacity(total);
        let mut v_1r = Vec::with_capacity(total);
        let mut v_helm = Vec::with_capacity(total);
        let mut v_chug_f = Vec::with_capacity(total);
        let mut v_chug_m = Vec::with_capacity(total);
        let mut v_ac_m = Vec::with_capacity(total);
        let mut v_stab = Vec::with_capacity(total);

        for row in points {
            v_1l.push(row.0);
            v_2l.push(row.1);
            v_1t.push(row.2);
            v_2t.push(row.3);
            v_1r.push(row.4);
            v_helm.push(row.5);
            v_chug_f.push(row.6);
            v_chug_m.push(row.7);
            v_ac_m.push(row.8);
            v_stab.push(row.9);
        }
        (
            v_1l, v_2l, v_1t, v_2t, v_1r, v_helm, v_chug_f, v_chug_m, v_ac_m, v_stab,
        )
    });

    Ok(res)
}
