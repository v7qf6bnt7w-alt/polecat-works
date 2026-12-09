use std::f64::consts::PI;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use polecat_gk::sparse_grid::SparseFieldData;

use crate::fea::voxel_fem::{
    AnisotropicConductivity, FixConstraintMode, VoxelFemConfig, solve_voxel_fem,
};
use crate::fluids::two_phase::{CoolantProps, haaland_friction};

const GRAVITY_M_S2: f64 = 9.806_65;

/// Alloy thermal conductivity curve `k(T)` + LPBF anisotropy + creep limit.
#[derive(Clone, Copy, Debug)]
struct AlloyThermalModel {
    name: &'static str,
    liner_k_ref: f64,
    liner_dk_dt: f64,
    liner_k_min: f64,
    liner_k_max: f64,
    outer_k_ref: f64,
    aniso_r: f64,
    aniso_theta: f64,
    aniso_z: f64,
    creep_limit_k: f64,
}

impl AlloyThermalModel {
    fn from_id(material_id: &str, aniso_scales: Option<[f64; 3]>) -> Self {
        let upper = material_id.to_ascii_uppercase();
        let mut model = if upper.contains("CUCRZR") && upper.contains("INCONEL") {
            Self {
                name: "CuCrZr_Inconel625_Bimetallic",
                liner_k_ref: 315.0,
                liner_dk_dt: -0.065,
                liner_k_min: 210.0,
                liner_k_max: 340.0,
                outer_k_ref: 18.0,
                aniso_r: 1.00,
                aniso_theta: 0.98,
                aniso_z: 0.92,
                creep_limit_k: 780.0,
            }
        } else if upper.contains("CUCRZR") || upper.contains("GRCOP") {
            Self {
                name: "CuCrZr",
                liner_k_ref: 315.0,
                liner_dk_dt: -0.065,
                liner_k_min: 210.0,
                liner_k_max: 340.0,
                outer_k_ref: 315.0,
                aniso_r: 1.00,
                aniso_theta: 0.98,
                aniso_z: 0.92,
                creep_limit_k: 780.0,
            }
        } else if upper.contains("INCONEL") || upper.contains("718") || upper.contains("625") {
            Self {
                name: "Inconel_625",
                liner_k_ref: 12.2,
                liner_dk_dt: 0.0155,
                liner_k_min: 10.5,
                liner_k_max: 29.0,
                outer_k_ref: 16.0,
                aniso_r: 1.00,
                aniso_theta: 0.97,
                aniso_z: 0.91,
                creep_limit_k: 1050.0,
            }
        } else if upper.contains("316") || upper.contains("304") || upper.contains("17_4") {
            Self {
                name: "SS_316L",
                liner_k_ref: 15.0,
                liner_dk_dt: 0.0145,
                liner_k_min: 12.5,
                liner_k_max: 29.5,
                outer_k_ref: 17.5,
                aniso_r: 1.00,
                aniso_theta: 0.98,
                aniso_z: 0.93,
                creep_limit_k: 920.0,
            }
        } else if upper.contains("AL") {
            Self {
                name: "Al6061_SiC_MMC",
                liner_k_ref: 175.0,
                liner_dk_dt: -0.04,
                liner_k_min: 130.0,
                liner_k_max: 200.0,
                outer_k_ref: 175.0,
                aniso_r: 1.00,
                aniso_theta: 0.97,
                aniso_z: 0.94,
                creep_limit_k: 620.0,
            }
        } else {
            Self {
                name: "CuCrZr",
                liner_k_ref: 315.0,
                liner_dk_dt: -0.065,
                liner_k_min: 210.0,
                liner_k_max: 340.0,
                outer_k_ref: 315.0,
                aniso_r: 1.00,
                aniso_theta: 0.98,
                aniso_z: 0.92,
                creep_limit_k: 780.0,
            }
        };

        if let Some([sr, st, sz]) = aniso_scales {
            model.aniso_r = sr.clamp(0.25, 2.5);
            model.aniso_theta = st.clamp(0.25, 2.5);
            model.aniso_z = sz.clamp(0.25, 2.5);
        }
        model
    }

    #[inline]
    fn k_iso_liner(&self, temp_k: f64) -> f64 {
        (self.liner_k_ref + self.liner_dk_dt * (temp_k - 300.0))
            .clamp(self.liner_k_min, self.liner_k_max)
    }

    #[inline]
    fn k_tensor_liner(&self, temp_k: f64) -> [f64; 3] {
        let k0 = self.k_iso_liner(temp_k);
        [k0 * self.aniso_r, k0 * self.aniso_theta, k0 * self.aniso_z]
    }

    #[inline]
    fn k_tensor_outer(&self, temp_k: f64) -> [f64; 3] {
        let k0 = if (self.outer_k_ref - self.liner_k_ref).abs() < 1.0 {
            self.k_iso_liner(temp_k)
        } else {
            (self.outer_k_ref + 0.015 * (temp_k - 300.0)).clamp(12.0, 32.0)
        };
        [k0 * self.aniso_r, k0 * self.aniso_theta, k0 * self.aniso_z]
    }
}

/// Solve isentropic area-Mach relation `A/At` for either subsonic or supersonic branch.
fn isentropic_mach(area_ratio: f64, gamma: f64, supersonic: bool) -> f64 {
    let ar = area_ratio.max(1.0);
    if (ar - 1.0).abs() < 1.0e-5 {
        return 1.0;
    }
    let gp1 = gamma + 1.0;
    let gm1 = (gamma - 1.0).max(0.05);
    let exp = gp1 / (2.0 * gm1);
    let mut m = if supersonic {
        1.2 + 0.65 * (ar - 1.0).sqrt()
    } else {
        (0.55 / ar).clamp(0.04, 0.96)
    };

    for _ in 0..24 {
        let t = 1.0 + 0.5 * gm1 * m * m;
        let fac = (2.0 / gp1) * t;
        let f = (fac.powf(exp) / m) - ar;
        let d_fac = (2.0 / gp1) * gm1 * m;
        let df_dm = (fac.powf(exp) / m) * (exp * d_fac / fac - 1.0 / m);
        if df_dm.abs() < 1.0e-12 {
            break;
        }
        let step = (f / df_dm).clamp(-0.35, 0.35);
        m -= step;
        if supersonic {
            m = m.clamp(1.001, 10.0);
        } else {
            m = m.clamp(0.02, 0.999);
        }
        if step.abs() < 1.0e-7 {
            break;
        }
    }
    m
}

/// Evaluate station hot-gas Bartz `h_g`, recovery temp `T_aw_eff`, and film cooling `eta_film`.
#[allow(clippy::too_many_arguments)]
fn compute_hot_gas_station(
    x_i: f64,
    x_start: f64,
    x_len: f64,
    r_inner: f64,
    r_throat: f64,
    throat_idx: usize,
    idx: usize,
    t_wall_hot: f64,
    pc_pa: f64,
    tc_k: f64,
    c_star_m_s: f64,
    gamma: f64,
    pr_g: f64,
    mu_g: f64,
    cp_g: f64,
    r_curv_throat_m: f64,
    htc_scale: f64,
    film_cooling_fraction: f64,
    film_injection_x_m: f64,
    film_coolant_temp_k: f64,
    is_aerospike: bool,
) -> (f64, f64, f64, f64) {
    let d_t = (2.0 * r_throat).max(0.004);
    let area_ratio = if is_aerospike {
        // Annular aerospike: throat at lip, expansion downstream along plug
        if idx <= throat_idx {
            (r_inner / r_throat).max(1.0).powi(2)
        } else {
            let s = ((idx - throat_idx) as f64) / ((throat_idx.max(1)) as f64);
            (1.0 + 3.5 * s).max(1.0)
        }
    } else {
        (r_inner / r_throat).max(1.0).powi(2)
    };
    let supersonic = idx > throat_idx;
    let mach = isentropic_mach(area_ratio, gamma, supersonic);

    let gm1 = gamma - 1.0;
    let term_m = 1.0 + 0.5 * gm1 * mach * mach;
    let t_ratio = (t_wall_hot / tc_k.max(500.0)).clamp(0.10, 1.15);
    let sigma = (0.5 * t_ratio * term_m + 0.5).powf(-0.68) * term_m.powf(-0.12);

    let bartz_core = (0.026 / d_t.powf(0.2))
        * (mu_g.powf(0.2) * cp_g / pr_g.powf(0.6))
        * (pc_pa / c_star_m_s.max(400.0)).powf(0.8)
        * (d_t / r_curv_throat_m.max(0.5 * d_t)).powf(0.1)
        * (1.0 / area_ratio).powf(0.9)
        * sigma;

    let mut h_g = (bartz_core * htc_scale).clamp(250.0, 220_000.0);

    // Aerospike shroud/plug expansion-wave plume impingement peak just downstream of throat
    let mut impingement_mult = 1.0_f64;
    if is_aerospike && idx >= throat_idx {
        let s_plug = ((x_i - x_start) / x_len.max(0.02)).clamp(0.0, 1.0);
        let peak_primary = 0.36 * (-((s_plug - 0.62) / 0.14).powi(2)).exp();
        let peak_secondary = 0.18 * (-((s_plug - 0.84) / 0.16).powi(2)).exp();
        impingement_mult = 1.0 + peak_primary + peak_secondary;
        h_g *= impingement_mult;
    }

    let r_rec = pr_g.cbrt();
    let t_aw_base = tc_k * (1.0 + r_rec * 0.5 * gm1 * mach * mach) / term_m;

    let eta_film = if film_cooling_fraction > 1.0e-5 && x_i >= film_injection_x_m - 1.0e-6 {
        let dx_film = (x_i - film_injection_x_m).max(0.0);
        let decay_len = (x_len * (0.20 + 6.5 * film_cooling_fraction)).max(0.015);
        let eta0 = (0.85 * (1.0 - (-12.0 * film_cooling_fraction).exp())).clamp(0.0, 0.72);
        (eta0 * (-dx_film / decay_len).exp()).clamp(0.0, 0.75)
    } else {
        0.0
    };

    let t_aw_eff = t_aw_base - eta_film * (t_aw_base - film_coolant_temp_k).max(0.0);
    (h_g, t_aw_eff, eta_film, impingement_mult)
}

struct SolidConduction3DResult {
    t_wall_hot_k: Vec<f64>,
    t_wall_cool_k: Vec<f64>,
    t_outer_shell_k: Vec<f64>,
    q_wall_w_m2: Vec<f64>,
}

/// Coupled 3D cylindrical sector anisotropic conduction solve over `(x, r, theta)`.
///
/// Resolves one symmetric half-channel + half-rib unit cell in azimuth `theta` (`nt = 5`),
/// `nr = 7` radial nodes spanning inner liner `t_liner(x)` -> fin/channel wall `h_ch(x)` ->
/// outer structural jacket `t_outer_shell`, and `n` axial stations with parallel Red-Black SOR.
#[allow(clippy::too_many_arguments)]
fn solve_anisotropic_solid_3d(
    x_m: &[f64],
    r_inner_m: &[f64],
    channel_count: usize,
    w_ch_m: &[f64],
    h_ch_m: &[f64],
    t_liner_m: &[f64],
    t_outer_shell_m: f64,
    alloy: &AlloyThermalModel,
    h_g: &[f64],
    t_aw_eff: &[f64],
    h_c: &[f64],
    t_cool: &[f64],
    ambient_htc_w_m2k: f64,
    ambient_temp_k: f64,
    t_guess: &[f64],
) -> SolidConduction3DResult {
    let n_z = x_m.len();
    const NR: usize = 7; // r0..r1: liner, r2..r4: fin/channel rib, r5..r6: outer jacket
    const NT: usize = 5; // t0..t2: over channel, t3..t4: solid rib land

    let idx = |iz: usize, ir: usize, it: usize| -> usize { (iz * NR + ir) * NT + it };
    let total = n_z * NR * NT;

    let mut temp = vec![350.0_f64; total];
    for iz in 0..n_z {
        let thot = t_guess[iz];
        let tc = t_cool[iz];
        for ir in 0..NR {
            let frac = (ir as f64) / ((NR - 1) as f64);
            let t_init = thot * (1.0 - 0.65 * frac) + tc * (0.65 * frac);
            for it in 0..NT {
                temp[idx(iz, ir, it)] = t_init;
            }
        }
    }

    // Channel void region inside the unit cell: radial layers 2..=4 and theta layers 0..=1
    let is_channel_void = |ir: usize, it: usize| -> bool { (2..=4).contains(&ir) && it <= 1 };

    // Axial spacing helpers
    let mut dz_node = vec![0.01_f64; n_z];
    for iz in 0..n_z {
        dz_node[iz] = if iz == 0 {
            (x_m[1] - x_m[0]).abs().max(1.0e-4)
        } else if iz + 1 == n_z {
            (x_m[n_z - 1] - x_m[n_z - 2]).abs().max(1.0e-4)
        } else {
            (0.5 * (x_m[iz + 1] - x_m[iz - 1]).abs()).max(1.0e-4)
        };
    }

    // Precompute radial node positions & cell areas per station
    let mut r_grid = vec![[0.0_f64; NR]; n_z];
    let mut dr_step = vec![[0.0_f64; NR]; n_z];
    let mut dtheta_step = vec![0.0_f64; n_z];
    for iz in 0..n_z {
        let r0 = r_inner_m[iz].max(0.004);
        let tl = t_liner_m[iz].max(3.0e-4);
        let hc = h_ch_m[iz].max(3.0e-4);
        let tj = t_outer_shell_m.max(4.0e-4);
        r_grid[iz] = [
            r0,
            r0 + 0.5 * tl,
            r0 + tl,
            r0 + tl + 0.5 * hc,
            r0 + tl + hc,
            r0 + tl + hc + 0.5 * tj,
            r0 + tl + hc + tj,
        ];
        for ir in 0..NR {
            dr_step[iz][ir] = if ir == 0 {
                (r_grid[iz][1] - r_grid[iz][0]).max(1.0e-5)
            } else if ir + 1 == NR {
                (r_grid[iz][NR - 1] - r_grid[iz][NR - 2]).max(1.0e-5)
            } else {
                (0.5 * (r_grid[iz][ir + 1] - r_grid[iz][ir - 1])).max(1.0e-5)
            };
        }
        let half_pitch_theta = (PI / (channel_count.max(4) as f64)).max(1.0e-3);
        dtheta_step[iz] = half_pitch_theta / ((NT - 1) as f64);
    }

    // Solve 3D anisotropic elliptic PDE by Red-Black SOR with temperature-dependent K(T)
    let omega = 1.25_f64;
    let mut temp_prev_sweep = vec![0.0_f64; total];
    for sweep in 0..400 {
        if sweep % 10 == 0 {
            temp_prev_sweep.copy_from_slice(&temp);
        }

        for parity in 0..2 {
            // Compute new values in parallel over axial stations matching parity, then write back
            let updates: Vec<(usize, f64)> = (0..n_z)
                .into_par_iter()
                .flat_map_iter(|iz| {
                    let mut local = Vec::with_capacity((NR * NT) / 2 + 2);
                    let dz = dz_node[iz];
                    let dth = dtheta_step[iz];
                    let w_ch = w_ch_m[iz].max(2.0e-4);
                    let half_pitch_m = PI * r_inner_m[iz].max(0.004) / (channel_count.max(4) as f64);
                    let ch_frac = (0.5 * w_ch / half_pitch_m).clamp(0.18, 0.85);
                    let w_theta_scale = [
                        ch_frac / 0.40,
                        ch_frac / 0.40,
                        1.0,
                        (1.0 - ch_frac) / 0.60,
                        (1.0 - ch_frac) / 0.60,
                    ];

                    for ir in 0..NR {
                        let r_here = r_grid[iz][ir];
                        let dr = dr_step[iz][ir];
                        let ds_th = (r_here * dth).max(1.0e-5);
                        for it in 0..NT {
                            if (iz + ir + it) % 2 != parity || is_channel_void(ir, it) {
                                continue;
                            }
                            let id = idx(iz, ir, it);
                            let t_node = temp[id];
                            let k_vec = if ir <= 4 {
                                alloy.k_tensor_liner(t_node)
                            } else {
                                alloy.k_tensor_outer(t_node)
                            };
                            let (kr, ktheta, kz) = (k_vec[0], k_vec[1], k_vec[2]);
                            let ds_th_eff = (ds_th * w_theta_scale[it]).max(5.0e-5);

                            let mut sum_a = 0.0_f64;
                            let mut sum_b = 0.0_f64;

                            // Radial neighbors & Robin BCs on hot gas, coolant roof/floor, outer shell
                            let vol_cell = dr * ds_th_eff * dz;
                            let _ = vol_cell;

                            if ir == 0 {
                                // Hot-gas Robin boundary condition
                                let a_face = ds_th_eff * dz;
                                sum_a += h_g[iz] * a_face;
                                sum_b += h_g[iz] * a_face * t_aw_eff[iz];
                            } else {
                                let r_m = 0.5 * (r_here + r_grid[iz][ir - 1]);
                                let a_face = r_m * dth * w_theta_scale[it] * dz;
                                let dr_m = (r_here - r_grid[iz][ir - 1]).abs().max(1.0e-5);
                                if is_channel_void(ir - 1, it) {
                                    // Top roof of coolant channel
                                    sum_a += 0.65 * h_c[iz] * a_face;
                                    sum_b += 0.65 * h_c[iz] * a_face * t_cool[iz];
                                } else {
                                    let km = if ir == 5 {
                                        let k_a = alloy.k_tensor_liner(temp[idx(iz, ir - 1, it)])[0];
                                        (2.0 * kr * k_a) / (kr + k_a).max(1.0e-9)
                                    } else {
                                        kr
                                    };
                                    let cond = km * a_face / dr_m;
                                    sum_a += cond;
                                    sum_b += cond * temp[idx(iz, ir - 1, it)];
                                }
                            }

                            if ir + 1 == NR {
                                // Outer structural shell ambient Robin BC
                                let a_face = ds_th_eff * dz;
                                sum_a += ambient_htc_w_m2k * a_face;
                                sum_b += ambient_htc_w_m2k * a_face * ambient_temp_k;
                            } else {
                                let r_p = 0.5 * (r_here + r_grid[iz][ir + 1]);
                                let a_face = r_p * dth * w_theta_scale[it] * dz;
                                let dr_p = (r_grid[iz][ir + 1] - r_here).abs().max(1.0e-5);
                                if is_channel_void(ir + 1, it) {
                                    // Bottom floor of coolant channel (hottest coolant boundary!)
                                    sum_a += h_c[iz] * a_face;
                                    sum_b += h_c[iz] * a_face * t_cool[iz];
                                } else {
                                    let kp = if ir == 4 {
                                        let k_b = alloy.k_tensor_outer(temp[idx(iz, ir + 1, it)])[0];
                                        (2.0 * kr * k_b) / (kr + k_b).max(1.0e-9)
                                    } else {
                                        kr
                                    };
                                    let cond = kp * a_face / dr_p;
                                    sum_a += cond;
                                    sum_b += cond * temp[idx(iz, ir + 1, it)];
                                }
                            }

                            // Circumferential neighbors (symmetry at it=0 and it=NT-1; channel side fin at it=2)
                            if it > 0 {
                                let a_face = dr * dz;
                                if is_channel_void(ir, it - 1) {
                                    // Vertical channel side fin wall
                                    sum_a += 0.85 * h_c[iz] * a_face;
                                    sum_b += 0.85 * h_c[iz] * a_face * t_cool[iz];
                                } else {
                                    let cond = ktheta * a_face / ds_th_eff;
                                    sum_a += cond;
                                    sum_b += cond * temp[idx(iz, ir, it - 1)];
                                }
                            }
                            if it + 1 < NT {
                                let a_face = dr * dz;
                                if is_channel_void(ir, it + 1) {
                                    sum_a += 0.85 * h_c[iz] * a_face;
                                    sum_b += 0.85 * h_c[iz] * a_face * t_cool[iz];
                                } else {
                                    let cond = ktheta * a_face / ds_th_eff;
                                    sum_a += cond;
                                    sum_b += cond * temp[idx(iz, ir, it + 1)];
                                }
                            }

                            // Axial neighbors (adiabatic ends at iz=0 and iz=n_z-1)
                            let a_axial = dr * ds_th_eff;
                            if iz > 0 && !is_channel_void(ir, it) {
                                let dz_m = (x_m[iz] - x_m[iz - 1]).abs().max(1.0e-4);
                                let cond = kz * a_axial / dz_m;
                                sum_a += cond;
                                sum_b += cond * temp[idx(iz - 1, ir, it)];
                            }
                            if iz + 1 < n_z && !is_channel_void(ir, it) {
                                let dz_p = (x_m[iz + 1] - x_m[iz]).abs().max(1.0e-4);
                                let cond = kz * a_axial / dz_p;
                                sum_a += cond;
                                sum_b += cond * temp[idx(iz + 1, ir, it)];
                            }

                            let t_gs = if sum_a > 1.0e-18 {
                                (sum_b / sum_a).clamp(15.0, 4200.0)
                            } else {
                                t_node
                            };
                            let t_new = ((1.0 - omega) * t_node + omega * t_gs).clamp(15.0, 4200.0);
                            local.push((id, t_new));
                        }
                    }
                    local
                })
                .collect();

            for (id, t_new) in updates {
                temp[id] = t_new;
            }
        }

        if sweep % 10 == 9 {
            let mut max_d = 0.0_f64;
            for (i, &t_now) in temp.iter().enumerate() {
                let d = (t_now - temp_prev_sweep[i]).abs();
                if d > max_d {
                    max_d = d;
                }
            }
            if max_d < 1.0e-4 {
                break;
            }
        }
    }

    // Extract circumferential-peak hot-wall temp (above rib-center / channel centerline),
    // coolant-wall temp (ir = 1, above channel floor), outer shell temp (ir = NR - 1), and q_wall
    let mut t_wall_hot_k = vec![0.0_f64; n_z];
    let mut t_wall_cool_k = vec![0.0_f64; n_z];
    let mut t_outer_shell_k = vec![0.0_f64; n_z];
    let mut q_wall_w_m2 = vec![0.0_f64; n_z];

    for iz in 0..n_z {
        let mut t_hot_avg = 0.0_f64;
        let mut t_hot_peak = 0.0_f64;
        for it in 0..NT {
            let t_ij = temp[idx(iz, 0, it)];
            t_hot_avg += t_ij / (NT as f64);
            if t_ij > t_hot_peak {
                t_hot_peak = t_ij;
            }
        }
        // Blend weighted circumferential peak and mean so 3D fin effect reflects true hot spot
        let t_hot_eff = 0.65 * t_hot_peak + 0.35 * t_hot_avg;
        let t_cool_wall = 0.5 * (temp[idx(iz, 1, 0)] + temp[idx(iz, 1, 1)]);
        let mut t_outer = 0.0_f64;
        for it in 0..NT {
            t_outer += temp[idx(iz, NR - 1, it)] / (NT as f64);
        }

        t_wall_hot_k[iz] = t_hot_eff;
        t_wall_cool_k[iz] = t_cool_wall;
        t_outer_shell_k[iz] = t_outer;
        q_wall_w_m2[iz] = (h_g[iz] * (t_aw_eff[iz] - t_hot_avg)).max(0.0);
    }

    SolidConduction3DResult {
        t_wall_hot_k,
        t_wall_cool_k,
        t_outer_shell_k,
        q_wall_w_m2,
    }
}

struct CoolantMarchResult {
    t_cool_k: Vec<f64>,
    p_cool_pa: Vec<f64>,
    v_cool_m_s: Vec<f64>,
    x_vapor: Vec<f64>,
    h_c_w_m2k: Vec<f64>,
    q_chf_w_m2: Vec<f64>,
    max_vapor_quality: f64,
    total_pressure_drop_pa: f64,
}

/// 1D/quasi-3D compressible & two-phase counter-flow coolant march with spatially varying
/// channel geometry `(w_ch(x), h_ch(x), alpha_helix(x))`.
#[allow(clippy::too_many_arguments)]
fn march_coolant_channels(
    x_m: &[f64],
    r_inner_m: &[f64],
    channel_count: usize,
    w_ch_m: &[f64],
    h_ch_m: &[f64],
    helix_angle_deg: &[f64],
    q_wall_w_m2: &[f64],
    t_wall_cool_k: &[f64],
    mdot_coolant_kg_s: f64,
    inlet_temp_k: f64,
    inlet_pressure_pa: f64,
    coolant_id: &str,
    surface_roughness_m: f64,
) -> CoolantMarchResult {
    let n = x_m.len();
    let props = CoolantProps::from_id(coolant_id);
    let mdot_ch = mdot_coolant_kg_s / (channel_count.max(1) as f64);
    let rough = surface_roughness_m.max(1.0e-7);

    let mut t_cool_k = vec![inlet_temp_k; n];
    let mut p_cool_pa = vec![inlet_pressure_pa; n];
    let mut v_cool_m_s = vec![0.0_f64; n];
    let mut x_vapor = vec![0.0_f64; n];
    let mut h_c_w_m2k = vec![0.0_f64; n];
    let mut q_chf_w_m2 = vec![0.0_f64; n];

    let mut t_bulk = inlet_temp_k.max(15.0);
    let mut p_local = inlet_pressure_pa.max(2.0e5);
    let mut h_local = props.cp_l_j_kg_k * t_bulk;
    let mut max_xv = 0.0_f64;

    for i in (0..n).rev() {
        let alpha_rad = helix_angle_deg[i].clamp(0.0, 55.0).to_radians();
        let sec_h = (1.0 / alpha_rad.cos().max(0.30)).min(3.5);
        let sin_h = alpha_rad.sin();

        let dx = if i + 1 < n {
            (x_m[i + 1] - x_m[i]).abs()
        } else {
            (x_m[n - 1] - x_m[n - 2]).abs()
        };
        let ds = dx * sec_h;

        let w_ch = w_ch_m[i].max(2.5e-4);
        let h_ch = h_ch_m[i].max(2.5e-4);
        let r_in = r_inner_m[i].max(4.0e-3);

        let area_ch = w_ch * h_ch;
        let dh = 2.0 * w_ch * h_ch / (w_ch + h_ch);
        let mass_flux = mdot_ch / area_ch;

        let (t_sat, h_fg_eff) = props.t_sat_at_pressure(p_local);
        let rho_v = props.vapor_density(p_local, t_sat);
        let h_f = props.cp_l_j_kg_k * t_sat;
        let x_eq = (h_local - h_f) / h_fg_eff;
        let xv = x_eq.clamp(0.0, 1.0);
        if xv > max_xv {
            max_xv = xv;
        }

        if h_local <= h_f {
            t_bulk = (h_local / props.cp_l_j_kg_k).max(15.0);
        } else if h_local <= h_f + h_fg_eff {
            t_bulk = t_sat;
        } else {
            t_bulk = t_sat + (h_local - h_f - h_fg_eff) / props.cp_v_j_kg_k;
        }

        // Quasi-compressible / homogeneous slip mixture density for velocity & dynamic pressure
        let rho_l_t = props.rho_l_kg_m3
            * (1.0 - 0.0007 * (t_bulk - props.t_mu_ref_k).clamp(-100.0, 180.0))
                .clamp(0.55, 1.15);
        let inv_rho_mix = (1.0 - xv) / rho_l_t + xv / rho_v;
        let rho_mix = (1.0 / inv_rho_mix).clamp(0.5 * rho_v, rho_l_t);
        let v_mix = mass_flux / rho_mix;
        let v_l = mass_flux / rho_l_t;

        let mu_b = props.mu_l(t_bulk);
        let mu_w = props.mu_l(t_wall_cool_k[i].max(t_bulk));
        let re_l = (mass_flux * dh / mu_b).max(100.0);
        let pr_l = (props.cp_l_j_kg_k * mu_b / props.k_l_w_m_k).max(0.5);
        let st_ratio = (mu_b / mu_w).clamp(0.5, 4.0).powf(0.14);

        // Helical Dean secondary flow enhancement
        let curvature_factor = if sin_h > 1.0e-3 {
            let r_curv = r_in / (sin_h * sin_h).max(1.0e-4);
            (1.0 + 1.85 * (dh / r_curv)).clamp(1.0, 1.50)
        } else {
            1.0
        };

        let nu_sp = if re_l >= 2300.0 {
            0.027 * re_l.powf(0.8) * pr_l.powf(1.0 / 3.0) * st_ratio * curvature_factor
        } else {
            4.36 * st_ratio
        };
        let h_sp = (nu_sp * props.k_l_w_m_k / dh).max(300.0);

        // Onset of nucleate boiling & Chen two-phase enhancement
        let q_w = q_wall_w_m2[i].max(1.0e5);
        let delta_onb = ((8.0 * props.sigma_n_m * t_sat * q_w)
            / (h_fg_eff * rho_v * props.k_l_w_m_k))
            .max(0.0)
            .sqrt()
            .min(80.0);
        let t_onb = t_sat + delta_onb;

        let x_tt_inv = if xv > 1.0e-4 {
            (xv / (1.0 - xv).max(1.0e-3)).powf(0.9)
                * (rho_l_t / rho_v).powf(0.5)
                * (1.0e-5 / mu_b).clamp(0.01, 2.0).powf(0.1)
        } else {
            0.0
        };
        let f_conv = if xv > 1.0e-4 {
            (1.0 + 18.0 * x_tt_inv + x_tt_inv * x_tt_inv)
                .powf(0.42)
                .clamp(1.0, 6.0)
        } else {
            1.0
        };
        let re_tp = re_l * (1.0 - xv).max(0.05) * f_conv.powf(1.25);
        let supp = 1.0 / (1.0 + 2.53e-6 * re_tp.powf(1.17));

        let t_wc = t_wall_cool_k[i];
        let blend_onb = if p_local < props.p_crit_pa {
            let u = ((t_wc - (t_onb - 7.0)) / 14.0).clamp(0.0, 1.0);
            let s_u = u * u * (3.0 - 2.0 * u);
            if xv > 0.0 { s_u.max(1.0_f64.min(xv * 10.0)) } else { s_u }
        } else {
            0.0
        };
        let h_nb = if blend_onb > 1.0e-5 {
            let d_tw_sat = (t_wc - t_sat).max(0.5);
            let d_psat = (h_fg_eff * rho_v * d_tw_sat / t_sat).max(100.0);
            blend_onb
                * (0.00122
                    * (props.k_l_w_m_k.powf(0.79)
                        * props.cp_l_j_kg_k.powf(0.45)
                        * rho_l_t.powf(0.49))
                    / (props.sigma_n_m.powf(0.5)
                        * mu_b.powf(0.29)
                        * h_fg_eff.powf(0.24)
                        * rho_v.powf(0.24))
                    * d_tw_sat.powf(0.24)
                    * d_psat.powf(0.75))
                .clamp(500.0, 120_000.0)
        } else {
            0.0
        };

        let mut h_eff = f_conv * h_sp + supp * h_nb;
        if p_local < props.p_crit_pa && xv > 0.80 {
            let dry_frac = ((xv - 0.80) / 0.20).clamp(0.0, 1.0);
            h_eff = h_eff * (1.0 - dry_frac) + (0.15 * h_sp).max(300.0) * dry_frac;
        }
        let pitch_circ = (2.0 * PI * r_in / (channel_count.max(1) as f64)).max(w_ch);
        let fin_eta = (w_ch + 1.35 * h_ch) / pitch_circ;
        let h_c = (h_eff * fin_eta.clamp(0.85, 2.25)).max(350.0);

        // Tong + Sieder-Tate q_CHF
        let x_eq_clamped = x_eq.clamp(-0.65, 0.70);
        let c_tong = (1.76 - 2.6 * x_eq_clamped + 1.8 * x_eq_clamped * x_eq_clamped).max(0.20)
            * (1.0 + 0.35 * (-x_eq_clamped).max(0.0));
        let st_chf = (mu_b / mu_w).clamp(0.5, 4.0).powf(0.14);
        let f_swirl = 1.0 + 0.48 * sin_h;
        let f_dryout = if p_local >= props.p_crit_pa {
            (1.0 - 0.42 * ((xv - 0.30).max(0.0) / 0.70)).max(0.55)
        } else {
            (1.0 - 0.88 * ((xv - 0.25).max(0.0) / 0.75)).max(0.08)
        };
        let q_zuber = 0.131
            * h_fg_eff
            * rho_v.sqrt()
            * (props.sigma_n_m * GRAVITY_M_S2 * (rho_l_t - rho_v).max(1.0)).powf(0.25);
        let q_chf_forced = c_tong
            * 0.28
            * mass_flux
            * re_l.powf(-0.35)
            * pr_l.powf(-0.20)
            * h_fg_eff
            * st_chf
            * f_swirl
            * f_dryout;
        let q_chf = q_chf_forced.max(q_zuber).max(5.0e4);

        t_cool_k[i] = t_bulk;
        p_cool_pa[i] = p_local;
        v_cool_m_s[i] = v_mix;
        x_vapor[i] = xv;
        h_c_w_m2k[i] = h_c;
        q_chf_w_m2[i] = q_chf;

        if i > 0 {
            let dx_step = (x_m[i] - x_m[i - 1]).abs();
            let dq = q_w_scalar_pos(q_wall_w_m2[i]) * pitch_circ * dx_step;
            h_local += dq / mdot_ch;

            let f_d = haaland_friction(re_l, rough / dh);
            let dp_sp = f_d * (ds / dh) * 0.5 * rho_l_t * v_l * v_l;
            let dens_ratio = (rho_l_t / rho_v - 1.0).clamp(0.0, 35.0);
            let phi_lo2 =
                1.0 + 12.0 * xv * dens_ratio * (1.0 - xv) + xv * xv * (dens_ratio + 1.0);
            let curvature_dp = 1.0 + 0.18 * sin_h;
            // Mild acceleration pressure drop as coolant warms / vaporizes
            let dp_acc = if xv > 1.0e-4 {
                0.08 * mass_flux * mass_flux * (1.0 / rho_mix - 1.0 / rho_l_t).max(0.0)
            } else {
                0.0
            };
            p_local = (p_local - (dp_sp * phi_lo2 * curvature_dp + dp_acc)).max(1.0e5);
        }
    }

    let total_pressure_drop_pa = (inlet_pressure_pa - p_cool_pa[0]).max(0.0);
    CoolantMarchResult {
        t_cool_k,
        p_cool_pa,
        v_cool_m_s,
        x_vapor,
        h_c_w_m2k,
        q_chf_w_m2,
        max_vapor_quality: max_xv,
        total_pressure_drop_pa,
    }
}

#[inline]
fn q_w_scalar_pos(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

struct AerospikeThermalBalance {
    plume_impingement_q_w_m2: Vec<f64>,
    centerbody_wall_temp_k: Vec<f64>,
    base_temp_k: f64,
    base_heat_load_w: f64,
    base_bleed_cooling_w: f64,
    base_margin_ok: bool,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_aerospike_centerbody_and_base(
    n: usize,
    throat_idx: usize,
    r_inner_m: &[f64],
    h_g: &[f64],
    t_aw_eff: &[f64],
    t_cool: &[f64],
    h_c: &[f64],
    t_liner_m: &[f64],
    impingement_mult: &[f64],
    alloy: &AlloyThermalModel,
    pc_pa: f64,
    tc_k: f64,
    mdot_coolant_kg_s: f64,
    truncation_fraction: f64,
    base_bleed_mass_fraction: f64,
) -> AerospikeThermalBalance {
    let mut plume_q = vec![0.0_f64; n];
    let mut center_t = vec![0.0_f64; n];

    for i in 0..n {
        let hg_plug = if i >= throat_idx {
            h_g[i]
        } else {
            0.85 * h_g[i]
        };
        let hc_plug = (0.92 * h_c[i]).max(500.0);
        let k_plug = alloy.k_iso_liner(0.5 * (t_cool[i] + alloy.creep_limit_k));
        let r_tot = (1.0 / hg_plug) + (t_liner_m[i].max(3.0e-4) / k_plug) + (1.0 / hc_plug);
        let q_plug = (t_aw_eff[i] - t_cool[i]).max(0.0) / r_tot;
        let t_plug = t_aw_eff[i] - q_plug / hg_plug;
        center_t[i] = t_plug;
        plume_q[i] = if i >= throat_idx {
            q_plug * (impingement_mult[i] - 1.0).max(0.15)
        } else {
            0.0
        };
    }

    // Truncated base wake recirculation vs base-bleed transpiration & internal cooling
    let trunc = truncation_fraction.clamp(0.15, 0.85);
    let r_exit = r_inner_m[n - 1].max(0.008);
    let r_base = (r_exit * (0.45 + 0.35 * trunc)).max(0.005);
    let a_base = PI * r_base * r_base;

    let t_rec_base = (0.52 * tc_k * (1.0 - 0.25 * trunc)).max(900.0);
    let h_wake = (480.0 * (pc_pa / 3.5e6).clamp(0.2, 5.0).powf(0.8) * (0.65 + 0.55 * trunc))
        .clamp(120.0, 2600.0);

    let bleed_frac = base_bleed_mass_fraction.clamp(0.0, 0.12);
    let mdot_bleed = bleed_frac * mdot_coolant_kg_s.max(0.05);
    let cp_bleed = 2400.0_f64;
    let t_bleed_in = t_cool[n - 1].max(100.0);
    // Boundary-layer blockage effectiveness of subsonic base-bleed gas
    let eta_bleed = (0.72 * (1.0 - (-85.0 * bleed_frac).exp())).clamp(0.0, 0.72);

    // Internal back-side regenerative cooling conductance of truncated plug baseplate
    let h_cool_base = (0.85 * h_c[n - 1]).clamp(1200.0, 25_000.0);
    let k_base = alloy.k_iso_liner(550.0);
    let u_cool = 1.0 / ((0.0025 / k_base) + (1.0 / h_cool_base));

    let g_wake = h_wake * a_base * (1.0 - eta_bleed);
    let g_cool = u_cool * a_base + mdot_bleed * cp_bleed;
    let base_temp_k =
        ((g_wake * t_rec_base + u_cool * a_base * t_cool[n - 1] + mdot_bleed * cp_bleed * t_bleed_in)
            / (g_wake + g_cool).max(1.0e-9))
        .clamp(150.0, 3500.0);

    let q_wake_total = h_wake * a_base * (t_rec_base - base_temp_k).max(0.0);
    let q_bleed_absorbed = mdot_bleed * cp_bleed * (base_temp_k - t_bleed_in).max(0.0)
        + eta_bleed * q_wake_total;
    let base_heat_load_w = (q_wake_total * (1.0 - eta_bleed)).max(0.0);
    let base_margin_ok = base_temp_k <= alloy.creep_limit_k;

    AerospikeThermalBalance {
        plume_impingement_q_w_m2: plume_q,
        centerbody_wall_temp_k: center_t,
        base_temp_k,
        base_heat_load_w,
        base_bleed_cooling_w: q_bleed_absorbed,
        base_margin_ok,
    }
}

#[pyclass(name = "ConjugateChtSolution")]
#[derive(Clone, Debug)]
pub struct PyConjugateChtSolution {
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub max_residual_k: f64,
    #[pyo3(get)]
    pub residual_history_k: Vec<f64>,
    #[pyo3(get)]
    pub liner_material: String,
    #[pyo3(get)]
    pub coolant_id: String,
    #[pyo3(get)]
    pub nozzle_architecture: String,
    #[pyo3(get)]
    pub material_temp_limit_k: f64,
    #[pyo3(get)]
    pub peak_wall_temp_k: f64,
    #[pyo3(get)]
    pub peak_coolant_wall_temp_k: f64,
    #[pyo3(get)]
    pub peak_outer_shell_temp_k: f64,
    #[pyo3(get)]
    pub coolant_outlet_temp_k: f64,
    #[pyo3(get)]
    pub wall_temp_margin_k: f64,
    #[pyo3(get)]
    pub peak_chf_ratio: f64,
    #[pyo3(get)]
    pub min_chf_margin_ratio: f64,
    #[pyo3(get)]
    pub max_vapor_quality: f64,
    #[pyo3(get)]
    pub total_pressure_drop_pa: f64,
    #[pyo3(get)]
    pub wall_temp_ok: bool,
    #[pyo3(get)]
    pub chf_margin_ok: bool,
    #[pyo3(get)]
    pub aerospike_base_temp_k: f64,
    #[pyo3(get)]
    pub aerospike_base_heat_load_w: f64,
    #[pyo3(get)]
    pub aerospike_base_bleed_cooling_w: f64,
    #[pyo3(get)]
    pub aerospike_base_margin_ok: bool,
    #[pyo3(get)]
    pub voxel_fem_coupled: bool,
    #[pyo3(get)]
    pub voxel_fem_max_temp_k: f64,
    #[pyo3(get)]
    pub voxel_fem_min_temp_k: f64,
    #[pyo3(get)]
    pub voxel_fem_thermal_converged: bool,
    #[pyo3(get)]
    pub voxel_fem_cell_count: usize,
    #[pyo3(get)]
    pub x_m: Vec<f64>,
    #[pyo3(get)]
    pub r_inner_m: Vec<f64>,
    #[pyo3(get)]
    pub h_g_w_m2k: Vec<f64>,
    #[pyo3(get)]
    pub t_aw_eff_k: Vec<f64>,
    #[pyo3(get)]
    pub eta_film: Vec<f64>,
    #[pyo3(get)]
    pub t_wall_hot_k: Vec<f64>,
    #[pyo3(get)]
    pub t_wall_cool_k: Vec<f64>,
    #[pyo3(get)]
    pub t_outer_shell_k: Vec<f64>,
    #[pyo3(get)]
    pub t_cool_k: Vec<f64>,
    #[pyo3(get)]
    pub p_cool_pa: Vec<f64>,
    #[pyo3(get)]
    pub v_cool_m_s: Vec<f64>,
    #[pyo3(get)]
    pub x_vapor: Vec<f64>,
    #[pyo3(get)]
    pub h_c_w_m2k: Vec<f64>,
    #[pyo3(get)]
    pub q_wall_w_m2: Vec<f64>,
    #[pyo3(get)]
    pub q_chf_w_m2: Vec<f64>,
    #[pyo3(get)]
    pub chf_ratio: Vec<f64>,
    #[pyo3(get)]
    pub plume_impingement_q_w_m2: Vec<f64>,
    #[pyo3(get)]
    pub centerbody_wall_temp_k: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_conjugate_cht_with_field(
    x_m: &[f64],
    r_inner_m: &[f64],
    channel_count: usize,
    channel_width_m: &[f64],
    channel_height_m: &[f64],
    liner_thickness_m: &[f64],
    outer_shell_thickness_m: f64,
    helix_angle_deg: &[f64],
    liner_material: &str,
    anisotropy_scales: Option<[f64; 3]>,
    chamber_pressure_pa: f64,
    chamber_temp_k: f64,
    c_star_m_s: f64,
    gamma: f64,
    gas_prandtl: f64,
    gas_viscosity_pa_s: f64,
    gas_cp_j_kgk: f64,
    r_curv_throat_m: Option<f64>,
    hot_gas_htc_scale: f64,
    film_cooling_fraction: f64,
    film_injection_x_m: Option<f64>,
    film_coolant_temp_k: f64,
    mdot_coolant_kg_s: f64,
    coolant_inlet_temp_k: f64,
    coolant_inlet_pressure_pa: f64,
    coolant_id: &str,
    surface_roughness_m: f64,
    ambient_htc_w_m2k: f64,
    ambient_temp_k: f64,
    nozzle_architecture: &str,
    aerospike_truncation_fraction: f64,
    base_bleed_mass_fraction: f64,
    chf_limit_ratio: f64,
    convergence_tol_k: f64,
    max_outer_iters: usize,
    sparse_field: Option<&SparseFieldData>,
    voxel_fem_base_cell_mm: Option<f32>,
) -> Result<PyConjugateChtSolution, String> {
    let n = x_m.len();
    if n < 3 {
        return Err("At least 3 axial stations are required for CHT coupling".to_string());
    }
    if r_inner_m.len() != n
        || channel_width_m.len() != n
        || channel_height_m.len() != n
        || liner_thickness_m.len() != n
        || helix_angle_deg.len() != n
    {
        return Err(
            "All axial arrays (x_m, r_inner_m, channel_width_m, channel_height_m, liner_thickness_m, helix_angle_deg) must have matching lengths"
                .to_string(),
        );
    }
    if channel_count == 0 || mdot_coolant_kg_s <= 0.0 || chamber_pressure_pa <= 0.0 {
        return Err(
            "channel_count, mdot_coolant_kg_s, and chamber_pressure_pa must be positive"
                .to_string(),
        );
    }

    let alloy = AlloyThermalModel::from_id(liner_material, anisotropy_scales);
    let is_aerospike = nozzle_architecture
        .to_ascii_uppercase()
        .contains("AEROSPIKE");

    // Identify throat station (min radius inside nozzle contour)
    let mut throat_idx = n / 2;
    let mut r_throat = f64::INFINITY;
    for (i, &ri) in r_inner_m.iter().enumerate() {
        if ri < r_throat {
            r_throat = ri;
            throat_idx = i;
        }
    }
    r_throat = r_throat.max(0.004);
    let r_curv = r_curv_throat_m.unwrap_or(1.5 * r_throat);
    let x_start = x_m[0];
    let x_len = (x_m[n - 1] - x_m[0]).abs().max(0.02);
    let x_film = film_injection_x_m.unwrap_or(x_start);

    let tol_k = convergence_tol_k.clamp(0.01, 10.0);
    let max_iters = max_outer_iters.clamp(3, 120).max(60);

    // Initial hot wall estimate
    let mut t_wall_hot = vec![(0.65 * alloy.creep_limit_k).max(coolant_inlet_temp_k + 80.0); n];
    let mut t_wall_cool = vec![coolant_inlet_temp_k + 40.0; n];
    let mut t_outer_shell = vec![coolant_inlet_temp_k + 15.0; n];
    let mut h_g = vec![4000.0_f64; n];
    let mut t_aw_eff = vec![chamber_temp_k; n];
    let mut eta_film = vec![0.0_f64; n];
    let mut imp_mult = vec![1.0_f64; n];
    let mut q_wall = vec![2.5e6_f64; n];
    let mut h_c_state = vec![0.0_f64; n];
    let mut coolant_res: CoolantMarchResult;

    let mut residual_history = Vec::with_capacity(max_iters);
    let mut prev_diff: Vec<f64> = vec![0.0; n];
    let mut omega_i = vec![0.45_f64; n];
    let mut converged = false;
    let mut max_residual = f64::INFINITY;
    let mut iters_done = 0_usize;

    for iter in 0..max_iters {
        iters_done = iter + 1;

        // 1. Hot-gas Bartz + film cooling
        for i in 0..n {
            let (hg_i, taw_i, eta_i, imp_i) = compute_hot_gas_station(
                x_m[i],
                x_start,
                x_len,
                r_inner_m[i],
                r_throat,
                throat_idx,
                i,
                t_wall_hot[i],
                chamber_pressure_pa,
                chamber_temp_k,
                c_star_m_s,
                gamma,
                gas_prandtl,
                gas_viscosity_pa_s,
                gas_cp_j_kgk,
                r_curv,
                hot_gas_htc_scale,
                film_cooling_fraction,
                x_film,
                film_coolant_temp_k,
                is_aerospike,
            );
            h_g[i] = hg_i;
            t_aw_eff[i] = taw_i;
            eta_film[i] = eta_i;
            imp_mult[i] = imp_i;
            if iter == 0 {
                let k_lin = alloy.k_iso_liner(t_wall_hot[i]);
                let r_est = (1.0 / hg_i) + (liner_thickness_m[i] / k_lin) + (1.0 / 25_000.0);
                q_wall[i] = (taw_i - coolant_inlet_temp_k).max(0.0) / r_est;
            }
        }

        // 2. Axial 1D/quasi-3D two-phase/compressible coolant marching
        coolant_res = march_coolant_channels(
            x_m,
            r_inner_m,
            channel_count,
            channel_width_m,
            channel_height_m,
            helix_angle_deg,
            &q_wall,
            &t_wall_cool,
            mdot_coolant_kg_s,
            coolant_inlet_temp_k,
            coolant_inlet_pressure_pa,
            coolant_id,
            surface_roughness_m,
        );
        if iter == 0 {
            h_c_state.copy_from_slice(&coolant_res.h_c_w_m2k);
        } else {
            for i in 0..n {
                let w = omega_i[i].clamp(0.10, 0.55);
                h_c_state[i] = ((1.0 - w) * h_c_state[i] + w * coolant_res.h_c_w_m2k[i]).max(250.0);
            }
        }

        // 3. 3D anisotropic solid conduction across liner + fin rib + outer shell
        let solid_res = solve_anisotropic_solid_3d(
            x_m,
            r_inner_m,
            channel_count,
            channel_width_m,
            channel_height_m,
            liner_thickness_m,
            outer_shell_thickness_m,
            &alloy,
            &h_g,
            &t_aw_eff,
            &h_c_state,
            &coolant_res.t_cool_k,
            ambient_htc_w_m2k,
            ambient_temp_k,
            &t_wall_hot,
        );

        // 4. Residual check & per-station safeguarded Newton-secant relaxation
        let mut cur_diff = vec![0.0_f64; n];
        let mut iter_res = 0.0_f64;
        for i in 0..n {
            let d = solid_res.t_wall_hot_k[i] - t_wall_hot[i];
            cur_diff[i] = d;
            if d.abs() > iter_res {
                iter_res = d.abs();
            }
        }
        max_residual = iter_res;
        residual_history.push(iter_res);

        if iter >= 2 && iter_res < tol_k {
            for i in 0..n {
                t_wall_hot[i] = solid_res.t_wall_hot_k[i];
                t_wall_cool[i] = solid_res.t_wall_cool_k[i];
                t_outer_shell[i] = solid_res.t_outer_shell_k[i];
                q_wall[i] = solid_res.q_wall_w_m2[i];
            }
            converged = true;
            break;
        }

        for i in 0..n {
            if iter >= 1 {
                let d_prev = prev_diff[i];
                let d_cur = cur_diff[i];
                if d_cur * d_prev < 0.0 {
                    // Sign flip across boiling/radiation knee: exact secant damping factor
                    let denom = (d_prev - d_cur).abs();
                    if denom > 1.0e-6 {
                        let w_sec = (omega_i[i] * d_prev.abs() / denom).clamp(0.08, 0.45);
                        omega_i[i] = 0.5 * omega_i[i] + 0.5 * w_sec;
                    } else {
                        omega_i[i] = (0.65 * omega_i[i]).max(0.10);
                    }
                } else if d_cur.abs() > 0.92 * d_prev.abs() && d_cur.abs() > tol_k {
                    omega_i[i] = (0.75 * omega_i[i]).max(0.10);
                } else {
                    omega_i[i] = (1.12 * omega_i[i]).min(0.60);
                }
            }
            let w = omega_i[i];
            t_wall_hot[i] = (t_wall_hot[i] + w * cur_diff[i]).clamp(20.0, 4000.0);
            t_wall_cool[i] =
                ((1.0 - w) * t_wall_cool[i] + w * solid_res.t_wall_cool_k[i]).clamp(20.0, 3500.0);
            t_outer_shell[i] = ((1.0 - w) * t_outer_shell[i] + w * solid_res.t_outer_shell_k[i])
                .clamp(20.0, 3000.0);
            q_wall[i] = ((1.0 - w) * q_wall[i] + w * solid_res.q_wall_w_m2[i]).max(0.0);
        }
        prev_diff = cur_diff;
    }

    // Final coolant evaluation at converged wall heat flux
    coolant_res = march_coolant_channels(
        x_m,
        r_inner_m,
        channel_count,
        channel_width_m,
        channel_height_m,
        helix_angle_deg,
        &q_wall,
        &t_wall_cool,
        mdot_coolant_kg_s,
        coolant_inlet_temp_k,
        coolant_inlet_pressure_pa,
        coolant_id,
        surface_roughness_m,
    );

    // Optional direct coupling to 3D cut-voxel FEA thermal solver (`voxel_fem.rs`)
    let mut voxel_fem_coupled = false;
    let mut voxel_fem_max_temp_k = 0.0_f64;
    let mut voxel_fem_min_temp_k = 0.0_f64;
    let mut voxel_fem_thermal_converged = false;
    let mut voxel_fem_cell_count = 0_usize;

    if let Some(field) = sparse_field {
        let mut r_hot_max_tbl = Vec::with_capacity(n);
        let mut r_out_min_tbl = Vec::with_capacity(n);
        let mut htc_hot_tbl = Vec::with_capacity(n);
        let mut temp_hot_tbl = Vec::with_capacity(n);
        let mut htc_cool_tbl = Vec::with_capacity(n);
        let mut temp_cool_tbl = Vec::with_capacity(n);
        for i in 0..n {
            let z_mm = (x_m[i] * 1.0e3) as f32;
            r_hot_max_tbl.push((
                z_mm,
                ((r_inner_m[i] + liner_thickness_m[i] * 0.85) * 1.0e3) as f32,
            ));
            r_out_min_tbl.push((
                z_mm,
                ((r_inner_m[i] + liner_thickness_m[i] + channel_height_m[i] * 0.90) * 1.0e3)
                    as f32,
            ));
            htc_hot_tbl.push((z_mm, h_g[i] as f32));
            temp_hot_tbl.push((z_mm, t_aw_eff[i] as f32));
            htc_cool_tbl.push((z_mm, coolant_res.h_c_w_m2k[i] as f32));
            temp_cool_tbl.push((z_mm, coolant_res.t_cool_k[i] as f32));
        }
        let t_avg = t_wall_hot.iter().sum::<f64>() / (n as f64);
        let k_ten = alloy.k_tensor_liner(t_avg);
        let fem_cfg = VoxelFemConfig {
            youngs_modulus_pa: 1.25e11,
            poisson_ratio: 0.33,
            thermal_conductivity_w_mk: alloy.k_iso_liner(t_avg),
            specific_heat_j_kgk: 410.0,
            density_kg_m3: 8600.0,
            thermal_expansion_per_k: 1.65e-5,
            reference_temp_k: 293.15,
            initial_temp_k: coolant_inlet_temp_k,
            solve_thermal: true,
            couple_thermal_strain: false,
            transient_duration_s: 0.0,
            transient_steps: 0,
            base_cell_size_mm: voxel_fem_base_cell_mm,
            octree_levels: 0,
            sub_voxel_div: 2,
            hot_wall_htc_w_m2k: h_g[throat_idx],
            hot_wall_temp_k: t_aw_eff[throat_idx],
            coolant_htc_w_m2k: coolant_res.h_c_w_m2k[throat_idx],
            coolant_temp_k: coolant_res.t_cool_k[throat_idx],
            coolant_pressure_pa: coolant_inlet_pressure_pa,
            ambient_htc_w_m2k,
            ambient_temp_k,
            chamber_pressure_pa,
            insulate_axial_ends: true,
            apply_pressure_to_axial_caps: false,
            hot_wall_r_max_zr_mm: r_hot_max_tbl,
            outer_wall_r_min_zr_mm: r_out_min_tbl,
            hot_htc_z_w_m2k: htc_hot_tbl,
            hot_temp_z_k: temp_hot_tbl,
            pressure_z_pa: Vec::new(),
            fix_mode: FixConstraintMode::ClampedZMin,
            orthotropic: None,
            anisotropic_conductivity: Some(AnisotropicConductivity {
                k_r_w_mk: k_ten[0],
                k_theta_w_mk: k_ten[1],
                k_z_w_mk: k_ten[2],
            }),
            coolant_htc_z_w_m2k: htc_cool_tbl,
            coolant_temp_z_k: temp_cool_tbl,
            pcg_tol: 1.0e-6,
            max_pcg_iters: 2000,
        };
        let fem_sol = solve_voxel_fem(field, &fem_cfg);
        voxel_fem_coupled = true;
        voxel_fem_max_temp_k = fem_sol.max_temp_k;
        voxel_fem_min_temp_k = fem_sol.min_temp_k;
        voxel_fem_thermal_converged = fem_sol.thermal_converged;
        voxel_fem_cell_count = fem_sol.cell_count;
    }

    // Aerospike centerbody plume-impingement & base-bleed cooling balance
    let aero_bal = if is_aerospike {
        evaluate_aerospike_centerbody_and_base(
            n,
            throat_idx,
            r_inner_m,
            &h_g,
            &t_aw_eff,
            &coolant_res.t_cool_k,
            &coolant_res.h_c_w_m2k,
            liner_thickness_m,
            &imp_mult,
            &alloy,
            chamber_pressure_pa,
            chamber_temp_k,
            mdot_coolant_kg_s,
            aerospike_truncation_fraction,
            base_bleed_mass_fraction,
        )
    } else {
        AerospikeThermalBalance {
            plume_impingement_q_w_m2: vec![0.0; n],
            centerbody_wall_temp_k: vec![0.0; n],
            base_temp_k: 0.0,
            base_heat_load_w: 0.0,
            base_bleed_cooling_w: 0.0,
            base_margin_ok: true,
        }
    };

    let chf_ratio: Vec<f64> = q_wall
        .iter()
        .zip(coolant_res.q_chf_w_m2.iter())
        .map(|(&qw, &qc)| qw / qc.max(1.0))
        .collect();

    let mut peak_wall_temp_k = 0.0_f64;
    let mut peak_cool_wall_k = 0.0_f64;
    let mut peak_outer_k = 0.0_f64;
    let mut peak_chf_ratio = 0.0_f64;
    let mut min_chf_margin = f64::INFINITY;
    for i in 0..n {
        peak_wall_temp_k = peak_wall_temp_k.max(t_wall_hot[i]);
        peak_cool_wall_k = peak_cool_wall_k.max(t_wall_cool[i]);
        peak_outer_k = peak_outer_k.max(t_outer_shell[i]);
        peak_chf_ratio = peak_chf_ratio.max(chf_ratio[i]);
        let margin = coolant_res.q_chf_w_m2[i] / q_wall[i].max(1.0);
        if margin < min_chf_margin {
            min_chf_margin = margin;
        }
    }

    let limit_k = alloy.creep_limit_k;
    let wall_temp_margin_k = limit_k - peak_wall_temp_k;
    let wall_temp_ok = peak_wall_temp_k < limit_k;
    let chf_margin_ok = peak_chf_ratio < chf_limit_ratio.clamp(0.30, 0.99);

    Ok(PyConjugateChtSolution {
        converged,
        iterations: iters_done,
        max_residual_k: max_residual,
        residual_history_k: residual_history,
        liner_material: alloy.name.to_string(),
        coolant_id: coolant_id.to_string(),
        nozzle_architecture: nozzle_architecture.to_string(),
        material_temp_limit_k: limit_k,
        peak_wall_temp_k,
        peak_coolant_wall_temp_k: peak_cool_wall_k,
        peak_outer_shell_temp_k: peak_outer_k,
        coolant_outlet_temp_k: coolant_res.t_cool_k[0],
        wall_temp_margin_k,
        peak_chf_ratio,
        min_chf_margin_ratio: min_chf_margin,
        max_vapor_quality: coolant_res.max_vapor_quality,
        total_pressure_drop_pa: coolant_res.total_pressure_drop_pa,
        wall_temp_ok,
        chf_margin_ok,
        aerospike_base_temp_k: aero_bal.base_temp_k,
        aerospike_base_heat_load_w: aero_bal.base_heat_load_w,
        aerospike_base_bleed_cooling_w: aero_bal.base_bleed_cooling_w,
        aerospike_base_margin_ok: aero_bal.base_margin_ok,
        voxel_fem_coupled,
        voxel_fem_max_temp_k,
        voxel_fem_min_temp_k,
        voxel_fem_thermal_converged,
        voxel_fem_cell_count,
        x_m: x_m.to_vec(),
        r_inner_m: r_inner_m.to_vec(),
        h_g_w_m2k: h_g,
        t_aw_eff_k: t_aw_eff,
        eta_film,
        t_wall_hot_k: t_wall_hot,
        t_wall_cool_k: t_wall_cool,
        t_outer_shell_k: t_outer_shell,
        t_cool_k: coolant_res.t_cool_k,
        p_cool_pa: coolant_res.p_cool_pa,
        v_cool_m_s: coolant_res.v_cool_m_s,
        x_vapor: coolant_res.x_vapor,
        h_c_w_m2k: coolant_res.h_c_w_m2k,
        q_wall_w_m2: q_wall,
        q_chf_w_m2: coolant_res.q_chf_w_m2,
        chf_ratio,
        plume_impingement_q_w_m2: aero_bal.plume_impingement_q_w_m2,
        centerbody_wall_temp_k: aero_bal.centerbody_wall_temp_k,
    })
}

/// Coupled 3D Conjugate Heat Transfer solver coupling hot-gas Bartz + film cooling,
/// 3D anisotropic solid conduction (with optional direct `voxel_fem.rs` SDF solve),
/// axial two-phase/compressible coolant marching, and aerospike plume impingement/base bleed.
#[pyfunction]
#[pyo3(signature = (
    x_m,
    r_inner_m,
    channel_count,
    channel_width_m,
    channel_height_m,
    liner_thickness_m,
    outer_shell_thickness_m = 0.0028,
    helix_angle_deg = Vec::new(),
    liner_material = "CuCrZr",
    anisotropy_scales = None,
    chamber_pressure_pa = 3.5e6,
    chamber_temp_k = 3100.0,
    c_star_m_s = 1650.0,
    gamma = 1.21,
    gas_prandtl = 0.72,
    gas_viscosity_pa_s = 8.5e-5,
    gas_cp_j_kgk = 2150.0,
    r_curv_throat_m = None,
    hot_gas_htc_scale = 1.0,
    film_cooling_fraction = 0.0,
    film_injection_x_m = None,
    film_coolant_temp_k = 340.0,
    mdot_coolant_kg_s = 1.0,
    coolant_inlet_temp_k = 293.15,
    coolant_inlet_pressure_pa = 4.6e6,
    coolant_id = "Ethanol",
    surface_roughness_m = 6.0e-6,
    ambient_htc_w_m2k = 25.0,
    ambient_temp_k = 293.15,
    nozzle_architecture = "RAO_BELL",
    aerospike_truncation_fraction = 0.32,
    base_bleed_mass_fraction = 0.02,
    chf_limit_ratio = 0.70,
    convergence_tol_k = 0.5,
    max_outer_iters = 40,
    sparse_field = None,
    voxel_fem_base_cell_mm = None
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_conjugate_cht(
    py: Python<'_>,
    x_m: Vec<f64>,
    r_inner_m: Vec<f64>,
    channel_count: usize,
    channel_width_m: Vec<f64>,
    channel_height_m: Vec<f64>,
    liner_thickness_m: Vec<f64>,
    outer_shell_thickness_m: f64,
    helix_angle_deg: Vec<f64>,
    liner_material: &str,
    anisotropy_scales: Option<[f64; 3]>,
    chamber_pressure_pa: f64,
    chamber_temp_k: f64,
    c_star_m_s: f64,
    gamma: f64,
    gas_prandtl: f64,
    gas_viscosity_pa_s: f64,
    gas_cp_j_kgk: f64,
    r_curv_throat_m: Option<f64>,
    hot_gas_htc_scale: f64,
    film_cooling_fraction: f64,
    film_injection_x_m: Option<f64>,
    film_coolant_temp_k: f64,
    mdot_coolant_kg_s: f64,
    coolant_inlet_temp_k: f64,
    coolant_inlet_pressure_pa: f64,
    coolant_id: &str,
    surface_roughness_m: f64,
    ambient_htc_w_m2k: f64,
    ambient_temp_k: f64,
    nozzle_architecture: &str,
    aerospike_truncation_fraction: f64,
    base_bleed_mass_fraction: f64,
    chf_limit_ratio: f64,
    convergence_tol_k: f64,
    max_outer_iters: usize,
    sparse_field: Option<&Bound<'_, PyAny>>,
    voxel_fem_base_cell_mm: Option<f32>,
) -> PyResult<PyConjugateChtSolution> {
    let n = x_m.len();
    let helix_vec = if helix_angle_deg.is_empty() {
        vec![15.0; n]
    } else {
        helix_angle_deg
    };

    let parsed_field: Option<SparseFieldData> = if let Some(sf_obj) = sparse_field {
        let field_bytes: Vec<u8> = if let Ok(raw) = sf_obj.extract::<Vec<u8>>() {
            raw
        } else {
            sf_obj.call_method0("to_bytes")?.extract::<Vec<u8>>()?
        };
        Some(SparseFieldData::from_bytes(&field_bytes).map_err(PyValueError::new_err)?)
    } else {
        None
    };

    py.detach(|| {
        compute_conjugate_cht_with_field(
            &x_m,
            &r_inner_m,
            channel_count,
            &channel_width_m,
            &channel_height_m,
            &liner_thickness_m,
            outer_shell_thickness_m,
            &helix_vec,
            liner_material,
            anisotropy_scales,
            chamber_pressure_pa,
            chamber_temp_k,
            c_star_m_s,
            gamma,
            gas_prandtl,
            gas_viscosity_pa_s,
            gas_cp_j_kgk,
            r_curv_throat_m,
            hot_gas_htc_scale,
            film_cooling_fraction,
            film_injection_x_m,
            film_coolant_temp_k,
            mdot_coolant_kg_s,
            coolant_inlet_temp_k,
            coolant_inlet_pressure_pa,
            coolant_id,
            surface_roughness_m,
            ambient_htc_w_m2k,
            ambient_temp_k,
            nozzle_architecture,
            aerospike_truncation_fraction,
            base_bleed_mass_fraction,
            chf_limit_ratio,
            convergence_tol_k,
            max_outer_iters,
            parsed_field.as_ref(),
            voxel_fem_base_cell_mm,
        )
    })
    .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::Vec3;
    use polecat_gk::csg::Subtract;
    use polecat_gk::primitives::{Cylinder, SdfNode};

    use super::*;

    fn sample_nozzle_geometry(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut tl = Vec::with_capacity(n);
        let mut hx = Vec::with_capacity(n);
        for i in 0..n {
            let s = (i as f64) / ((n - 1) as f64);
            x.push(-0.06 + 0.14 * s);
            // Smooth chamber -> throat (s=0.55) -> bell exit
            let rt = 0.014;
            let ri = if s < 0.55 {
                let u = ((0.55 - s) / 0.55).powi(2);
                rt + 0.016 * u
            } else {
                let u = ((s - 0.55) / 0.45).powf(1.4);
                rt + 0.018 * u
            };
            r.push(ri);
            w.push(0.0014);
            h.push(0.0018);
            tl.push(0.0012);
            hx.push(20.0);
        }
        (x, r, w, h, tl, hx)
    }

    #[test]
    fn conjugate_cht_converges_sub_05k_across_alloys() {
        let (x, r, w, h, tl, hx) = sample_nozzle_geometry(15);
        for alloy in ["CuCrZr", "Inconel_625", "SS_316L"] {
            let sol = compute_conjugate_cht_with_field(
                &x,
                &r,
                32,
                &w,
                &h,
                &tl,
                0.0025,
                &hx,
                alloy,
                None,
                3.5e6,
                3050.0,
                1650.0,
                1.21,
                0.72,
                8.5e-5,
                2150.0,
                None,
                1.0,
                0.0,
                None,
                330.0,
                0.95,
                293.15,
                4.8e6,
                "Ethanol",
                6.0e-6,
                25.0,
                293.15,
                "RAO_BELL",
                0.32,
                0.02,
                0.70,
                0.5,
                40,
                None,
                None,
            )
            .expect("cht solve should succeed");
            assert!(
                sol.converged && sol.max_residual_k < 0.5,
                "alloy={alloy} converged={} res={} hist={:?} twc={:?}",
                sol.converged,
                sol.max_residual_k,
                &sol.residual_history_k[sol.residual_history_k.len().saturating_sub(8)..],
                &sol.t_wall_cool_k
            );
            assert!(sol.peak_wall_temp_k > sol.peak_coolant_wall_temp_k);
        }
    }

    #[test]
    fn film_cooling_reduces_peak_hot_wall_temperature() {
        let (x, r, w, h, tl, hx) = sample_nozzle_geometry(15);
        let dry = compute_conjugate_cht_with_field(
            &x,
            &r,
            32,
            &w,
            &h,
            &tl,
            0.0025,
            &hx,
            "Inconel_625",
            None,
            4.5e6,
            3250.0,
            1700.0,
            1.21,
            0.72,
            8.5e-5,
            2150.0,
            None,
            1.0,
            0.0,
            None,
            320.0,
            1.05,
            293.15,
            5.8e6,
            "Ethanol",
            6.0e-6,
            25.0,
            293.15,
            "RAO_BELL",
            0.32,
            0.02,
            0.70,
            0.5,
            40,
            None,
            None,
        )
        .unwrap();
        let filmed = compute_conjugate_cht_with_field(
            &x,
            &r,
            32,
            &w,
            &h,
            &tl,
            0.0025,
            &hx,
            "Inconel_625",
            None,
            4.5e6,
            3250.0,
            1700.0,
            1.21,
            0.72,
            8.5e-5,
            2150.0,
            None,
            1.0,
            0.08,
            None,
            320.0,
            1.05,
            293.15,
            5.8e6,
            "Ethanol",
            6.0e-6,
            25.0,
            293.15,
            "RAO_BELL",
            0.32,
            0.02,
            0.70,
            0.5,
            40,
            None,
            None,
        )
        .unwrap();
        assert!(filmed.eta_film[0] > 0.25);
        assert!(
            filmed.peak_wall_temp_k < dry.peak_wall_temp_k - 25.0,
            "filmed={} dry={}",
            filmed.peak_wall_temp_k,
            dry.peak_wall_temp_k
        );
    }

    #[test]
    fn aerospike_impingement_and_base_bleed_balance() {
        let (x, r, w, h, tl, hx) = sample_nozzle_geometry(15);
        let low_bleed = compute_conjugate_cht_with_field(
            &x,
            &r,
            36,
            &w,
            &h,
            &tl,
            0.0025,
            &hx,
            "CuCrZr",
            None,
            3.5e6,
            3050.0,
            1650.0,
            1.21,
            0.72,
            8.5e-5,
            2150.0,
            None,
            1.0,
            0.0,
            None,
            330.0,
            0.95,
            293.15,
            4.8e6,
            "Ethanol",
            6.0e-6,
            25.0,
            293.15,
            "TOROIDAL_AEROSPIKE",
            0.32,
            0.002,
            0.70,
            0.5,
            40,
            None,
            None,
        )
        .unwrap();
        let high_bleed = compute_conjugate_cht_with_field(
            &x,
            &r,
            36,
            &w,
            &h,
            &tl,
            0.0025,
            &hx,
            "CuCrZr",
            None,
            3.5e6,
            3050.0,
            1650.0,
            1.21,
            0.72,
            8.5e-5,
            2150.0,
            None,
            1.0,
            0.0,
            None,
            330.0,
            0.95,
            293.15,
            4.8e6,
            "Ethanol",
            6.0e-6,
            25.0,
            293.15,
            "TOROIDAL_AEROSPIKE",
            0.32,
            0.05,
            0.70,
            0.5,
            40,
            None,
            None,
        )
        .unwrap();
        assert!(low_bleed.plume_impingement_q_w_m2.iter().any(|&q| q > 1.0e5));
        assert!(low_bleed.centerbody_wall_temp_k.iter().all(|&t| t > 250.0));
        assert!(high_bleed.aerospike_base_bleed_cooling_w > low_bleed.aerospike_base_bleed_cooling_w);
        assert!(high_bleed.aerospike_base_temp_k < low_bleed.aerospike_base_temp_k);
    }

    #[test]
    fn sparse_field_couples_directly_to_voxel_fem() {
        let (x, r, w, h, tl, hx) = sample_nozzle_geometry(11);
        let pipe = Subtract {
            a: Arc::new(Cylinder {
                radius: 0.022,
                half_height: 0.030,
            }),
            b: Arc::new(Cylinder {
                radius: 0.014,
                half_height: 0.034,
            }),
        };
        let field = SparseFieldData::from_sdf_fn(
            |p| pipe.distance(p),
            Vec3::new(-0.026, -0.026, -0.034),
            Vec3::new(0.026, 0.026, 0.034),
            2.5,
            1.0,
        );
        let sol = compute_conjugate_cht_with_field(
            &x,
            &r,
            28,
            &w,
            &h,
            &tl,
            0.0025,
            &hx,
            "CuCrZr_Inconel625_Bimetallic",
            None,
            3.5e6,
            3050.0,
            1650.0,
            1.21,
            0.72,
            8.5e-5,
            2150.0,
            None,
            1.0,
            0.0,
            None,
            330.0,
            0.95,
            293.15,
            4.8e6,
            "Ethanol",
            6.0e-6,
            25.0,
            293.15,
            "RAO_BELL",
            0.32,
            0.02,
            0.70,
            0.5,
            40,
            Some(&field),
            Some(5.0),
        )
        .unwrap();
        assert!(
            sol.converged,
            "sparse_field CHT did not converge: iters={} res={} hist={:?}",
            sol.iterations, sol.max_residual_k, sol.residual_history_k
        );
        assert!(sol.voxel_fem_coupled);
        assert!(sol.voxel_fem_thermal_converged);
        assert!(sol.voxel_fem_cell_count > 0);
        assert!(sol.voxel_fem_max_temp_k > sol.voxel_fem_min_temp_k);
    }
}
