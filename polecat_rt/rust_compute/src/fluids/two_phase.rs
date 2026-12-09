use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618;
const P_ATM_PA: f64 = 101_325.0;
const GRAVITY_M_S2: f64 = 9.806_65;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CoolantProps {
    pub(crate) rho_l_kg_m3: f64,
    pub(crate) rho_v_1atm_kg_m3: f64,
    pub(crate) cp_l_j_kg_k: f64,
    pub(crate) cp_v_j_kg_k: f64,
    pub(crate) mu_l_ref_pa_s: f64,
    pub(crate) t_mu_ref_k: f64,
    pub(crate) b_visc_k: f64,
    pub(crate) k_l_w_m_k: f64,
    pub(crate) h_fg_j_kg: f64,
    pub(crate) sigma_n_m: f64,
    pub(crate) t_sat_1atm_k: f64,
    pub(crate) t_crit_k: f64,
    pub(crate) p_crit_pa: f64,
    pub(crate) molar_mass_kg_mol: f64,
}

impl CoolantProps {
    pub(crate) fn from_id(coolant_id: &str) -> Self {
        let upper = coolant_id.to_ascii_uppercase();
        if upper.contains("ETHANOL") || upper.contains("E75") {
            Self {
                rho_l_kg_m3: 855.0,
                rho_v_1atm_kg_m3: 1.55,
                cp_l_j_kg_k: 2800.0,
                cp_v_j_kg_k: 1850.0,
                mu_l_ref_pa_s: 1.15e-3,
                t_mu_ref_k: 293.15,
                b_visc_k: 1650.0,
                k_l_w_m_k: 0.255,
                h_fg_j_kg: 1.08e6,
                sigma_n_m: 0.032,
                t_sat_1atm_k: 355.0,
                t_crit_k: 545.0,
                p_crit_pa: 8.2e6,
                molar_mass_kg_mol: 0.034,
            }
        } else if upper.contains("LCH4") || upper.contains("METHANE") || upper.contains("CH4") {
            Self {
                rho_l_kg_m3: 422.0,
                rho_v_1atm_kg_m3: 1.82,
                cp_l_j_kg_k: 3450.0,
                cp_v_j_kg_k: 2220.0,
                mu_l_ref_pa_s: 1.18e-4,
                t_mu_ref_k: 111.7,
                b_visc_k: 320.0,
                k_l_w_m_k: 0.190,
                h_fg_j_kg: 5.10e5,
                sigma_n_m: 0.0135,
                t_sat_1atm_k: 111.66,
                t_crit_k: 190.56,
                p_crit_pa: 4.599e6,
                molar_mass_kg_mol: 0.01604,
            }
        } else if upper.contains("LH2") || upper.contains("HYDROGEN") {
            Self {
                rho_l_kg_m3: 70.85,
                rho_v_1atm_kg_m3: 1.34,
                cp_l_j_kg_k: 9690.0,
                cp_v_j_kg_k: 11_500.0,
                mu_l_ref_pa_s: 1.33e-5,
                t_mu_ref_k: 20.3,
                b_visc_k: 45.0,
                k_l_w_m_k: 0.100,
                h_fg_j_kg: 4.46e5,
                sigma_n_m: 0.0019,
                t_sat_1atm_k: 20.28,
                t_crit_k: 33.19,
                p_crit_pa: 1.313e6,
                molar_mass_kg_mol: 0.002016,
            }
        } else if upper.contains("WATER") || upper.contains("H2O") {
            Self {
                rho_l_kg_m3: 997.0,
                rho_v_1atm_kg_m3: 0.598,
                cp_l_j_kg_k: 4184.0,
                cp_v_j_kg_k: 2080.0,
                mu_l_ref_pa_s: 8.9e-4,
                t_mu_ref_k: 298.15,
                b_visc_k: 1750.0,
                k_l_w_m_k: 0.607,
                h_fg_j_kg: 2.257e6,
                sigma_n_m: 0.0589,
                t_sat_1atm_k: 373.15,
                t_crit_k: 647.10,
                p_crit_pa: 22.064e6,
                molar_mass_kg_mol: 0.018015,
            }
        } else {
            // Default: RP-1 kerosene
            Self {
                rho_l_kg_m3: 805.0,
                rho_v_1atm_kg_m3: 4.8,
                cp_l_j_kg_k: 2010.0,
                cp_v_j_kg_k: 1850.0,
                mu_l_ref_pa_s: 1.85e-3,
                t_mu_ref_k: 293.15,
                b_visc_k: 1550.0,
                k_l_w_m_k: 0.145,
                h_fg_j_kg: 2.95e5,
                sigma_n_m: 0.024,
                t_sat_1atm_k: 489.0,
                t_crit_k: 676.0,
                p_crit_pa: 2.38e6,
                molar_mass_kg_mol: 0.172,
            }
        }
    }

    pub(crate) fn mu_l(&self, t_k: f64) -> f64 {
        let t_clamped = t_k.clamp(0.4 * self.t_mu_ref_k, self.t_crit_k * 1.4);
        let expo = self.b_visc_k * ((1.0 / t_clamped) - (1.0 / self.t_mu_ref_k));
        (self.mu_l_ref_pa_s * expo.clamp(-3.5, 3.5).exp()).clamp(5.0e-6, 0.08)
    }

    pub(crate) fn t_sat_at_pressure(&self, p_pa: f64) -> (f64, f64) {
        let p = p_pa.max(1.0e4);
        if p >= self.p_crit_pa {
            // Supercritical pseudocritical transition: no boiling interface, smooth pseudo-enthalpy span
            let pr = (p / self.p_crit_pa).ln().max(0.0);
            let t_pseudo = self.t_crit_k * (1.0 + 0.055 * pr).min(1.22);
            let h_fg_eff = 0.85 * self.h_fg_j_kg;
            return (t_pseudo, h_fg_eff);
        }
        let inv_t_sat = (1.0 / self.t_sat_1atm_k)
            - (GAS_CONSTANT_J_MOL_K / (self.h_fg_j_kg * self.molar_mass_kg_mol))
                * (p / P_ATM_PA).ln();
        let t_sat = if inv_t_sat > 1.0e-4 {
            (1.0 / inv_t_sat).clamp(0.5 * self.t_sat_1atm_k, 0.985 * self.t_crit_k)
        } else {
            0.985 * self.t_crit_k
        };
        let p_ratio = (p / self.p_crit_pa).clamp(0.0, 0.99);
        let h_fg_eff = self.h_fg_j_kg * (1.0 - p_ratio).powf(0.28).max(0.35);
        (t_sat, h_fg_eff)
    }

    pub(crate) fn vapor_density(&self, p_pa: f64, t_sat_k: f64) -> f64 {
        let scaled = self.rho_v_1atm_kg_m3 * (p_pa / P_ATM_PA) * (self.t_sat_1atm_k / t_sat_k);
        scaled.clamp(0.2, 0.55 * self.rho_l_kg_m3)
    }
}

pub(crate) fn haaland_friction(re: f64, rel_roughness: f64) -> f64 {
    if re < 2300.0 {
        return (64.0 / re.max(100.0)).clamp(0.015, 0.15);
    }
    let term = (rel_roughness / 3.7).powf(1.11) + (6.9 / re);
    let inv_sqrt_f = -1.8 * term.max(1.0e-12).log10();
    (1.0 / (inv_sqrt_f * inv_sqrt_f)).clamp(0.008, 0.12)
}

#[pyclass(name = "TwoPhaseCoolingSolution")]
#[derive(Clone, Debug)]
pub struct PyTwoPhaseCoolingSolution {
    #[pyo3(get)]
    pub x_m: Vec<f64>,
    #[pyo3(get)]
    pub t_cool_k: Vec<f64>,
    #[pyo3(get)]
    pub t_sat_k: Vec<f64>,
    #[pyo3(get)]
    pub t_onb_k: Vec<f64>,
    #[pyo3(get)]
    pub t_wall_hot_k: Vec<f64>,
    #[pyo3(get)]
    pub t_wall_cool_k: Vec<f64>,
    #[pyo3(get)]
    pub p_cool_pa: Vec<f64>,
    #[pyo3(get)]
    pub v_cool_m_s: Vec<f64>,
    #[pyo3(get)]
    pub x_vapor: Vec<f64>,
    #[pyo3(get)]
    pub x_equilibrium: Vec<f64>,
    #[pyo3(get)]
    pub h_c_w_m2k: Vec<f64>,
    #[pyo3(get)]
    pub q_wall_w_m2: Vec<f64>,
    #[pyo3(get)]
    pub q_chf_w_m2: Vec<f64>,
    #[pyo3(get)]
    pub chf_ratio: Vec<f64>,
    #[pyo3(get)]
    pub nucleate_boiling_active: Vec<bool>,
    #[pyo3(get)]
    pub burnout_risk_stations: Vec<usize>,
    #[pyo3(get)]
    pub flags: Vec<String>,
    #[pyo3(get)]
    pub chf_burnout_risk: bool,
    #[pyo3(get)]
    pub nucleate_boiling_onset_detected: bool,
    #[pyo3(get)]
    pub max_vapor_quality: f64,
    #[pyo3(get)]
    pub peak_chf_ratio: f64,
    #[pyo3(get)]
    pub min_chf_margin_ratio: f64,
    #[pyo3(get)]
    pub worst_chf_station_idx: usize,
    #[pyo3(get)]
    pub worst_chf_x_m: f64,
    #[pyo3(get)]
    pub total_pressure_drop_pa: f64,
    #[pyo3(get)]
    pub recommended_channel_width_scale: f64,
    #[pyo3(get)]
    pub recommended_channel_width_m: f64,
    #[pyo3(get)]
    pub recommended_helical_twist_deg: f64,
    #[pyo3(get)]
    pub recommendation_summary: String,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_two_phase_regen_cooling(
    x_m: &[f64],
    r_inner_m: &[f64],
    h_g_w_m2k: &[f64],
    t_aw_k: &[f64],
    channel_count: usize,
    channel_width_m: &[f64],
    channel_height_m: f64,
    liner_thickness_m: f64,
    liner_k_w_mk: f64,
    helical_twist_deg: f64,
    mdot_coolant_kg_s: f64,
    inlet_temp_k: f64,
    inlet_pressure_pa: f64,
    coolant_id: &str,
    surface_roughness_m: f64,
    chf_risk_fraction: f64,
) -> Result<PyTwoPhaseCoolingSolution, String> {
    let n = x_m.len();
    if n < 2 {
        return Err("At least 2 axial stations are required".to_string());
    }
    if r_inner_m.len() != n
        || h_g_w_m2k.len() != n
        || t_aw_k.len() != n
        || channel_width_m.len() != n
    {
        return Err(
            "x_m, r_inner_m, h_g_w_m2k, t_aw_k, and channel_width_m must have matching lengths"
                .to_string(),
        );
    }
    if channel_count == 0 {
        return Err("channel_count must be positive".to_string());
    }
    if mdot_coolant_kg_s <= 0.0 || channel_height_m <= 0.0 || liner_k_w_mk <= 0.0 {
        return Err("mdot_coolant_kg_s, channel_height_m, and liner_k_w_mk must be positive".into());
    }

    let props = CoolantProps::from_id(coolant_id);
    let risk_thresh = chf_risk_fraction.clamp(0.30, 0.99);
    let helix_rad = helical_twist_deg.clamp(0.0, 60.0).to_radians();
    let sec_helix = (1.0 / helix_rad.cos().max(0.25)).min(4.0);
    let mdot_ch = mdot_coolant_kg_s / (channel_count as f64);
    let h_ch = channel_height_m.max(2.0e-4);
    let t_liner = liner_thickness_m.max(1.0e-4);
    let rough = surface_roughness_m.max(1.0e-7);

    let mut t_cool_k = vec![0.0_f64; n];
    let mut t_sat_k = vec![0.0_f64; n];
    let mut t_onb_k = vec![0.0_f64; n];
    let mut t_wall_hot_k = vec![0.0_f64; n];
    let mut t_wall_cool_k = vec![0.0_f64; n];
    let mut p_cool_pa = vec![0.0_f64; n];
    let mut v_cool_m_s = vec![0.0_f64; n];
    let mut x_vapor = vec![0.0_f64; n];
    let mut x_equilibrium = vec![0.0_f64; n];
    let mut h_c_w_m2k = vec![0.0_f64; n];
    let mut q_wall_w_m2 = vec![0.0_f64; n];
    let mut q_chf_w_m2 = vec![0.0_f64; n];
    let mut chf_ratio = vec![0.0_f64; n];
    let mut nucleate_boiling_active = vec![false; n];
    let mut burnout_risk_stations: Vec<usize> = Vec::new();

    let mut t_bulk = inlet_temp_k.max(15.0);
    let mut p_local = inlet_pressure_pa.max(1.5e5);
    let mut h_local = props.cp_l_j_kg_k * t_bulk;

    let mut max_vapor_quality = 0.0_f64;
    let mut peak_chf_ratio = 0.0_f64;
    let mut min_chf_margin_ratio = f64::INFINITY;
    let mut worst_idx = 0usize;
    let mut nb_detected = false;

    // Counter-flow march from nozzle exit (n - 1) toward injector face (0)
    for i in (0..n).rev() {
        let ds = if i + 1 < n {
            (x_m[i + 1] - x_m[i]).abs() * sec_helix
        } else {
            (x_m[n - 1] - x_m[n - 2]).abs() * sec_helix
        };

        let w_ch = channel_width_m[i].max(2.0e-4);
        let r_in = r_inner_m[i].max(3.0e-3);
        let h_g = h_g_w_m2k[i].max(1.0);
        let t_aw = t_aw_k[i].max(t_bulk);

        let area_ch = w_ch * h_ch;
        let dh = 2.0 * w_ch * h_ch / (w_ch + h_ch);
        let mass_flux = mdot_ch / area_ch;
        let v_l = mass_flux / props.rho_l_kg_m3;
        let mu_b = props.mu_l(t_bulk);
        let re_l = (mass_flux * dh / mu_b).max(100.0);
        let pr_l = (props.cp_l_j_kg_k * mu_b / props.k_l_w_m_k).max(0.5);

        let (t_sat, h_fg_eff) = props.t_sat_at_pressure(p_local);
        let rho_v = props.vapor_density(p_local, t_sat);
        let h_f = props.cp_l_j_kg_k * t_sat;
        let x_eq = (h_local - h_f) / h_fg_eff;
        let xv = x_eq.clamp(0.0, 1.0);

        // Update bulk fluid temperature from enthalpy
        if h_local <= h_f {
            t_bulk = (h_local / props.cp_l_j_kg_k).max(15.0);
        } else if h_local <= h_f + h_fg_eff {
            t_bulk = t_sat;
        } else {
            t_bulk = t_sat + (h_local - h_f - h_fg_eff) / props.cp_v_j_kg_k;
        }

        // Helical Dean curvature heat-transfer augmentation
        let sin_h = helix_rad.sin();
        let curvature_factor = if sin_h > 1.0e-3 {
            let r_curv = r_in / (sin_h * sin_h).max(1.0e-4);
            (1.0 + 1.8 * (dh / r_curv)).clamp(1.0, 1.45)
        } else {
            1.0
        };

        // Coupled fixed-point iteration for wall heat flux & two-phase coolant HTC
        let mut t_wc_est = (t_bulk + 60.0).min(t_aw);
        let mut h_c = 15_000.0_f64;
        let mut q_w = 0.0_f64;
        let mut t_wh = t_aw;
        let mut t_onb = t_sat + 8.0;
        let mut mu_w = props.mu_l(t_wc_est);

        for _ in 0..5 {
            mu_w = props.mu_l(t_wc_est);
            let st_ratio = (mu_b / mu_w).clamp(0.5, 4.0).powf(0.14);
            let nu_sp = if re_l >= 2300.0 {
                0.027 * re_l.powf(0.8) * pr_l.powf(1.0 / 3.0) * st_ratio * curvature_factor
            } else {
                4.36 * st_ratio
            };
            let h_sp = (nu_sp * props.k_l_w_m_k / dh).max(200.0);

            // Bergles-Rohsenow / Davis-Anderson Onset of Nucleate Boiling
            let q_probe = q_w.max(2.0e5);
            let delta_onb = ((8.0 * props.sigma_n_m * t_sat * q_probe)
                / (h_fg_eff * rho_v * props.k_l_w_m_k))
                .max(0.0)
                .sqrt()
                .min(80.0);
            t_onb = t_sat + delta_onb;

            // Chen two-phase enhancement + nucleate boiling
            let x_tt_inv = if xv > 1.0e-4 {
                (xv / (1.0 - xv).max(1.0e-3)).powf(0.9)
                    * (props.rho_l_kg_m3 / rho_v).powf(0.5)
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

            let h_nb = if t_wc_est > t_onb || xv > 0.0 {
                let d_tw_sat = (t_wc_est - t_sat).max(0.5);
                let d_psat = (h_fg_eff * rho_v * d_tw_sat / t_sat).max(100.0);
                let forster_zuber = 0.00122
                    * (props.k_l_w_m_k.powf(0.79)
                        * props.cp_l_j_kg_k.powf(0.45)
                        * props.rho_l_kg_m3.powf(0.49))
                    / (props.sigma_n_m.powf(0.5)
                        * mu_b.powf(0.29)
                        * h_fg_eff.powf(0.24)
                        * rho_v.powf(0.24))
                    * d_tw_sat.powf(0.24)
                    * d_psat.powf(0.75);
                forster_zuber.clamp(500.0, 120_000.0)
            } else {
                0.0
            };

            let mut h_eff = f_conv * h_sp + supp * h_nb;
            if p_local < props.p_crit_pa && xv > 0.80 {
                // Smooth transition toward film dryout if subcritical vapor quality exceeds 80%
                let dry_frac = ((xv - 0.80) / 0.20).clamp(0.0, 1.0);
                let h_vap = (0.12 * h_sp).max(300.0);
                h_eff = h_eff * (1.0 - dry_frac) + h_vap * dry_frac;
            }
            let pitch_ch = (2.0 * std::f64::consts::PI * r_in / (channel_count as f64)).max(w_ch);
            let fin_eta = (w_ch + 1.35 * h_ch) / pitch_ch;
            h_c = (h_eff * fin_eta.clamp(0.85, 2.2)).max(250.0);

            let r_tot = (1.0 / h_g) + (t_liner / liner_k_w_mk) + (1.0 / h_c);
            q_w = (t_aw - t_bulk).max(0.0) / r_tot;
            t_wh = t_aw - q_w / h_g;
            t_wc_est = t_bulk + q_w / h_c;
        }

        let nb_active = (p_local < props.p_crit_pa) && (t_wc_est > t_onb || xv > 0.0);
        if nb_active {
            nb_detected = true;
        }

        // Tong + Sieder-Tate Critical Heat Flux (q_CHF) correlation
        let x_eq_clamped = x_eq.clamp(-0.65, 0.70);
        let c_tong = (1.76 - 2.6 * x_eq_clamped + 1.8 * x_eq_clamped * x_eq_clamped).max(0.20)
            * (1.0 + 0.35 * (-x_eq_clamped).max(0.0));
        let st_chf = (mu_b / mu_w).clamp(0.5, 4.0).powf(0.14);
        let f_swirl = 1.0 + 0.45 * sin_h;
        let f_dryout = if p_local >= props.p_crit_pa {
            // Supercritical heat transfer deterioration stays bounded (no discrete phase interface)
            (1.0 - 0.42 * ((xv - 0.30).max(0.0) / 0.70)).max(0.55)
        } else {
            (1.0 - 0.88 * ((xv - 0.25).max(0.0) / 0.75)).max(0.08)
        };
        let q_zuber = 0.131
            * h_fg_eff
            * rho_v.sqrt()
            * (props.sigma_n_m * GRAVITY_M_S2 * (props.rho_l_kg_m3 - rho_v).max(1.0)).powf(0.25);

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

        let ratio = q_w / q_chf;
        let margin = q_chf / q_w.max(1.0);

        if ratio > peak_chf_ratio {
            peak_chf_ratio = ratio;
            worst_idx = i;
        }
        if margin < min_chf_margin_ratio {
            min_chf_margin_ratio = margin;
        }
        if xv > max_vapor_quality {
            max_vapor_quality = xv;
        }
        if ratio >= risk_thresh {
            burnout_risk_stations.push(i);
        }

        // Store station results
        t_cool_k[i] = t_bulk;
        t_sat_k[i] = t_sat;
        t_onb_k[i] = t_onb;
        t_wall_hot_k[i] = t_wh;
        t_wall_cool_k[i] = t_wc_est;
        p_cool_pa[i] = p_local;
        v_cool_m_s[i] = v_l * (1.0 + xv * (props.rho_l_kg_m3 / rho_v - 1.0).min(15.0));
        x_vapor[i] = xv;
        x_equilibrium[i] = x_eq;
        h_c_w_m2k[i] = h_c;
        q_wall_w_m2[i] = q_w;
        q_chf_w_m2[i] = q_chf;
        chf_ratio[i] = ratio;
        nucleate_boiling_active[i] = nb_active;

        // March enthalpy and pressure upstream toward injector face (station i - 1)
        if i > 0 {
            let pitch_circumferential = 2.0 * std::f64::consts::PI * r_in / (channel_count as f64);
            let dx = (x_m[i] - x_m[i - 1]).abs();
            let dq = q_w * pitch_circumferential * dx;
            h_local += dq / mdot_ch;

            let f_d = haaland_friction(re_l, rough / dh);
            let dp_sp = f_d * (ds / dh) * 0.5 * props.rho_l_kg_m3 * v_l * v_l;
            let dens_ratio = (props.rho_l_kg_m3 / rho_v - 1.0).clamp(0.0, 35.0);
            let phi_lo2 =
                1.0 + 12.0 * xv * dens_ratio * (1.0 - xv) + xv * xv * (dens_ratio + 1.0);
            let curvature_dp = 1.0 + 0.15 * sin_h;
            p_local = (p_local - dp_sp * phi_lo2 * curvature_dp).max(1.0e5);
        }
    }

    burnout_risk_stations.reverse();

    let chf_burnout_risk = !burnout_risk_stations.is_empty();
    let flags = if chf_burnout_risk {
        vec!["CHF_BURNOUT_RISK".to_string()]
    } else {
        Vec::new()
    };

    let worst_width = channel_width_m[worst_idx].max(2.0e-4);
    let worst_x = x_m[worst_idx];
    let (rec_scale, rec_width_m, rec_twist_deg, summary) = if chf_burnout_risk {
        let target_ratio = (0.82 * risk_thresh).clamp(0.45, 0.68);
        let scale = (target_ratio / peak_chf_ratio.max(risk_thresh))
            .powf(1.20)
            .clamp(0.40, 0.90);
        let new_w = (worst_width * scale).max(4.0e-4);
        let new_twist = (helical_twist_deg + 12.0 + 20.0 * (peak_chf_ratio - risk_thresh).max(0.0))
            .clamp(18.0, 48.0);
        let msg = format!(
            "CHF_BURNOUT_RISK at x={:.3} m (q_wall/q_CHF={:.2}, threshold={:.2}): \
             narrow channel width near throat/peak flux to {:.2} mm (scale {:.2}x) \
             and tighten helical pitch angle to {:.1} deg to raise v_cool & swirl margin.",
            worst_x,
            peak_chf_ratio,
            risk_thresh,
            new_w * 1.0e3,
            scale,
            new_twist,
        );
        (scale, new_w, new_twist, msg)
    } else {
        (
            1.0,
            worst_width,
            helical_twist_deg,
            format!(
                "CHF margin nominal across all {} axial stations (min q_CHF/q_wall={:.2}, peak utilization={:.2}).",
                n, min_chf_margin_ratio, peak_chf_ratio
            ),
        )
    };

    let total_dp = (inlet_pressure_pa - p_cool_pa[0]).max(0.0);

    Ok(PyTwoPhaseCoolingSolution {
        x_m: x_m.to_vec(),
        t_cool_k,
        t_sat_k,
        t_onb_k,
        t_wall_hot_k,
        t_wall_cool_k,
        p_cool_pa,
        v_cool_m_s,
        x_vapor,
        x_equilibrium,
        h_c_w_m2k,
        q_wall_w_m2,
        q_chf_w_m2,
        chf_ratio,
        nucleate_boiling_active,
        burnout_risk_stations,
        flags,
        chf_burnout_risk,
        nucleate_boiling_onset_detected: nb_detected,
        max_vapor_quality,
        peak_chf_ratio,
        min_chf_margin_ratio,
        worst_chf_station_idx: worst_idx,
        worst_chf_x_m: worst_x,
        total_pressure_drop_pa: total_dp,
        recommended_channel_width_scale: rec_scale,
        recommended_channel_width_m: rec_width_m,
        recommended_helical_twist_deg: rec_twist_deg,
        recommendation_summary: summary,
    })
}

#[pyfunction]
#[pyo3(signature = (
    x_m,
    r_inner_m,
    h_g_w_m2k,
    t_aw_k,
    channel_count,
    channel_width_m,
    channel_height_m,
    liner_thickness_m,
    liner_k_w_mk,
    helical_twist_deg,
    mdot_coolant_kg_s,
    inlet_temp_k,
    inlet_pressure_pa,
    coolant_id = "RP-1",
    surface_roughness_m = 6.0e-6,
    chf_risk_fraction = 0.75
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_two_phase_regen_cooling(
    py: Python<'_>,
    x_m: Vec<f64>,
    r_inner_m: Vec<f64>,
    h_g_w_m2k: Vec<f64>,
    t_aw_k: Vec<f64>,
    channel_count: usize,
    channel_width_m: Vec<f64>,
    channel_height_m: f64,
    liner_thickness_m: f64,
    liner_k_w_mk: f64,
    helical_twist_deg: f64,
    mdot_coolant_kg_s: f64,
    inlet_temp_k: f64,
    inlet_pressure_pa: f64,
    coolant_id: &str,
    surface_roughness_m: f64,
    chf_risk_fraction: f64,
) -> PyResult<PyTwoPhaseCoolingSolution> {
    let cid = coolant_id.to_string();
    py.detach(move || {
        compute_two_phase_regen_cooling(
            &x_m,
            &r_inner_m,
            &h_g_w_m2k,
            &t_aw_k,
            channel_count,
            &channel_width_m,
            channel_height_m,
            liner_thickness_m,
            liner_k_w_mk,
            helical_twist_deg,
            mdot_coolant_kg_s,
            inlet_temp_k,
            inlet_pressure_pa,
            &cid,
            surface_roughness_m,
            chf_risk_fraction,
        )
    })
    .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nozzle_inputs(
        n: usize,
        w_m: f64,
        h_g_peak: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        let mut h_g = Vec::with_capacity(n);
        let mut t_aw = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let s = i as f64 / ((n - 1) as f64);
            let xi = 0.22 * s;
            let gauss = (-((xi - 0.14) / 0.03).powi(2)).exp();
            x.push(xi);
            r.push(0.032 - 0.017 * gauss);
            h_g.push(2800.0 + h_g_peak * gauss);
            t_aw.push(3100.0);
            w.push(w_m);
        }
        (x, r, h_g, t_aw, w)
    }

    #[test]
    fn nominal_rp1_stays_subcooled_and_below_chf_limit() {
        let (x, r, h_g, t_aw, w) = sample_nozzle_inputs(30, 0.0018, 4500.0);
        let sol = compute_two_phase_regen_cooling(
            &x,
            &r,
            &h_g,
            &t_aw,
            40,
            &w,
            0.0018,
            0.0012,
            165.0,
            15.0,
            1.4,
            293.15,
            4.5e6,
            "RP-1",
            6.0e-6,
            0.75,
        )
        .expect("two-phase solve should succeed");

        assert!(!sol.chf_burnout_risk);
        assert!(sol.flags.is_empty());
        assert!(sol.min_chf_margin_ratio > 1.33);
        assert!(sol.peak_chf_ratio < 0.75);
        assert!(sol.max_vapor_quality >= 0.0);
    }

    #[test]
    fn stressed_low_flow_triggers_chf_risk_and_mitigation_helps() {
        let (x, r, h_g, t_aw, w) = sample_nozzle_inputs(30, 0.0040, 14_000.0);
        let stressed = compute_two_phase_regen_cooling(
            &x,
            &r,
            &h_g,
            &t_aw,
            48,
            &w,
            0.0032,
            0.0010,
            165.0,
            0.0,
            0.22,
            340.0,
            3.0e5,
            "Ethanol-75",
            6.0e-6,
            0.75,
        )
        .expect("stressed solve should succeed");

        assert!(stressed.chf_burnout_risk);
        assert!(stressed.flags.iter().any(|f| f == "CHF_BURNOUT_RISK"));
        assert!(stressed.peak_chf_ratio >= 0.75);
        assert!(stressed.nucleate_boiling_onset_detected);
        assert!(stressed.recommended_channel_width_scale < 1.0);
        assert!(stressed.recommended_helical_twist_deg > 10.0);

        let w_fixed: Vec<f64> = w
            .iter()
            .map(|wi| wi * stressed.recommended_channel_width_scale)
            .collect();
        let mitigated = compute_two_phase_regen_cooling(
            &x,
            &r,
            &h_g,
            &t_aw,
            48,
            &w_fixed,
            0.0032,
            0.0010,
            165.0,
            stressed.recommended_helical_twist_deg,
            0.22,
            340.0,
            3.0e5,
            "Ethanol-75",
            6.0e-6,
            0.75,
        )
        .expect("mitigated solve should succeed");

        assert!(mitigated.peak_chf_ratio < stressed.peak_chf_ratio);
    }
}
