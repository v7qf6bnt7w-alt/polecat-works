use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use polecat_gk::sparse_grid::SparseFieldData;

const GAUSS_1D_2PT: [f64; 2] = [-0.577_350_269_189_625_7, 0.577_350_269_189_625_7];

/// Canonical local hex corner offsets in `(0/1, 0/1, 0/1)` order.
const HEX_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0], // 0
    [1, 0, 0], // 1
    [1, 1, 0], // 2
    [0, 1, 0], // 3
    [0, 0, 1], // 4
    [1, 0, 1], // 5
    [1, 1, 1], // 6
    [0, 1, 1], // 7
];

/// Reference coordinates `[-1, +1]^3` for hex corners `0..8`.
const HEX_REF_SIGNS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Periodic 6-Kuhn tetrahedra decomposition of `[0..8]` sharing main diagonal `0-6`.
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixConstraintMode {
    ClampedZMin,
    ClampedBothEnds,
    AxialRollerBothEnds,
}

impl FixConstraintMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "clamped_z_min" | "z_min" | "cantilever" => Ok(Self::ClampedZMin),
            "clamped_both_ends" | "both_ends" => Ok(Self::ClampedBothEnds),
            "axial_roller_both_ends" | "axial_roller" | "plane_strain" => {
                Ok(Self::AxialRollerBothEnds)
            }
            _ => Err(format!(
                "Unknown fix_mode '{s}'; expected 'clamped_z_min', 'clamped_both_ends', or 'axial_roller_both_ends'"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OrthotropicElasticity {
    pub e_r_pa: f64,
    pub e_theta_pa: f64,
    pub e_z_pa: f64,
    pub nu_rt: f64,
    pub nu_rz: f64,
    pub nu_tz: f64,
    pub g_rt_pa: f64,
    pub g_rz_pa: f64,
    pub g_tz_pa: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AnisotropicConductivity {
    pub k_r_w_mk: f64,
    pub k_theta_w_mk: f64,
    pub k_z_w_mk: f64,
}

#[derive(Clone, Debug)]
pub struct VoxelFemConfig {
    /// Young's modulus [Pa].
    pub youngs_modulus_pa: f64,
    /// Poisson's ratio [-].
    pub poisson_ratio: f64,
    /// Thermal conductivity [W/(m·K)].
    pub thermal_conductivity_w_mk: f64,
    /// Specific heat [J/(kg·K)].
    pub specific_heat_j_kgk: f64,
    /// Mass density [kg/m^3].
    pub density_kg_m3: f64,
    /// Coefficient of thermal expansion [1/K].
    pub thermal_expansion_per_k: f64,
    /// Reference stress-free temperature [K].
    pub reference_temp_k: f64,
    /// Initial solid temperature [K] for transient solves.
    pub initial_temp_k: f64,
    /// Solve thermal field (`true`) or hold uniform temperature (`false`).
    pub solve_thermal: bool,
    /// Couple thermal strain (`alpha * (T - T_ref)`) into elasticity.
    pub couple_thermal_strain: bool,
    /// Solve transient heat conduction when `transient_duration_s > 0.0`.
    pub transient_duration_s: f64,
    /// Number of Backward-Euler steps when transient heat conduction is enabled.
    pub transient_steps: usize,
    /// Coarse base hex cell size [mm]. `None` auto-sizes from bounding box.
    pub base_cell_size_mm: Option<f32>,
    /// Octree refinement levels around `phi = 0` (`0`, `1`, or `2`).
    pub octree_levels: usize,
    /// Sub-voxel Gauss integration divisions per axis on cut cells (`2..=5`).
    pub sub_voxel_div: usize,
    /// Scalar / default hot gas wall convection coefficient [W/(m^2·K)].
    pub hot_wall_htc_w_m2k: f64,
    /// Scalar / default hot gas adiabatic wall temperature [K].
    pub hot_wall_temp_k: f64,
    /// Coolant channel convection coefficient [W/(m^2·K)].
    pub coolant_htc_w_m2k: f64,
    /// Coolant bulk temperature [K].
    pub coolant_temp_k: f64,
    /// Coolant channel internal pressure [Pa].
    pub coolant_pressure_pa: f64,
    /// Outer ambient convection coefficient [W/(m^2·K)].
    pub ambient_htc_w_m2k: f64,
    /// Outer ambient temperature [K].
    pub ambient_temp_k: f64,
    /// Chamber / hot-gas pressure [Pa].
    pub chamber_pressure_pa: f64,
    /// Insulate axial end faces (`|n_z| > 0.85`).
    pub insulate_axial_ends: bool,
    /// Apply pressure traction only when `|n_z| <= 0.85` unless `true`.
    pub apply_pressure_to_axial_caps: bool,
    /// Axial table `[(z_mm, r_max_hot_mm)]` separating hot bore from coolant passages.
    pub hot_wall_r_max_zr_mm: Vec<(f32, f32)>,
    /// Axial table `[(z_mm, r_min_outer_mm)]` separating coolant passages from outer ambient wall.
    pub outer_wall_r_min_zr_mm: Vec<(f32, f32)>,
    /// Axial table `[(z_mm, htc_w_m2k)]` for spatially varying hot-gas convection (Bartz).
    pub hot_htc_z_w_m2k: Vec<(f32, f32)>,
    /// Axial table `[(z_mm, T_aw_k)]` for hot-gas adiabatic wall temperature.
    pub hot_temp_z_k: Vec<(f32, f32)>,
    /// Axial table `[(z_mm, pressure_pa)]` for varying wall static pressure.
    pub pressure_z_pa: Vec<(f32, f32)>,
    /// Displacement boundary constraint mode.
    pub fix_mode: FixConstraintMode,
    /// Optional cylindrical orthotropic elasticity `(E_r, E_theta, E_z, nu_rt, nu_rz, nu_tz, G_rt, G_rz, G_tz)`.
    pub orthotropic: Option<OrthotropicElasticity>,
    /// Optional cylindrical anisotropic thermal conductivity `(k_r, k_theta, k_z)` [W/(m·K)].
    pub anisotropic_conductivity: Option<AnisotropicConductivity>,
    /// Optional axial table `[(z_mm, htc_w_m2k)]` for spatially varying coolant convection.
    pub coolant_htc_z_w_m2k: Vec<(f32, f32)>,
    /// Optional axial table `[(z_mm, T_cool_k)]` for spatially varying coolant bulk temperature.
    pub coolant_temp_z_k: Vec<(f32, f32)>,
    /// Relative PCG tolerance.
    pub pcg_tol: f64,
    /// Maximum PCG iterations.
    pub max_pcg_iters: usize,
}

#[derive(Clone, Debug)]
pub struct VoxelFemSolutionData {
    pub cell_count: usize,
    pub full_cell_count: usize,
    pub cut_cell_count: usize,
    pub node_count: usize,
    pub free_dof_count: usize,
    pub hanging_node_count: usize,
    pub surface_tri_count: usize,
    pub base_cell_size_mm: f32,
    pub fine_cell_size_mm: f32,
    pub solid_volume_m3: f64,
    pub min_temp_k: f64,
    pub max_temp_k: f64,
    pub temp_history_k: Vec<(f64, f64)>,
    pub s_vm_max_pa: f64,
    pub s_vm_p99_pa: f64,
    pub max_displacement_m: f64,
    pub max_radial_deflection_m: f64,
    pub thermal_pcg_iters: usize,
    pub structural_pcg_iters: usize,
    pub thermal_converged: bool,
    pub structural_converged: bool,
    pub mesh_elapsed_ms: f64,
    pub thermal_elapsed_ms: f64,
    pub structural_elapsed_ms: f64,
    pub total_elapsed_ms: f64,
    pub node_coords_m: Vec<[f32; 3]>,
    pub hex_cells: Vec<[usize; 8]>,
    pub cell_vol_fractions: Vec<f32>,
    pub nodal_temp_k: Vec<f64>,
    pub nodal_disp_m: Vec<[f64; 3]>,
    pub nodal_s_vm_pa: Vec<f64>,
}

impl VoxelFemSolutionData {
    /// Export the octree hexahedral finite-cell grid and solved fields to legacy ASCII `.vtk`.
    pub fn to_vtk_string(&self) -> String {
        let mut s = String::with_capacity(self.node_count * 48 + self.hex_cells.len() * 64);
        s.push_str("# vtk DataFile Version 3.0\n");
        s.push_str("Polecat Works Native Rust Cut-Voxel FEM\n");
        s.push_str("ASCII\n");
        s.push_str("DATASET UNSTRUCTURED_GRID\n");
        let _ = writeln!(s, "POINTS {} double", self.node_coords_m.len());
        for p in &self.node_coords_m {
            let _ = writeln!(s, "{:.8e} {:.8e} {:.8e}", p[0], p[1], p[2]);
        }
        let n_cells = self.hex_cells.len();
        let _ = writeln!(s, "CELLS {} {}", n_cells, n_cells * 9);
        for c in &self.hex_cells {
            let _ = writeln!(
                s,
                "8 {} {} {} {} {} {} {} {}",
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
            );
        }
        let _ = writeln!(s, "CELL_TYPES {n_cells}");
        for _ in 0..n_cells {
            s.push_str("12\n");
        }
        let _ = writeln!(s, "POINT_DATA {}", self.node_coords_m.len());
        s.push_str("SCALARS temp_k double 1\nLOOKUP_TABLE default\n");
        for &t in &self.nodal_temp_k {
            let _ = writeln!(s, "{t:.6}");
        }
        s.push_str("SCALARS von_mises_mpa double 1\nLOOKUP_TABLE default\n");
        for &svm in &self.nodal_s_vm_pa {
            let _ = writeln!(s, "{:.6e}", svm * 1.0e-6);
        }
        s.push_str("SCALARS von_mises_pa double 1\nLOOKUP_TABLE default\n");
        for &svm in &self.nodal_s_vm_pa {
            let _ = writeln!(s, "{svm:.6e}");
        }
        s.push_str("VECTORS disp_m double\n");
        for u in &self.nodal_disp_m {
            let _ = writeln!(s, "{:.8e} {:.8e} {:.8e}", u[0], u[1], u[2]);
        }
        let _ = writeln!(s, "CELL_DATA {n_cells}");
        s.push_str("SCALARS vol_fraction float 1\nLOOKUP_TABLE default\n");
        for &vf in &self.cell_vol_fractions {
            let _ = writeln!(s, "{vf:.5}");
        }
        s
    }
}

#[derive(Clone, Copy)]
struct HangingConstraint {
    level: usize,
    node: usize,
    parents: [(usize, f64); 4],
    count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SurfaceZone {
    HotGas,
    Coolant,
    Ambient,
    AdiabaticEnd,
}

#[derive(Clone)]
struct TriExtract {
    centroid_m: Vec3,
    ref_centroid: [f64; 3],
    ref_pts: [[f64; 3]; 3],
    area_m2: f64,
    outward_normal: Vec3,
}

#[derive(Clone)]
struct BoundaryTri {
    cell_idx: usize,
    centroid_m: Vec3,
    ref_centroid: [f64; 3],
    ref_pts: [[f64; 3]; 3],
    area_m2: f64,
    outward_normal: Vec3,
    zone: SurfaceZone,
    htc_w_m2k: f64,
    t_inf_k: f64,
    pressure_pa: f64,
}

#[derive(Clone)]
struct CellData {
    level: usize,
    nodes: [usize; 8],
    center_m: Vec3,
    size_m: f64,
    vol_fraction: f64,
    solid_vol_m3: f64,
    #[allow(dead_code)]
    is_full: bool,
    k_th_cut_idx: usize,
    k_el_cut_idx: usize,
}

/// Evaluate trilinear Q1 shape functions `N[0..8]` and reference derivatives `dN/dxi, dN/deta, dN/dzeta`.
#[inline]
fn hex_shape(xi: f64, eta: f64, zeta: f64) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0_f64; 8];
    let mut dn = [[0.0_f64; 3]; 8];
    for i in 0..8 {
        let sx = HEX_REF_SIGNS[i][0];
        let sy = HEX_REF_SIGNS[i][1];
        let sz = HEX_REF_SIGNS[i][2];
        let ax = 1.0 + sx * xi;
        let ay = 1.0 + sy * eta;
        let az = 1.0 + sz * zeta;
        n[i] = 0.125 * ax * ay * az;
        dn[i][0] = 0.125 * sx * ay * az;
        dn[i][1] = 0.125 * ax * sy * az;
        dn[i][2] = 0.125 * ax * ay * sz;
    }
    (n, dn)
}

#[inline]
fn sample_piecewise_table(pts: &[(f32, f32)], x: f32) -> Option<f64> {
    if pts.is_empty() {
        return None;
    }
    if pts.len() == 1 || x <= pts[0].0 {
        return Some(f64::from(pts[0].1));
    }
    let last = pts.len() - 1;
    if x >= pts[last].0 {
        return Some(f64::from(pts[last].1));
    }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if (x >= x0 && x <= x1) || (x >= x1 && x <= x0) {
            let dx = x1 - x0;
            let t = if dx.abs() > 1.0e-9 {
                ((x - x0) / dx).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Some(f64::from(y0 + t * (y1 - y0)));
        }
    }
    Some(f64::from(pts[last].1))
}

#[inline]
fn smooth_heaviside_weight(phi: f64, eps: f64, alpha_min: f64) -> (f64, f64) {
    // Returns (stiffness/conductivity weight in [alpha_min, 1], solid fraction in [0, 1])
    let solid = if phi <= -eps {
        1.0
    } else if phi >= eps {
        0.0
    } else {
        let s = 0.5 - 0.5 * (phi / eps);
        // Smooth C1 cubic Hermite step 3s^2 - 2s^3
        s * s * (3.0 - 2.0 * s)
    };
    let weight = alpha_min + (1.0 - alpha_min) * solid;
    (weight, solid)
}

#[inline]
fn compute_cell_matrices_full(
    h_cell: f64,
    k_cond: f64,
    youngs: f64,
    nu: f64,
) -> ([f64; 64], Vec<f64>) {
    let mut k_th = [0.0_f64; 64];
    let mut k_el = vec![0.0_f64; 576];
    let inv_j = 2.0 / h_cell;
    let det_j = (0.5 * h_cell).powi(3);

    let mu = youngs / (2.0 * (1.0 + nu));
    let lambda = (youngs * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let two_mu = 2.0 * mu;

    // 1. 2x2x2 Gauss for Thermal & Deviatoric Elastic (B-bar)
    for &xi in &GAUSS_1D_2PT {
        for &eta in &GAUSS_1D_2PT {
            for &zeta in &GAUSS_1D_2PT {
                let (_, dn_ref) = hex_shape(xi, eta, zeta);
                let mut dn = [[0.0_f64; 3]; 8];
                for i in 0..8 {
                    dn[i][0] = dn_ref[i][0] * inv_j;
                    dn[i][1] = dn_ref[i][1] * inv_j;
                    dn[i][2] = dn_ref[i][2] * inv_j;
                }
                let wt = det_j;
                for a in 0..8 {
                    for b in a..8 {
                        let gdot = dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1] + dn[a][2] * dn[b][2];
                        let val_th = k_cond * wt * gdot;
                        k_th[a * 8 + b] += val_th;
                        if a != b {
                            k_th[b * 8 + a] += val_th;
                        }
                        add_bbar_dev(&mut k_el, a, b, dn[a], dn[b], two_mu, mu, wt);
                    }
                }
            }
        }
    }

    // 2. 1-point centroid Volumetric term (B-bar selective reduced integration: zero locking)
    let (_, dn0_ref) = hex_shape(0.0, 0.0, 0.0);
    let mut dn0 = [[0.0_f64; 3]; 8];
    for i in 0..8 {
        dn0[i][0] = dn0_ref[i][0] * inv_j;
        dn0[i][1] = dn0_ref[i][1] * inv_j;
        dn0[i][2] = dn0_ref[i][2] * inv_j;
    }
    let vol_wt = 8.0 * det_j;
    let kappa_mod = lambda; // C = (lambda)*m*m^T + 2*mu*I_dev + mu*I_shear? Wait: m*m^T lambda + 2*mu*eps!
    // Careful! C * eps = lambda * tr(eps) * I + 2 * mu * eps!
    // Integrating 2*mu*(eps:eps) on 2x2x2 + lambda*(tr(eps))^2 on centroid is standard B-bar ONLY IF
    // tr(eps) uses 1-point! Let's check: sigma = lambda * tr(eps) * I + 2*mu*(eps_dev + 1/3*tr(eps)*I)
    // = K_bulk * tr(eps) * I + 2 * mu * eps_dev!
    //Wait: K_bulk = lambda + 2*mu/3!
    // So splitting C = K_bulk * (m * m^T) (1-pt) + 2*mu * I_dev (2x2x2) is EXACT B-bar!
    let _ = kappa_mod;
    let k_bulk = lambda + (2.0 / 3.0) * mu;
    for a in 0..8 {
        for b in a..8 {
            add_bbar_vol(&mut k_el, a, b, dn0[a], dn0[b], k_bulk, vol_wt);
        }
    }

    (k_th, k_el)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn add_bbar_dev(
    k_el: &mut [f64],
    a: usize,
    b: usize,
    da: [f64; 3],
    db: [f64; 3],
    two_mu: f64,
    mu: f64,
    wt: f64,
) {
    // 2*mu * (eps_dev(a) : eps_dev(b)) + mu * gamma(a).gamma(b)
    // Note: e_dev = diag - 1/3 * tr * [1,1,1]
    // B^T D_dev B block (3x3) between node a and node b:
    // For normal components:
    // u_x affects eps_xx, gamma_xy, gamma_xz ->
    // diag term i in {0,1,2} on eps_ii is d_i, so dev[j] = delta_ij * d_i - (1/3)*d_i
    // sum_{j=0..3} (2*mu) * (delta_ij - 1/3) * d_a[i] * (delta_kj - 1/3) * d_b[k]
    // Notice sum_j (delta_ij - 1/3)(delta_kj - 1/3) = delta_ik - 1/3!
    let w2m = wt * two_mu;
    let wm = wt * mu;
    let dot = da[0] * db[0] + da[1] * db[1] + da[2] * db[2];

    for i in 0..3 {
        for j in 0..3 {
            // Deviatoric normal contribution: 2*mu * (delta_ij - 1/3) * da[i] * db[j]
            let dev_factor = if i == j { 2.0 / 3.0 } else { -1.0 / 3.0 };
            let mut val = w2m * dev_factor * da[i] * db[j];
            // Engineering shear contribution: mu * (sum_{k!=i} da[k]*db[k] if i==j else da[j]*db[i])
            if i == j {
                val += wm * (dot - da[i] * db[i]);
            } else {
                val += wm * da[j] * db[i];
            }
            let r = 3 * a + i;
            let c = 3 * b + j;
            k_el[r * 24 + c] += val;
            if a != b {
                k_el[c * 24 + r] += val;
            }
        }
    }
}

#[inline]
fn add_bbar_vol(k_el: &mut [f64], a: usize, b: usize, da: [f64; 3], db: [f64; 3], k_bulk: f64, wt: f64) {
    let wk = wt * k_bulk;
    for (i, &dai) in da.iter().enumerate() {
        for (j, &dbj) in db.iter().enumerate() {
            let val = wk * dai * dbj;
            let r = 3 * a + i;
            let c = 3 * b + j;
            k_el[r * 24 + c] += val;
            if a != b {
                k_el[c * 24 + r] += val;
            }
        }
    }
}

#[inline]
fn invert_6x6(a_in: &[[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    let mut a = *a_in;
    let mut inv = [[0.0_f64; 6]; 6];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..6 {
        let mut piv_row = col;
        let mut max_abs = a[col][col].abs();
        for (r, row_vals) in a.iter().enumerate().skip(col + 1) {
            if row_vals[col].abs() > max_abs {
                max_abs = row_vals[col].abs();
                piv_row = r;
            }
        }
        if max_abs < 1.0e-24 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            inv.swap(col, piv_row);
        }
        let inv_piv = 1.0 / a[col][col];
        for k in 0..6 {
            a[col][k] *= inv_piv;
            inv[col][k] *= inv_piv;
        }
        for r in 0..6 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f.abs() > 0.0 {
                for k in 0..6 {
                    a[r][k] -= f * a[col][k];
                    inv[r][k] -= f * inv[col][k];
                }
            }
        }
    }
    Some(inv)
}

/// Rotate cylindrical orthotropic Voigt stiffness `(r, theta, z, rt, tz, rz)` to global `(x, y, z, xy, yz, xz)`.
fn cylindrical_orthotropic_d_matrix(ortho: &OrthotropicElasticity, pos_m: Vec3) -> [[f64; 6]; 6] {
    let mut s = [[0.0_f64; 6]; 6];
    let er = ortho.e_r_pa.max(1.0e6);
    let et = ortho.e_theta_pa.max(1.0e6);
    let ez = ortho.e_z_pa.max(1.0e6);
    s[0][0] = 1.0 / er;
    s[1][1] = 1.0 / et;
    s[2][2] = 1.0 / ez;
    s[0][1] = -ortho.nu_rt / er;
    s[1][0] = s[0][1];
    s[0][2] = -ortho.nu_rz / er;
    s[2][0] = s[0][2];
    s[1][2] = -ortho.nu_tz / et;
    s[2][1] = s[1][2];
    s[3][3] = 1.0 / ortho.g_rt_pa.max(1.0e6);
    s[4][4] = 1.0 / ortho.g_tz_pa.max(1.0e6);
    s[5][5] = 1.0 / ortho.g_rz_pa.max(1.0e6);

    let c_cyl = invert_6x6(&s).unwrap_or_else(|| {
        let mut fallback = [[0.0_f64; 6]; 6];
        fallback[0][0] = er;
        fallback[1][1] = et;
        fallback[2][2] = ez;
        fallback[3][3] = ortho.g_rt_pa;
        fallback[4][4] = ortho.g_tz_pa;
        fallback[5][5] = ortho.g_rz_pa;
        fallback
    });

    let theta = f64::from(pos_m.y).atan2(f64::from(pos_m.x));
    let c = theta.cos();
    let si = theta.sin();
    let cc = c * c;
    let ss = si * si;
    let cs = c * si;

    // eps_cyl = T * eps_glob with engineering shear [xy, yz, xz] -> [rt, tz, rz]
    let t = [
        [cc, ss, 0.0, cs, 0.0, 0.0],
        [ss, cc, 0.0, -cs, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [-2.0 * cs, 2.0 * cs, 0.0, cc - ss, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c, -si],
        [0.0, 0.0, 0.0, 0.0, si, c],
    ];

    let mut ct = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0_f64;
            for k in 0..6 {
                sum += c_cyl[i][k] * t[k][j];
            }
            ct[i][j] = sum;
        }
    }
    let mut c_glob = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0_f64;
            for k in 0..6 {
                sum += t[k][i] * ct[k][j];
            }
            c_glob[i][j] = sum;
        }
    }
    c_glob
}

#[inline]
fn add_orthotropic_btdb(
    k_el: &mut [f64],
    a: usize,
    b: usize,
    da: [f64; 3],
    db: [f64; 3],
    d_mat: &[[f64; 6]; 6],
    wt: f64,
) {
    // B_a columns for node a (rows in Voigt order [xx, yy, zz, xy, yz, xz])
    let ba = [
        [da[0], 0.0, 0.0],
        [0.0, da[1], 0.0],
        [0.0, 0.0, da[2]],
        [da[1], da[0], 0.0],
        [0.0, da[2], da[1]],
        [da[2], 0.0, da[0]],
    ];
    let bb = [
        [db[0], 0.0, 0.0],
        [0.0, db[1], 0.0],
        [0.0, 0.0, db[2]],
        [db[1], db[0], 0.0],
        [0.0, db[2], db[1]],
        [db[2], 0.0, db[0]],
    ];
    let mut d_bb = [[0.0_f64; 3]; 6];
    for row in 0..6 {
        for col in 0..3 {
            let mut s = 0.0_f64;
            for k in 0..6 {
                s += d_mat[row][k] * bb[k][col];
            }
            d_bb[row][col] = s;
        }
    }
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0_f64;
            for row in 0..6 {
                s += ba[row][i] * d_bb[row][j];
            }
            let val = wt * s;
            let r = 3 * a + i;
            let c = 3 * b + j;
            k_el[r * 24 + c] += val;
            if a != b {
                k_el[c * 24 + r] += val;
            }
        }
    }
}

#[inline]
fn cylindrical_conductivity_tensor(
    aniso: &AnisotropicConductivity,
    pos_m: Vec3,
) -> [[f64; 3]; 3] {
    let r_xy = f64::from(pos_m.x).hypot(f64::from(pos_m.y));
    let (c, s) = if r_xy > 1.0e-9 {
        (f64::from(pos_m.x) / r_xy, f64::from(pos_m.y) / r_xy)
    } else {
        (1.0, 0.0)
    };
    let kr = aniso.k_r_w_mk;
    let kt = aniso.k_theta_w_mk;
    let kz = aniso.k_z_w_mk;
    [
        [kr * c * c + kt * s * s, (kr - kt) * c * s, 0.0],
        [(kr - kt) * c * s, kr * s * s + kt * c * c, 0.0],
        [0.0, 0.0, kz],
    ]
}

#[inline]
fn add_anisotropic_th(
    k_th: &mut [f64; 64],
    a: usize,
    b: usize,
    da: [f64; 3],
    db: [f64; 3],
    k_mat: &[[f64; 3]; 3],
    wt: f64,
) {
    let kb0 = k_mat[0][0] * db[0] + k_mat[0][1] * db[1] + k_mat[0][2] * db[2];
    let kb1 = k_mat[1][0] * db[0] + k_mat[1][1] * db[1] + k_mat[1][2] * db[2];
    let kb2 = k_mat[2][0] * db[0] + k_mat[2][1] * db[1] + k_mat[2][2] * db[2];
    let val = wt * (da[0] * kb0 + da[1] * kb1 + da[2] * kb2);
    k_th[a * 8 + b] += val;
    if a != b {
        k_th[b * 8 + a] += val;
    }
}

fn compute_cell_th_anisotropic(h_cell: f64, k_mat: &[[f64; 3]; 3]) -> [f64; 64] {
    let mut k_th = [0.0_f64; 64];
    let inv_j = 2.0 / h_cell;
    let det_j = (0.5 * h_cell).powi(3);
    for &xi in &GAUSS_1D_2PT {
        for &eta in &GAUSS_1D_2PT {
            for &zeta in &GAUSS_1D_2PT {
                let (_, dn_ref) = hex_shape(xi, eta, zeta);
                let mut dn = [[0.0_f64; 3]; 8];
                for i in 0..8 {
                    dn[i][0] = dn_ref[i][0] * inv_j;
                    dn[i][1] = dn_ref[i][1] * inv_j;
                    dn[i][2] = dn_ref[i][2] * inv_j;
                }
                for a in 0..8 {
                    for b in a..8 {
                        add_anisotropic_th(&mut k_th, a, b, dn[a], dn[b], k_mat, det_j);
                    }
                }
            }
        }
    }
    k_th
}

fn compute_cell_el_orthotropic(h_cell: f64, d_mat: &[[f64; 6]; 6]) -> Vec<f64> {
    let mut k_el = vec![0.0_f64; 576];
    let inv_j = 2.0 / h_cell;
    let det_j = (0.5 * h_cell).powi(3);
    for &xi in &GAUSS_1D_2PT {
        for &eta in &GAUSS_1D_2PT {
            for &zeta in &GAUSS_1D_2PT {
                let (_, dn_ref) = hex_shape(xi, eta, zeta);
                let mut dn = [[0.0_f64; 3]; 8];
                for i in 0..8 {
                    dn[i][0] = dn_ref[i][0] * inv_j;
                    dn[i][1] = dn_ref[i][1] * inv_j;
                    dn[i][2] = dn_ref[i][2] * inv_j;
                }
                for a in 0..8 {
                    for b in a..8 {
                        add_orthotropic_btdb(&mut k_el, a, b, dn[a], dn[b], d_mat, det_j);
                    }
                }
            }
        }
    }
    k_el
}

/// Integrate cut cell using `sub_div^3` sub-voxel Gauss points weighted by smooth Heaviside SDF occupancy.
#[allow(clippy::too_many_arguments)]
fn integrate_cut_cell_matrices(
    field: &SparseFieldData,
    origin_m: Vec3,
    h_cell: f64,
    sub_div: usize,
    k_cond: f64,
    aniso_k: Option<&[[f64; 3]; 3]>,
    youngs: f64,
    nu: f64,
    ortho_d: Option<&[[f64; 6]; 6]>,
    alpha_min: f64,
    eps: f64,
) -> (f64, [f64; 64], Vec<f64>) {
    let mut k_th = [0.0_f64; 64];
    let mut k_el = vec![0.0_f64; 576];

    let mu = youngs / (2.0 * (1.0 + nu));
    let lambda = (youngs * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let two_mu = 2.0 * mu;
    let k_bulk = lambda + (2.0 / 3.0) * mu;

    let inv_j = 2.0 / h_cell;
    let n_sub = sub_div.clamp(2, 5);
    let sub_h = h_cell / (n_sub as f64);
    let sub_vol = sub_h * sub_h * sub_h;
    let d_ref = 2.0 / (n_sub as f64);

    let mut solid_sum = 0.0_f64;
    let total_pts = (n_sub * n_sub * n_sub) as f64;

    // 1-point centroid volumetric basis scaled by total weighted volume (B-bar)
    let (_, dn0_ref) = hex_shape(0.0, 0.0, 0.0);
    let mut dn0 = [[0.0_f64; 3]; 8];
    for i in 0..8 {
        dn0[i][0] = dn0_ref[i][0] * inv_j;
        dn0[i][1] = dn0_ref[i][1] * inv_j;
        dn0[i][2] = dn0_ref[i][2] * inv_j;
    }
    let mut weighted_vol = 0.0_f64;

    for sx in 0..n_sub {
        let xi = -1.0 + ((sx as f64) + 0.5) * d_ref;
        let px = origin_m.x + (((sx as f64) + 0.5) * sub_h) as f32;
        for sy in 0..n_sub {
            let eta = -1.0 + ((sy as f64) + 0.5) * d_ref;
            let py = origin_m.y + (((sy as f64) + 0.5) * sub_h) as f32;
            for sz in 0..n_sub {
                let zeta = -1.0 + ((sz as f64) + 0.5) * d_ref;
                let pz = origin_m.z + (((sz as f64) + 0.5) * sub_h) as f32;

                let phi = f64::from(field.sample(Vec3::new(px, py, pz)));
                let (w_occ, solid_occ) = smooth_heaviside_weight(phi, eps, alpha_min);
                solid_sum += solid_occ;

                let wt = sub_vol * w_occ;
                weighted_vol += wt;

                let (_, dn_ref) = hex_shape(xi, eta, zeta);
                let mut dn = [[0.0_f64; 3]; 8];
                for i in 0..8 {
                    dn[i][0] = dn_ref[i][0] * inv_j;
                    dn[i][1] = dn_ref[i][1] * inv_j;
                    dn[i][2] = dn_ref[i][2] * inv_j;
                }

                for a in 0..8 {
                    for b in a..8 {
                        if let Some(k_mat) = aniso_k {
                            add_anisotropic_th(&mut k_th, a, b, dn[a], dn[b], k_mat, wt);
                        } else {
                            let gdot = dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1] + dn[a][2] * dn[b][2];
                            let val_th = k_cond * wt * gdot;
                            k_th[a * 8 + b] += val_th;
                            if a != b {
                                k_th[b * 8 + a] += val_th;
                            }
                        }
                        if let Some(d_mat) = ortho_d {
                            add_orthotropic_btdb(&mut k_el, a, b, dn[a], dn[b], d_mat, wt);
                        } else {
                            add_bbar_dev(&mut k_el, a, b, dn[a], dn[b], two_mu, mu, wt);
                        }
                    }
                }
            }
        }
    }

    if ortho_d.is_none() {
        for a in 0..8 {
            for b in a..8 {
                add_bbar_vol(&mut k_el, a, b, dn0[a], dn0[b], k_bulk, weighted_vol);
            }
        }
    }

    let vol_fraction = solid_sum / total_pts;
    (vol_fraction, k_th, k_el)
}

/// Extract exact zero-level triangles inside one cut hex cell using 6-Kuhn Marching Tetrahedra.
fn extract_cell_boundary_tris(
    field: &SparseFieldData,
    corner_phi: &[f64; 8],
    cell_origin: Vec3,
    h_cell: f64,
) -> Vec<TriExtract> {
    let mut out = Vec::new();

    for tet in &KUHN_TETS {
        let mut inside = [false; 4];
        let mut n_in = 0_usize;
        for (k, &ci) in tet.iter().enumerate() {
            if corner_phi[ci] <= 0.0 {
                inside[k] = true;
                n_in += 1;
            }
        }
        if n_in == 0 || n_in == 4 {
            continue;
        }

        let interp_edge = |ia: usize, ib: usize| -> (Vec3, [f64; 3]) {
            let ca = tet[ia];
            let cb = tet[ib];
            let pa = corner_phi[ca];
            let pb = corner_phi[cb];
            let denom = pa - pb;
            let t = if denom.abs() > 1.0e-12 {
                (pa / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let ra = HEX_REF_SIGNS[ca];
            let rb = HEX_REF_SIGNS[cb];
            let r_pt = [
                ra[0] + t * (rb[0] - ra[0]),
                ra[1] + t * (rb[1] - ra[1]),
                ra[2] + t * (rb[2] - ra[2]),
            ];
            let w_pt = cell_origin
                + Vec3::new(
                    ((0.5 * (r_pt[0] + 1.0)) * h_cell) as f32,
                    ((0.5 * (r_pt[1] + 1.0)) * h_cell) as f32,
                    ((0.5 * (r_pt[2] + 1.0)) * h_cell) as f32,
                );
            (w_pt, r_pt)
        };

        let mut in_idx = Vec::with_capacity(3);
        let mut out_idx = Vec::with_capacity(3);
        for (k, &is_in) in inside.iter().enumerate() {
            if is_in {
                in_idx.push(k);
            } else {
                out_idx.push(k);
            }
        }

        let mut push_tri = |w0: Vec3, r0: [f64; 3], w1: Vec3, r1: [f64; 3], w2: Vec3, r2: [f64; 3]| {
            let cross = (w1 - w0).cross(w2 - w0);
            let dbl_area = f64::from(cross.length());
            if dbl_area <= 1.0e-15 {
                return;
            }
            let area = 0.5 * dbl_area;
            let centroid = (w0 + w1 + w2) / 3.0;
            let r_cent = [
                (r0[0] + r1[0] + r2[0]) / 3.0,
                (r0[1] + r1[1] + r2[1]) / 3.0,
                (r0[2] + r1[2] + r2[2]) / 3.0,
            ];
            let mut n = cross / (dbl_area as f32);
            let grad = field.gradient(centroid);
            if grad.length_squared() > 1.0e-8 && n.dot(grad) < 0.0 {
                n = -n;
            }
            // 3 edge-midpoint quadrature reference coordinates for quadratic precision
            let r_mids = [
                [
                    0.5 * (r0[0] + r1[0]),
                    0.5 * (r0[1] + r1[1]),
                    0.5 * (r0[2] + r1[2]),
                ],
                [
                    0.5 * (r1[0] + r2[0]),
                    0.5 * (r1[1] + r2[1]),
                    0.5 * (r1[2] + r2[2]),
                ],
                [
                    0.5 * (r2[0] + r0[0]),
                    0.5 * (r2[1] + r0[1]),
                    0.5 * (r2[2] + r0[2]),
                ],
            ];
            out.push(TriExtract {
                centroid_m: centroid,
                ref_centroid: r_cent,
                ref_pts: r_mids,
                area_m2: area,
                outward_normal: n,
            });
        };

        if n_in == 1 {
            let i0 = in_idx[0];
            let (w0, r0) = interp_edge(i0, out_idx[0]);
            let (w1, r1) = interp_edge(i0, out_idx[1]);
            let (w2, r2) = interp_edge(i0, out_idx[2]);
            push_tri(w0, r0, w1, r1, w2, r2);
        } else if n_in == 3 {
            let o0 = out_idx[0];
            let (w0, r0) = interp_edge(in_idx[0], o0);
            let (w1, r1) = interp_edge(in_idx[1], o0);
            let (w2, r2) = interp_edge(in_idx[2], o0);
            push_tri(w0, r0, w1, r1, w2, r2);
        } else {
            // n_in == 2 -> quad split into 2 triangles along ordered cyclic quad
            let a0 = in_idx[0];
            let a1 = in_idx[1];
            let b0 = out_idx[0];
            let b1 = out_idx[1];
            let (p0, r0) = interp_edge(a0, b0);
            let (p1, r1) = interp_edge(a0, b1);
            let (p2, r2) = interp_edge(a1, b1);
            let (p3, r3) = interp_edge(a1, b0);
            push_tri(p0, r0, p1, r1, p2, r2);
            push_tri(p0, r0, p2, r2, p3, r3);
        }
    }

    out
}

fn classify_boundary_surface(
    cfg: &VoxelFemConfig,
    tri_centroid: Vec3,
    normal: Vec3,
) -> (SurfaceZone, f64, f64, f64) {
    if cfg.insulate_axial_ends && normal.z.abs() > 0.85 {
        return (SurfaceZone::AdiabaticEnd, 0.0, cfg.ambient_temp_k, 0.0);
    }

    let z_mm = tri_centroid.z * 1.0e3;
    let r_mm = f64::from(tri_centroid.x.hypot(tri_centroid.y)) * 1.0e3;
    let r_xy = tri_centroid.x.hypot(tri_centroid.y);
    let n_r = if r_xy > 1.0e-9 {
        (tri_centroid.x * normal.x + tri_centroid.y * normal.y) / r_xy
    } else {
        0.0
    };

    let hot_h = sample_piecewise_table(&cfg.hot_htc_z_w_m2k, z_mm).unwrap_or(cfg.hot_wall_htc_w_m2k);
    let hot_t = sample_piecewise_table(&cfg.hot_temp_z_k, z_mm).unwrap_or(cfg.hot_wall_temp_k);
    let p_cham = sample_piecewise_table(&cfg.pressure_z_pa, z_mm).unwrap_or(cfg.chamber_pressure_pa);

    let r_hot_max = sample_piecewise_table(&cfg.hot_wall_r_max_zr_mm, z_mm);
    let r_out_min = sample_piecewise_table(&cfg.outer_wall_r_min_zr_mm, z_mm);

    if let Some(rh) = r_hot_max {
        if r_mm <= rh + 0.35 && n_r < 0.35 {
            return (SurfaceZone::HotGas, hot_h, hot_t, p_cham);
        }
    } else if n_r < -0.25 {
        return (SurfaceZone::HotGas, hot_h, hot_t, p_cham);
    }

    if let (Some(rh), Some(ro)) = (r_hot_max, r_out_min)
        && r_mm > rh + 0.35
        && r_mm < ro - 0.35
    {
        let cool_h = sample_piecewise_table(&cfg.coolant_htc_z_w_m2k, z_mm)
            .unwrap_or(cfg.coolant_htc_w_m2k);
        let cool_t =
            sample_piecewise_table(&cfg.coolant_temp_z_k, z_mm).unwrap_or(cfg.coolant_temp_k);
        return (
            SurfaceZone::Coolant,
            cool_h,
            cool_t,
            cfg.coolant_pressure_pa,
        );
    }

    (
        SurfaceZone::Ambient,
        cfg.ambient_htc_w_m2k,
        cfg.ambient_temp_k,
        0.0,
    )
}

#[inline]
fn dot_par(a: &[f64], b: &[f64]) -> f64 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(&x, &y)| x * y)
        .sum()
}

#[inline]
fn invert_3x3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if det.abs() <= 1.0e-30 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    Some([
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    ])
}

/// Solve 4x4 symmetric positive semi-definite linear system via partial pivoting.
fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v <= 1.0e-18 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..4 {
            let f = a[r][col] * inv;
            if f.abs() <= 1.0e-18 {
                continue;
            }
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 4];
    for i in (0..4).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..4 {
            rhs -= a[i][j] * x[j];
        }
        x[i] = rhs / a[i][i];
    }
    Some(x)
}

#[inline]
fn prolongate_scalar(constraints: &[HangingConstraint], x: &mut [f64]) {
    for hc in constraints {
        let mut val = 0.0_f64;
        for &(p, w) in hc.parents.iter().take(hc.count) {
            val += w * x[p];
        }
        x[hc.node] = val;
    }
}

#[inline]
fn restrict_scalar(constraints: &[HangingConstraint], y: &mut [f64]) {
    for hc in constraints.iter().rev() {
        let val = y[hc.node];
        if val != 0.0 {
            for &(p, w) in hc.parents.iter().take(hc.count) {
                y[p] += w * val;
            }
            y[hc.node] = 0.0;
        }
    }
}

#[inline]
fn prolongate_vec3(constraints: &[HangingConstraint], x: &mut [f64], fixed_dof: &[bool]) {
    for hc in constraints {
        for d in 0..3 {
            let dof = 3 * hc.node + d;
            if fixed_dof[dof] {
                x[dof] = 0.0;
                continue;
            }
            let mut val = 0.0_f64;
            for &(p, w) in hc.parents.iter().take(hc.count) {
                val += w * x[3 * p + d];
            }
            x[dof] = val;
        }
    }
}

#[inline]
fn restrict_vec3(constraints: &[HangingConstraint], y: &mut [f64], fixed_dof: &[bool]) {
    for hc in constraints.iter().rev() {
        for d in 0..3 {
            let dof = 3 * hc.node + d;
            let val = y[dof];
            if val != 0.0 {
                for &(p, w) in hc.parents.iter().take(hc.count) {
                    let pdof = 3 * p + d;
                    if !fixed_dof[pdof] {
                        y[pdof] += w * val;
                    }
                }
                y[dof] = 0.0;
            }
        }
    }
    for (dof, &is_fix) in fixed_dof.iter().enumerate() {
        if is_fix {
            y[dof] = 0.0;
        }
    }
}

/// Extract tight solid world bounds `[min_m, max_m]` from active/interior SDF bricks.
fn solid_tight_bounds_m(field: &SparseFieldData) -> (Vec3, Vec3) {
    let h = field.voxel_size_m;
    let dim = polecat_gk::sparse_grid::BRICK_DIM;
    let brick_span = (dim as f32) * h;

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    for &coord in &field.interior_bricks {
        let o = Vec3::new(
            (coord[0] as f32) * brick_span,
            (coord[1] as f32) * brick_span,
            (coord[2] as f32) * brick_span,
        );
        bmin = bmin.min(o);
        bmax = bmax.max(o + Vec3::splat(brick_span));
    }

    for (&coord, arr) in &field.bricks {
        let o = Vec3::new(
            (coord[0] as f32) * brick_span,
            (coord[1] as f32) * brick_span,
            (coord[2] as f32) * brick_span,
        );
        for lx in 0..dim {
            for ly in 0..dim {
                for lz in 0..dim {
                    if arr[polecat_gk::sparse_grid::linear_idx(lx, ly, lz)] <= 1.2 * h {
                        let p = Vec3::new(
                            o.x + ((lx as f32) + 0.5) * h,
                            o.y + ((ly as f32) + 0.5) * h,
                            o.z + ((lz as f32) + 0.5) * h,
                        );
                        bmin = bmin.min(p - Vec3::splat(h));
                        bmax = bmax.max(p + Vec3::splat(h));
                    }
                }
            }
        }
    }

    if !bmin.x.is_finite() {
        return (field.bbox_min_m, field.bbox_max_m);
    }
    (bmin, bmax)
}

#[derive(Clone, Copy)]
struct RawCell {
    ix: i32,
    iy: i32,
    iz: i32,
    level: usize,
}

/// Build octree-refined 2:1-balanced cut-voxel hexahedral discretization directly on `SparseFieldData`.
pub fn solve_voxel_fem(field: &SparseFieldData, cfg: &VoxelFemConfig) -> VoxelFemSolutionData {
    let t_total = Instant::now();
    let t_mesh = Instant::now();

    let (bmin, bmax) = solid_tight_bounds_m(field);
    let span = (bmax - bmin).max(Vec3::splat(1.0e-4));
    let auto_h_mm = ((f64::from(span.x.max(span.y)) * 1.0e3) / 16.0)
        .max(f64::from(field.voxel_size_mm) * 1.5)
        .min((f64::from(span.max_element()) * 1.0e3) / 6.0) as f32;

    let max_lvl = cfg.octree_levels.min(2);
    let scale_int = 1_i32 << max_lvl;
    let h_base_mm = cfg.base_cell_size_mm.unwrap_or(auto_h_mm).max(field.voxel_size_mm);
    let h_base = f64::from(h_base_mm) * 1.0e-3;
    let h_fine = h_base / f64::from(scale_int);

    let grid_origin = Vec3::new(
        ((f64::from(bmin.x) / h_base).floor() * h_base) as f32,
        ((f64::from(bmin.y) / h_base).floor() * h_base) as f32,
        ((f64::from(bmin.z) / h_base).floor() * h_base) as f32,
    );
    let nx0 = (((f64::from(bmax.x) - f64::from(grid_origin.x)) / h_base).ceil() as i32).max(1);
    let ny0 = (((f64::from(bmax.y) - f64::from(grid_origin.y)) / h_base).ceil() as i32).max(1);
    let nz0 = (((f64::from(bmax.z) - f64::from(grid_origin.z)) / h_base).ceil() as i32).max(1);

    let cell_origin_m = |ix: i32, iy: i32, iz: i32| -> Vec3 {
        grid_origin
            + Vec3::new(
                ((ix as f64) * h_fine) as f32,
                ((iy as f64) * h_fine) as f32,
                ((iz as f64) * h_fine) as f32,
            )
    };

    // 1. Seed coarse cells overlapping phi <= diag
    let mut leaves: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
    let diag_base = (3.0_f64).sqrt() * h_base;
    for cx in 0..nx0 {
        for cy in 0..ny0 {
            for cz in 0..nz0 {
                let ix = cx * scale_int;
                let iy = cy * scale_int;
                let iz = cz * scale_int;
                let center = cell_origin_m(ix, iy, iz) + Vec3::splat((0.5 * h_base) as f32);
                let d_c = f64::from(field.sample(center));
                if d_c <= 0.85 * diag_base {
                    leaves.insert((ix, iy, iz), 0);
                }
            }
        }
    }

    // 2. Octree refinement of cells straddling phi = 0 up to max_lvl
    let step_at_lvl = |lvl: usize| -> i32 { 1_i32 << (max_lvl - lvl) };
    let size_at_lvl = |lvl: usize| -> f64 { h_base / f64::from(1_i32 << lvl) };

    for cur_lvl in 0..max_lvl {
        let s = step_at_lvl(cur_lvl);
        let hs = size_at_lvl(cur_lvl);
        let diag = (3.0_f64).sqrt() * hs;
        let to_split: Vec<(i32, i32, i32)> = leaves
            .iter()
            .filter_map(|(&coord, &lvl)| {
                if lvl != cur_lvl {
                    return None;
                }
                let o = cell_origin_m(coord.0, coord.1, coord.2);
                let mut phi_min = f64::INFINITY;
                let mut phi_max = f64::NEG_INFINITY;
                for hc in &HEX_CORNERS {
                    let p = o
                        + Vec3::new(
                            ((hc[0] as f64) * hs) as f32,
                            ((hc[1] as f64) * hs) as f32,
                            ((hc[2] as f64) * hs) as f32,
                        );
                    let ph = f64::from(field.sample(p));
                    phi_min = phi_min.min(ph);
                    phi_max = phi_max.max(ph);
                }
                let d_c = f64::from(field.sample(o + Vec3::splat((0.5 * hs) as f32)));
                phi_min = phi_min.min(d_c);
                phi_max = phi_max.max(d_c);

                if (phi_min <= 0.25 * hs && phi_max >= -0.25 * hs) || d_c.abs() <= 0.75 * diag {
                    Some(coord)
                } else {
                    None
                }
            })
            .collect();

        let half_s = s / 2;
        let h_child = 0.5 * hs;
        let diag_child = 0.85 * (3.0_f64).sqrt() * h_child;
        for coord in to_split {
            leaves.remove(&coord);
            for dc in &HEX_CORNERS {
                let cc = (
                    coord.0 + (dc[0] as i32) * half_s,
                    coord.1 + (dc[1] as i32) * half_s,
                    coord.2 + (dc[2] as i32) * half_s,
                );
                let o_c = cell_origin_m(cc.0, cc.1, cc.2);
                let d_c = f64::from(field.sample(o_c + Vec3::splat((0.5 * h_child) as f32)));
                if d_c <= diag_child {
                    leaves.insert(cc, cur_lvl + 1);
                }
            }
        }
    }

    // 3. Enforce 2:1 octree balance (only needed if max_lvl == 2)
    if max_lvl >= 2 {
        loop {
            let mut split_cands = Vec::new();
            let finer_cells: Vec<((i32, i32, i32), usize)> = leaves
                .iter()
                .filter_map(|(&c, &l)| if l == max_lvl { Some((c, l)) } else { None })
                .collect();
            for (&c, &lvl) in &leaves {
                if lvl + 2 <= max_lvl {
                    let s = step_at_lvl(lvl);
                    let x0 = c.0 - 1;
                    let x1 = c.0 + s;
                    let y0 = c.1 - 1;
                    let y1 = c.1 + s;
                    let z0 = c.2 - 1;
                    let z1 = c.2 + s;
                    let needs_split = finer_cells.iter().any(|&(fc, _)| {
                        fc.0 >= x0 && fc.0 <= x1 && fc.1 >= y0 && fc.1 <= y1 && fc.2 >= z0 && fc.2 <= z1
                    });
                    if needs_split {
                        split_cands.push((c, lvl));
                    }
                }
            }
            if split_cands.is_empty() {
                break;
            }
            for (coord, lvl) in split_cands {
                leaves.remove(&coord);
                let half_s = step_at_lvl(lvl) / 2;
                let h_child = size_at_lvl(lvl + 1);
                let diag_child = 0.9 * (3.0_f64).sqrt() * h_child;
                for dc in &HEX_CORNERS {
                    let cc = (
                        coord.0 + (dc[0] as i32) * half_s,
                        coord.1 + (dc[1] as i32) * half_s,
                        coord.2 + (dc[2] as i32) * half_s,
                    );
                    let o_c = cell_origin_m(cc.0, cc.1, cc.2);
                    let d_c = f64::from(field.sample(o_c + Vec3::splat((0.5 * h_child) as f32)));
                    if d_c <= diag_child {
                        leaves.insert(cc, lvl + 1);
                    }
                }
            }
        }
    }

    let raw_cells: Vec<RawCell> = leaves
        .into_iter()
        .map(|((ix, iy, iz), level)| RawCell { ix, iy, iz, level })
        .collect();

    // 4. Precompute level stiffness/conductivity templates + integrate cut cells in parallel
    let alpha_min = 1.0e-5_f64;
    let sub_div = cfg.sub_voxel_div.clamp(2, 5);
    let mut level_k_th = Vec::with_capacity(max_lvl + 1);
    let mut level_k_el = Vec::with_capacity(max_lvl + 1);
    for lvl in 0..=max_lvl {
        let hl = size_at_lvl(lvl);
        let (kt, ke) = compute_cell_matrices_full(
            hl,
            cfg.thermal_conductivity_w_mk,
            cfg.youngs_modulus_pa,
            cfg.poisson_ratio,
        );
        level_k_th.push(kt);
        level_k_el.push(ke);
    }

    enum EvalCell {
        Discard,
        Full {
            raw: RawCell,
            aniso_k_th: Option<Box<[f64; 64]>>,
            ortho_k_el: Option<Vec<f64>>,
        },
        Cut {
            raw: RawCell,
            vol_fraction: f64,
            k_th: Box<[f64; 64]>,
            k_el: Vec<f64>,
            tris: Vec<TriExtract>,
        },
    }

    let evaluated: Vec<EvalCell> = raw_cells
        .par_iter()
        .map(|&raw| {
            let hl = size_at_lvl(raw.level);
            let o = cell_origin_m(raw.ix, raw.iy, raw.iz);
            let center_m = o + Vec3::splat((0.5 * hl) as f32);
            let ortho_d = cfg
                .orthotropic
                .as_ref()
                .map(|ord| cylindrical_orthotropic_d_matrix(ord, center_m));
            let aniso_k = cfg
                .anisotropic_conductivity
                .as_ref()
                .map(|aniso| cylindrical_conductivity_tensor(aniso, center_m));
            let mut corner_phi = [0.0_f64; 8];
            let mut phi_min = f64::INFINITY;
            let mut phi_max = f64::NEG_INFINITY;
            for (c_i, hc) in HEX_CORNERS.iter().enumerate() {
                let p = o
                    + Vec3::new(
                        ((hc[0] as f64) * hl) as f32,
                        ((hc[1] as f64) * hl) as f32,
                        ((hc[2] as f64) * hl) as f32,
                    );
                let ph = f64::from(field.sample(p));
                corner_phi[c_i] = ph;
                phi_min = phi_min.min(ph);
                phi_max = phi_max.max(ph);
            }
            let d_c = f64::from(field.sample(center_m));
            phi_min = phi_min.min(d_c);
            phi_max = phi_max.max(d_c);

            let sub_h = hl / (sub_div as f64);
            let eps = (0.35 * f64::from(field.voxel_size_m)).min(0.45 * sub_h);

            if phi_max < -eps - 0.1 * hl {
                let aniso_k_th = aniso_k
                    .as_ref()
                    .map(|k_mat| Box::new(compute_cell_th_anisotropic(hl, k_mat)));
                let ortho_k_el = ortho_d
                    .as_ref()
                    .map(|d_mat| compute_cell_el_orthotropic(hl, d_mat));
                EvalCell::Full {
                    raw,
                    aniso_k_th,
                    ortho_k_el,
                }
            } else if phi_min > eps + 0.1 * hl {
                EvalCell::Discard
            } else {
                let (vf, k_th, k_el) = integrate_cut_cell_matrices(
                    field,
                    o,
                    hl,
                    sub_div,
                    cfg.thermal_conductivity_w_mk,
                    aniso_k.as_ref(),
                    cfg.youngs_modulus_pa,
                    cfg.poisson_ratio,
                    ortho_d.as_ref(),
                    alpha_min,
                    eps,
                );
                if vf < 1.0e-3 {
                    return EvalCell::Discard;
                }
                let tris = extract_cell_boundary_tris(field, &corner_phi, o, hl);
                EvalCell::Cut {
                    raw,
                    vol_fraction: vf,
                    k_th: Box::new(k_th),
                    k_el,
                    tris,
                }
            }
        })
        .collect();

    // 5. Build node table on integer fine grid and assemble CellData + cut arrays + BoundaryTris
    let mut node_map: FxHashMap<(i32, i32, i32), usize> = FxHashMap::default();
    let mut node_int_coords: Vec<(i32, i32, i32)> = Vec::new();
    let mut node_coords_m: Vec<[f32; 3]> = Vec::new();
    let mut cell_raw_list: Vec<RawCell> = Vec::new();
    let mut cells: Vec<CellData> = Vec::new();
    let mut cut_k_th: Vec<[f64; 64]> = Vec::new();
    let mut cut_k_el: Vec<Vec<f64>> = Vec::new();
    let mut boundary_tris: Vec<BoundaryTri> = Vec::new();

    let mut full_cell_count = 0_usize;
    let mut cut_cell_count = 0_usize;
    let mut solid_volume_m3 = 0.0_f64;

    let mut intern_node = |key: (i32, i32, i32)| -> usize {
        if let Some(&idx) = node_map.get(&key) {
            return idx;
        }
        let idx = node_int_coords.len();
        node_map.insert(key, idx);
        node_int_coords.push(key);
        let p = cell_origin_m(key.0, key.1, key.2);
        node_coords_m.push(p.to_array());
        idx
    };

    for ev in evaluated {
        match ev {
            EvalCell::Discard => {}
            EvalCell::Full {
                raw,
                aniso_k_th,
                ortho_k_el,
            } => {
                let s = step_at_lvl(raw.level);
                let mut nodes = [0_usize; 8];
                for (ci, hc) in HEX_CORNERS.iter().enumerate() {
                    nodes[ci] = intern_node((
                        raw.ix + (hc[0] as i32) * s,
                        raw.iy + (hc[1] as i32) * s,
                        raw.iz + (hc[2] as i32) * s,
                    ));
                }
                let hl = size_at_lvl(raw.level);
                let vol = hl * hl * hl;
                let center_m = cell_origin_m(raw.ix, raw.iy, raw.iz) + Vec3::splat((0.5 * hl) as f32);
                let kt_idx = if let Some(kt) = aniso_k_th {
                    let idx = cut_k_th.len();
                    cut_k_th.push(*kt);
                    idx
                } else {
                    usize::MAX
                };
                let ke_idx = if let Some(ke) = ortho_k_el {
                    let idx = cut_k_el.len();
                    cut_k_el.push(ke);
                    idx
                } else {
                    usize::MAX
                };
                full_cell_count += 1;
                solid_volume_m3 += vol;
                cell_raw_list.push(raw);
                cells.push(CellData {
                    level: raw.level,
                    nodes,
                    center_m,
                    size_m: hl,
                    vol_fraction: 1.0,
                    solid_vol_m3: vol,
                    is_full: true,
                    k_th_cut_idx: kt_idx,
                    k_el_cut_idx: ke_idx,
                });
            }
            EvalCell::Cut {
                raw,
                vol_fraction,
                k_th,
                k_el,
                tris,
            } => {
                let s = step_at_lvl(raw.level);
                let mut nodes = [0_usize; 8];
                for (ci, hc) in HEX_CORNERS.iter().enumerate() {
                    nodes[ci] = intern_node((
                        raw.ix + (hc[0] as i32) * s,
                        raw.iy + (hc[1] as i32) * s,
                        raw.iz + (hc[2] as i32) * s,
                    ));
                }
                let hl = size_at_lvl(raw.level);
                let vol = hl * hl * hl * vol_fraction;
                let center_m = cell_origin_m(raw.ix, raw.iy, raw.iz) + Vec3::splat((0.5 * hl) as f32);
                let cidx = cells.len();
                let kt_idx = cut_k_th.len();
                cut_k_th.push(*k_th);
                let ke_idx = cut_k_el.len();
                cut_k_el.push(k_el);
                cut_cell_count += 1;
                solid_volume_m3 += vol;

                for tri in tris {
                    let (zone, htc_w_m2k, t_inf_k, p_pa) =
                        classify_boundary_surface(cfg, tri.centroid_m, tri.outward_normal);
                    let eff_p =
                        if !cfg.apply_pressure_to_axial_caps && tri.outward_normal.z.abs() > 0.85 {
                            0.0
                        } else {
                            p_pa
                        };
                    boundary_tris.push(BoundaryTri {
                        cell_idx: cidx,
                        centroid_m: tri.centroid_m,
                        ref_centroid: tri.ref_centroid,
                        ref_pts: tri.ref_pts,
                        area_m2: tri.area_m2,
                        outward_normal: tri.outward_normal,
                        zone,
                        htc_w_m2k,
                        t_inf_k,
                        pressure_pa: eff_p,
                    });
                }

                cell_raw_list.push(raw);
                cells.push(CellData {
                    level: raw.level,
                    nodes,
                    center_m,
                    size_m: hl,
                    vol_fraction,
                    solid_vol_m3: vol,
                    is_full: false,
                    k_th_cut_idx: kt_idx,
                    k_el_cut_idx: ke_idx,
                });
            }
        }
    }

    // 6. Detect octree hanging nodes in coarse-to-fine level order
    let n_nodes = node_coords_m.len();
    let mut hanging_map: FxHashMap<usize, HangingConstraint> = FxHashMap::default();
    for (raw, cell) in cell_raw_list.iter().zip(cells.iter()) {
        if raw.level >= max_lvl {
            continue;
        }
        let child_lvl = raw.level + 1;
        let s = step_at_lvl(raw.level);
        let hs = s / 2;

        // 12 edges of coarse hex -> possible midpoint node
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (3, 2),
            (4, 5),
            (7, 6),
            (0, 3),
            (1, 2),
            (4, 7),
            (5, 6),
            (0, 4),
            (1, 5),
            (3, 7),
            (2, 6),
        ];
        for &(a, b) in &EDGES {
            let ca = HEX_CORNERS[a];
            let cb = HEX_CORNERS[b];
            let mid = (
                raw.ix + ((ca[0] + cb[0]) as i32) * hs,
                raw.iy + ((ca[1] + cb[1]) as i32) * hs,
                raw.iz + ((ca[2] + cb[2]) as i32) * hs,
            );
            if let Some(&h_node) = node_map.get(&mid) {
                hanging_map.entry(h_node).or_insert(HangingConstraint {
                    level: child_lvl,
                    node: h_node,
                    parents: [
                        (cell.nodes[a], 0.5),
                        (cell.nodes[b], 0.5),
                        (0, 0.0),
                        (0, 0.0),
                    ],
                    count: 2,
                });
            }
        }

        // 6 faces of coarse hex -> possible center midpoint node (4 parents)
        const FACES: [[usize; 4]; 6] = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 3, 7, 4],
            [1, 2, 6, 5],
            [0, 1, 5, 4],
            [3, 2, 6, 7],
        ];
        for f in &FACES {
            let mut sum_i = (0_i32, 0_i32, 0_i32);
            for &vi in f {
                sum_i.0 += HEX_CORNERS[vi][0] as i32;
                sum_i.1 += HEX_CORNERS[vi][1] as i32;
                sum_i.2 += HEX_CORNERS[vi][2] as i32;
            }
            // Note: sum across 4 vertices / 4 * s = sum_i * s / 4; since s = 2*hs and sums are 0 or 4 (for const coord) or 2 (varying):
            let fmid = (
                raw.ix + (sum_i.0 * hs) / 2,
                raw.iy + (sum_i.1 * hs) / 2,
                raw.iz + (sum_i.2 * hs) / 2,
            );
            if let Some(&h_node) = node_map.get(&fmid) {
                hanging_map.entry(h_node).or_insert(HangingConstraint {
                    level: child_lvl,
                    node: h_node,
                    parents: [
                        (cell.nodes[f[0]], 0.25),
                        (cell.nodes[f[1]], 0.25),
                        (cell.nodes[f[2]], 0.25),
                        (cell.nodes[f[3]], 0.25),
                    ],
                    count: 4,
                });
            }
        }
    }

    let mut hanging_constraints: Vec<HangingConstraint> = hanging_map.into_values().collect();
    hanging_constraints.sort_by_key(|hc| (hc.level, hc.node));
    let mut is_hanging = vec![false; n_nodes];
    for hc in &hanging_constraints {
        is_hanging[hc.node] = true;
    }
    let hanging_node_count = hanging_constraints.len();
    let mesh_elapsed_ms = t_mesh.elapsed().as_secs_f64() * 1.0e3;

    if cells.is_empty() || n_nodes == 0 {
        return VoxelFemSolutionData {
            cell_count: 0,
            full_cell_count: 0,
            cut_cell_count: 0,
            node_count: 0,
            free_dof_count: 0,
            hanging_node_count: 0,
            surface_tri_count: 0,
            base_cell_size_mm: h_base_mm,
            fine_cell_size_mm: (h_fine * 1.0e3) as f32,
            solid_volume_m3: 0.0,
            min_temp_k: cfg.initial_temp_k,
            max_temp_k: cfg.initial_temp_k,
            temp_history_k: Vec::new(),
            s_vm_max_pa: 0.0,
            s_vm_p99_pa: 0.0,
            max_displacement_m: 0.0,
            max_radial_deflection_m: 0.0,
            thermal_pcg_iters: 0,
            structural_pcg_iters: 0,
            thermal_converged: false,
            structural_converged: false,
            mesh_elapsed_ms,
            thermal_elapsed_ms: 0.0,
            structural_elapsed_ms: 0.0,
            total_elapsed_ms: t_total.elapsed().as_secs_f64() * 1.0e3,
            node_coords_m: Vec::new(),
            hex_cells: Vec::new(),
            cell_vol_fractions: Vec::new(),
            nodal_temp_k: Vec::new(),
            nodal_disp_m: Vec::new(),
            nodal_s_vm_pa: Vec::new(),
        };
    }

    // 7. Thermal Conduction Solve (Steady and/or Backward-Euler Transient)
    let t_therm = Instant::now();
    let mut nodal_temp_k = vec![cfg.initial_temp_k; n_nodes];
    let mut thermal_pcg_iters = 0_usize;
    let mut thermal_converged = true;
    let mut temp_history_k = Vec::new();

    // Node-level lumped thermal capacitance and Robin boundary load/stiffness vectors
    let mut lump_cap = vec![0.0_f64; n_nodes];
    let mut f_th_robin = vec![0.0_f64; n_nodes];
    let mut robin_cells: Vec<(usize, [f64; 64])> = Vec::new();
    let mut robin_diag = vec![0.0_f64; n_nodes];

    for c in &cells {
        let cap_node =
            0.125 * cfg.density_kg_m3 * cfg.specific_heat_j_kgk * c.solid_vol_m3.max(1.0e-18);
        for &ni in &c.nodes {
            lump_cap[ni] += cap_node;
        }
    }

    // Accumulate surface Robin contributions per cell
    let mut tri_map: FxHashMap<usize, [f64; 64]> = FxHashMap::default();
    for bt in &boundary_tris {
        if bt.htc_w_m2k <= 0.0 || matches!(bt.zone, SurfaceZone::AdiabaticEnd) {
            continue;
        }
        let cell_nodes = cells[bt.cell_idx].nodes;
        let k_rob = tri_map.entry(bt.cell_idx).or_insert([0.0_f64; 64]);
        let w_q = bt.area_m2 / 3.0;
        for r_pt in &bt.ref_pts {
            let (n_sh, _) = hex_shape(r_pt[0], r_pt[1], r_pt[2]);
            for a in 0..8 {
                let fa = bt.htc_w_m2k * w_q * n_sh[a];
                f_th_robin[cell_nodes[a]] += fa * bt.t_inf_k;
                for b in 0..8 {
                    let v = fa * n_sh[b];
                    k_rob[a * 8 + b] += v;
                    if a == b {
                        robin_diag[cell_nodes[a]] += v;
                    }
                }
            }
        }
    }
    for (cidx, mat) in tri_map {
        robin_cells.push((cidx, mat));
    }

    if cfg.solve_thermal && !robin_cells.is_empty() {
        let has_robin = robin_diag.iter().any(|&v| v > 0.0);
        if has_robin {
            let is_transient = cfg.transient_duration_s > 0.0 && cfg.transient_steps > 0;
            let n_steps = if is_transient { cfg.transient_steps } else { 1 };
            let dt = if is_transient {
                cfg.transient_duration_s / (n_steps as f64)
            } else {
                0.0
            };

            // Precompute reduced stiffness diagonal `diag(P^T K_th P)` and assemble reduced `P^T f`
            let mut k_diag = vec![0.0_f64; n_nodes];
            for c in &cells {
                let kt = if c.k_th_cut_idx != usize::MAX {
                    &cut_k_th[c.k_th_cut_idx]
                } else {
                    &level_k_th[c.level]
                };
                for a in 0..8 {
                    k_diag[c.nodes[a]] += kt[a * 8 + a];
                }
            }
            for i in 0..n_nodes {
                k_diag[i] += robin_diag[i];
            }
            // Add diagonal estimate from hanging constraints for robust Jacobi scaling
            for hc in &hanging_constraints {
                let kh = k_diag[hc.node];
                for &(p, w) in hc.parents.iter().take(hc.count) {
                    k_diag[p] += w * w * kh;
                }
            }

            let mut rhs_fixed = f_th_robin.clone();
            restrict_scalar(&hanging_constraints, &mut rhs_fixed);

            // Pre-allocated scratch buffers for zero-allocation parallel matvec
            let mut cell_matvec_buf = vec![0.0_f64; n_nodes];
            let mut local_th_forces = vec![[0.0_f64; 8]; cells.len()];
            let mut p_vec = vec![0.0_f64; n_nodes];
            let mut z_vec = vec![0.0_f64; n_nodes];
            let mut r_vec = vec![0.0_f64; n_nodes];
            let mut q_vec = vec![0.0_f64; n_nodes];
            let mut rhs_step = vec![0.0_f64; n_nodes];

            let apply_k_th = |x_in: &[f64],
                              y_out: &mut [f64],
                              tmp_x: &mut [f64],
                              local_forces: &mut [[f64; 8]],
                              inv_dt: f64| {
                tmp_x.copy_from_slice(x_in);
                prolongate_scalar(&hanging_constraints, tmp_x);

                cells
                    .par_iter()
                    .zip(local_forces.par_iter_mut())
                    .for_each(|(c, fe)| {
                        let kt = if c.k_th_cut_idx != usize::MAX {
                            &cut_k_th[c.k_th_cut_idx]
                        } else {
                            &level_k_th[c.level]
                        };
                        let mut ue = [0.0_f64; 8];
                        for a in 0..8 {
                            ue[a] = tmp_x[c.nodes[a]];
                        }
                        for a in 0..8 {
                            let mut s = 0.0_f64;
                            let row = &kt[a * 8..(a + 1) * 8];
                            for b in 0..8 {
                                s += row[b] * ue[b];
                            }
                            fe[a] = s;
                        }
                    });

                y_out.fill(0.0);
                for (c, fe) in cells.iter().zip(local_forces.iter()) {
                    for a in 0..8 {
                        y_out[c.nodes[a]] += fe[a];
                    }
                }
                for &(cidx, ref rmat) in &robin_cells {
                    let cn = cells[cidx].nodes;
                    for a in 0..8 {
                        let mut s = 0.0_f64;
                        for b in 0..8 {
                            s += rmat[a * 8 + b] * tmp_x[cn[b]];
                        }
                        y_out[cn[a]] += s;
                    }
                }
                if inv_dt > 0.0 {
                    for i in 0..n_nodes {
                        y_out[i] += inv_dt * lump_cap[i] * tmp_x[i];
                    }
                }
                restrict_scalar(&hanging_constraints, y_out);
            };

            let inv_dt = if is_transient { 1.0 / dt } else { 0.0 };
            let mut inv_diag = vec![0.0_f64; n_nodes];
            for i in 0..n_nodes {
                if !is_hanging[i] {
                    let d = k_diag[i] + inv_dt * lump_cap[i];
                    inv_diag[i] = if d > 1.0e-18 { 1.0 / d } else { 0.0 };
                }
            }

            if is_transient {
                temp_history_k.push((0.0, cfg.initial_temp_k));
            }

            let physical_node_mask: Vec<bool> = node_coords_m
                .iter()
                .map(|&p| f64::from(field.sample(Vec3::from_array(p))) <= 0.1 * h_fine)
                .collect();

            for step in 1..=n_steps {
                rhs_step.copy_from_slice(&rhs_fixed);
                if is_transient {
                    // Add (M / dt) * T_prev projected onto free DOFs
                    let mut m_t = vec![0.0_f64; n_nodes];
                    for i in 0..n_nodes {
                        m_t[i] = inv_dt * lump_cap[i] * nodal_temp_k[i];
                    }
                    restrict_scalar(&hanging_constraints, &mut m_t);
                    for i in 0..n_nodes {
                        rhs_step[i] += m_t[i];
                    }
                }

                // Zero hanging components in initial guess before PCG
                for (i, &hang) in is_hanging.iter().enumerate() {
                    if hang {
                        nodal_temp_k[i] = 0.0;
                    }
                }
                apply_k_th(
                    &nodal_temp_k,
                    &mut q_vec,
                    &mut cell_matvec_buf,
                    &mut local_th_forces,
                    inv_dt,
                );
                for i in 0..n_nodes {
                    r_vec[i] = if is_hanging[i] { 0.0 } else { rhs_step[i] - q_vec[i] };
                    z_vec[i] = r_vec[i] * inv_diag[i];
                    p_vec[i] = z_vec[i];
                }
                let r0_norm = dot_par(&r_vec, &r_vec).sqrt().max(1.0e-15);
                let mut rz_old = dot_par(&r_vec, &z_vec);
                let mut step_conv = r0_norm <= cfg.pcg_tol;

                let mut iters = 0_usize;
                while !step_conv && iters < cfg.max_pcg_iters {
                    iters += 1;
                    apply_k_th(
                        &p_vec,
                        &mut q_vec,
                        &mut cell_matvec_buf,
                        &mut local_th_forces,
                        inv_dt,
                    );
                    let pq = dot_par(&p_vec, &q_vec);
                    if pq <= 1.0e-30 {
                        break;
                    }
                    let alpha = rz_old / pq;
                    for i in 0..n_nodes {
                        if !is_hanging[i] {
                            nodal_temp_k[i] += alpha * p_vec[i];
                            r_vec[i] -= alpha * q_vec[i];
                        }
                    }
                    let res_norm = dot_par(&r_vec, &r_vec).sqrt();
                    if res_norm <= cfg.pcg_tol * r0_norm {
                        step_conv = true;
                        break;
                    }
                    for i in 0..n_nodes {
                        z_vec[i] = r_vec[i] * inv_diag[i];
                    }
                    let rz_new = dot_par(&r_vec, &z_vec);
                    let beta = rz_new / rz_old.max(1.0e-30);
                    for i in 0..n_nodes {
                        p_vec[i] = z_vec[i] + beta * p_vec[i];
                    }
                    rz_old = rz_new;
                }
                thermal_pcg_iters += iters;
                thermal_converged &= step_conv;
                prolongate_scalar(&hanging_constraints, &mut nodal_temp_k);

                if is_transient {
                    let mut tmax = f64::NEG_INFINITY;
                    for (ni, &is_phys) in physical_node_mask.iter().enumerate() {
                        if is_phys {
                            tmax = tmax.max(nodal_temp_k[ni]);
                        }
                    }
                    for bt in &boundary_tris {
                        let (n_sh, _) = hex_shape(
                            bt.ref_centroid[0],
                            bt.ref_centroid[1],
                            bt.ref_centroid[2],
                        );
                        let cn = cells[bt.cell_idx].nodes;
                        let mut ts = 0.0_f64;
                        for a in 0..8 {
                            ts += n_sh[a] * nodal_temp_k[cn[a]];
                        }
                        tmax = tmax.max(ts);
                    }
                    temp_history_k.push(((step as f64) * dt, tmax));
                }
            }
        }
    }

    let mut min_temp_k = f64::INFINITY;
    let mut max_temp_k = f64::NEG_INFINITY;
    for (ni, &p) in node_coords_m.iter().enumerate() {
        if f64::from(field.sample(Vec3::from_array(p))) <= 0.0 {
            min_temp_k = min_temp_k.min(nodal_temp_k[ni]);
            max_temp_k = max_temp_k.max(nodal_temp_k[ni]);
        }
    }
    for bt in &boundary_tris {
        let (n_sh, _) = hex_shape(bt.ref_centroid[0], bt.ref_centroid[1], bt.ref_centroid[2]);
        let cn = cells[bt.cell_idx].nodes;
        let mut ts = 0.0_f64;
        for a in 0..8 {
            ts += n_sh[a] * nodal_temp_k[cn[a]];
        }
        min_temp_k = min_temp_k.min(ts);
        max_temp_k = max_temp_k.max(ts);
    }
    if !min_temp_k.is_finite() {
        min_temp_k = nodal_temp_k.iter().copied().fold(f64::INFINITY, f64::min);
        max_temp_k = nodal_temp_k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let thermal_elapsed_ms = t_therm.elapsed().as_secs_f64() * 1.0e3;

    // 8. 3D Coupled Thermo-Elastic Structural PCG Solver
    let t_struct = Instant::now();
    let n_dof = 3 * n_nodes;

    // 8a. Identify displacement boundary constraints & FCM Dirichlet cap penalty matrices
    let mut z_min_nodal = f64::INFINITY;
    let mut z_max_nodal = f64::NEG_INFINITY;
    for p in &node_coords_m {
        z_min_nodal = z_min_nodal.min(f64::from(p[2]));
        z_max_nodal = z_max_nodal.max(f64::from(p[2]));
    }
    let mut z_phys_min = f64::INFINITY;
    let mut z_phys_max = f64::NEG_INFINITY;
    for bt in &boundary_tris {
        z_phys_min = z_phys_min.min(f64::from(bt.centroid_m.z));
        z_phys_max = z_phys_max.max(f64::from(bt.centroid_m.z));
    }
    if !z_phys_min.is_finite() {
        z_phys_min = z_min_nodal;
        z_phys_max = z_max_nodal;
    }

    let z_cap_tol = 0.5 * h_fine;
    let beta_pen = 400.0 * cfg.youngs_modulus_pa / h_fine;
    let mut pen_map: FxHashMap<(usize, [bool; 3]), [f64; 64]> = FxHashMap::default();
    for bt in &boundary_tris {
        let comp_mask: [bool; 3] = match cfg.fix_mode {
            FixConstraintMode::ClampedZMin => {
                if f64::from(bt.centroid_m.z) <= z_phys_min + z_cap_tol
                    && bt.outward_normal.z < -0.75
                {
                    [true, true, true]
                } else {
                    [false, false, false]
                }
            }
            FixConstraintMode::ClampedBothEnds => {
                if (f64::from(bt.centroid_m.z) <= z_phys_min + z_cap_tol
                    && bt.outward_normal.z < -0.75)
                    || (f64::from(bt.centroid_m.z) >= z_phys_max - z_cap_tol
                        && bt.outward_normal.z > 0.75)
                {
                    [true, true, true]
                } else {
                    [false, false, false]
                }
            }
            FixConstraintMode::AxialRollerBothEnds => {
                if (f64::from(bt.centroid_m.z) <= z_phys_min + z_cap_tol
                    && bt.outward_normal.z < -0.75)
                    || (f64::from(bt.centroid_m.z) >= z_phys_max - z_cap_tol
                        && bt.outward_normal.z > 0.75)
                {
                    [false, false, true]
                } else {
                    [false, false, false]
                }
            }
        };
        if !comp_mask[0] && !comp_mask[1] && !comp_mask[2] {
            continue;
        }
        let pmat = pen_map.entry((bt.cell_idx, comp_mask)).or_insert([0.0_f64; 64]);
        let w_q = beta_pen * bt.area_m2 / 3.0;
        for r_pt in &bt.ref_pts {
            let (n_sh, _) = hex_shape(r_pt[0], r_pt[1], r_pt[2]);
            for a in 0..8 {
                for b in 0..8 {
                    pmat[a * 8 + b] += w_q * n_sh[a] * n_sh[b];
                }
            }
        }
    }
    let cap_pen_cells: Vec<(usize, [bool; 3], [f64; 64])> = pen_map
        .into_iter()
        .map(|((cidx, mask), mat)| (cidx, mask, mat))
        .collect();

    let z_tol = 0.6 * h_fine;
    let mut fixed_dof = vec![false; n_dof];

    match cfg.fix_mode {
        FixConstraintMode::ClampedZMin | FixConstraintMode::ClampedBothEnds => {
            if cap_pen_cells.is_empty() {
                let both = matches!(cfg.fix_mode, FixConstraintMode::ClampedBothEnds);
                for (ni, p) in node_coords_m.iter().enumerate() {
                    if !is_hanging[ni]
                        && (f64::from(p[2]) <= z_min_nodal + z_tol
                            || (both && f64::from(p[2]) >= z_max_nodal - z_tol))
                    {
                        fixed_dof[3 * ni] = true;
                        fixed_dof[3 * ni + 1] = true;
                        fixed_dof[3 * ni + 2] = true;
                    }
                }
            }
        }
        FixConstraintMode::AxialRollerBothEnds => {
            let plane_tol = 1.0e-3 * h_fine;
            let mut x_axis_pins = 0_usize;
            let mut y_axis_pins = 0_usize;
            for (ni, p) in node_coords_m.iter().enumerate() {
                if is_hanging[ni] {
                    continue;
                }
                let px = f64::from(p[0]);
                let py = f64::from(p[1]);
                if cap_pen_cells.is_empty() {
                    let pz = f64::from(p[2]);
                    if pz <= z_min_nodal + z_tol || pz >= z_max_nodal - z_tol {
                        fixed_dof[3 * ni + 2] = true;
                    }
                }
                if py.abs() <= plane_tol && px.abs() > h_fine {
                    fixed_dof[3 * ni + 1] = true;
                    x_axis_pins += 1;
                }
                if px.abs() <= plane_tol && py.abs() > h_fine {
                    fixed_dof[3 * ni] = true;
                    y_axis_pins += 1;
                }
            }
            if (x_axis_pins == 0 || y_axis_pins == 0) && cap_pen_cells.is_empty() {
                for (ni, p) in node_coords_m.iter().enumerate() {
                    if !is_hanging[ni] && f64::from(p[2]) <= z_min_nodal + z_tol {
                        fixed_dof[3 * ni] = true;
                        fixed_dof[3 * ni + 1] = true;
                        fixed_dof[3 * ni + 2] = true;
                    }
                }
            }
        }
    }

    // Also mark hanging node DOFs as dependent (zeroed in free vector)
    for &hc in &hanging_constraints {
        for d in 0..3 {
            fixed_dof[3 * hc.node + d] = false; // Handled via is_hanging[node] + restrict/prolongate
        }
    }

    let is_free_dof = |dof: usize| -> bool { !fixed_dof[dof] && !is_hanging[dof / 3] };
    let free_dof_count = (0..n_dof).filter(|&d| is_free_dof(d)).count();

    // 8b. Assemble elastic RHS: pressure tractions on boundary triangles + thermal strain load
    let mut f_el = vec![0.0_f64; n_dof];
    for bt in &boundary_tris {
        if bt.pressure_pa.abs() <= 1.0e-3 {
            continue;
        }
        let cell_nodes = cells[bt.cell_idx].nodes;
        let trac = [
            -bt.pressure_pa * f64::from(bt.outward_normal.x),
            -bt.pressure_pa * f64::from(bt.outward_normal.y),
            -bt.pressure_pa * f64::from(bt.outward_normal.z),
        ];
        let w_q = bt.area_m2 / 3.0;
        for r_pt in &bt.ref_pts {
            let (n_sh, _) = hex_shape(r_pt[0], r_pt[1], r_pt[2]);
            for a in 0..8 {
                let ni = cell_nodes[a];
                f_el[3 * ni] += n_sh[a] * w_q * trac[0];
                f_el[3 * ni + 1] += n_sh[a] * w_q * trac[1];
                f_el[3 * ni + 2] += n_sh[a] * w_q * trac[2];
            }
        }
    }

    let bulk_mod_3k = cfg.youngs_modulus_pa / (1.0 - 2.0 * cfg.poisson_ratio);
    if cfg.couple_thermal_strain && cfg.thermal_expansion_per_k.abs() > 0.0 {
        let th_loads: Vec<[f64; 24]> = cells
            .par_iter()
            .map(|c| {
                let mut fe = [0.0_f64; 24];
                let inv_j = 2.0 / c.size_m;
                let mut t_elem = 0.0_f64;
                for &ni in &c.nodes {
                    t_elem += 0.125 * nodal_temp_k[ni];
                }
                let dt_k = t_elem - cfg.reference_temp_k;
                if dt_k.abs() <= 1.0e-6 {
                    return fe;
                }
                // F_th = integral B^T * [E / (1 - 2*nu)] * alpha * (T - T_ref) * [1,1,1,0,0,0]^T dV
                let sig_th = bulk_mod_3k * cfg.thermal_expansion_per_k * dt_k * c.solid_vol_m3;
                let (_, dn_ref) = hex_shape(0.0, 0.0, 0.0);
                for a in 0..8 {
                    fe[3 * a] = dn_ref[a][0] * inv_j * sig_th;
                    fe[3 * a + 1] = dn_ref[a][1] * inv_j * sig_th;
                    fe[3 * a + 2] = dn_ref[a][2] * inv_j * sig_th;
                }
                fe
            })
            .collect();

        for (c, fe) in cells.iter().zip(th_loads.iter()) {
            for a in 0..8 {
                let ni = c.nodes[a];
                f_el[3 * ni] += fe[3 * a];
                f_el[3 * ni + 1] += fe[3 * a + 1];
                f_el[3 * ni + 2] += fe[3 * a + 2];
            }
        }
    }

    restrict_vec3(&hanging_constraints, &mut f_el, &fixed_dof);

    // 8c. Build 3x3 nodal block-Jacobi preconditioner from element 3x3 diagonal blocks
    let mut node_diag_blocks = vec![[0.0_f64; 9]; n_nodes];
    for c in &cells {
        let ke = if c.k_el_cut_idx != usize::MAX {
            &cut_k_el[c.k_el_cut_idx]
        } else {
            &level_k_el[c.level]
        };
        for a in 0..8 {
            let blk = &mut node_diag_blocks[c.nodes[a]];
            for i in 0..3 {
                for j in 0..3 {
                    let r = 3 * a + i;
                    let col = 3 * a + j;
                    blk[i * 3 + j] += ke[r * 24 + col];
                }
            }
        }
    }
    for &(cidx, mask, ref pmat) in &cap_pen_cells {
        let cn = cells[cidx].nodes;
        for a in 0..8 {
            let p_aa = pmat[a * 8 + a];
            let blk = &mut node_diag_blocks[cn[a]];
            for (d, &is_pen) in mask.iter().enumerate() {
                if is_pen {
                    blk[d * 3 + d] += p_aa;
                }
            }
        }
    }
    for hc in &hanging_constraints {
        let hb = node_diag_blocks[hc.node];
        for &(p, w) in hc.parents.iter().take(hc.count) {
            let w2 = w * w;
            for (idx, &hb_val) in hb.iter().enumerate() {
                node_diag_blocks[p][idx] += w2 * hb_val;
            }
        }
    }

    let mut inv_blocks = vec![[0.0_f64; 9]; n_nodes];
    for ni in 0..n_nodes {
        if is_hanging[ni] {
            continue;
        }
        let mut blk = node_diag_blocks[ni];
        for d in 0..3 {
            if fixed_dof[3 * ni + d] {
                for k in 0..3 {
                    blk[d * 3 + k] = 0.0;
                    blk[k * 3 + d] = 0.0;
                }
                blk[d * 3 + d] = 1.0;
            }
        }
        if let Some(mut inv) = invert_3x3(&blk) {
            for d in 0..3 {
                if fixed_dof[3 * ni + d] {
                    for k in 0..3 {
                        inv[d * 3 + k] = 0.0;
                        inv[k * 3 + d] = 0.0;
                    }
                }
            }
            inv_blocks[ni] = inv;
        } else {
            let mut fallback = [0.0_f64; 9];
            for d in 0..3 {
                if !fixed_dof[3 * ni + d] && blk[d * 3 + d] > 1.0e-18 {
                    fallback[d * 3 + d] = 1.0 / blk[d * 3 + d];
                }
            }
            inv_blocks[ni] = fallback;
        }
    }

    let apply_block_precond = |r_in: &[f64], z_out: &mut [f64]| {
        z_out
            .par_chunks_mut(3)
            .enumerate()
            .for_each(|(ni, zslice)| {
                if is_hanging[ni] {
                    zslice.fill(0.0);
                    return;
                }
                let inv = &inv_blocks[ni];
                let rx = r_in[3 * ni];
                let ry = r_in[3 * ni + 1];
                let rz = r_in[3 * ni + 2];
                zslice[0] = inv[0] * rx + inv[1] * ry + inv[2] * rz;
                zslice[1] = inv[3] * rx + inv[4] * ry + inv[5] * rz;
                zslice[2] = inv[6] * rx + inv[7] * ry + inv[8] * rz;
            });
    };

    // 8d. Parallel matrix-free 3D elasticity PCG
    let mut u_vec = vec![0.0_f64; n_dof];
    let mut r_vec = f_el.clone();
    let mut z_vec = vec![0.0_f64; n_dof];
    let mut p_vec = vec![0.0_f64; n_dof];
    let mut q_vec = vec![0.0_f64; n_dof];
    let mut tmp_u = vec![0.0_f64; n_dof];

    for (dof, rv) in r_vec.iter_mut().enumerate().take(n_dof) {
        if !is_free_dof(dof) {
            *rv = 0.0;
        }
    }
    apply_block_precond(&r_vec, &mut z_vec);
    p_vec.copy_from_slice(&z_vec);

    let r0_norm_el = dot_par(&r_vec, &r_vec).sqrt().max(1.0e-15);
    let mut rz_old_el = dot_par(&r_vec, &z_vec);
    let mut structural_iters = 0_usize;
    let mut structural_converged = r0_norm_el <= 1.0e-12;
    let mut local_fe = vec![[0.0_f64; 24]; cells.len()];

    while !structural_converged && structural_iters < cfg.max_pcg_iters {
        structural_iters += 1;

        tmp_u.copy_from_slice(&p_vec);
        prolongate_vec3(&hanging_constraints, &mut tmp_u, &fixed_dof);

        cells
            .par_iter()
            .zip(local_fe.par_iter_mut())
            .for_each(|(c, fe)| {
                let ke = if c.k_el_cut_idx != usize::MAX {
                    &cut_k_el[c.k_el_cut_idx]
                } else {
                    &level_k_el[c.level]
                };
                let mut ue = [0.0_f64; 24];
                for a in 0..8 {
                    let ni = c.nodes[a];
                    ue[3 * a] = tmp_u[3 * ni];
                    ue[3 * a + 1] = tmp_u[3 * ni + 1];
                    ue[3 * a + 2] = tmp_u[3 * ni + 2];
                }
                for r in 0..24 {
                    let row = &ke[r * 24..(r + 1) * 24];
                    let mut sum = 0.0_f64;
                    for col in 0..24 {
                        sum += row[col] * ue[col];
                    }
                    fe[r] = sum;
                }
            });

        q_vec.fill(0.0);
        for (c, fe) in cells.iter().zip(local_fe.iter()) {
            for a in 0..8 {
                let ni = c.nodes[a];
                q_vec[3 * ni] += fe[3 * a];
                q_vec[3 * ni + 1] += fe[3 * a + 1];
                q_vec[3 * ni + 2] += fe[3 * a + 2];
            }
        }
        for &(cidx, mask, ref pmat) in &cap_pen_cells {
            let cn = cells[cidx].nodes;
            for a in 0..8 {
                let na = cn[a];
                for (d, &is_pen) in mask.iter().enumerate() {
                    if !is_pen {
                        continue;
                    }
                    let mut sum = 0.0_f64;
                    for b in 0..8 {
                        sum += pmat[a * 8 + b] * tmp_u[3 * cn[b] + d];
                    }
                    q_vec[3 * na + d] += sum;
                }
            }
        }
        restrict_vec3(&hanging_constraints, &mut q_vec, &fixed_dof);

        let pq = dot_par(&p_vec, &q_vec);
        if pq <= 1.0e-30 {
            break;
        }
        let alpha = rz_old_el / pq;
        for dof in 0..n_dof {
            if is_free_dof(dof) {
                u_vec[dof] += alpha * p_vec[dof];
                r_vec[dof] -= alpha * q_vec[dof];
            }
        }
        let res_norm = dot_par(&r_vec, &r_vec).sqrt();
        if res_norm <= cfg.pcg_tol * r0_norm_el {
            structural_converged = true;
            break;
        }
        apply_block_precond(&r_vec, &mut z_vec);
        let rz_new = dot_par(&r_vec, &z_vec);
        let beta = rz_new / rz_old_el.max(1.0e-30);
        for dof in 0..n_dof {
            p_vec[dof] = if is_free_dof(dof) {
                z_vec[dof] + beta * p_vec[dof]
            } else {
                0.0
            };
        }
        rz_old_el = rz_new;
    }

    prolongate_vec3(&hanging_constraints, &mut u_vec, &fixed_dof);

    let mut nodal_disp_m = vec![[0.0_f64; 3]; n_nodes];
    let mut max_displacement_m = 0.0_f64;
    let mut max_radial_deflection_m = 0.0_f64;
    for ni in 0..n_nodes {
        let ux = u_vec[3 * ni];
        let uy = u_vec[3 * ni + 1];
        let uz = u_vec[3 * ni + 2];
        nodal_disp_m[ni] = [ux, uy, uz];
        let p = Vec3::from_array(node_coords_m[ni]);
        let ph = field.sample(p);
        if f64::from(ph) <= 0.0 {
            let umag = (ux * ux + uy * uy + uz * uz).sqrt();
            max_displacement_m = max_displacement_m.max(umag);
            let r_xy = f64::from(p.x).hypot(f64::from(p.y));
            if r_xy > 1.0e-9 {
                let ur = (f64::from(p.x) * ux + f64::from(p.y) * uy) / r_xy;
                max_radial_deflection_m = max_radial_deflection_m.max(ur.abs());
            }
        }
    }
    for bt in &boundary_tris {
        let (n_sh, _) = hex_shape(bt.ref_centroid[0], bt.ref_centroid[1], bt.ref_centroid[2]);
        let cn = cells[bt.cell_idx].nodes;
        let mut ux = 0.0_f64;
        let mut uy = 0.0_f64;
        let mut uz = 0.0_f64;
        for a in 0..8 {
            let ni = cn[a];
            ux += n_sh[a] * nodal_disp_m[ni][0];
            uy += n_sh[a] * nodal_disp_m[ni][1];
            uz += n_sh[a] * nodal_disp_m[ni][2];
        }
        let umag = (ux * ux + uy * uy + uz * uz).sqrt();
        max_displacement_m = max_displacement_m.max(umag);
        let r_xy = f64::from(bt.centroid_m.x).hypot(f64::from(bt.centroid_m.y));
        if r_xy > 1.0e-9 {
            let ur = (f64::from(bt.centroid_m.x) * ux + f64::from(bt.centroid_m.y) * uy) / r_xy;
            max_radial_deflection_m = max_radial_deflection_m.max(ur.abs());
        }
    }

    // 9. Superconvergent Patch Recovery (SPR) Stress Post-Processing
    let mu = cfg.youngs_modulus_pa / (2.0 * (1.0 + cfg.poisson_ratio));
    let lambda =
        (cfg.youngs_modulus_pa * cfg.poisson_ratio) / ((1.0 + cfg.poisson_ratio) * (1.0 - 2.0 * cfg.poisson_ratio));
    let two_mu = 2.0 * mu;

    struct StressSample {
        pos_m: Vec3,
        cell_h: f64,
        stress: [f64; 6],
    }

    // 9a. Sample Cauchy stress at solid Gauss points (`phi <= 0`, B-bar centroid vol + 2x2x2 dev)
    let gauss_samples_nested: Vec<Vec<StressSample>> = cells
        .par_iter()
        .map(|c| {
            if c.vol_fraction < 0.25 {
                return Vec::new();
            }
            let mut local = Vec::with_capacity(8);
            let inv_j = 2.0 / c.size_m;
            let mut t_elem = 0.0_f64;
            let (_, dn0_ref) = hex_shape(0.0, 0.0, 0.0);
            let mut tr_cent = 0.0_f64;
            for a in 0..8 {
                let ni = c.nodes[a];
                t_elem += 0.125 * nodal_temp_k[ni];
                tr_cent += (dn0_ref[a][0] * nodal_disp_m[ni][0]
                    + dn0_ref[a][1] * nodal_disp_m[ni][1]
                    + dn0_ref[a][2] * nodal_disp_m[ni][2])
                    * inv_j;
            }
            let k_bulk = lambda + (2.0 / 3.0) * mu;
            let eps_th = if cfg.couple_thermal_strain {
                cfg.thermal_expansion_per_k * (t_elem - cfg.reference_temp_k)
            } else {
                0.0
            };
            let sigma_vol = k_bulk * (tr_cent - 3.0 * eps_th);

            for &xi in &GAUSS_1D_2PT {
                for &eta in &GAUSS_1D_2PT {
                    for &zeta in &GAUSS_1D_2PT {
                        let gp = c.center_m
                            + Vec3::new(
                                (0.5 * xi * c.size_m) as f32,
                                (0.5 * eta * c.size_m) as f32,
                                (0.5 * zeta * c.size_m) as f32,
                            );
                        if f64::from(field.sample(gp)) > 0.0 {
                            continue;
                        }
                        let (_, dn_ref) = hex_shape(xi, eta, zeta);
                        let mut exx = 0.0_f64;
                        let mut eyy = 0.0_f64;
                        let mut ezz = 0.0_f64;
                        let mut gxy = 0.0_f64;
                        let mut gyz = 0.0_f64;
                        let mut gxz = 0.0_f64;
                        for a in 0..8 {
                            let ni = c.nodes[a];
                            let dux = dn_ref[a][0] * inv_j;
                            let duy = dn_ref[a][1] * inv_j;
                            let duz = dn_ref[a][2] * inv_j;
                            let ux = nodal_disp_m[ni][0];
                            let uy = nodal_disp_m[ni][1];
                            let uz = nodal_disp_m[ni][2];
                            exx += dux * ux;
                            eyy += duy * uy;
                            ezz += duz * uz;
                            gxy += dux * uy + duy * ux;
                            gyz += duy * uz + duz * uy;
                            gxz += dux * uz + duz * ux;
                        }
                        let tr_local = exx + eyy + ezz;
                        let cell_stress = if let Some(ref ord) = cfg.orthotropic {
                            let d_mat = cylindrical_orthotropic_d_matrix(ord, c.center_m);
                            let e_vec = [
                                exx - eps_th,
                                eyy - eps_th,
                                ezz - eps_th,
                                gxy,
                                gyz,
                                gxz,
                            ];
                            let mut s_out = [0.0_f64; 6];
                            for row in 0..6 {
                                let mut acc = 0.0_f64;
                                for col in 0..6 {
                                    acc += d_mat[row][col] * e_vec[col];
                                }
                                s_out[row] = acc;
                            }
                            s_out
                        } else {
                            let edev_x = exx - tr_local / 3.0;
                            let edev_y = eyy - tr_local / 3.0;
                            let edev_z = ezz - tr_local / 3.0;
                            [
                                sigma_vol + two_mu * edev_x,
                                sigma_vol + two_mu * edev_y,
                                sigma_vol + two_mu * edev_z,
                                mu * gxy,
                                mu * gyz,
                                mu * gxz,
                            ]
                        };
                        local.push(StressSample {
                            pos_m: gp,
                            cell_h: c.size_m,
                            stress: cell_stress,
                        });
                    }
                }
            }
            local
        })
        .collect();

    let mut samples: Vec<StressSample> = Vec::with_capacity(cells.len() * 4);
    for chunk in gauss_samples_nested {
        samples.extend(chunk);
    }

    // Spatial bin lookup keyed on finest cell size so patches stay ultra-local (~1.7*h_fine)
    let bin_h = h_fine;
    let patch_r = 1.75 * h_fine;
    let patch_r2 = patch_r * patch_r;
    let mut sample_bins: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (si, sp) in samples.iter().enumerate() {
        let bx = (f64::from(sp.pos_m.x) / bin_h).floor() as i32;
        let by = (f64::from(sp.pos_m.y) / bin_h).floor() as i32;
        let bz = (f64::from(sp.pos_m.z) / bin_h).floor() as i32;
        sample_bins.entry((bx, by, bz)).or_default().push(si);
    }

    let evaluate_spr_von_mises = |pt: Vec3| -> f64 {
        let bx = (f64::from(pt.x) / bin_h).floor() as i32;
        let by = (f64::from(pt.y) / bin_h).floor() as i32;
        let bz = (f64::from(pt.z) / bin_h).floor() as i32;

        let mut nearby = Vec::with_capacity(32);
        for dx in -2..=2 {
            for dy in -2..=2 {
                for dz in -2..=2 {
                    if let Some(list) = sample_bins.get(&(bx + dx, by + dy, bz + dz)) {
                        for &si in list {
                            let d2 = f64::from((samples[si].pos_m - pt).length_squared());
                            if d2 <= patch_r2 {
                                nearby.push((si, d2));
                            }
                        }
                    }
                }
            }
        }
        if nearby.is_empty() {
            return 0.0;
        }

        let sig = if nearby.len() >= 8 {
            let mut a = [[0.0_f64; 4]; 4];
            let mut b_comp = [[0.0_f64; 4]; 6];
            for &(si, d2) in &nearby {
                let sp = &samples[si];
                let w = 1.0 / (0.15 + d2 / (bin_h * bin_h));
                let dx = f64::from(sp.pos_m.x - pt.x) / bin_h;
                let dy = f64::from(sp.pos_m.y - pt.y) / bin_h;
                let dz = f64::from(sp.pos_m.z - pt.z) / bin_h;
                let pvec = [1.0, dx, dy, dz];
                let _ = sp.cell_h;
                for r in 0..4 {
                    for col in 0..4 {
                        a[r][col] += w * pvec[r] * pvec[col];
                    }
                    for comp in 0..6 {
                        b_comp[comp][r] += w * pvec[r] * sp.stress[comp];
                    }
                }
            }
            // Small ridge on linear gradient slopes avoids ill-conditioned thin-shell patches
            for (d, row) in a.iter_mut().enumerate().skip(1) {
                row[d] += 1.0e-3;
            }
            let mut out_s = [0.0_f64; 6];
            let mut ok = true;
            for comp in 0..6 {
                if let Some(sol) = solve_4x4(a, b_comp[comp]) {
                    out_s[comp] = sol[0];
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                out_s
            } else {
                let mut wsum = 0.0_f64;
                let mut avg = [0.0_f64; 6];
                for &(si, d2) in &nearby {
                    let w = 1.0 / (0.15 + d2 / (bin_h * bin_h));
                    wsum += w;
                    for comp in 0..6 {
                        avg[comp] += w * samples[si].stress[comp];
                    }
                }
                if wsum > 0.0 {
                    for v in &mut avg {
                        *v /= wsum;
                    }
                }
                avg
            }
        } else {
            let mut wsum = 0.0_f64;
            let mut avg = [0.0_f64; 6];
            for &(si, d2) in &nearby {
                let w = 1.0 / (0.15 + d2 / (bin_h * bin_h));
                wsum += w;
                for comp in 0..6 {
                    avg[comp] += w * samples[si].stress[comp];
                }
            }
            if wsum > 0.0 {
                for v in &mut avg {
                    *v /= wsum;
                }
            }
            avg
        };

        let sxx = sig[0];
        let syy = sig[1];
        let szz = sig[2];
        let sxy = sig[3];
        let syz = sig[4];
        let sxz = sig[5];
        let vm2 = 0.5 * ((sxx - syy).powi(2) + (syy - szz).powi(2) + (szz - sxx).powi(2))
            + 3.0 * (sxy * sxy + syz * syz + sxz * sxz);
        vm2.max(0.0).sqrt()
    };

    let nodal_s_vm_pa: Vec<f64> = node_coords_m
        .par_iter()
        .map(|&p| evaluate_spr_von_mises(Vec3::from_array(p)))
        .collect();

    let surf_vm: Vec<f64> = boundary_tris
        .par_iter()
        .map(|bt| evaluate_spr_von_mises(bt.centroid_m))
        .collect();

    let mut solid_vms: Vec<f64> = Vec::with_capacity(n_nodes + surf_vm.len());
    for (ni, &p) in node_coords_m.iter().enumerate() {
        if f64::from(field.sample(Vec3::from_array(p))) <= 0.15 * h_fine {
            solid_vms.push(nodal_s_vm_pa[ni]);
        }
    }
    solid_vms.extend_from_slice(&surf_vm);
    solid_vms.sort_by(|a, b| a.total_cmp(b));

    let s_vm_max_pa = solid_vms.last().copied().unwrap_or(0.0);
    let p99_idx = ((0.99 * (solid_vms.len().saturating_sub(1) as f64)).round() as usize)
        .min(solid_vms.len().saturating_sub(1));
    let s_vm_p99_pa = solid_vms.get(p99_idx).copied().unwrap_or(0.0);

    let structural_elapsed_ms = t_struct.elapsed().as_secs_f64() * 1.0e3;
    let hex_cells: Vec<[usize; 8]> = cells.iter().map(|c| c.nodes).collect();
    let cell_vol_fractions: Vec<f32> = cells.iter().map(|c| c.vol_fraction as f32).collect();

    VoxelFemSolutionData {
        cell_count: cells.len(),
        full_cell_count,
        cut_cell_count,
        node_count: n_nodes,
        free_dof_count,
        hanging_node_count,
        surface_tri_count: boundary_tris.len(),
        base_cell_size_mm: h_base_mm,
        fine_cell_size_mm: (h_fine * 1.0e3) as f32,
        solid_volume_m3,
        min_temp_k,
        max_temp_k,
        temp_history_k,
        s_vm_max_pa,
        s_vm_p99_pa,
        max_displacement_m,
        max_radial_deflection_m,
        thermal_pcg_iters,
        structural_pcg_iters: structural_iters,
        thermal_converged,
        structural_converged,
        mesh_elapsed_ms,
        thermal_elapsed_ms,
        structural_elapsed_ms,
        total_elapsed_ms: t_total.elapsed().as_secs_f64() * 1.0e3,
        node_coords_m,
        hex_cells,
        cell_vol_fractions,
        nodal_temp_k,
        nodal_disp_m,
        nodal_s_vm_pa,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use polecat_gk::csg::Subtract;
    use polecat_gk::primitives::{Cylinder, SdfNode};
    use polecat_gk::sparse_grid::SparseFieldData;

    use super::*;

    #[test]
    fn orthotropic_hoop_stiffening_reduces_radial_deflection() {
        let pipe = Subtract {
            a: Arc::new(Cylinder {
                radius: 0.016,
                half_height: 0.016,
            }),
            b: Arc::new(Cylinder {
                radius: 0.012,
                half_height: 0.020,
            }),
        };
        let field = SparseFieldData::from_sdf_fn(
            |p| pipe.distance(p),
            Vec3::new(-0.020, -0.020, -0.020),
            Vec3::new(0.020, 0.020, 0.020),
            2.0,
            1.0,
        );
        let iso_cfg = VoxelFemConfig {
            youngs_modulus_pa: 1.0e11,
            poisson_ratio: 0.30,
            thermal_conductivity_w_mk: 10.0,
            specific_heat_j_kgk: 500.0,
            density_kg_m3: 2650.0,
            thermal_expansion_per_k: 6.4e-6,
            reference_temp_k: 293.15,
            initial_temp_k: 293.15,
            solve_thermal: false,
            couple_thermal_strain: false,
            transient_duration_s: 0.0,
            transient_steps: 0,
            base_cell_size_mm: Some(4.0),
            octree_levels: 0,
            sub_voxel_div: 2,
            hot_wall_htc_w_m2k: 100.0,
            hot_wall_temp_k: 293.15,
            coolant_htc_w_m2k: 100.0,
            coolant_temp_k: 293.15,
            coolant_pressure_pa: 0.0,
            ambient_htc_w_m2k: 25.0,
            ambient_temp_k: 293.15,
            chamber_pressure_pa: 1.0e7,
            insulate_axial_ends: true,
            apply_pressure_to_axial_caps: false,
            hot_wall_r_max_zr_mm: Vec::new(),
            outer_wall_r_min_zr_mm: Vec::new(),
            hot_htc_z_w_m2k: Vec::new(),
            hot_temp_z_k: Vec::new(),
            pressure_z_pa: Vec::new(),
            fix_mode: FixConstraintMode::ClampedZMin,
            orthotropic: None,
            anisotropic_conductivity: None,
            coolant_htc_z_w_m2k: Vec::new(),
            coolant_temp_z_k: Vec::new(),
            pcg_tol: 1.0e-7,
            max_pcg_iters: 2000,
        };
        let mut ortho_cfg = iso_cfg.clone();
        ortho_cfg.orthotropic = Some(OrthotropicElasticity {
            e_r_pa: 0.40e11,
            e_theta_pa: 2.20e11, // Stiff carbon hoop overwrap
            e_z_pa: 0.55e11,
            nu_rt: 0.22,
            nu_rz: 0.25,
            nu_tz: 0.16,
            g_rt_pa: 0.14e11,
            g_rz_pa: 0.14e11,
            g_tz_pa: 0.16e11,
        });

        let sol_iso = solve_voxel_fem(&field, &iso_cfg);
        let sol_ortho = solve_voxel_fem(&field, &ortho_cfg);
        assert!(sol_iso.structural_converged);
        assert!(sol_ortho.structural_converged);
        assert!(
            sol_ortho.max_radial_deflection_m < sol_iso.max_radial_deflection_m,
            "ortho={} iso={}",
            sol_ortho.max_radial_deflection_m,
            sol_iso.max_radial_deflection_m
        );
    }

    #[test]
    fn anisotropic_conductivity_alters_steady_wall_temperature() {
        let pipe = Subtract {
            a: Arc::new(Cylinder {
                radius: 0.018,
                half_height: 0.020,
            }),
            b: Arc::new(Cylinder {
                radius: 0.011,
                half_height: 0.024,
            }),
        };
        let field = SparseFieldData::from_sdf_fn(
            |p| pipe.distance(p),
            Vec3::new(-0.022, -0.022, -0.024),
            Vec3::new(0.022, 0.022, 0.024),
            2.0,
            1.0,
        );
        let iso_cfg = VoxelFemConfig {
            youngs_modulus_pa: 1.2e11,
            poisson_ratio: 0.34,
            thermal_conductivity_w_mk: 315.0,
            specific_heat_j_kgk: 385.0,
            density_kg_m3: 8900.0,
            thermal_expansion_per_k: 1.7e-5,
            reference_temp_k: 293.15,
            initial_temp_k: 350.0,
            solve_thermal: true,
            couple_thermal_strain: false,
            transient_duration_s: 0.0,
            transient_steps: 0,
            base_cell_size_mm: Some(4.0),
            octree_levels: 0,
            sub_voxel_div: 2,
            hot_wall_htc_w_m2k: 15000.0,
            hot_wall_temp_k: 2600.0,
            coolant_htc_w_m2k: 25000.0,
            coolant_temp_k: 320.0,
            coolant_pressure_pa: 0.0,
            ambient_htc_w_m2k: 4500.0,
            ambient_temp_k: 310.0,
            chamber_pressure_pa: 3.5e6,
            insulate_axial_ends: true,
            apply_pressure_to_axial_caps: false,
            hot_wall_r_max_zr_mm: Vec::new(),
            outer_wall_r_min_zr_mm: Vec::new(),
            hot_htc_z_w_m2k: Vec::new(),
            hot_temp_z_k: Vec::new(),
            pressure_z_pa: Vec::new(),
            fix_mode: FixConstraintMode::ClampedZMin,
            orthotropic: None,
            anisotropic_conductivity: None,
            coolant_htc_z_w_m2k: Vec::new(),
            coolant_temp_z_k: Vec::new(),
            pcg_tol: 1.0e-7,
            max_pcg_iters: 2000,
        };
        let mut low_radial_k = iso_cfg.clone();
        low_radial_k.anisotropic_conductivity = Some(AnisotropicConductivity {
            k_r_w_mk: 45.0,
            k_theta_w_mk: 315.0,
            k_z_w_mk: 315.0,
        });

        let sol_iso = solve_voxel_fem(&field, &iso_cfg);
        let sol_low = solve_voxel_fem(&field, &low_radial_k);
        assert!(sol_iso.thermal_converged);
        assert!(sol_low.thermal_converged);
        assert!(
            sol_low.max_temp_k > sol_iso.max_temp_k + 15.0,
            "low_k_r maxT={} iso maxT={}",
            sol_low.max_temp_k,
            sol_iso.max_temp_k
        );
    }
}
