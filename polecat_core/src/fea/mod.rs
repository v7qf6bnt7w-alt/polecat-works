pub mod voxel_fem;

use std::path::PathBuf;

use pyo3::prelude::*;

use crate::fea::voxel_fem::{
    FixConstraintMode, VoxelFemConfig, VoxelFemSolutionData, solve_voxel_fem,
};
use crate::geom::PySparseField;

/// Solved octree cut-voxel Finite Cell 3D thermal & thermo-elastic FEA solution.
#[pyclass(name = "VoxelFemSolution", frozen)]
#[derive(Clone)]
pub struct PyVoxelFemSolution {
    inner: VoxelFemSolutionData,
}

#[pymethods]
impl PyVoxelFemSolution {
    #[getter]
    pub fn cell_count(&self) -> usize {
        self.inner.cell_count
    }

    #[getter]
    pub fn full_cell_count(&self) -> usize {
        self.inner.full_cell_count
    }

    #[getter]
    pub fn cut_cell_count(&self) -> usize {
        self.inner.cut_cell_count
    }

    #[getter]
    pub fn node_count(&self) -> usize {
        self.inner.node_count
    }

    #[getter]
    pub fn free_dof_count(&self) -> usize {
        self.inner.free_dof_count
    }

    #[getter]
    pub fn hanging_node_count(&self) -> usize {
        self.inner.hanging_node_count
    }

    #[getter]
    pub fn surface_tri_count(&self) -> usize {
        self.inner.surface_tri_count
    }

    #[getter]
    pub fn base_cell_size_mm(&self) -> f32 {
        self.inner.base_cell_size_mm
    }

    #[getter]
    pub fn fine_cell_size_mm(&self) -> f32 {
        self.inner.fine_cell_size_mm
    }

    #[getter]
    pub fn solid_volume_m3(&self) -> f64 {
        self.inner.solid_volume_m3
    }

    #[getter]
    pub fn min_temp_k(&self) -> f64 {
        self.inner.min_temp_k
    }

    #[getter]
    pub fn max_temp_k(&self) -> f64 {
        self.inner.max_temp_k
    }

    #[getter]
    pub fn temp_history_k(&self) -> Vec<(f64, f64)> {
        self.inner.temp_history_k.clone()
    }

    #[getter]
    pub fn s_vm_max_pa(&self) -> f64 {
        self.inner.s_vm_max_pa
    }

    #[getter]
    pub fn s_vm_p99_pa(&self) -> f64 {
        self.inner.s_vm_p99_pa
    }

    #[getter]
    pub fn max_displacement_m(&self) -> f64 {
        self.inner.max_displacement_m
    }

    #[getter]
    pub fn max_radial_deflection_m(&self) -> f64 {
        self.inner.max_radial_deflection_m
    }

    #[getter]
    pub fn thermal_pcg_iters(&self) -> usize {
        self.inner.thermal_pcg_iters
    }

    #[getter]
    pub fn structural_pcg_iters(&self) -> usize {
        self.inner.structural_pcg_iters
    }

    #[getter]
    pub fn thermal_converged(&self) -> bool {
        self.inner.thermal_converged
    }

    #[getter]
    pub fn structural_converged(&self) -> bool {
        self.inner.structural_converged
    }

    #[getter]
    pub fn mesh_elapsed_ms(&self) -> f64 {
        self.inner.mesh_elapsed_ms
    }

    #[getter]
    pub fn thermal_elapsed_ms(&self) -> f64 {
        self.inner.thermal_elapsed_ms
    }

    #[getter]
    pub fn structural_elapsed_ms(&self) -> f64 {
        self.inner.structural_elapsed_ms
    }

    #[getter]
    pub fn total_elapsed_ms(&self) -> f64 {
        self.inner.total_elapsed_ms
    }

    #[getter]
    pub fn nodal_temp_k(&self) -> Vec<f64> {
        self.inner.nodal_temp_k.clone()
    }

    #[getter]
    pub fn nodal_s_vm_pa(&self) -> Vec<f64> {
        self.inner.nodal_s_vm_pa.clone()
    }

    #[getter]
    pub fn nodal_disp_m(&self) -> Vec<[f64; 3]> {
        self.inner.nodal_disp_m.clone()
    }

    pub fn to_vtk(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.to_vtk_string())
    }

    pub fn export_vtk(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        let vtk = py.detach(|| self.inner.to_vtk_string());
        std::fs::write(&path, &vtk)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(vtk.len())
    }
}

/// Run the native Rust octree cut-voxel Finite Cell 3D thermal & thermo-elastic FEA solver.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    field,
    *,
    youngs_modulus_pa=68.9e9,
    poisson_ratio=0.33,
    thermal_conductivity_w_mk=167.0,
    specific_heat_j_kgk=896.0,
    density_kg_m3=2700.0,
    thermal_expansion_per_k=2.36e-5,
    reference_temp_k=293.15,
    initial_temp_k=293.15,
    solve_thermal=true,
    couple_thermal_strain=true,
    transient_duration_s=0.0,
    transient_steps=0,
    base_cell_size_mm=None,
    octree_levels=1,
    sub_voxel_div=3,
    hot_wall_htc_w_m2k=3500.0,
    hot_wall_temp_k=1400.0,
    coolant_htc_w_m2k=12000.0,
    coolant_temp_k=320.0,
    coolant_pressure_pa=0.0,
    ambient_htc_w_m2k=25.0,
    ambient_temp_k=293.15,
    chamber_pressure_pa=5.0e6,
    insulate_axial_ends=true,
    apply_pressure_to_axial_caps=false,
    hot_wall_r_max_zr_mm=Vec::new(),
    outer_wall_r_min_zr_mm=Vec::new(),
    hot_htc_z_w_m2k=Vec::new(),
    hot_temp_z_k=Vec::new(),
    pressure_z_pa=Vec::new(),
    fix_mode="clamped_z_min",
    pcg_tol=1.0e-7,
    max_pcg_iters=4000,
))]
pub fn solve_native_voxel_fem(
    py: Python<'_>,
    field: &PySparseField,
    youngs_modulus_pa: f64,
    poisson_ratio: f64,
    thermal_conductivity_w_mk: f64,
    specific_heat_j_kgk: f64,
    density_kg_m3: f64,
    thermal_expansion_per_k: f64,
    reference_temp_k: f64,
    initial_temp_k: f64,
    solve_thermal: bool,
    couple_thermal_strain: bool,
    transient_duration_s: f64,
    transient_steps: usize,
    base_cell_size_mm: Option<f32>,
    octree_levels: usize,
    sub_voxel_div: usize,
    hot_wall_htc_w_m2k: f64,
    hot_wall_temp_k: f64,
    coolant_htc_w_m2k: f64,
    coolant_temp_k: f64,
    coolant_pressure_pa: f64,
    ambient_htc_w_m2k: f64,
    ambient_temp_k: f64,
    chamber_pressure_pa: f64,
    insulate_axial_ends: bool,
    apply_pressure_to_axial_caps: bool,
    hot_wall_r_max_zr_mm: Vec<(f32, f32)>,
    outer_wall_r_min_zr_mm: Vec<(f32, f32)>,
    hot_htc_z_w_m2k: Vec<(f32, f32)>,
    hot_temp_z_k: Vec<(f32, f32)>,
    pressure_z_pa: Vec<(f32, f32)>,
    fix_mode: &str,
    pcg_tol: f64,
    max_pcg_iters: usize,
) -> PyResult<PyVoxelFemSolution> {
    let parsed_fix = FixConstraintMode::parse(fix_mode)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let cfg = VoxelFemConfig {
        youngs_modulus_pa,
        poisson_ratio,
        thermal_conductivity_w_mk,
        specific_heat_j_kgk,
        density_kg_m3,
        thermal_expansion_per_k,
        reference_temp_k,
        initial_temp_k,
        solve_thermal,
        couple_thermal_strain,
        transient_duration_s,
        transient_steps,
        base_cell_size_mm,
        octree_levels,
        sub_voxel_div,
        hot_wall_htc_w_m2k,
        hot_wall_temp_k,
        coolant_htc_w_m2k,
        coolant_temp_k,
        coolant_pressure_pa,
        ambient_htc_w_m2k,
        ambient_temp_k,
        chamber_pressure_pa,
        insulate_axial_ends,
        apply_pressure_to_axial_caps,
        hot_wall_r_max_zr_mm,
        outer_wall_r_min_zr_mm,
        hot_htc_z_w_m2k,
        hot_temp_z_k,
        pressure_z_pa,
        fix_mode: parsed_fix,
        pcg_tol,
        max_pcg_iters,
    };
    let sol = py.detach(|| solve_voxel_fem(&field.inner, &cfg));
    Ok(PyVoxelFemSolution { inner: sol })
}
