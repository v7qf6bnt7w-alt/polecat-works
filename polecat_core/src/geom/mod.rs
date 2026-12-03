pub mod aerospace_fields;
pub mod csg;
pub mod dfm_field;
pub mod diff;
pub mod dual_contour;
pub mod eikonal;
pub mod metrology;
pub mod primitives;
pub mod sparse_grid;

use crate::geom::aerospace_fields::{
    HelicalChannelConfig, HelicalChannelField, LatticeField, TpmsConfig, TpmsField, TpmsType,
};
use crate::geom::csg::{
    Intersect, Shell, SmoothBlendMode, SmoothSubtract, SmoothUnion, Subtract, Union,
};
use crate::geom::dfm_field::{
    SdfDfmReportData, analyze_sparse_field_dfm, compute_vertex_overhang_severity,
};
use crate::geom::diff::{SdfDiffReportData, compute_sdf_diff};
use crate::geom::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use crate::geom::eikonal::{
    hollow_body, mean_surface_gradient_norm, offset_shell, reinitialize_eikonal,
};
use crate::geom::metrology::{
    MetrologyReportData, ORingGlandInput, align_scan_to_sdf_impl, build_as_built_sparse_field,
    load_scan_points_from_file,
};
use crate::geom::primitives::{
    BoxPrimitive, Capsule, ConeFrustum, Cylinder, ProfileInterpolation, RevolvedProfile, SdfNode,
    Sphere, Torus, TransformedSdf,
};
use crate::geom::sparse_grid::{BRICK_DIM, DEFAULT_VOXEL_SIZE_MM, SparseFieldData, linear_idx};
use glam::{EulerRot, Mat4, Quat, Vec3};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;

fn parse_interp(mode: &str) -> PyResult<ProfileInterpolation> {
    match mode.to_ascii_lowercase().as_str() {
        "linear" => Ok(ProfileInterpolation::Linear),
        "cubic" | "cubic_spline" | "cubicspline" => Ok(ProfileInterpolation::CubicSpline),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown interpolation '{mode}', expected 'linear' or 'cubic'"
        ))),
    }
}

fn parse_blend_mode(mode: &str) -> PyResult<SmoothBlendMode> {
    match mode.to_ascii_lowercase().as_str() {
        "poly" | "polynomial" => Ok(SmoothBlendMode::Polynomial),
        "exp" | "exponential" => Ok(SmoothBlendMode::Exponential),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown blend mode '{mode}', expected 'polynomial' or 'exponential'"
        ))),
    }
}

fn parse_tpms_type(kind: &str) -> PyResult<TpmsType> {
    match kind.to_ascii_lowercase().as_str() {
        "gyroid" => Ok(TpmsType::Gyroid),
        "schwarz_d" | "schwarzd" | "diamond" | "schwarz-d" => Ok(TpmsType::SchwarzD),
        "split_p" | "splitp" | "split-p" => Ok(TpmsType::SplitP),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown TPMS type '{kind}', expected 'gyroid', 'schwarz_d', or 'split_p'"
        ))),
    }
}

/// Composable 3D Signed Distance Field AST node exposed cleanly to Python.
#[pyclass(name = "SdfNode")]
#[derive(Clone)]
pub struct PySdfNode {
    pub inner: Arc<dyn SdfNode>,
}

#[pymethods]
impl PySdfNode {
    #[staticmethod]
    pub fn sphere(radius_m: f32) -> Self {
        Self {
            inner: Arc::new(Sphere { radius: radius_m }),
        }
    }

    #[staticmethod]
    pub fn box_primitive(size_x_m: f32, size_y_m: f32, size_z_m: f32) -> Self {
        Self {
            inner: Arc::new(BoxPrimitive {
                half_extents: 0.5 * Vec3::new(size_x_m, size_y_m, size_z_m).abs(),
            }),
        }
    }

    #[staticmethod]
    pub fn cylinder(radius_m: f32, height_m: f32) -> Self {
        Self {
            inner: Arc::new(Cylinder {
                radius: radius_m,
                half_height: 0.5 * height_m,
            }),
        }
    }

    #[staticmethod]
    pub fn cone_frustum(r_bottom_m: f32, r_top_m: f32, height_m: f32) -> Self {
        Self {
            inner: Arc::new(ConeFrustum {
                r_bottom: r_bottom_m,
                r_top: r_top_m,
                half_height: 0.5 * height_m,
            }),
        }
    }

    #[staticmethod]
    pub fn torus(major_radius_m: f32, minor_radius_m: f32) -> Self {
        Self {
            inner: Arc::new(Torus {
                major_radius: major_radius_m,
                minor_radius: minor_radius_m,
            }),
        }
    }

    #[staticmethod]
    pub fn capsule(a: [f32; 3], b: [f32; 3], radius_m: f32) -> Self {
        Self {
            inner: Arc::new(Capsule {
                a: Vec3::from_array(a),
                b: Vec3::from_array(b),
                radius: radius_m,
            }),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (axial_coords_m, radial_coords_m, wall_thickness_m=None, interpolation="cubic", axis_is_x=false))]
    pub fn revolved_profile(
        axial_coords_m: Vec<f32>,
        radial_coords_m: Vec<f32>,
        wall_thickness_m: Option<f32>,
        interpolation: &str,
        axis_is_x: bool,
    ) -> PyResult<Self> {
        if axial_coords_m.len() < 2 || axial_coords_m.len() != radial_coords_m.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "axial_coords_m and radial_coords_m must match in length (>= 2)",
            ));
        }
        let interp = parse_interp(interpolation)?;
        Ok(Self {
            inner: Arc::new(RevolvedProfile::new(
                &axial_coords_m,
                &radial_coords_m,
                wall_thickness_m,
                interp,
                axis_is_x,
            )),
        })
    }

    pub fn translate(&self, dx: f32, dy: f32, dz: f32) -> Self {
        let mat = Mat4::from_translation(Vec3::new(dx, dy, dz));
        Self {
            inner: Arc::new(TransformedSdf::new(Arc::clone(&self.inner), mat)),
        }
    }

    pub fn rotate_xyz(&self, rx_rad: f32, ry_rad: f32, rz_rad: f32) -> Self {
        let rot = Quat::from_euler(EulerRot::XYZ, rx_rad, ry_rad, rz_rad);
        let mat = Mat4::from_quat(rot);
        Self {
            inner: Arc::new(TransformedSdf::new(Arc::clone(&self.inner), mat)),
        }
    }

    /// Apply a row-major 4x4 affine matrix (`16` floats) via `glam::Mat4`.
    pub fn transform_mat4(&self, row_major_16: [f32; 16]) -> Self {
        let mat = Mat4::from_cols_array(&row_major_16).transpose();
        Self {
            inner: Arc::new(TransformedSdf::new(Arc::clone(&self.inner), mat)),
        }
    }

    pub fn union(&self, other: &Self) -> Self {
        Self {
            inner: Arc::new(Union {
                a: Arc::clone(&self.inner),
                b: Arc::clone(&other.inner),
            }),
        }
    }

    pub fn subtract(&self, other: &Self) -> Self {
        Self {
            inner: Arc::new(Subtract {
                a: Arc::clone(&self.inner),
                b: Arc::clone(&other.inner),
            }),
        }
    }

    pub fn intersect(&self, other: &Self) -> Self {
        Self {
            inner: Arc::new(Intersect {
                a: Arc::clone(&self.inner),
                b: Arc::clone(&other.inner),
            }),
        }
    }

    pub fn shell(&self, wall_thickness_m: f32) -> Self {
        Self {
            inner: Arc::new(Shell {
                child: Arc::clone(&self.inner),
                half_thickness: 0.5 * wall_thickness_m,
            }),
        }
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_union(&self, other: &Self, k_m: f32, mode: &str) -> PyResult<Self> {
        let blend_mode = parse_blend_mode(mode)?;
        Ok(Self {
            inner: Arc::new(SmoothUnion {
                a: Arc::clone(&self.inner),
                b: Arc::clone(&other.inner),
                k: k_m,
                mode: blend_mode,
            }),
        })
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_subtract(&self, other: &Self, k_m: f32, mode: &str) -> PyResult<Self> {
        let blend_mode = parse_blend_mode(mode)?;
        Ok(Self {
            inner: Arc::new(SmoothSubtract {
                a: Arc::clone(&self.inner),
                b: Arc::clone(&other.inner),
                k: k_m,
                mode: blend_mode,
            }),
        })
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    pub fn sample_points(&self, py: Python<'_>, points: Vec<[f32; 3]>) -> Vec<f32> {
        let node = Arc::clone(&self.inner);
        py.detach(move || {
            points
                .into_par_iter()
                .map(|p| node.distance(Vec3::from_array(p)))
                .collect()
        })
    }
}

/// Sparse narrow-band 8x8x8 SDF brick grid exposed cleanly to Python.
#[pyclass(name = "SparseField")]
pub struct PySparseField {
    pub inner: SparseFieldData,
}

#[pymethods]
impl PySparseField {
    #[staticmethod]
    #[pyo3(signature = (node, voxel_size_mm=DEFAULT_VOXEL_SIZE_MM, padding_voxels=4.0, bounds_min=None, bounds_max=None))]
    pub fn from_sdf(
        py: Python<'_>,
        node: &PySdfNode,
        voxel_size_mm: f32,
        padding_voxels: f32,
        bounds_min: Option<[f32; 3]>,
        bounds_max: Option<[f32; 3]>,
    ) -> Self {
        let (auto_lo, auto_hi) = node.inner.bounds();
        let pad = padding_voxels.max(3.5) * voxel_size_mm.max(0.01) * 1.0e-3;
        let lo = bounds_min
            .map(Vec3::from_array)
            .unwrap_or_else(|| auto_lo - Vec3::splat(pad));
        let hi = bounds_max
            .map(Vec3::from_array)
            .unwrap_or_else(|| auto_hi + Vec3::splat(pad));
        let sdf = Arc::clone(&node.inner);
        let lip = sdf.lipschitz();

        let data = py.detach(move || {
            SparseFieldData::from_sdf_fn(|p| sdf.distance(p), lo, hi, voxel_size_mm, lip)
        });
        Self { inner: data }
    }

    #[getter]
    pub fn voxel_size_mm(&self) -> f32 {
        self.inner.voxel_size_mm
    }

    #[getter]
    pub fn voxel_size_m(&self) -> f32 {
        self.inner.voxel_size_m
    }

    #[getter]
    pub fn narrow_band_m(&self) -> f32 {
        self.inner.narrow_band_m
    }

    #[getter]
    pub fn active_brick_count(&self) -> usize {
        self.inner.active_brick_count()
    }

    #[getter]
    pub fn interior_brick_count(&self) -> usize {
        self.inner.interior_brick_count
    }

    #[getter]
    pub fn total_domain_bricks(&self) -> usize {
        self.inner.total_domain_bricks
    }

    #[getter]
    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    #[getter]
    pub fn dense_equivalent_bytes(&self) -> usize {
        self.inner.dense_equivalent_bytes()
    }

    #[getter]
    pub fn compression_ratio(&self) -> f64 {
        let m = self.inner.memory_bytes().max(1) as f64;
        (self.inner.dense_equivalent_bytes() as f64) / m
    }

    #[getter]
    pub fn build_elapsed_ms(&self) -> f64 {
        self.inner.build_elapsed_ms
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (
            self.inner.bbox_min_m.to_array(),
            self.inner.bbox_max_m.to_array(),
        )
    }

    pub fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.sample(Vec3::new(x, y, z))
    }

    pub fn gradient(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        self.inner.gradient(Vec3::new(x, y, z)).to_array()
    }

    pub fn estimate_volume_m3(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.estimate_volume_m3())
    }

    pub fn mean_surface_gradient_norm(&self, py: Python<'_>) -> f64 {
        py.detach(|| mean_surface_gradient_norm(&self.inner))
    }

    #[pyo3(signature = (max_iters=4))]
    pub fn reinitialize_eikonal(&self, py: Python<'_>, max_iters: usize) -> Self {
        let next = py.detach(|| reinitialize_eikonal(&self.inner, max_iters));
        Self { inner: next }
    }

    pub fn offset_shell(&self, py: Python<'_>, delta_mm: f32) -> Self {
        let next = py.detach(|| offset_shell(&self.inner, delta_mm));
        Self { inner: next }
    }

    pub fn hollow_body(&self, py: Python<'_>, wall_thickness_mm: f32) -> Self {
        let next = py.detach(|| hollow_body(&self.inner, wall_thickness_mm));
        Self { inner: next }
    }

    pub fn extract_mesh(&self, py: Python<'_>) -> PyExtractedMesh {
        let mesh = py.detach(|| extract_dual_contouring_mesh(&self.inner));
        PyExtractedMesh { inner: mesh }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        layer_height_mm=0.05,
        hatch_spacing_mm=0.11,
        beam_offset_mm=0.05,
        contour_count=2,
        hatch_rotation_deg=67.0,
        grid_step_mm=None,
        z_min_mm=None,
        z_max_mm=None,
        max_layers=None,
    ))]
    pub fn slice_lpbf(
        &self,
        py: Python<'_>,
        layer_height_mm: f32,
        hatch_spacing_mm: f32,
        beam_offset_mm: f32,
        contour_count: usize,
        hatch_rotation_deg: f32,
        grid_step_mm: Option<f32>,
        z_min_mm: Option<f32>,
        z_max_mm: Option<f32>,
        max_layers: Option<usize>,
    ) -> crate::cam::PyLpbfSliceStack {
        crate::cam::slice_sparse_field_for_lpbf(
            py,
            self,
            layer_height_mm,
            hatch_spacing_mm,
            beam_offset_mm,
            contour_count,
            hatch_rotation_deg,
            grid_step_mm,
            z_min_mm,
            z_max_mm,
            max_layers,
        )
    }

    #[pyo3(signature = (build_dir=[0.0, 0.0, 1.0], max_overhang_angle_deg=45.0, min_wall_mm=0.70, ignore_bottom_mm=None))]
    pub fn analyze_dfm(
        &self,
        py: Python<'_>,
        build_dir: [f32; 3],
        max_overhang_angle_deg: f32,
        min_wall_mm: f32,
        ignore_bottom_mm: Option<f32>,
    ) -> PySdfDfmReport {
        let report = py.detach(|| {
            analyze_sparse_field_dfm(
                &self.inner,
                Vec3::from_array(build_dir),
                max_overhang_angle_deg,
                min_wall_mm,
                ignore_bottom_mm,
            )
        });
        PySdfDfmReport { inner: report }
    }

    #[pyo3(signature = (other, tolerance_mm=0.05, color_scale_mm=None))]
    pub fn diff_against(
        &self,
        py: Python<'_>,
        other: &PySparseField,
        tolerance_mm: f32,
        color_scale_mm: Option<f32>,
    ) -> PySdfDiffReport {
        let report =
            py.detach(|| compute_sdf_diff(&self.inner, &other.inner, tolerance_mm, color_scale_mm));
        PySdfDiffReport { inner: report }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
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
    pub fn solve_voxel_fem(
        &self,
        py: Python<'_>,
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
    ) -> PyResult<crate::fea::PyVoxelFemSolution> {
        crate::fea::solve_native_voxel_fem(
            py,
            self,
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
            fix_mode,
            pcg_tol,
            max_pcg_iters,
        )
    }

    #[pyo3(signature = (linear_scale=1.0, radial_quadratic_warp=0.0))]
    pub fn warp_values(&self, py: Python<'_>, linear_scale: f32, radial_quadratic_warp: f32) -> Self {
        let next = py.detach(|| {
            let mut cloned = self.inner.clone();
            let h = cloned.voxel_size_m;
            let dim = BRICK_DIM as i32;
            cloned.bricks.par_iter_mut().for_each(|(&coord, brick)| {
                for lx in 0..BRICK_DIM {
                    let x = ((coord[0] * dim + lx as i32) as f32 + 0.5) * h;
                    for ly in 0..BRICK_DIM {
                        let y = ((coord[1] * dim + ly as i32) as f32 + 0.5) * h;
                        let r2 = x * x + y * y;
                        let factor = linear_scale * (1.0 + radial_quadratic_warp * r2).max(0.05);
                        for lz in 0..BRICK_DIM {
                            let idx = linear_idx(lx, ly, lz);
                            brick[idx] *= factor;
                        }
                    }
                }
            });
            cloned
        });
        Self { inner: next }
    }
}

/// Watertight sharp-featured mesh extracted by Dual Contouring with QEF corner solving.
#[pyclass(name = "ExtractedMesh", frozen)]
pub struct PyExtractedMesh {
    inner: ExtractedMeshData,
}

#[pymethods]
impl PyExtractedMesh {
    #[getter]
    pub fn vertex_count(&self) -> usize {
        self.inner.vertex_count()
    }

    #[getter]
    pub fn triangle_count(&self) -> usize {
        self.inner.triangle_count()
    }

    #[getter]
    pub fn quad_count(&self) -> usize {
        self.inner.quad_count()
    }

    #[getter]
    pub fn boundary_edge_count(&self) -> usize {
        self.inner.boundary_edge_count
    }

    #[getter]
    pub fn non_manifold_edge_count(&self) -> usize {
        self.inner.non_manifold_edge_count
    }

    #[getter]
    pub fn euler_characteristic(&self) -> i64 {
        self.inner.euler_characteristic
    }

    #[getter]
    pub fn is_watertight(&self) -> bool {
        self.inner.is_watertight
    }

    #[getter]
    pub fn volume_m3(&self) -> f64 {
        self.inner.volume_m3
    }

    #[getter]
    pub fn surface_area_m2(&self) -> f64 {
        self.inner.surface_area_m2
    }

    #[getter]
    pub fn extract_elapsed_ms(&self) -> f64 {
        self.inner.extract_elapsed_ms
    }

    #[getter]
    pub fn vertices(&self) -> Vec<[f32; 3]> {
        self.inner.vertices.clone()
    }

    #[getter]
    pub fn normals(&self) -> Vec<[f32; 3]> {
        self.inner.normals.clone()
    }

    #[getter]
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.inner.triangles.clone()
    }

    #[getter]
    pub fn quads(&self) -> Vec<[u32; 4]> {
        self.inner.quads.clone()
    }

    pub fn vertices_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut buf = Vec::with_capacity(self.inner.vertices.len() * 12);
        for v in &self.inner.vertices {
            for c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        PyBytes::new(py, &buf)
    }

    pub fn normals_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut buf = Vec::with_capacity(self.inner.normals.len() * 12);
        for n in &self.inner.normals {
            for c in n {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        PyBytes::new(py, &buf)
    }

    pub fn triangles_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut buf = Vec::with_capacity(self.inner.triangles.len() * 12);
        for t in &self.inner.triangles {
            for i in t {
                buf.extend_from_slice(&i.to_le_bytes());
            }
        }
        PyBytes::new(py, &buf)
    }

    pub fn quads_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut buf = Vec::with_capacity(self.inner.quads.len() * 16);
        for q in &self.inner.quads {
            for i in q {
                buf.extend_from_slice(&i.to_le_bytes());
            }
        }
        PyBytes::new(py, &buf)
    }

    pub fn to_stl_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.to_stl_bytes());
        PyBytes::new(py, &bytes)
    }

    pub fn to_glb_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.to_glb_bytes());
        PyBytes::new(py, &bytes)
    }

    pub fn export_stl(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| self.inner.export_stl(&path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    pub fn export_glb(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| self.inner.export_glb(&path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    #[pyo3(signature = (build_dir=[0.0, 0.0, 1.0], max_overhang_angle_deg=45.0, ignore_bottom_mm=0.5))]
    pub fn compute_overhang_severity(
        &self,
        py: Python<'_>,
        build_dir: [f32; 3],
        max_overhang_angle_deg: f32,
        ignore_bottom_mm: f32,
    ) -> Vec<f32> {
        py.detach(|| {
            compute_vertex_overhang_severity(
                &self.inner,
                Vec3::from_array(build_dir),
                max_overhang_angle_deg,
                ignore_bottom_mm,
            )
        })
    }

    #[pyo3(signature = (severities=None, build_dir=[0.0, 0.0, 1.0], max_overhang_angle_deg=45.0, ignore_bottom_mm=0.5))]
    pub fn to_overhang_glb_bytes<'py>(
        &self,
        py: Python<'py>,
        severities: Option<Vec<f32>>,
        build_dir: [f32; 3],
        max_overhang_angle_deg: f32,
        ignore_bottom_mm: f32,
    ) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| {
            let sev = severities.unwrap_or_else(|| {
                compute_vertex_overhang_severity(
                    &self.inner,
                    Vec3::from_array(build_dir),
                    max_overhang_angle_deg,
                    ignore_bottom_mm,
                )
            });
            self.inner.to_overhang_glb_bytes(&sev)
        });
        PyBytes::new(py, &bytes)
    }

    #[pyo3(signature = (path, severities=None, build_dir=[0.0, 0.0, 1.0], max_overhang_angle_deg=45.0, ignore_bottom_mm=0.5))]
    pub fn export_overhang_glb(
        &self,
        py: Python<'_>,
        path: PathBuf,
        severities: Option<Vec<f32>>,
        build_dir: [f32; 3],
        max_overhang_angle_deg: f32,
        ignore_bottom_mm: f32,
    ) -> PyResult<usize> {
        py.detach(|| {
            let sev = severities.unwrap_or_else(|| {
                compute_vertex_overhang_severity(
                    &self.inner,
                    Vec3::from_array(build_dir),
                    max_overhang_angle_deg,
                    ignore_bottom_mm,
                )
            });
            self.inner.export_overhang_glb(&path, &sev)
        })
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

/// Native narrow-band SDF DFM audit report (overhangs, minimum walls, trapped-powder check).
#[pyclass(name = "SdfDfmReport", frozen)]
#[derive(Clone)]
pub struct PySdfDfmReport {
    inner: SdfDfmReportData,
}

#[pymethods]
impl PySdfDfmReport {
    #[getter]
    pub fn overhang_area_pct(&self) -> f64 {
        self.inner.overhang_area_pct
    }
    #[getter]
    pub fn total_surface_area_mm2(&self) -> f64 {
        self.inner.total_surface_area_mm2
    }
    #[getter]
    pub fn overhang_area_mm2(&self) -> f64 {
        self.inner.overhang_area_mm2
    }
    #[getter]
    pub fn max_overhang_angle_deg_observed(&self) -> f64 {
        self.inner.max_overhang_angle_deg_observed
    }
    #[getter]
    pub fn overhang_threshold_deg(&self) -> f32 {
        self.inner.overhang_threshold_deg
    }
    #[getter]
    pub fn min_wall_thickness_mm(&self) -> f64 {
        self.inner.min_wall_thickness_mm
    }
    #[getter]
    pub fn p01_wall_thickness_mm(&self) -> f64 {
        self.inner.p01_wall_thickness_mm
    }
    #[getter]
    pub fn thin_wall_area_pct(&self) -> f64 {
        self.inner.thin_wall_area_pct
    }
    #[getter]
    pub fn min_wall_threshold_mm(&self) -> f32 {
        self.inner.min_wall_threshold_mm
    }
    #[getter]
    pub fn min_wall_location_m(&self) -> [f32; 3] {
        self.inner.min_wall_location_m
    }
    #[getter]
    pub fn wall_samples_evaluated(&self) -> usize {
        self.inner.wall_samples_evaluated
    }
    #[getter]
    pub fn has_trapped_powder(&self) -> bool {
        self.inner.has_trapped_powder
    }
    #[getter]
    pub fn trapped_pocket_count(&self) -> usize {
        self.inner.trapped_pocket_count
    }
    #[getter]
    pub fn trapped_void_voxel_count(&self) -> usize {
        self.inner.trapped_void_voxel_count
    }
    #[getter]
    pub fn trapped_void_volume_mm3(&self) -> f64 {
        self.inner.trapped_void_volume_mm3
    }
    #[getter]
    pub fn exterior_reachable_void_fraction(&self) -> f64 {
        self.inner.exterior_reachable_void_fraction
    }
    #[getter]
    pub fn trapped_pocket_centroids_m(&self) -> Vec<[f32; 3]> {
        self.inner.trapped_pocket_centroids_m.clone()
    }
    #[getter]
    pub fn passed(&self) -> bool {
        self.inner.passed
    }
    #[getter]
    pub fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("overhang_area_pct", self.inner.overhang_area_pct)?;
        d.set_item("total_surface_area_mm2", self.inner.total_surface_area_mm2)?;
        d.set_item("overhang_area_mm2", self.inner.overhang_area_mm2)?;
        d.set_item(
            "max_overhang_angle_deg_observed",
            self.inner.max_overhang_angle_deg_observed,
        )?;
        d.set_item("overhang_threshold_deg", self.inner.overhang_threshold_deg)?;
        d.set_item("min_wall_thickness_mm", self.inner.min_wall_thickness_mm)?;
        d.set_item("p01_wall_thickness_mm", self.inner.p01_wall_thickness_mm)?;
        d.set_item("thin_wall_area_pct", self.inner.thin_wall_area_pct)?;
        d.set_item("min_wall_threshold_mm", self.inner.min_wall_threshold_mm)?;
        d.set_item("min_wall_location_m", self.inner.min_wall_location_m)?;
        d.set_item("wall_samples_evaluated", self.inner.wall_samples_evaluated)?;
        d.set_item("has_trapped_powder", self.inner.has_trapped_powder)?;
        d.set_item("trapped_pocket_count", self.inner.trapped_pocket_count)?;
        d.set_item("trapped_void_voxel_count", self.inner.trapped_void_voxel_count)?;
        d.set_item("trapped_void_volume_mm3", self.inner.trapped_void_volume_mm3)?;
        d.set_item(
            "exterior_reachable_void_fraction",
            self.inner.exterior_reachable_void_fraction,
        )?;
        d.set_item(
            "trapped_pocket_centroids_m",
            self.inner.trapped_pocket_centroids_m.clone(),
        )?;
        d.set_item("passed", self.inner.passed)?;
        d.set_item("elapsed_ms", self.inner.elapsed_ms)?;
        Ok(d.unbind())
    }
}

/// 3D spatial SDF deviation report (`field_rev_b - field_rev_a`) with diverging `.glb` export.
#[pyclass(name = "SdfDiffReport", frozen)]
#[derive(Clone)]
pub struct PySdfDiffReport {
    inner: SdfDiffReportData,
}

#[pymethods]
impl PySdfDiffReport {
    #[getter]
    pub fn max_added_material_mm(&self) -> f64 {
        self.inner.max_added_material_mm
    }
    #[getter]
    pub fn max_removed_material_mm(&self) -> f64 {
        self.inner.max_removed_material_mm
    }
    #[getter]
    pub fn rms_surface_deviation_mm(&self) -> f64 {
        self.inner.rms_surface_deviation_mm
    }
    #[getter]
    pub fn mean_signed_deviation_mm(&self) -> f64 {
        self.inner.mean_signed_deviation_mm
    }
    #[getter]
    pub fn volume_a_cm3(&self) -> f64 {
        self.inner.volume_a_cm3
    }
    #[getter]
    pub fn volume_b_cm3(&self) -> f64 {
        self.inner.volume_b_cm3
    }
    #[getter]
    pub fn volume_delta_cm3(&self) -> f64 {
        self.inner.volume_delta_cm3
    }
    #[getter]
    pub fn unchanged_area_pct(&self) -> f64 {
        self.inner.unchanged_area_pct
    }
    #[getter]
    pub fn added_area_pct(&self) -> f64 {
        self.inner.added_area_pct
    }
    #[getter]
    pub fn removed_area_pct(&self) -> f64 {
        self.inner.removed_area_pct
    }
    #[getter]
    pub fn tolerance_mm(&self) -> f32 {
        self.inner.tolerance_mm
    }
    #[getter]
    pub fn color_scale_mm(&self) -> f32 {
        self.inner.color_scale_mm
    }
    #[getter]
    pub fn vertex_count(&self) -> usize {
        self.inner.mesh.vertices.len()
    }
    #[getter]
    pub fn triangle_count(&self) -> usize {
        self.inner.mesh.triangles.len()
    }
    #[getter]
    pub fn vertex_delta_phi_mm(&self) -> Vec<f32> {
        self.inner.vertex_delta_phi_mm.clone()
    }
    #[getter]
    pub fn mesh(&self) -> PyExtractedMesh {
        PyExtractedMesh {
            inner: self.inner.mesh.clone(),
        }
    }
    #[getter]
    pub fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    pub fn to_glb_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.to_glb_bytes());
        PyBytes::new(py, &bytes)
    }

    pub fn export_glb(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| self.inner.export_glb(&path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("max_added_material_mm", self.inner.max_added_material_mm)?;
        d.set_item("max_removed_material_mm", self.inner.max_removed_material_mm)?;
        d.set_item("rms_surface_deviation_mm", self.inner.rms_surface_deviation_mm)?;
        d.set_item("mean_signed_deviation_mm", self.inner.mean_signed_deviation_mm)?;
        d.set_item("volume_a_cm3", self.inner.volume_a_cm3)?;
        d.set_item("volume_b_cm3", self.inner.volume_b_cm3)?;
        d.set_item("volume_delta_cm3", self.inner.volume_delta_cm3)?;
        d.set_item("unchanged_area_pct", self.inner.unchanged_area_pct)?;
        d.set_item("added_area_pct", self.inner.added_area_pct)?;
        d.set_item("removed_area_pct", self.inner.removed_area_pct)?;
        d.set_item("tolerance_mm", self.inner.tolerance_mm)?;
        d.set_item("color_scale_mm", self.inner.color_scale_mm)?;
        d.set_item("vertex_count", self.inner.mesh.vertices.len())?;
        d.set_item("triangle_count", self.inner.mesh.triangles.len())?;
        d.set_item("elapsed_ms", self.inner.elapsed_ms)?;
        Ok(d.unbind())
    }
}

/// Compare two `SparseField` revisions (`field_rev_b - field_rev_a`) across the narrow band.
#[pyfunction]
#[pyo3(signature = (field_rev_a, field_rev_b, tolerance_mm=0.05, color_scale_mm=None))]
pub fn diff_sparse_fields(
    py: Python<'_>,
    field_rev_a: &PySparseField,
    field_rev_b: &PySparseField,
    tolerance_mm: f32,
    color_scale_mm: Option<f32>,
) -> PySdfDiffReport {
        let report = py.detach(|| {
            compute_sdf_diff(
                &field_rev_a.inner,
                &field_rev_b.inner,
                tolerance_mm,
                color_scale_mm,
            )
        });
        PySdfDiffReport { inner: report }
    }

/// Stage 36 3D scan-to-SDF ICP alignment & as-built wall-thickness report.
#[pyclass(name = "MetrologyReport", frozen)]
pub struct PyMetrologyReport {
    pub inner: MetrologyReportData,
}

#[pymethods]
impl PyMetrologyReport {
    #[getter]
    pub fn icp_iterations(&self) -> usize {
        self.inner.icp_iterations
    }
    #[getter]
    pub fn icp_converged(&self) -> bool {
        self.inner.icp_converged
    }
    #[getter]
    pub fn point_count(&self) -> usize {
        self.inner.point_count
    }
    #[getter]
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        self.inner.rotation_matrix
    }
    #[getter]
    pub fn translation_m(&self) -> [f64; 3] {
        self.inner.translation_m
    }
    #[getter]
    pub fn rms_deviation_mm(&self) -> f64 {
        self.inner.rms_deviation_mm
    }
    #[getter]
    pub fn mean_signed_deviation_mm(&self) -> f64 {
        self.inner.mean_signed_deviation_mm
    }
    #[getter]
    pub fn max_positive_deviation_mm(&self) -> f64 {
        self.inner.max_positive_deviation_mm
    }
    #[getter]
    pub fn max_negative_deviation_mm(&self) -> f64 {
        self.inner.max_negative_deviation_mm
    }
    #[getter]
    pub fn max_abs_deviation_mm(&self) -> f64 {
        self.inner.max_abs_deviation_mm
    }
    #[getter]
    pub fn print_distortion_mm(&self) -> f64 {
        self.inner.print_distortion_mm
    }
    #[getter]
    pub fn min_as_built_wall_mm(&self) -> f64 {
        self.inner.min_as_built_wall_mm
    }
    #[getter]
    pub fn mean_as_built_wall_mm(&self) -> f64 {
        self.inner.mean_as_built_wall_mm
    }
    #[getter]
    pub fn max_as_built_wall_mm(&self) -> f64 {
        self.inner.max_as_built_wall_mm
    }
    #[getter]
    pub fn oring_glands_compliant(&self) -> bool {
        self.inner.oring_glands_compliant
    }
    #[getter]
    pub fn oring_max_deviation_mm(&self) -> f64 {
        self.inner.oring_max_deviation_mm
    }
    #[getter]
    pub fn aligned_points_m(&self) -> Vec<[f32; 3]> {
        self.inner.aligned_points_m.clone()
    }
    #[getter]
    pub fn point_deviations_mm(&self) -> Vec<f32> {
        self.inner.point_deviations_mm.clone()
    }
    #[getter]
    pub fn point_wall_thickness_mm(&self) -> Vec<f32> {
        self.inner.point_wall_thickness_mm.clone()
    }
    #[getter]
    pub fn vertex_deviation_mm(&self) -> Vec<f32> {
        self.inner.vertex_deviation_mm.clone()
    }
    #[getter]
    pub fn tolerance_mm(&self) -> f32 {
        self.inner.tolerance_mm
    }
    #[getter]
    pub fn color_scale_mm(&self) -> f32 {
        self.inner.color_scale_mm
    }
    #[getter]
    pub fn mesh(&self) -> PyExtractedMesh {
        PyExtractedMesh {
            inner: self.inner.mesh.clone(),
        }
    }
    #[getter]
    pub fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    pub fn to_glb_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.to_glb_bytes());
        PyBytes::new(py, &bytes)
    }

    pub fn export_glb(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| self.inner.export_glb(&path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

/// Align a 3D hardware scan (points or `.stl`/`.ply`/`.xyz` file) onto `nominal_field` via ICP.
#[pyfunction]
#[pyo3(signature = (
    nominal_field,
    scan_points_m=None,
    scan_file_path=None,
    unit_scale=1.0,
    oring_glands=None,
    max_iters=40,
    trim_fraction=0.90,
    initial_centroid_align=true,
    tolerance_mm=0.05,
    color_scale_mm=0.50,
))]
#[allow(clippy::too_many_arguments)]
pub fn align_scan_to_sdf(
    py: Python<'_>,
    nominal_field: &PySparseField,
    scan_points_m: Option<Vec<[f32; 3]>>,
    scan_file_path: Option<PathBuf>,
    unit_scale: f32,
    oring_glands: Option<Vec<[f32; 4]>>,
    max_iters: usize,
    trim_fraction: f32,
    initial_centroid_align: bool,
    tolerance_mm: f32,
    color_scale_mm: f32,
) -> PyResult<PyMetrologyReport> {
    let points = if let Some(pts) = scan_points_m {
        pts
    } else if let Some(path) = scan_file_path {
        py.detach(|| load_scan_points_from_file(&path, unit_scale))
            .map_err(pyo3::exceptions::PyValueError::new_err)?
    } else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Provide either scan_points_m or scan_file_path",
        ));
    };

    let glands: Vec<ORingGlandInput> = oring_glands
        .unwrap_or_default()
        .into_iter()
        .map(|g| ORingGlandInput {
            z_center_m: g[0],
            nominal_depth_mm: g[1],
            nominal_width_mm: g[2],
            tolerance_mm: g[3],
        })
        .collect();

    let report = py
        .detach(|| {
            align_scan_to_sdf_impl(
                &nominal_field.inner,
                &points,
                &glands,
                max_iters,
                trim_fraction,
                initial_centroid_align,
                tolerance_mm,
                color_scale_mm,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyMetrologyReport { inner: report })
}

/// Perturb `nominal_field` using aligned scan deviations and re-initialize Eikonal distances.
#[pyfunction]
#[pyo3(signature = (
    nominal_field,
    aligned_points_m,
    signed_deviations_mm,
    influence_radius_mm=8.0,
    reinit_iters=4,
))]
pub fn perturb_sdf_as_built(
    py: Python<'_>,
    nominal_field: &PySparseField,
    aligned_points_m: Vec<[f32; 3]>,
    signed_deviations_mm: Vec<f32>,
    influence_radius_mm: f32,
    reinit_iters: usize,
) -> PyResult<PySparseField> {
    let inner = py
        .detach(|| {
            build_as_built_sparse_field(
                &nominal_field.inner,
                &aligned_points_m,
                &signed_deviations_mm,
                influence_radius_mm,
                reinit_iters,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PySparseField { inner })
}

/// Closed-form variable-pitch helical regenerative cooling channels + annular manifolds.
#[pyclass(name = "HelicalChannelField", frozen)]
#[derive(Clone)]
pub struct PyHelicalChannelField {
    inner: Arc<HelicalChannelField>,
}

#[pymethods]
impl PyHelicalChannelField {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        axial_coords_m,
        r_inner_m,
        n_channels,
        channel_width_m,
        channel_height_m,
        inner_liner_thickness_m,
        helix_angle_deg,
        inlet_manifold_width_m=0.006,
        inlet_manifold_height_m=0.004,
        outlet_manifold_width_m=0.006,
        outlet_manifold_height_m=0.004,
        manifold_blend_m=0.001,
        channel_fillet_m=0.00025,
        interpolation="cubic",
        axis_is_x=false,
    ))]
    pub fn new(
        axial_coords_m: Vec<f32>,
        r_inner_m: Vec<f32>,
        n_channels: usize,
        channel_width_m: Vec<f32>,
        channel_height_m: Vec<f32>,
        inner_liner_thickness_m: Vec<f32>,
        helix_angle_deg: Vec<f32>,
        inlet_manifold_width_m: f32,
        inlet_manifold_height_m: f32,
        outlet_manifold_width_m: f32,
        outlet_manifold_height_m: f32,
        manifold_blend_m: f32,
        channel_fillet_m: f32,
        interpolation: &str,
        axis_is_x: bool,
    ) -> PyResult<Self> {
        let n = axial_coords_m.len();
        if n < 2
            || r_inner_m.len() != n
            || channel_width_m.len() != n
            || channel_height_m.len() != n
            || inner_liner_thickness_m.len() != n
            || helix_angle_deg.len() != n
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "All station arrays must share length >= 2",
            ));
        }
        let interp = parse_interp(interpolation)?;
        let field = HelicalChannelField::new(HelicalChannelConfig {
            axial_coords_m,
            r_inner_m,
            n_channels,
            channel_width_m,
            channel_height_m,
            inner_liner_thickness_m,
            helix_angle_deg,
            inlet_manifold_width_m,
            inlet_manifold_height_m,
            outlet_manifold_width_m,
            outlet_manifold_height_m,
            manifold_blend_m,
            channel_fillet_m,
            interpolation: interp,
            axis_is_x,
        });
        Ok(Self {
            inner: Arc::new(field),
        })
    }

    #[getter]
    pub fn n_channels(&self) -> usize {
        self.inner.n_channels
    }

    #[getter]
    pub fn axis_is_x(&self) -> bool {
        self.inner.axis_is_x
    }

    pub fn helix_twist_at(&self, x_m: f32) -> f32 {
        self.inner.helix_twist_at(x_m)
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    pub fn sample_points(&self, py: Python<'_>, points: Vec<[f32; 3]>) -> Vec<f32> {
        self.as_sdf().sample_points(py, points)
    }

    pub fn translate(&self, dx: f32, dy: f32, dz: f32) -> PySdfNode {
        self.as_sdf().translate(dx, dy, dz)
    }

    pub fn rotate_xyz(&self, rx_rad: f32, ry_rad: f32, rz_rad: f32) -> PySdfNode {
        self.as_sdf().rotate_xyz(rx_rad, ry_rad, rz_rad)
    }

    pub fn union(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().union(other)
    }

    pub fn subtract(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().subtract(other)
    }

    pub fn intersect(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().intersect(other)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_union(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_union(other, k_m, mode)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_subtract(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_subtract(other, k_m, mode)
    }
}

/// BVH-accelerated node-and-tapered-strut lattice generator with smooth-min joint fillets.
#[pyclass(name = "LatticeField", frozen)]
#[derive(Clone)]
pub struct PyLatticeField {
    inner: Arc<LatticeField>,
}

#[pymethods]
impl PyLatticeField {
    #[new]
    #[pyo3(signature = (nodes, struts, blend_radius_m=0.0015))]
    pub fn new(
        nodes: Vec<([f32; 3], f32)>,
        struts: Vec<(usize, usize, f32, f32)>,
        blend_radius_m: f32,
    ) -> PyResult<Self> {
        if nodes.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "LatticeField requires at least one node",
            ));
        }
        for &(ia, ib, _, _) in &struts {
            if ia >= nodes.len() || ib >= nodes.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Strut node index ({ia}, {ib}) out of range for {} nodes",
                    nodes.len()
                )));
            }
        }
        let rust_nodes: Vec<(Vec3, f32)> =
            nodes.into_iter().map(|(c, r)| (Vec3::from_array(c), r)).collect();
        Ok(Self {
            inner: Arc::new(LatticeField::new(&rust_nodes, &struts, blend_radius_m)),
        })
    }

    #[getter]
    pub fn node_count(&self) -> usize {
        self.inner.node_count
    }

    #[getter]
    pub fn strut_count(&self) -> usize {
        self.inner.strut_count
    }

    #[getter]
    pub fn bvh_node_count(&self) -> usize {
        self.inner.bvh_node_count()
    }

    #[getter]
    pub fn blend_radius_m(&self) -> f32 {
        self.inner.blend_radius_m
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    pub fn brute_force_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.brute_force_distance(Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    pub fn sample_points(&self, py: Python<'_>, points: Vec<[f32; 3]>) -> Vec<f32> {
        self.as_sdf().sample_points(py, points)
    }

    pub fn translate(&self, dx: f32, dy: f32, dz: f32) -> PySdfNode {
        self.as_sdf().translate(dx, dy, dz)
    }

    pub fn rotate_xyz(&self, rx_rad: f32, ry_rad: f32, rz_rad: f32) -> PySdfNode {
        self.as_sdf().rotate_xyz(rx_rad, ry_rad, rz_rad)
    }

    pub fn union(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().union(other)
    }

    pub fn subtract(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().subtract(other)
    }

    pub fn intersect(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().intersect(other)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_union(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_union(other, k_m, mode)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_subtract(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_subtract(other, k_m, mode)
    }
}

/// Implicit Triply Periodic Minimal Surface (Gyroid, Schwarz-D, Split-P) with graded walls & skin.
#[pyclass(name = "TpmsField", frozen)]
#[derive(Clone)]
pub struct PyTpmsField {
    inner: Arc<TpmsField>,
    kind_name: String,
}

#[pymethods]
impl PyTpmsField {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        container,
        tpms_type="gyroid",
        cell_size_m=[0.008, 0.008, 0.008],
        base_thickness_m=0.0012,
        radial_grad_m=0.0,
        axial_grad_m=0.0,
        min_thickness_m=0.0005,
        max_thickness_m=0.0040,
        skin_thickness_m=0.0015,
        skin_blend_m=0.0008,
        axis_is_x=false,
        solid_network=false,
    ))]
    pub fn new(
        container: &PySdfNode,
        tpms_type: &str,
        cell_size_m: [f32; 3],
        base_thickness_m: f32,
        radial_grad_m: f32,
        axial_grad_m: f32,
        min_thickness_m: f32,
        max_thickness_m: f32,
        skin_thickness_m: f32,
        skin_blend_m: f32,
        axis_is_x: bool,
        solid_network: bool,
    ) -> PyResult<Self> {
        let parsed = parse_tpms_type(tpms_type)?;
        let canonical = match parsed {
            TpmsType::Gyroid => "gyroid",
            TpmsType::SchwarzD => "schwarz_d",
            TpmsType::SplitP => "split_p",
        };
        let field = TpmsField::new(TpmsConfig {
            tpms_type: parsed,
            cell_size_m: Vec3::from_array(cell_size_m),
            base_thickness_m,
            radial_grad_m,
            axial_grad_m,
            min_thickness_m,
            max_thickness_m,
            skin_thickness_m,
            skin_blend_m,
            axis_is_x,
            solid_network,
            container: Arc::clone(&container.inner),
        });
        Ok(Self {
            inner: Arc::new(field),
            kind_name: canonical.to_owned(),
        })
    }

    #[getter]
    pub fn tpms_type(&self) -> &str {
        &self.kind_name
    }

    #[getter]
    pub fn cell_size_m(&self) -> [f32; 3] {
        self.inner.cell_size_m.to_array()
    }

    #[getter]
    pub fn skin_thickness_m(&self) -> f32 {
        self.inner.skin_thickness_m
    }

    pub fn local_thickness_at(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.local_thickness(Vec3::new(x, y, z))
    }

    pub fn surface_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.surface_distance(Vec3::new(x, y, z))
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    pub fn sample_points(&self, py: Python<'_>, points: Vec<[f32; 3]>) -> Vec<f32> {
        self.as_sdf().sample_points(py, points)
    }

    pub fn translate(&self, dx: f32, dy: f32, dz: f32) -> PySdfNode {
        self.as_sdf().translate(dx, dy, dz)
    }

    pub fn rotate_xyz(&self, rx_rad: f32, ry_rad: f32, rz_rad: f32) -> PySdfNode {
        self.as_sdf().rotate_xyz(rx_rad, ry_rad, rz_rad)
    }

    pub fn union(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().union(other)
    }

    pub fn subtract(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().subtract(other)
    }

    pub fn intersect(&self, other: &PySdfNode) -> PySdfNode {
        self.as_sdf().intersect(other)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_union(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_union(other, k_m, mode)
    }

    #[pyo3(signature = (other, k_m, mode="polynomial"))]
    pub fn smooth_subtract(&self, other: &PySdfNode, k_m: f32, mode: &str) -> PyResult<PySdfNode> {
        self.as_sdf().smooth_subtract(other, k_m, mode)
    }
}
