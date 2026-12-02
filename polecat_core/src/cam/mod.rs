pub mod cnc_lathe;
pub mod implicit_slicer;

use std::path::PathBuf;

use pyo3::prelude::*;

use crate::cam::cnc_lathe::{
    GCodeDialect, GrooveSpec, LatheConfig, LatheProgramData, ThreadSpec, compile_lathe_program,
};
use crate::cam::implicit_slicer::{LpbfSliceConfig, LpbfSliceStackData, slice_sparse_field_lpbf};
use crate::geom::PySparseField;

/// Compiled axisymmetric CNC turning/boring/grooving/threading G-code program.
#[pyclass(name = "LatheProgram", frozen)]
#[derive(Clone)]
pub struct PyLatheProgram {
    inner: LatheProgramData,
}

#[pymethods]
impl PyLatheProgram {
    #[getter]
    pub fn part_name(&self) -> &str {
        &self.inner.part_name
    }

    #[getter]
    pub fn dialect(&self) -> &str {
        &self.inner.dialect
    }

    #[getter]
    pub fn gcode(&self) -> &str {
        &self.inner.gcode
    }

    #[getter]
    pub fn line_count(&self) -> usize {
        self.inner.line_count
    }

    #[getter]
    pub fn collision_count(&self) -> usize {
        self.inner.collision_count
    }

    #[getter]
    pub fn estimated_cycle_time_s(&self) -> f64 {
        self.inner.estimated_cycle_time_s
    }

    #[getter]
    pub fn peak_cutting_force_n(&self) -> f64 {
        self.inner.peak_cutting_force_n
    }

    #[getter]
    pub fn peak_spindle_power_kw(&self) -> f64 {
        self.inner.peak_spindle_power_kw
    }

    #[getter]
    pub fn material_removal_volume_mm3(&self) -> f64 {
        self.inner.material_removal_volume_mm3
    }

    #[getter]
    pub fn compensated_od_profile_zr_mm(&self) -> Vec<(f32, f32)> {
        self.inner.compensated_od_profile_zr_mm.clone()
    }

    #[getter]
    pub fn compensated_id_profile_zr_mm(&self) -> Vec<(f32, f32)> {
        self.inner.compensated_id_profile_zr_mm.clone()
    }

    #[getter]
    pub fn segments(&self) -> Vec<(u8, [f32; 3], [f32; 3])> {
        self.inner
            .segments
            .iter()
            .map(|s| (s.kind, s.p0_m, s.p1_m))
            .collect()
    }

    pub fn export_ngc(&self, path: PathBuf) -> PyResult<usize> {
        std::fs::write(&path, &self.inner.gcode)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(self.inner.gcode.len())
    }
}

/// Zero-tessellation LPBF slice stack generated directly from `SparseField`.
#[pyclass(name = "LpbfSliceStack", frozen)]
#[derive(Clone)]
pub struct PyLpbfSliceStack {
    inner: LpbfSliceStackData,
}

#[pymethods]
impl PyLpbfSliceStack {
    #[getter]
    pub fn layer_height_mm(&self) -> f32 {
        self.inner.layer_height_mm
    }

    #[getter]
    pub fn hatch_spacing_mm(&self) -> f32 {
        self.inner.hatch_spacing_mm
    }

    #[getter]
    pub fn beam_offset_mm(&self) -> f32 {
        self.inner.beam_offset_mm
    }

    #[getter]
    pub fn layer_count(&self) -> usize {
        self.inner.layers.len()
    }

    #[getter]
    pub fn total_domain_layers(&self) -> usize {
        self.inner.total_domain_layers
    }

    #[getter]
    pub fn slice_elapsed_ms(&self) -> f64 {
        self.inner.slice_elapsed_ms
    }

    #[getter]
    pub fn bounds_mm(&self) -> ([f32; 3], [f32; 3]) {
        (
            [
                self.inner.x_min_mm,
                self.inner.y_min_mm,
                self.inner.z_min_mm,
            ],
            [
                self.inner.x_max_mm,
                self.inner.y_max_mm,
                self.inner.z_max_mm,
            ],
        )
    }

    pub fn layer_z_mm(&self) -> Vec<f32> {
        self.inner.layers.iter().map(|l| l.z_mm).collect()
    }

    pub fn layer_summary(&self, layer_index: usize) -> PyResult<Py<pyo3::types::PyDict>> {
        let Some(layer) = self.inner.layers.get(layer_index) else {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "Layer index {layer_index} out of range (len={})",
                self.inner.layers.len()
            )));
        };
        Python::attach(|py| {
            let d = pyo3::types::PyDict::new(py);
            d.set_item("layer_index", layer.layer_index)?;
            d.set_item("z_mm", layer.z_mm)?;
            d.set_item("hatch_angle_deg", layer.hatch_angle_deg)?;
            d.set_item("outer_contour_count", layer.outer_contours_mm.len())?;
            d.set_item("inner_contour_count", layer.inner_contours_mm.len())?;
            d.set_item("secondary_contour_count", layer.secondary_contours_mm.len())?;
            d.set_item("hatch_count", layer.hatches_mm.len())?;
            d.set_item("contour_length_mm", layer.contour_length_mm)?;
            d.set_item("hatch_length_mm", layer.hatch_length_mm)?;
            Ok(d.unbind())
        })
    }

    pub fn to_cli(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.to_cli_string())
    }

    pub fn export_cli(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        let text = py.detach(|| self.inner.to_cli_string());
        std::fs::write(&path, &text)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(text.len())
    }

    pub fn layer_to_svg(&self, layer_index: usize) -> PyResult<String> {
        self.inner
            .layer_to_svg(layer_index)
            .map_err(pyo3::exceptions::PyIndexError::new_err)
    }

    pub fn export_layer_svg(&self, path: PathBuf, layer_index: usize) -> PyResult<usize> {
        let svg = self
            .inner
            .layer_to_svg(layer_index)
            .map_err(pyo3::exceptions::PyIndexError::new_err)?;
        std::fs::write(&path, &svg)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(svg.len())
    }

    pub fn to_3d_segments_m(&self, py: Python<'_>) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        py.detach(|| self.inner.to_3d_segments_m())
    }
}

/// Compile a collision-checked CNC lathe `.ngc` program from axisymmetric OD/ID profiles.
///
/// `grooves`: list of `(name, z_start_mm, z_end_mm, r_top_mm, r_bottom_mm, is_internal, peck_mm, width_mm)`
/// `threads`: list of `(name, z_start_mm, z_end_mm, major_radius_mm, pitch_mm, is_internal, passes)`
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (
    part_name,
    stock_outer_radius_mm,
    stock_inner_radius_mm,
    stock_z_min_mm,
    stock_z_max_mm,
    od_profile_zr_mm,
    id_profile_zr_mm=Vec::new(),
    grooves=Vec::new(),
    threads=Vec::new(),
    dialect="linuxcnc",
    r_nose_mm=0.4,
    depth_of_cut_mm=1.0,
    finish_allowance_mm=0.2,
    rough_feed_mm_rev=0.18,
    finish_feed_mm_rev=0.08,
    groove_feed_mm_rev=0.05,
    surface_speed_m_min=160.0,
    max_rpm=2800.0,
    specific_cutting_force_n_mm2=1800.0,
))]
pub fn compile_lathe_gcode(
    py: Python<'_>,
    part_name: String,
    stock_outer_radius_mm: f32,
    stock_inner_radius_mm: f32,
    stock_z_min_mm: f32,
    stock_z_max_mm: f32,
    od_profile_zr_mm: Vec<(f32, f32)>,
    id_profile_zr_mm: Vec<(f32, f32)>,
    grooves: Vec<(String, f32, f32, f32, f32, bool, f32, f32)>,
    threads: Vec<(String, f32, f32, f32, f32, bool, usize)>,
    dialect: &str,
    r_nose_mm: f32,
    depth_of_cut_mm: f32,
    finish_allowance_mm: f32,
    rough_feed_mm_rev: f32,
    finish_feed_mm_rev: f32,
    groove_feed_mm_rev: f32,
    surface_speed_m_min: f32,
    max_rpm: f32,
    specific_cutting_force_n_mm2: f32,
) -> PyResult<PyLatheProgram> {
    let parsed_dialect =
        GCodeDialect::parse(dialect).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let groove_specs: Vec<GrooveSpec> = grooves
        .into_iter()
        .map(
            |(name, z_start_mm, z_end_mm, r_top_mm, r_bottom_mm, is_internal, peck_depth_mm, tool_width_mm)| {
                GrooveSpec {
                    name,
                    z_start_mm,
                    z_end_mm,
                    r_top_mm,
                    r_bottom_mm,
                    is_internal,
                    peck_depth_mm,
                    tool_width_mm,
                }
            },
        )
        .collect();
    let thread_specs: Vec<ThreadSpec> = threads
        .into_iter()
        .map(
            |(name, z_start_mm, z_end_mm, major_radius_mm, pitch_mm, is_internal, passes)| {
                ThreadSpec {
                    name,
                    z_start_mm,
                    z_end_mm,
                    major_radius_mm,
                    pitch_mm,
                    is_internal,
                    passes,
                }
            },
        )
        .collect();

    let cfg = LatheConfig {
        part_name,
        dialect: parsed_dialect,
        stock_outer_radius_mm,
        stock_inner_radius_mm,
        stock_z_min_mm,
        stock_z_max_mm,
        od_profile_zr_mm,
        id_profile_zr_mm,
        grooves: groove_specs,
        threads: thread_specs,
        r_nose_mm,
        depth_of_cut_mm,
        finish_allowance_mm,
        rough_feed_mm_rev,
        finish_feed_mm_rev,
        groove_feed_mm_rev,
        surface_speed_m_min,
        max_rpm,
        specific_cutting_force_n_mm2,
    };

    let data = py.detach(|| compile_lathe_program(&cfg));
    Ok(PyLatheProgram { inner: data })
}

/// Directly slice a `SparseField` along Z planes via parallel Marching Squares (zero STL).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    field,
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
pub fn slice_sparse_field_for_lpbf(
    py: Python<'_>,
    field: &PySparseField,
    layer_height_mm: f32,
    hatch_spacing_mm: f32,
    beam_offset_mm: f32,
    contour_count: usize,
    hatch_rotation_deg: f32,
    grid_step_mm: Option<f32>,
    z_min_mm: Option<f32>,
    z_max_mm: Option<f32>,
    max_layers: Option<usize>,
) -> PyLpbfSliceStack {
    let cfg = LpbfSliceConfig {
        layer_height_mm,
        hatch_spacing_mm,
        beam_offset_mm,
        contour_count,
        hatch_rotation_deg,
        grid_step_mm,
        z_min_mm,
        z_max_mm,
        max_layers,
    };
    let stack = py.detach(|| slice_sparse_field_lpbf(&field.inner, &cfg));
    PyLpbfSliceStack { inner: stack }
}
