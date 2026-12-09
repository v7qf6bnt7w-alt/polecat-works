use std::path::PathBuf;
use std::sync::Arc;

use polecat_gk::dfm_field::compute_vertex_overhang_severity;
use polecat_gk::primitives::SdfNode;
use pyo3::prelude::*;

use crate::aerospace::{ConstantVelocityManifold, RibbedPressureShell};
use crate::aerospace_fields::TpmsType;
use crate::base_shapes::{BaseCylinder, BaseLens, BasePipe, BaseRing};
use crate::fluid_routing::{
    InletPortBoss, InjectorArchitecture, MonolithicEngineBody, MonolithicEngineConfig,
    NozzleRoutingKind, PortStandard,
};
use crate::injector_crown::{MonolithicInjectorCrownConfig, build_monolithic_injector_crown};
use crate::modulations::{LineModulation, SurfaceModulation};
use crate::py_gk::{PyExtractedMesh, PyRefinementZone, PySdfDfmReport, PySdfNode, PySparseField};
use crate::threads::{HelicalThreadField, RadialScrewRingField};

/// Functional 1D modulation ``f(u) -> f32`` exposed to Python.
#[pyclass(name = "LineModulation", frozen)]
#[derive(Clone)]
pub struct PyLineModulation {
    pub inner: LineModulation,
}

#[pymethods]
impl PyLineModulation {
    #[staticmethod]
    pub fn constant(value: f32) -> Self {
        Self {
            inner: LineModulation::constant(value),
        }
    }

    #[staticmethod]
    pub fn linear(start: f32, end: f32) -> Self {
        Self {
            inner: LineModulation::linear(start, end),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (u_knots, values, cubic=true))]
    pub fn spline(u_knots: Vec<f32>, values: Vec<f32>, cubic: bool) -> PyResult<Self> {
        LineModulation::spline(u_knots, values, cubic)
            .map(|inner| Self { inner })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (base, amplitude, cycles=1.0, phase_rad=0.0))]
    pub fn harmonic(base: f32, amplitude: f32, cycles: f32, phase_rad: f32) -> Self {
        Self {
            inner: LineModulation::Harmonic {
                base,
                amplitude,
                cycles,
                phase_rad,
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (x_coords, field_values, scale=1.0, bias=0.0, min_val=0.0005, max_val=0.050))]
    pub fn from_physics_field(
        x_coords: Vec<f32>,
        field_values: Vec<f32>,
        scale: f32,
        bias: f32,
        min_val: f32,
        max_val: f32,
    ) -> PyResult<Self> {
        LineModulation::from_physics_field(x_coords, field_values, scale, bias, min_val, max_val)
            .map(|inner| Self { inner })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: LineModulation::CompositeAdd(vec![
                Arc::new(self.inner.clone()),
                Arc::new(other.inner.clone()),
            ]),
        }
    }

    pub fn mul(&self, other: &Self) -> Self {
        Self {
            inner: LineModulation::CompositeMul {
                a: Arc::new(self.inner.clone()),
                b: Arc::new(other.inner.clone()),
            },
        }
    }

    pub fn eval(&self, u: f32) -> f32 {
        self.inner.eval(u)
    }

    pub fn min_max(&self) -> (f32, f32) {
        self.inner.min_max()
    }
}

/// Functional 2D surface modulation ``f(phi_rad, z_norm) -> f32`` exposed to Python.
#[pyclass(name = "SurfaceModulation", frozen)]
#[derive(Clone)]
pub struct PySurfaceModulation {
    pub inner: SurfaceModulation,
}

#[pymethods]
impl PySurfaceModulation {
    #[staticmethod]
    pub fn constant(value: f32) -> Self {
        Self {
            inner: SurfaceModulation::Constant(value),
        }
    }

    #[staticmethod]
    pub fn from_line_z(line: &PyLineModulation) -> Self {
        Self {
            inner: SurfaceModulation::FromLineZ(line.inner.clone()),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (base, amplitude, n_circ=6.0, n_axial=0.0, helix_twist_rad=0.0, phase_rad=0.0))]
    pub fn harmonic_ripple(
        base: f32,
        amplitude: f32,
        n_circ: f32,
        n_axial: f32,
        helix_twist_rad: f32,
        phase_rad: f32,
    ) -> Self {
        Self {
            inner: SurfaceModulation::HarmonicRipple {
                base,
                amplitude,
                n_circ,
                n_axial,
                helix_twist_rad,
                phase_rad,
            },
        }
    }

    #[staticmethod]
    pub fn from_grid(phi_count: usize, z_count: usize, values: Vec<f32>) -> PyResult<Self> {
        SurfaceModulation::from_grid(phi_count, z_count, values)
            .map(|inner| Self { inner })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (base, n_ribs, rib_height_m, rib_width_rad=0.12, twist_rad=0.0, flank_blend_rad=0.05))]
    pub fn helical_ribs(
        base: f32,
        n_ribs: usize,
        rib_height_m: f32,
        rib_width_rad: f32,
        twist_rad: f32,
        flank_blend_rad: f32,
    ) -> Self {
        Self {
            inner: SurfaceModulation::HelicalRibs {
                base,
                n_ribs,
                rib_height_m,
                rib_width_rad,
                twist_rad,
                flank_blend_rad,
            },
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: SurfaceModulation::CompositeAdd(vec![
                Arc::new(self.inner.clone()),
                Arc::new(other.inner.clone()),
            ]),
        }
    }

    pub fn eval(&self, phi_rad: f32, z_norm: f32) -> f32 {
        self.inner.eval(phi_rad, z_norm)
    }

    pub fn min_max(&self) -> (f32, f32) {
        self.inner.min_max()
    }
}

/// Modulated solid cylinder ShapeKernel primitive.
#[pyclass(name = "BaseCylinder", frozen)]
#[derive(Clone)]
pub struct PyBaseCylinder {
    inner: Arc<BaseCylinder>,
}

#[pymethods]
impl PyBaseCylinder {
    #[new]
    pub fn new(z_min_m: f32, z_max_m: f32, outer_radius: &PySurfaceModulation) -> Self {
        Self {
            inner: Arc::new(BaseCylinder::new(
                z_min_m,
                z_max_m,
                outer_radius.inner.clone(),
            )),
        }
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Hollow modulated annular pipe ShapeKernel primitive.
#[pyclass(name = "BasePipe", frozen)]
#[derive(Clone)]
pub struct PyBasePipe {
    inner: Arc<BasePipe>,
}

#[pymethods]
impl PyBasePipe {
    #[new]
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        inner_radius: &PySurfaceModulation,
        outer_radius: &PySurfaceModulation,
    ) -> Self {
        Self {
            inner: Arc::new(BasePipe::new(
                z_min_m,
                z_max_m,
                inner_radius.inner.clone(),
                outer_radius.inner.clone(),
            )),
        }
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Azimuthally modulated elliptical torus ring ShapeKernel primitive.
#[pyclass(name = "BaseRing", frozen)]
#[derive(Clone)]
pub struct PyBaseRing {
    inner: Arc<BaseRing>,
}

#[pymethods]
impl PyBaseRing {
    #[new]
    pub fn new(
        z_center_m: f32,
        major_radius: &PyLineModulation,
        minor_radius_r: &PyLineModulation,
        minor_radius_z: &PyLineModulation,
    ) -> Self {
        Self {
            inner: Arc::new(BaseRing::new(
                z_center_m,
                major_radius.inner.clone(),
                minor_radius_r.inner.clone(),
                minor_radius_z.inner.clone(),
            )),
        }
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Axisymmetric dome/bulkhead lens ShapeKernel primitive.
#[pyclass(name = "BaseLens", frozen)]
#[derive(Clone)]
pub struct PyBaseLens {
    inner: Arc<BaseLens>,
}

#[pymethods]
impl PyBaseLens {
    #[new]
    pub fn new(
        r_outer_m: f32,
        z_bottom: &PyLineModulation,
        z_top: &PyLineModulation,
    ) -> Self {
        Self {
            inner: Arc::new(BaseLens::new(
                r_outer_m,
                z_bottom.inner.clone(),
                z_top.inner.clone(),
            )),
        }
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Toroidal constant-velocity distribution manifold (`A(phi) = A_inlet * (1 - phi/(2*pi))`).
#[pyclass(name = "ConstantVelocityManifold", frozen)]
#[derive(Clone)]
pub struct PyConstantVelocityManifold {
    inner: Arc<ConstantVelocityManifold>,
}

#[pymethods]
impl PyConstantVelocityManifold {
    #[new]
    #[pyo3(signature = (
        z_center_m,
        r_major_m,
        area_inlet_m2,
        inlet_phi_rad=0.0,
        min_area_fraction=0.15,
        teardrop_cap=true,
        inlet_stub_length_m=0.014,
        blend_k_m=0.0015,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z_center_m: f32,
        r_major_m: f32,
        area_inlet_m2: f32,
        inlet_phi_rad: f32,
        min_area_fraction: f32,
        teardrop_cap: bool,
        inlet_stub_length_m: f32,
        blend_k_m: f32,
    ) -> Self {
        let mut man = ConstantVelocityManifold::new(
            z_center_m,
            r_major_m,
            area_inlet_m2,
            inlet_phi_rad,
            min_area_fraction,
        );
        man.teardrop_cap = teardrop_cap;
        man.inlet_stub_length_m = inlet_stub_length_m;
        man.blend_k_m = blend_k_m;
        Self {
            inner: Arc::new(man),
        }
    }

    pub fn area_at_phi(&self, phi_rad: f32) -> f32 {
        self.inner.area_at_phi(phi_rad)
    }

    pub fn radius_at_phi(&self, phi_rad: f32) -> f32 {
        self.inner.radius_at_phi(phi_rad)
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Pressure-bearing chamber/nozzle shell wrapped in G2-blended LPBF-safe stiffening ribs.
#[pyclass(name = "RibbedPressureShell", frozen)]
#[derive(Clone)]
pub struct PyRibbedPressureShell {
    inner: Arc<RibbedPressureShell>,
}

#[pymethods]
impl PyRibbedPressureShell {
    #[new]
    #[pyo3(signature = (
        z_coords_m,
        r_inner_m,
        wall_thickness,
        n_ribs=12,
        rib_height_m=0.0025,
        rib_width_m=0.0028,
        helix_angle_deg=25.0,
        blend_k_m=0.0012,
        enforce_lpbf_overhang=true,
        min_overhang_deg=45.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z_coords_m: Vec<f32>,
        r_inner_m: Vec<f32>,
        wall_thickness: &PyLineModulation,
        n_ribs: usize,
        rib_height_m: f32,
        rib_width_m: f32,
        helix_angle_deg: f32,
        blend_k_m: f32,
        enforce_lpbf_overhang: bool,
        min_overhang_deg: f32,
    ) -> PyResult<Self> {
        RibbedPressureShell::new(
            z_coords_m,
            r_inner_m,
            wall_thickness.inner.clone(),
            n_ribs,
            rib_height_m,
            rib_width_m,
            helix_angle_deg,
            blend_k_m,
            enforce_lpbf_overhang,
            min_overhang_deg,
        )
        .map(|shell| Self {
            inner: Arc::new(shell),
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[getter]
    pub fn effective_helix_angle_deg(&self) -> f32 {
        self.inner.effective_helix_angle_deg()
    }

    #[getter]
    pub fn effective_twist_rad(&self) -> f32 {
        self.inner.effective_twist_rad()
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }
}

/// Output report returned by ``MonolithicInjectorCrown.build``.
#[pyclass(name = "MonolithicCrownReport")]
pub struct PyMonolithicCrownReport {
    field_data: polecat_gk::sparse_grid::SparseFieldData,
    mesh_data: polecat_gk::dual_contour::ExtractedMeshData,
    dfm_data: polecat_gk::dfm_field::SdfDfmReportData,
    #[pyo3(get)]
    pub enclosed_volume_cm3: f64,
    #[pyo3(get)]
    pub ox_manifold_inlet_area_mm2: f64,
    #[pyo3(get)]
    pub ox_manifold_tail_area_mm2: f64,
    #[pyo3(get)]
    pub fuel_manifold_inlet_area_mm2: f64,
    #[pyo3(get)]
    pub rib_helix_angle_deg: f32,
}

#[pymethods]
impl PyMonolithicCrownReport {
    #[getter]
    pub fn field(&self) -> PySparseField {
        PySparseField {
            inner: self.field_data.clone(),
        }
    }

    #[getter]
    pub fn mesh(&self) -> PyExtractedMesh {
        PyExtractedMesh {
            inner: self.mesh_data.clone(),
        }
    }

    #[getter]
    pub fn dfm(&self) -> PySdfDfmReport {
        PySdfDfmReport {
            inner: self.dfm_data.clone(),
        }
    }

    pub fn export_glb(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| {
            let sev = compute_vertex_overhang_severity(
                &self.mesh_data,
                glam::Vec3::Z,
                45.0,
                0.5,
            );
            self.mesh_data.export_overhang_glb(&path, &sev)
        })
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

/// Parametric generator combining dual constant-velocity manifolds, helical cooling channels,
/// TPMS core, ribbed LPBF-safe shell, and injector orifices into a single boolean-proof solid.
#[pyclass(name = "MonolithicInjectorCrown", frozen)]
#[derive(Clone)]
pub struct PyMonolithicInjectorCrown {
    cfg: MonolithicInjectorCrownConfig,
}

#[pymethods]
impl PyMonolithicInjectorCrown {
    #[new]
    #[pyo3(signature = (
        chamber_inner_radius_m=0.024,
        wall_thickness_m=0.0085,
        crown_height_m=0.056,
        ox_manifold_area_m2=6.5e-5,
        fuel_manifold_area_m2=4.8e-5,
        n_coolant_channels=24,
        helix_angle_deg=22.0,
        channel_width_m=0.0018,
        channel_height_m=0.0020,
        inner_liner_thickness_m=0.0016,
        tpms_type="gyroid",
        tpms_cell_size_m=0.0065,
        tpms_wall_thickness_m=0.0011,
        n_orifice_rings=2,
        orifices_per_ring=12,
        orifice_radius_m=0.0009,
        rib_count=12,
        rib_height_m=0.0024,
        rib_width_m=0.0026,
        blend_k_m=0.0012,
        voxel_size_mm=0.80,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        chamber_inner_radius_m: f32,
        wall_thickness_m: f32,
        crown_height_m: f32,
        ox_manifold_area_m2: f32,
        fuel_manifold_area_m2: f32,
        n_coolant_channels: usize,
        helix_angle_deg: f32,
        channel_width_m: f32,
        channel_height_m: f32,
        inner_liner_thickness_m: f32,
        tpms_type: &str,
        tpms_cell_size_m: f32,
        tpms_wall_thickness_m: f32,
        n_orifice_rings: usize,
        orifices_per_ring: usize,
        orifice_radius_m: f32,
        rib_count: usize,
        rib_height_m: f32,
        rib_width_m: f32,
        blend_k_m: f32,
        voxel_size_mm: f32,
    ) -> PyResult<Self> {
        let parsed_tpms = match tpms_type.to_ascii_lowercase().as_str() {
            "gyroid" => TpmsType::Gyroid,
            "schwarz_d" | "schwarzd" | "schwarz-d" | "diamond" => TpmsType::SchwarzD,
            "split_p" | "splitp" | "split-p" => TpmsType::SplitP,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown tpms_type '{tpms_type}'"
                )));
            }
        };
        Ok(Self {
            cfg: MonolithicInjectorCrownConfig {
                chamber_inner_radius_m,
                wall_thickness_m,
                crown_height_m,
                ox_manifold_area_m2,
                fuel_manifold_area_m2,
                n_coolant_channels,
                helix_angle_deg,
                channel_width_m,
                channel_height_m,
                inner_liner_thickness_m,
                tpms_type: parsed_tpms,
                tpms_cell_size_m,
                tpms_wall_thickness_m,
                n_orifice_rings,
                orifices_per_ring,
                orifice_radius_m,
                rib_count,
                rib_height_m,
                rib_width_m,
                blend_k_m,
                voxel_size_mm,
            },
        })
    }

    #[pyo3(signature = (glb_path=None))]
    pub fn build(
        &self,
        py: Python<'_>,
        glb_path: Option<PathBuf>,
    ) -> PyResult<PyMonolithicCrownReport> {
        let res = py
            .detach(|| build_monolithic_injector_crown(&self.cfg, glb_path.as_deref()))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyMonolithicCrownReport {
            field_data: res.field,
            mesh_data: res.mesh,
            dfm_data: res.dfm,
            enclosed_volume_cm3: res.enclosed_volume_cm3,
            ox_manifold_inlet_area_mm2: res.ox_manifold_inlet_area_mm2,
            ox_manifold_tail_area_mm2: res.ox_manifold_tail_area_mm2,
            fuel_manifold_inlet_area_mm2: res.fuel_manifold_inlet_area_mm2,
            rib_helix_angle_deg: res.rib_helix_angle_deg,
        })
    }

    #[pyo3(signature = (orifice_target_cell_mm=0.05))]
    pub fn refinement_zones(&self, orifice_target_cell_mm: f32) -> Vec<PyRefinementZone> {
        self.cfg
            .refinement_zones(orifice_target_cell_mm * 1.0e-3)
            .into_iter()
            .map(|inner| PyRefinementZone { inner })
            .collect()
    }
}

/// ISO 68-1 / UNJ helical metric thread SDF field (`internal` or `external`).
#[pyclass(name = "HelicalThreadField", frozen)]
#[derive(Clone)]
pub struct PyHelicalThreadField {
    inner: Arc<HelicalThreadField>,
}

#[pymethods]
impl PyHelicalThreadField {
    #[new]
    #[pyo3(signature = (
        z_min_m,
        z_max_m,
        major_radius_m,
        pitch_m,
        is_internal=true,
        unj_root_fillet=true,
        relief_undercut_width_m=0.002,
        relief_depth_m=0.0004,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        z_min_m: f32,
        z_max_m: f32,
        major_radius_m: f32,
        pitch_m: f32,
        is_internal: bool,
        unj_root_fillet: bool,
        relief_undercut_width_m: f32,
        relief_depth_m: f32,
    ) -> PyResult<Self> {
        HelicalThreadField::new(
            z_min_m,
            z_max_m,
            major_radius_m,
            pitch_m,
            is_internal,
            unj_root_fillet,
            relief_undercut_width_m,
            relief_depth_m,
        )
        .map(|inner| Self {
            inner: Arc::new(inner),
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[getter]
    pub fn minor_radius_m(&self) -> f32 {
        self.inner.minor_radius_m()
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    #[pyo3(signature = (target_cell_size_mm=0.04))]
    pub fn refinement_zone(&self, target_cell_size_mm: f32) -> PyRefinementZone {
        PyRefinementZone {
            inner: self.inner.refinement_zone(target_cell_size_mm * 1.0e-3),
        }
    }
}

/// Radial counterbored cap-screw ring SDF primitive (`n_screws` radial holes).
#[pyclass(name = "RadialScrewRingField", frozen)]
#[derive(Clone)]
pub struct PyRadialScrewRingField {
    inner: Arc<RadialScrewRingField>,
}

#[pymethods]
impl PyRadialScrewRingField {
    #[new]
    #[pyo3(signature = (
        n_screws,
        screw_diameter_m,
        counterbore_diameter_m,
        counterbore_depth_m,
        z_ring_m,
        r_inner_m,
        r_outer_m,
    ))]
    pub fn new(
        n_screws: usize,
        screw_diameter_m: f32,
        counterbore_diameter_m: f32,
        counterbore_depth_m: f32,
        z_ring_m: f32,
        r_inner_m: f32,
        r_outer_m: f32,
    ) -> PyResult<Self> {
        RadialScrewRingField::new(
            n_screws,
            screw_diameter_m,
            counterbore_diameter_m,
            counterbore_depth_m,
            z_ring_m,
            r_inner_m,
            r_outer_m,
        )
        .map(|inner| Self {
            inner: Arc::new(inner),
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn as_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: Arc::clone(&self.inner) as Arc<dyn SdfNode>,
        }
    }

    pub fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.inner.distance(glam::Vec3::new(x, y, z))
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (lo, hi) = self.inner.bounds();
        (lo.to_array(), hi.to_array())
    }

    #[pyo3(signature = (target_cell_size_mm=0.05))]
    pub fn refinement_zone(&self, target_cell_size_mm: f32) -> PyRefinementZone {
        PyRefinementZone {
            inner: self.inner.refinement_zone(target_cell_size_mm * 1.0e-3),
        }
    }
}

/// Stage 41 plug-and-play SAE J1926 / flanged propellant inlet boss with >= 45 deg LPBF support.
#[pyclass(name = "InletPortBoss", frozen)]
#[derive(Clone)]
pub struct PyInletPortBoss {
    inner: InletPortBoss,
}

#[pymethods]
impl PyInletPortBoss {
    #[new]
    #[pyo3(signature = (
        label="OX_INLET",
        standard="AN-8",
        z_manifold_m=-0.10,
        r_manifold_m=0.040,
        azimuth_rad=0.0,
        tilt_from_horizontal_deg=50.0,
        standoff_m=0.024,
    ))]
    pub fn new(
        label: &str,
        standard: &str,
        z_manifold_m: f32,
        r_manifold_m: f32,
        azimuth_rad: f32,
        tilt_from_horizontal_deg: f32,
        standoff_m: f32,
    ) -> PyResult<Self> {
        let std = PortStandard::parse(standard).map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner: InletPortBoss::new(
                label,
                std,
                z_manifold_m,
                r_manifold_m,
                azimuth_rad,
                tilt_from_horizontal_deg,
                standoff_m,
            ),
        })
    }

    #[getter]
    pub fn overhang_angle_deg(&self) -> f32 {
        self.inner.overhang_angle_deg()
    }

    #[getter]
    pub fn wrench_clearance_mm(&self) -> f32 {
        self.inner.wrench_clearance_mm()
    }

    #[getter]
    pub fn bore_diameter_mm(&self) -> f32 {
        self.inner.standard.bore_diameter_m() * 1.0e3
    }

    pub fn fluid_bore_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: self.inner.fluid_bore_sdf(),
        }
    }

    pub fn external_boss_sdf(&self) -> PySdfNode {
        PySdfNode {
            inner: self.inner.external_boss_sdf(),
        }
    }
}

/// Output bundle returned by ``MonolithicEngineBody.build()``.
#[pyclass(name = "MonolithicEngineReport")]
pub struct PyMonolithicEngineReport {
    field_data: polecat_gk::sparse_grid::SparseFieldData,
    wet_field_data: polecat_gk::sparse_grid::SparseFieldData,
    mesh_data: polecat_gk::dual_contour::ExtractedMeshData,
    wet_mesh_data: polecat_gk::dual_contour::ExtractedMeshData,
    dfm_data: polecat_gk::dfm_field::SdfDfmReportData,
    #[pyo3(get)]
    pub solid_volume_cm3: f64,
    #[pyo3(get)]
    pub wet_fluid_volume_cm3: f64,
    #[pyo3(get)]
    pub min_orifice_diameter_mm: f32,
    #[pyo3(get)]
    pub ox_manifold_inlet_area_mm2: f64,
    #[pyo3(get)]
    pub ox_manifold_tail_area_mm2: f64,
    #[pyo3(get)]
    pub fuel_manifold_inlet_area_mm2: f64,
    #[pyo3(get)]
    pub port_summaries: Vec<(String, String, f32, f32)>,
    #[pyo3(get)]
    pub sensor_taps: Vec<(String, f32, f32)>,
}

#[pymethods]
impl PyMonolithicEngineReport {
    #[getter]
    pub fn field(&self) -> PySparseField {
        PySparseField {
            inner: self.field_data.clone(),
        }
    }

    #[getter]
    pub fn wet_fluid_field(&self) -> PySparseField {
        PySparseField {
            inner: self.wet_field_data.clone(),
        }
    }

    #[getter]
    pub fn mesh(&self) -> PyExtractedMesh {
        PyExtractedMesh {
            inner: self.mesh_data.clone(),
        }
    }

    #[getter]
    pub fn wet_fluid_mesh(&self) -> PyExtractedMesh {
        PyExtractedMesh {
            inner: self.wet_mesh_data.clone(),
        }
    }

    #[getter]
    pub fn dfm(&self) -> PySdfDfmReport {
        PySdfDfmReport {
            inner: self.dfm_data.clone(),
        }
    }

    pub fn export_glb(&self, py: Python<'_>, path: PathBuf) -> PyResult<usize> {
        py.detach(|| {
            let sev = compute_vertex_overhang_severity(
                &self.mesh_data,
                glam::Vec3::Z,
                45.0,
                1.0,
            );
            self.mesh_data.export_overhang_glb(&path, &sev)
        })
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

/// Stage 41 Negative-Space Propellant & Coolant Router -> Single-Subtraction Monolithic Engine.
#[pyclass(name = "MonolithicEngineBody", frozen)]
#[derive(Clone)]
pub struct PyMonolithicEngineBody {
    cfg: MonolithicEngineConfig,
}

#[pymethods]
impl PyMonolithicEngineBody {
    #[new]
    #[pyo3(signature = (
        nozzle_kind="TOROIDAL_AEROSPIKE",
        injector_arch="COAXIAL_SWIRL",
        ox_port_standard="AN-8",
        fuel_port_standard="AN-6",
        chamber_z_m=None,
        chamber_r_inner_m=None,
        plug_z_m=None,
        plug_r_outer_m=None,
        t_liner_curve_m=None,
        t_jacket_curve_m=None,
        coolant_passes=2,
        n_cowl_channels=36,
        n_plug_channels=16,
        channel_width_m=0.0020,
        channel_height_m=0.0022,
        helix_angle_deg=20.0,
        ox_manifold_area_m2=9.5e-5,
        fuel_manifold_area_m2=7.2e-5,
        n_injector_elements=24,
        ox_orifice_diameter_m=0.0014,
        fuel_orifice_diameter_m=0.0011,
        rib_count=12,
        rib_height_m=0.0030,
        n_gimbal_lugs=2,
        blend_k_m=0.0014,
        voxel_size_mm=1.20,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nozzle_kind: &str,
        injector_arch: &str,
        ox_port_standard: &str,
        fuel_port_standard: &str,
        chamber_z_m: Option<Vec<f32>>,
        chamber_r_inner_m: Option<Vec<f32>>,
        plug_z_m: Option<Vec<f32>>,
        plug_r_outer_m: Option<Vec<f32>>,
        t_liner_curve_m: Option<Vec<f32>>,
        t_jacket_curve_m: Option<Vec<f32>>,
        coolant_passes: u8,
        n_cowl_channels: usize,
        n_plug_channels: usize,
        channel_width_m: f32,
        channel_height_m: f32,
        helix_angle_deg: f32,
        ox_manifold_area_m2: f32,
        fuel_manifold_area_m2: f32,
        n_injector_elements: usize,
        ox_orifice_diameter_m: f32,
        fuel_orifice_diameter_m: f32,
        rib_count: usize,
        rib_height_m: f32,
        n_gimbal_lugs: usize,
        blend_k_m: f32,
        voxel_size_mm: f32,
    ) -> PyResult<Self> {
        let base = MonolithicEngineConfig::akl5_toroidal_aerospike();
        let ch_z = chamber_z_m.unwrap_or(base.chamber_z_m);
        let ch_r = chamber_r_inner_m.unwrap_or(base.chamber_r_inner_m);
        let n_st = ch_z.len();
        let cfg = MonolithicEngineConfig {
            nozzle_kind: NozzleRoutingKind::parse(nozzle_kind)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            injector_arch: InjectorArchitecture::parse(injector_arch)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            ox_port_standard: PortStandard::parse(ox_port_standard)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            fuel_port_standard: PortStandard::parse(fuel_port_standard)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            chamber_z_m: ch_z,
            chamber_r_inner_m: ch_r,
            plug_z_m: plug_z_m.unwrap_or(base.plug_z_m),
            plug_r_outer_m: plug_r_outer_m.unwrap_or(base.plug_r_outer_m),
            t_liner_curve_m: t_liner_curve_m.unwrap_or_else(|| vec![0.0022; n_st]),
            t_jacket_curve_m: t_jacket_curve_m.unwrap_or_else(|| vec![0.0038; n_st]),
            coolant_passes,
            n_cowl_channels,
            n_plug_channels,
            channel_width_m,
            channel_height_m,
            helix_angle_deg,
            ox_manifold_area_m2,
            fuel_manifold_area_m2,
            n_injector_elements,
            ox_orifice_diameter_m,
            fuel_orifice_diameter_m,
            rib_count,
            rib_height_m,
            n_gimbal_lugs,
            blend_k_m,
            voxel_size_mm,
        };
        MonolithicEngineBody::new(cfg.clone())
            .map(|_| Self { cfg })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[staticmethod]
    #[pyo3(signature = (voxel_size_mm=1.20))]
    pub fn akl5_toroidal_aerospike(voxel_size_mm: f32) -> Self {
        let mut cfg = MonolithicEngineConfig::akl5_toroidal_aerospike();
        cfg.voxel_size_mm = voxel_size_mm;
        Self { cfg }
    }

    #[pyo3(signature = (glb_path=None))]
    pub fn build(
        &self,
        py: Python<'_>,
        glb_path: Option<PathBuf>,
    ) -> PyResult<PyMonolithicEngineReport> {
        let body = MonolithicEngineBody::new(self.cfg.clone())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let res = py
            .detach(|| body.build(glb_path.as_deref()))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyMonolithicEngineReport {
            field_data: res.field,
            wet_field_data: res.wet_fluid_field,
            mesh_data: res.mesh,
            wet_mesh_data: res.wet_fluid_mesh,
            dfm_data: res.dfm,
            solid_volume_cm3: res.solid_volume_cm3,
            wet_fluid_volume_cm3: res.wet_fluid_volume_cm3,
            min_orifice_diameter_mm: res.min_orifice_diameter_mm,
            ox_manifold_inlet_area_mm2: res.ox_manifold_inlet_area_mm2,
            ox_manifold_tail_area_mm2: res.ox_manifold_tail_area_mm2,
            fuel_manifold_inlet_area_mm2: res.fuel_manifold_inlet_area_mm2,
            port_summaries: res.port_summaries,
            sensor_taps: res.sensor_taps,
        })
    }

    #[pyo3(signature = (fine_cell_mm=0.08))]
    pub fn refinement_zones(&self, fine_cell_mm: f32) -> Vec<PyRefinementZone> {
        self.cfg
            .refinement_zones(fine_cell_mm * 1.0e-3)
            .into_iter()
            .map(|inner| PyRefinementZone { inner })
            .collect()
    }
}
