#![forbid(unsafe_code)]

pub mod aerospace;
pub mod aerospace_fields;
pub mod base_shapes;
pub mod fluid_routing;
pub mod injector_crown;
pub mod kernel_fusion;
pub mod modulations;
mod py_bindings;
mod py_cam;
mod py_gk;
pub mod threads;

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn polecat_sk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(py_cam::compile_lathe_gcode, m)?)?;
    m.add_function(wrap_pyfunction!(py_cam::slice_sparse_field_for_lpbf, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::align_scan_to_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::diff_sparse_fields, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::perturb_sdf_as_built, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::smin_g2, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::ssub_g2, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::estimate_fillet_kt, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::reconstruct_brep_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(py_gk::inspect_vdb_file, m)?)?;

    m.add_class::<py_cam::PyLatheProgram>()?;
    m.add_class::<py_cam::PyLpbfSliceStack>()?;
    m.add_class::<py_gk::PySdfNode>()?;
    m.add_class::<py_gk::PySparseField>()?;
    m.add_class::<py_gk::PyAdaptiveSdfTree>()?;
    m.add_class::<py_gk::PyRefinementZone>()?;
    m.add_class::<py_gk::PyBrepReconstructionReport>()?;
    m.add_class::<py_gk::PyExtractedMesh>()?;
    m.add_class::<py_gk::PySdfDfmReport>()?;
    m.add_class::<py_gk::PySdfDiffReport>()?;
    m.add_class::<py_gk::PyMetrologyReport>()?;
    m.add_class::<py_gk::PyHelicalChannelField>()?;
    m.add_class::<py_gk::PyLatticeField>()?;
    m.add_class::<py_gk::PyTpmsField>()?;

    // Stage 37 ShapeKernel Modulation & Aerospace Classes
    m.add_class::<py_bindings::PyLineModulation>()?;
    m.add_class::<py_bindings::PySurfaceModulation>()?;
    m.add_class::<py_bindings::PyBaseCylinder>()?;
    m.add_class::<py_bindings::PyBasePipe>()?;
    m.add_class::<py_bindings::PyBaseRing>()?;
    m.add_class::<py_bindings::PyBaseLens>()?;
    m.add_class::<py_bindings::PyConstantVelocityManifold>()?;
    m.add_class::<py_bindings::PyRibbedPressureShell>()?;
    m.add_class::<py_bindings::PyMonolithicInjectorCrown>()?;
    m.add_class::<py_bindings::PyMonolithicCrownReport>()?;
    m.add_class::<py_bindings::PyHelicalThreadField>()?;
    m.add_class::<py_bindings::PyRadialScrewRingField>()?;

    // Stage 41 Negative-Space Propellant/Coolant Router & Monolithic Engine Synthesizer
    m.add_class::<py_bindings::PyInletPortBoss>()?;
    m.add_class::<py_bindings::PyMonolithicEngineBody>()?;
    m.add_class::<py_bindings::PyMonolithicEngineReport>()?;

    // Stage 43 Polecat + PicoGK Kernel Fusion & Bishop-Frame Sweeps
    m.add_class::<kernel_fusion::PyVariableSweepField>()?;
    m.add_class::<kernel_fusion::PyQuasiCrystalLatticeField>()?;
    m.add_class::<kernel_fusion::PyZeroCopyMeshBuffer>()?;
    m.add_class::<kernel_fusion::PyFusionExecutionReport>()?;
    m.add_class::<kernel_fusion::PyKernelFusionEngine>()?;
    Ok(())
}
