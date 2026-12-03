#![forbid(unsafe_code)]

mod cam;
mod daq;
mod fea;
mod fluids;
mod geom;
mod physics;

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn polecat_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(physics::run_monte_carlo_tolerance, m)?)?;
    m.add_function(wrap_pyfunction!(physics::solve_water_hammer_moc, m)?)?;
    m.add_function(wrap_pyfunction!(physics::sweep_chamber_acoustics, m)?)?;
    m.add_function(wrap_pyfunction!(daq::check_redline_frame, m)?)?;
    m.add_function(wrap_pyfunction!(daq::parse_and_check_daq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(cam::compile_lathe_gcode, m)?)?;
    m.add_function(wrap_pyfunction!(cam::slice_sparse_field_for_lpbf, m)?)?;
    m.add_function(wrap_pyfunction!(fea::solve_native_voxel_fem, m)?)?;
    m.add_function(wrap_pyfunction!(fluids::solve_two_phase_regen_cooling, m)?)?;
    m.add_function(wrap_pyfunction!(geom::align_scan_to_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(geom::diff_sparse_fields, m)?)?;
    m.add_function(wrap_pyfunction!(geom::perturb_sdf_as_built, m)?)?;
    m.add_class::<daq::LockFreeDAQRingBuffer>()?;
    m.add_class::<cam::PyLatheProgram>()?;
    m.add_class::<cam::PyLpbfSliceStack>()?;
    m.add_class::<fea::PyVoxelFemSolution>()?;
    m.add_class::<fluids::PyTwoPhaseCoolingSolution>()?;
    m.add_class::<geom::PySdfNode>()?;
    m.add_class::<geom::PySparseField>()?;
    m.add_class::<geom::PyExtractedMesh>()?;
    m.add_class::<geom::PySdfDfmReport>()?;
    m.add_class::<geom::PySdfDiffReport>()?;
    m.add_class::<geom::PyMetrologyReport>()?;
    m.add_class::<geom::PyHelicalChannelField>()?;
    m.add_class::<geom::PyLatticeField>()?;
    m.add_class::<geom::PyTpmsField>()?;
    Ok(())
}
