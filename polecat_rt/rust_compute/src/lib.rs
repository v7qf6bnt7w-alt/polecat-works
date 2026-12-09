#![forbid(unsafe_code)]

mod conjugate_cht;
mod daq_ring;
mod fea;
mod fluids;
mod physics;

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn polecat_rt_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(physics::run_monte_carlo_tolerance, m)?)?;
    m.add_function(wrap_pyfunction!(physics::solve_water_hammer_moc, m)?)?;
    m.add_function(wrap_pyfunction!(physics::sweep_chamber_acoustics, m)?)?;
    m.add_function(wrap_pyfunction!(daq_ring::check_redline_frame, m)?)?;
    m.add_function(wrap_pyfunction!(daq_ring::parse_and_check_daq_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fea::solve_native_voxel_fem, m)?)?;
    m.add_function(wrap_pyfunction!(fluids::solve_two_phase_regen_cooling, m)?)?;
    m.add_function(wrap_pyfunction!(conjugate_cht::solve_conjugate_cht, m)?)?;
    m.add_class::<daq_ring::LockFreeDAQRingBuffer>()?;
    m.add_class::<fea::PyVoxelFemSolution>()?;
    m.add_class::<fluids::PyTwoPhaseCoolingSolution>()?;
    m.add_class::<conjugate_cht::PyConjugateChtSolution>()?;
    Ok(())
}
