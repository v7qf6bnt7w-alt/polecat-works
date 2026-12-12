//! Lock-free Experimental Worklab DAQ ingestion (`worklab_daq`).

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TelemetryFrame {
    pub timestamp_s: f64,
    pub chamber_pressure_pa: f64,
    pub thrust_n: f64,
    pub wall_temp_k: f64,
}
