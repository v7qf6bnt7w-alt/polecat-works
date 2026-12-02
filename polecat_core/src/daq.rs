use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::time::Instant;

const FRAME_SIZE: usize = 26;
const SYNC0: u8 = 0xAA;
const SYNC1: u8 = 0x55;

pub const FAULT_IGNITION_OVERPRESSURE: u32 = 1 << 0;
pub const FAULT_STEADY_OVERPRESSURE: u32 = 1 << 1;
pub const FAULT_FLAMEOUT_UNDERPRESSURE: u32 = 1 << 2;
pub const FAULT_THROAT_OVERTEMP: u32 = 1 << 3;
pub const FAULT_WALL_OVERTEMP: u32 = 1 << 4;
pub const FAULT_THERMAL_RUNAWAY_DTDT: u32 = 1 << 5;

#[allow(dead_code)]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedlineDecision {
    pub abort: bool,
    pub fault_mask: u32,
    pub reason: String,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_redline_inline(
    t_s: f64,
    pc_bar: f64,
    tc_throat_k: f64,
    tc_bulkhead_k: f64,
    dt_dt_k_s: f64,
    ignition_window_s: f64,
    pc_ignition_max_bar: f64,
    pc_steady_max_bar: f64,
    pc_steady_min_bar: f64,
    dt_dt_max_k_s: f64,
    t_wall_abort_k: f64,
    t_throat_abort_k: f64,
) -> (bool, u32) {
    let mut mask = 0u32;
    if t_s <= ignition_window_s {
        if pc_bar > pc_ignition_max_bar {
            mask |= FAULT_IGNITION_OVERPRESSURE;
        }
    } else {
        if pc_bar > pc_steady_max_bar {
            mask |= FAULT_STEADY_OVERPRESSURE;
        }
        if pc_bar < pc_steady_min_bar {
            mask |= FAULT_FLAMEOUT_UNDERPRESSURE;
        }
    }
    if tc_throat_k > t_throat_abort_k {
        mask |= FAULT_THROAT_OVERTEMP;
    }
    if tc_bulkhead_k > t_wall_abort_k {
        mask |= FAULT_WALL_OVERTEMP;
    }
    if dt_dt_k_s > dt_dt_max_k_s {
        mask |= FAULT_THERMAL_RUNAWAY_DTDT;
    }
    (mask != 0, mask)
}

fn format_fault_mask(mask: u32) -> String {
    if mask == 0 {
        return "NOMINAL".to_owned();
    }
    let mut labels = Vec::with_capacity(6);
    if (mask & FAULT_IGNITION_OVERPRESSURE) != 0 {
        labels.push("IGNITION_OVERPRESSURE");
    }
    if (mask & FAULT_STEADY_OVERPRESSURE) != 0 {
        labels.push("STEADY_OVERPRESSURE");
    }
    if (mask & FAULT_FLAMEOUT_UNDERPRESSURE) != 0 {
        labels.push("FLAMEOUT_UNDERPRESSURE");
    }
    if (mask & FAULT_THROAT_OVERTEMP) != 0 {
        labels.push("THROAT_OVERTEMP");
    }
    if (mask & FAULT_WALL_OVERTEMP) != 0 {
        labels.push("WALL_OVERTEMP");
    }
    if (mask & FAULT_THERMAL_RUNAWAY_DTDT) != 0 {
        labels.push("THERMAL_RUNAWAY_DTDT");
    }
    labels.join("|")
}

/// Real-time single-frame redline threshold evaluator.
///
/// Returns `(abort, fault_mask, reason_str)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn check_redline_frame(
    t_s: f64,
    pc_bar: f64,
    tc_throat_k: f64,
    tc_bulkhead_k: f64,
    dt_dt_k_s: f64,
    ignition_window_s: f64,
    pc_ignition_max_bar: f64,
    pc_steady_max_bar: f64,
    pc_steady_min_bar: f64,
    dt_dt_max_k_s: f64,
    t_wall_abort_k: f64,
    t_throat_abort_k: f64,
) -> (bool, u32, String) {
    let (abort, mask) = eval_redline_inline(
        t_s,
        pc_bar,
        tc_throat_k,
        tc_bulkhead_k,
        dt_dt_k_s,
        ignition_window_s,
        pc_ignition_max_bar,
        pc_steady_max_bar,
        pc_steady_min_bar,
        dt_dt_max_k_s,
        t_wall_abort_k,
        t_throat_abort_k,
    );
    (abort, mask, format_fault_mask(mask))
}

#[inline]
fn decode_26_byte_frame(slice: &[u8; FRAME_SIZE]) -> Option<(u64, f32, f32, f32, f32)> {
    if slice[0] != SYNC0 || slice[1] != SYNC1 {
        return None;
    }
    let ts_us = u64::from_le_bytes([
        slice[2], slice[3], slice[4], slice[5], slice[6], slice[7], slice[8], slice[9],
    ]);
    let f_n = f32::from_le_bytes([slice[10], slice[11], slice[12], slice[13]]);
    let pc_bar = f32::from_le_bytes([slice[14], slice[15], slice[16], slice[17]]);
    let tc_th = f32::from_le_bytes([slice[18], slice[19], slice[20], slice[21]]);
    let tc_bh = f32::from_le_bytes([slice[22], slice[23], slice[24], slice[25]]);
    if !(f_n.is_finite() && pc_bar.is_finite() && tc_th.is_finite() && tc_bh.is_finite()) {
        return None;
    }
    Some((ts_us, f_n, pc_bar, tc_th, tc_bh))
}

/// Zero-allocation contiguous byte-stream DAQ parser + inline redline threshold evaluator.
///
/// Parses all valid `0xAA 0x55` 26-byte frames in `raw_bytes` without heap allocations, returning:
/// `(parsed_count, abort_count, first_abort_index, first_fault_mask,
///   peak_pc_bar, max_tc_throat_k, elapsed_ms)`
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn parse_and_check_daq_batch(
    py: Python<'_>,
    raw_bytes: &[u8],
    ignition_window_s: f64,
    pc_ignition_max_bar: f64,
    pc_steady_max_bar: f64,
    pc_steady_min_bar: f64,
    dt_dt_max_k_s: f64,
    t_wall_abort_k: f64,
    t_throat_abort_k: f64,
) -> (usize, usize, i64, u32, f64, f64, f64) {
    let len = raw_bytes.len();
    let ptr_len = len;
    // Borrow raw_bytes cleanly into local slice while releasing GIL is unnecessary for small copies
    // or we iterate directly over raw_bytes with zero heap allocation!
    let _ = py;
    let t0 = Instant::now();

    let mut parsed_count = 0usize;
    let mut abort_count = 0usize;
    let mut first_abort_index = -1_i64;
    let mut first_fault_mask = 0u32;
    let mut peak_pc_bar = 0.0_f64;
    let mut max_tc_throat_k = 0.0_f64;

    let mut t0_us: Option<u64> = None;
    let mut prev_t_s = 0.0_f64;
    let mut prev_tc_th = 0.0_f64;
    let mut idx = 0usize;

    while idx + FRAME_SIZE <= ptr_len {
        if raw_bytes[idx] == SYNC0 && raw_bytes[idx + 1] == SYNC1 {
            let chunk: [u8; FRAME_SIZE] = [
                raw_bytes[idx],
                raw_bytes[idx + 1],
                raw_bytes[idx + 2],
                raw_bytes[idx + 3],
                raw_bytes[idx + 4],
                raw_bytes[idx + 5],
                raw_bytes[idx + 6],
                raw_bytes[idx + 7],
                raw_bytes[idx + 8],
                raw_bytes[idx + 9],
                raw_bytes[idx + 10],
                raw_bytes[idx + 11],
                raw_bytes[idx + 12],
                raw_bytes[idx + 13],
                raw_bytes[idx + 14],
                raw_bytes[idx + 15],
                raw_bytes[idx + 16],
                raw_bytes[idx + 17],
                raw_bytes[idx + 18],
                raw_bytes[idx + 19],
                raw_bytes[idx + 20],
                raw_bytes[idx + 21],
                raw_bytes[idx + 22],
                raw_bytes[idx + 23],
                raw_bytes[idx + 24],
                raw_bytes[idx + 25],
            ];
            if let Some((ts_us, _f_n, pc_f32, tc_th_f32, tc_bh_f32)) = decode_26_byte_frame(&chunk) {
                let start_us = *t0_us.get_or_insert(ts_us);
                let t_s = (ts_us.saturating_sub(start_us) as f64) * 1.0e-6;
                let pc_bar = pc_f32 as f64;
                let tc_th = tc_th_f32 as f64;
                let tc_bh = tc_bh_f32 as f64;

                let dt_dt = if parsed_count > 0 && t_s > prev_t_s {
                    (tc_th - prev_tc_th) / (t_s - prev_t_s)
                } else {
                    0.0
                };
                prev_t_s = t_s;
                prev_tc_th = tc_th;

                if pc_bar > peak_pc_bar {
                    peak_pc_bar = pc_bar;
                }
                if tc_th > max_tc_throat_k {
                    max_tc_throat_k = tc_th;
                }

                let (aborted, mask) = eval_redline_inline(
                    t_s,
                    pc_bar,
                    tc_th,
                    tc_bh,
                    dt_dt,
                    ignition_window_s,
                    pc_ignition_max_bar,
                    pc_steady_max_bar,
                    pc_steady_min_bar,
                    dt_dt_max_k_s,
                    t_wall_abort_k,
                    t_throat_abort_k,
                );
                if aborted {
                    if abort_count == 0 {
                        first_abort_index = parsed_count as i64;
                        first_fault_mask = mask;
                    }
                    abort_count += 1;
                }

                parsed_count += 1;
                idx += FRAME_SIZE;
                continue;
            }
        }
        idx += 1;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    (
        parsed_count,
        abort_count,
        first_abort_index,
        first_fault_mask,
        peak_pc_bar,
        max_tc_throat_k,
        elapsed_ms,
    )
}

/// Lock-free pre-allocated SPSC ring buffer for high-rate binary DAQ frame ingestion.
#[pyclass]
pub struct LockFreeDAQRingBuffer {
    storage: Box<[AtomicU8]>,
    mask: usize,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl LockFreeDAQRingBuffer {
    #[inline]
    fn available_with(&self, head: usize, tail: usize) -> usize {
        head.wrapping_sub(tail)
    }

    #[inline]
    fn peek_byte(&self, idx: usize) -> u8 {
        self.storage[idx & self.mask].load(Ordering::Relaxed)
    }
}

#[pymethods]
impl LockFreeDAQRingBuffer {
    #[new]
    #[pyo3(signature = (capacity=65536))]
    pub fn new(capacity: usize) -> PyResult<Self> {
        let cap = capacity.max(64).next_power_of_two();
        let storage: Box<[AtomicU8]> = (0..cap).map(|_| AtomicU8::new(0)).collect();
        Ok(Self {
            storage,
            mask: cap - 1,
            capacity: cap,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn available_bytes(&self) -> usize {
        let h = self.head.load(Ordering::Acquire);
        let t = self.tail.load(Ordering::Acquire);
        self.available_with(h, t)
    }

    pub fn clear(&self) {
        let h = self.head.load(Ordering::Acquire);
        self.tail.store(h, Ordering::Release);
    }

    /// Push raw incoming UDP/Serial bytes into the ring buffer without heap allocation.
    pub fn push_bytes(&self, data: &[u8]) -> usize {
        let h = self.head.load(Ordering::Relaxed);
        let t = self.tail.load(Ordering::Acquire);
        let free = self.capacity - self.available_with(h, t);
        let to_write = data.len().min(free);
        for (i, &b) in data[..to_write].iter().enumerate() {
            let slot = h.wrapping_add(i) & self.mask;
            self.storage[slot].store(b, Ordering::Relaxed);
        }
        self.head.store(h.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Scan to the next `0xAA 0x55` sync marker and decode one 26-byte telemetry frame.
    pub fn pop_frame(&self) -> Option<(u64, f32, f32, f32, f32)> {
        let h = self.head.load(Ordering::Acquire);
        let mut t = self.tail.load(Ordering::Relaxed);

        while self.available_with(h, t) >= FRAME_SIZE {
            if self.peek_byte(t) == SYNC0 && self.peek_byte(t.wrapping_add(1)) == SYNC1 {
                let mut frame = [0u8; FRAME_SIZE];
                for (i, byte_slot) in frame.iter_mut().enumerate() {
                    *byte_slot = self.peek_byte(t.wrapping_add(i));
                }
                if let Some(decoded) = decode_26_byte_frame(&frame) {
                    self.tail.store(t.wrapping_add(FRAME_SIZE), Ordering::Release);
                    return Some(decoded);
                }
            }
            t = t.wrapping_add(1);
        }
        self.tail.store(t, Ordering::Release);
        None
    }

    /// Drain all currently buffered complete frames and evaluate redlines inline.
    ///
    /// Returns `(parsed_count, abort_count, first_fault_mask, peak_pc_bar)`.
    #[allow(clippy::too_many_arguments)]
    pub fn drain_and_check_redlines(
        &self,
        ignition_window_s: f64,
        pc_ignition_max_bar: f64,
        pc_steady_max_bar: f64,
        pc_steady_min_bar: f64,
        dt_dt_max_k_s: f64,
        t_wall_abort_k: f64,
        t_throat_abort_k: f64,
    ) -> (usize, usize, u32, f64) {
        let mut parsed = 0usize;
        let mut aborts = 0usize;
        let mut first_mask = 0u32;
        let mut peak_pc = 0.0_f64;
        let mut t0_us: Option<u64> = None;
        let mut prev_t_s = 0.0_f64;
        let mut prev_tc_th = 0.0_f64;

        while let Some((ts_us, _f_n, pc_f32, tc_th_f32, tc_bh_f32)) = self.pop_frame() {
            let start_us = *t0_us.get_or_insert(ts_us);
            let t_s = (ts_us.saturating_sub(start_us) as f64) * 1.0e-6;
            let pc_bar = pc_f32 as f64;
            let tc_th = tc_th_f32 as f64;
            let tc_bh = tc_bh_f32 as f64;
            let dt_dt = if parsed > 0 && t_s > prev_t_s {
                (tc_th - prev_tc_th) / (t_s - prev_t_s)
            } else {
                0.0
            };
            prev_t_s = t_s;
            prev_tc_th = tc_th;
            if pc_bar > peak_pc {
                peak_pc = pc_bar;
            }
            let (aborted, mask) = eval_redline_inline(
                t_s,
                pc_bar,
                tc_th,
                tc_bh,
                dt_dt,
                ignition_window_s,
                pc_ignition_max_bar,
                pc_steady_max_bar,
                pc_steady_min_bar,
                dt_dt_max_k_s,
                t_wall_abort_k,
                t_throat_abort_k,
            );
            if aborted {
                if aborts == 0 {
                    first_mask = mask;
                }
                aborts += 1;
            }
            parsed += 1;
        }
        (parsed, aborts, first_mask, peak_pc)
    }
}
