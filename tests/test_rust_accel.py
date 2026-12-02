"""Benchmarks and numerical equivalence suite for Stage 26 Rust PyO3 acceleration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from polecat import (
    RUST_ACCEL_AVAILABLE,
    benchmark_rust_vs_python,
    check_redline_frame,
    parse_and_check_daq_batch,
    run_monte_carlo_tolerance,
    solve_water_hammer_moc,
    sweep_chamber_acoustics,
)
from polecat.core_accel import backend_name, create_daq_ring_buffer
from polecat.daq.stream_bridge import (
    DAQPacket,
    encode_binary_daq_frame,
    evaluate_redline_frame,
    parse_and_check_binary_stream,
)
from polecat.gui.main_window import PolecatMainWindow

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

_QAPP_HOLDER: list[object] = []


def _get_qapp() -> QApplication:
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        if not _QAPP_HOLDER:
            _QAPP_HOLDER.append(existing)
        return existing
    app = QApplication([])
    _QAPP_HOLDER.append(app)
    return app


def test_rust_extension_is_compiled_and_loaded() -> None:
    """Verify compiled polecat_core extension imports cleanly from .venv."""
    assert RUST_ACCEL_AVAILABLE is True
    assert backend_name() == "rust_pyo3"


def test_monte_carlo_tolerance_equivalence_and_sub_5ms_speed() -> None:
    """Compare Rust vs Python 10,000-sample tolerance MC (rtol < 1e-9, Rust < 5 ms)."""
    # Warmup Rayon worker pool once before measuring tight 5 ms target
    _ = run_monte_carlo_tolerance(n_samples=256, force_python=False)

    rust_res = run_monte_carlo_tolerance(n_samples=10_000, force_python=False)
    py_res = run_monte_carlo_tolerance(n_samples=10_000, force_python=True)

    assert rust_res.backend == "rust_pyo3"
    assert py_res.backend == "python_numpy"
    assert rust_res.n_samples == 10_000
    assert math.isclose(rust_res.worst_case_fos, py_res.worst_case_fos, rel_tol=1.0e-9)
    assert math.isclose(rust_res.p1_margin, py_res.p1_margin, rel_tol=1.0e-9, abs_tol=1.0e-12)
    assert math.isclose(rust_res.p5_margin, py_res.p5_margin, rel_tol=1.0e-9, abs_tol=1.0e-12)
    assert math.isclose(rust_res.p50_margin, py_res.p50_margin, rel_tol=1.0e-9, abs_tol=1.0e-12)
    assert math.isclose(rust_res.mean_fos, py_res.mean_fos, rel_tol=1.0e-9)
    assert rust_res.structural_failures == py_res.structural_failures
    assert rust_res.thermal_failures == py_res.thermal_failures
    assert rust_res.combined_failures == py_res.combined_failures
    assert rust_res.total_failures == py_res.total_failures

    assert rust_res.elapsed_ms < 5.0
    assert py_res.elapsed_ms > rust_res.elapsed_ms


def test_water_hammer_moc_equivalence_and_speedup() -> None:
    """Verify 1D unsteady MOC solver equivalence (rtol < 1e-9) between Rust and Python."""
    kwargs = {
        "density_kg_m3": 1141.0,
        "viscosity_pa_s": 1.9e-4,
        "bulk_modulus_pa": 1.05e9,
        "mdot_steady_kg_s": 0.55,
        "pipe_diameter_m": 0.016,
        "pipe_length_m": 1.4,
        "upstream_pressure_pa": 5.0e6,
        "downstream_pressure_pa": 3.4e6,
        "transient_duration_s": 0.050,
        "n_seg": 16,
    }
    moc_rust = solve_water_hammer_moc(**kwargs, force_python=False)
    moc_py = solve_water_hammer_moc(**kwargs, force_python=True)

    assert moc_rust.backend == "rust_pyo3"
    assert moc_py.backend == "python_numpy"
    assert np.allclose(moc_rust.t_s, moc_py.t_s, rtol=1.0e-9, atol=1.0e-12)
    assert np.allclose(moc_rust.valve_opening, moc_py.valve_opening, rtol=1.0e-9, atol=1.0e-12)
    assert np.allclose(
        moc_rust.P_valve_upstream_Pa, moc_py.P_valve_upstream_Pa, rtol=1.0e-9, atol=1.0e-6
    )
    assert np.allclose(moc_rust.P_manifold_Pa, moc_py.P_manifold_Pa, rtol=1.0e-9, atol=1.0e-6)
    assert np.allclose(moc_rust.Q_valve_m3_s, moc_py.Q_valve_m3_s, rtol=1.0e-9, atol=1.0e-12)
    assert math.isclose(moc_rust.wave_speed_m_s, moc_py.wave_speed_m_s, rel_tol=1.0e-9)
    assert math.isclose(moc_rust.P_surge_max_Pa, moc_py.P_surge_max_Pa, rel_tol=1.0e-9)
    assert math.isclose(moc_rust.surge_ratio, moc_py.surge_ratio, rel_tol=1.0e-9)
    assert moc_py.elapsed_ms > moc_rust.elapsed_ms


def test_chamber_acoustics_grid_sweep_equivalence_and_speedup() -> None:
    """Verify parallel Rayon 1L/2L/1T/2T/1R & Helmholtz grid sweep equivalence (rtol < 1e-9)."""
    l_grid = np.linspace(0.08, 0.35, 50)
    r_grid = np.linspace(0.02, 0.08, 50)

    ac_rust = sweep_chamber_acoustics(l_c_grid_m=l_grid, r_c_grid_m=r_grid, force_python=False)
    ac_py = sweep_chamber_acoustics(l_c_grid_m=l_grid, r_c_grid_m=r_grid, force_python=True)

    assert ac_rust.backend == "rust_pyo3"
    assert ac_rust.f_1l_hz.shape == (50, 50)
    assert np.allclose(ac_rust.f_1l_hz, ac_py.f_1l_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_2l_hz, ac_py.f_2l_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_1t_hz, ac_py.f_1t_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_2t_hz, ac_py.f_2t_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_1r_hz, ac_py.f_1r_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_helmholtz_hz, ac_py.f_helmholtz_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.f_chug_hz, ac_py.f_chug_hz, rtol=1.0e-9)
    assert np.allclose(ac_rust.chug_margin, ac_py.chug_margin, rtol=1.0e-9)
    assert np.allclose(ac_rust.min_acoustic_margin, ac_py.min_acoustic_margin, rtol=1.0e-9)
    assert np.array_equal(ac_rust.stable_mask, ac_py.stable_mask)
    assert ac_py.elapsed_ms > ac_rust.elapsed_ms


def test_lock_free_daq_ring_buffer_and_high_rate_redline_evaluator() -> None:
    """Verify zero-alloc DAQ ring buffer + >10,000 frames/s redline evaluator & equivalence."""
    # Single-frame evaluator check
    r_rust = check_redline_frame(
        t_s=0.80,
        pc_bar=64.0,
        tc_throat_k=2450.0,
        tc_bulkhead_k=360.0,
        dt_dt_k_s=120.0,
        ignition_window_s=0.25,
        pc_ignition_max_bar=65.0,
        pc_steady_max_bar=58.0,
        pc_steady_min_bar=10.0,
        dt_dt_max_k_s=450.0,
        t_wall_abort_k=520.0,
        t_throat_abort_k=2400.0,
        force_python=False,
    )
    r_py = evaluate_redline_frame(
        DAQPacket(1_000_000, 800.0, 64.0, 2450.0, 360.0),
        t_s=0.80,
        dt_dt_k_s=120.0,
    )
    assert r_rust.abort is True
    assert r_rust.fault_mask == r_py.fault_mask
    assert "STEADY_OVERPRESSURE" in r_rust.reason
    assert "THROAT_OVERTEMP" in r_rust.reason

    # Ring buffer resync test with leading noise bytes + chunked feed
    rb_rust = create_daq_ring_buffer(4096, force_python=False)
    rb_py = create_daq_ring_buffer(4096, force_python=True)
    pkt1 = DAQPacket(100_000, 750.0, 44.5, 1450.0, 340.0)
    pkt2 = DAQPacket(600_000, 910.0, 61.2, 1520.0, 355.0)  # triggers STEADY_OVERPRESSURE
    noisy_stream = (
        b"\x00\xff\x12garbage" + encode_binary_daq_frame(pkt1) + encode_binary_daq_frame(pkt2)
    )
    assert rb_rust.push_bytes(noisy_stream) == len(noisy_stream)
    assert rb_py.push_bytes(noisy_stream) == len(noisy_stream)

    drain_rust = rb_rust.drain_and_check_redlines(0.25, 65.0, 58.0, 10.0, 450.0, 520.0, 2400.0)
    drain_py = rb_py.drain_and_check_redlines(0.25, 65.0, 58.0, 10.0, 450.0, 520.0, 2400.0)
    assert drain_rust[0] == 2
    assert drain_rust[1] == 1
    assert drain_rust[2] == drain_py[2]
    assert math.isclose(drain_rust[3], drain_py[3], rel_tol=1.0e-6)

    # 12,000-frame batch throughput & exact equivalence
    n_frames = 12_000
    stream_buf = bytearray()
    for i in range(n_frames):
        pc_val = 62.5 if i == 9_500 else 43.0
        stream_buf.extend(
            encode_binary_daq_frame(
                DAQPacket(1_000_000 + i * 100, 760.0, pc_val, 1480.0, 350.0, seq_no=i)
            )
        )
    raw_bytes = bytes(stream_buf)

    batch_rust = parse_and_check_binary_stream(raw_bytes)
    batch_py = parse_and_check_daq_batch(raw_bytes, force_python=True)

    assert batch_rust.backend == "rust_pyo3"
    assert batch_rust.parsed_count == n_frames
    assert batch_rust.abort_count == batch_py.abort_count == 1
    assert batch_rust.first_abort_index == batch_py.first_abort_index == 9_500
    assert batch_rust.first_fault_mask == batch_py.first_fault_mask
    assert math.isclose(batch_rust.peak_pc_bar, batch_py.peak_pc_bar, rel_tol=1.0e-6)

    fps = batch_rust.parsed_count / max(1.0e-6, batch_rust.elapsed_ms * 1.0e-3)
    assert fps > 10_000.0


def test_benchmark_and_workstation_console_logs_speedup(tmp_path: Path) -> None:
    """Verify full benchmark summary & workstation console speedup log."""
    summary = benchmark_rust_vs_python(mc_samples=10_000, daq_frames=10_000)
    print(f"\n{summary.summary_line}")
    assert summary.backend == "rust_pyo3"
    assert summary.mc_speedup_x > 1.0
    assert summary.daq_throughput_fps > 10_000.0

    app = _get_qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=tmp_path / "polecat_memory.db",
    )
    win.log_rust_accel_benchmark(mc_samples=10_000, daq_frames=10_000)
    console_txt = win.console_log.toPlainText()
    assert "polecat_core" in console_txt
    assert "x)" in console_txt

    win.close()
    app.processEvents()
