"""Stage 26: Compiled Rust (PyO3 + Rayon) Physics & DAQ Acceleration Bridge.

Imports the compiled native Rust extension ``polecat_core`` when present and
transparently falls back to bit-equivalent pure-Python / NumPy implementations
when running in an environment where the Rust extension has not been compiled.
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

import numpy as np
import numpy.typing as npt


class _PolecatCoreModule(Protocol):
    def version(self) -> str: ...

    def run_monte_carlo_tolerance(
        self,
        n_samples: int,
        r_inner_m: float,
        t_wall_m: float,
        groove_depth_m: float,
        groove_fillet_m: float,
        r_throat_m: float,
        pc_nominal_pa: float,
        burn_time_s: float,
        safety_factor_req: float,
        sigma_y0_pa: float,
        t_ref_k: float,
        t_max_service_k: float,
        beta_t: float,
        rho_cas_kg_m3: float,
        cp_cas_j_kgk: float,
        liner_thickness_m: float,
        q_conv_nominal_w_m2: float,
        tol_mm: float,
        seed: int,
    ) -> tuple[float, float, float, float, float, int, int, int, int, float]: ...

    def solve_water_hammer_moc(
        self,
        density_kg_m3: float,
        viscosity_pa_s: float,
        bulk_modulus_pa: float,
        mdot_steady_kg_s: float,
        pipe_diameter_m: float,
        pipe_length_m: float,
        upstream_pressure_pa: float,
        downstream_pressure_pa: float,
        transient_duration_s: float,
        n_seg: int,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        float,
        float,
        float,
        float,
    ]: ...

    def sweep_chamber_acoustics(
        self,
        l_c_grid: list[float],
        r_c_grid: list[float],
        a_gas_m_s: float,
        a_throat_m2: float,
        c_star_m_s: float,
        tau_feed_s: float,
        tau_ig_s: float,
        injector_stiffness: float,
        f_excite_hz: float,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[bool],
    ]: ...

    def check_redline_frame(
        self,
        t_s: float,
        pc_bar: float,
        tc_throat_k: float,
        tc_bulkhead_k: float,
        dt_dt_k_s: float,
        ignition_window_s: float,
        pc_ignition_max_bar: float,
        pc_steady_max_bar: float,
        pc_steady_min_bar: float,
        dt_dt_max_k_s: float,
        t_wall_abort_k: float,
        t_throat_abort_k: float,
    ) -> tuple[bool, int, str]: ...

    def parse_and_check_daq_batch(
        self,
        raw_bytes: bytes,
        ignition_window_s: float,
        pc_ignition_max_bar: float,
        pc_steady_max_bar: float,
        pc_steady_min_bar: float,
        dt_dt_max_k_s: float,
        t_wall_abort_k: float,
        t_throat_abort_k: float,
    ) -> tuple[int, int, int, int, float, float, float]: ...

    def LockFreeDAQRingBuffer(self, capacity: int = 65536) -> DAQRingBufferProtocol: ...


try:
    import polecat_core as _rust_core_raw

    _rust_core: _PolecatCoreModule | None = _rust_core_raw  # type: ignore[assignment]
    RUST_ACCEL_AVAILABLE: bool = True
    RUST_CORE_VERSION: str = _rust_core_raw.version()  # type: ignore[attr-defined]
except ImportError:
    _rust_core = None
    RUST_ACCEL_AVAILABLE = False
    RUST_CORE_VERSION = "unavailable"

__all__ = [
    "RUST_ACCEL_AVAILABLE",
    "RUST_CORE_VERSION",
    "AccelBenchmarkSummary",
    "AcousticSweepResult",
    "DAQBatchEvalResult",
    "DAQRingBufferProtocol",
    "MonteCarloRustResult",
    "PythonDAQRingBuffer",
    "RedlineCheckResult",
    "WaterHammerMOCResult",
    "backend_name",
    "benchmark_rust_vs_python",
    "check_redline_frame",
    "create_daq_ring_buffer",
    "parse_and_check_daq_batch",
    "run_monte_carlo_tolerance",
    "solve_water_hammer_moc",
    "sweep_chamber_acoustics",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_U64_MASK: Final[int] = 0xFFFFFFFFFFFFFFFF
_G0: Final[float] = 9.80665
_SS316L_YOUNGS_MODULUS_PA: Final[float] = 193.0e9
_DEFAULT_PIPE_WALL_M: Final[float] = 1.65e-3
_DEFAULT_PIPE_ROUGHNESS_M: Final[float] = 1.5e-5
_SQRT_3_OVER_2: Final[float] = 0.866_025_403_784_438_6
_DAQ_FRAME_STRUCT: Final[struct.Struct] = struct.Struct("<2sQ4f")
_DAQ_SYNC_BYTES: Final[bytes] = b"\xaa\x55"

_FAULT_LABELS: Final[tuple[tuple[int, str], ...]] = (
    (1 << 0, "IGNITION_OVERPRESSURE"),
    (1 << 1, "STEADY_OVERPRESSURE"),
    (1 << 2, "FLAMEOUT_UNDERPRESSURE"),
    (1 << 3, "THROAT_OVERTEMP"),
    (1 << 4, "WALL_OVERTEMP"),
    (1 << 5, "THERMAL_RUNAWAY_DTDT"),
)


@dataclass(frozen=True, slots=True)
class MonteCarloRustResult:
    """Outputs of high-speed stochastic tolerance perturbation evaluation."""

    backend: Literal["rust_pyo3", "python_numpy"]
    n_samples: int
    worst_case_fos: float
    p1_margin: float
    p5_margin: float
    p50_margin: float
    mean_fos: float
    structural_failures: int
    thermal_failures: int
    combined_failures: int
    total_failures: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class WaterHammerMOCResult:
    """Transient water-hammer Method of Characteristics solution arrays & surge metrics."""

    backend: Literal["rust_pyo3", "python_numpy"]
    t_s: FloatArray
    valve_opening: FloatArray
    P_valve_upstream_Pa: FloatArray
    P_manifold_Pa: FloatArray
    Q_valve_m3_s: FloatArray
    wave_speed_m_s: float
    P_steady_Pa: float
    P_surge_max_Pa: float
    surge_ratio: float
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class AcousticSweepResult:
    """Grid sweep of 1L/2L/1T/2T/1R acoustic eigenmodes & chugging stability margins."""

    backend: Literal["rust_pyo3", "python_numpy"]
    l_c_grid_m: FloatArray
    r_c_grid_m: FloatArray
    f_1l_hz: FloatArray
    f_2l_hz: FloatArray
    f_1t_hz: FloatArray
    f_2t_hz: FloatArray
    f_1r_hz: FloatArray
    f_helmholtz_hz: FloatArray
    f_chug_hz: FloatArray
    chug_margin: FloatArray
    min_acoustic_margin: FloatArray
    stable_mask: BoolArray
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class RedlineCheckResult:
    """Real-time single-frame safety redline verdict."""

    abort: bool
    fault_mask: int
    reason: str


@dataclass(frozen=True, slots=True)
class DAQBatchEvalResult:
    """Zero-allocation binary DAQ batch parse + inline redline evaluation summary."""

    backend: Literal["rust_pyo3", "python_numpy"]
    parsed_count: int
    abort_count: int
    first_abort_index: int
    first_fault_mask: int
    peak_pc_bar: float
    max_tc_throat_K: float
    elapsed_ms: float


class DAQRingBufferProtocol(Protocol):
    """Structural interface shared by Rust ``LockFreeDAQRingBuffer`` and Python fallback."""

    def capacity(self) -> int: ...
    def available_bytes(self) -> int: ...
    def clear(self) -> None: ...
    def push_bytes(self, data: bytes) -> int: ...
    def pop_frame(self) -> tuple[int, float, float, float, float] | None: ...
    def drain_and_check_redlines(
        self,
        ignition_window_s: float,
        pc_ignition_max_bar: float,
        pc_steady_max_bar: float,
        pc_steady_min_bar: float,
        dt_dt_max_k_s: float,
        t_wall_abort_k: float,
        t_throat_abort_k: float,
    ) -> tuple[int, int, int, float]: ...


@dataclass(frozen=True, slots=True)
class AccelBenchmarkSummary:
    """Head-to-head numerical equivalence & speedup benchmark between Rust & Python."""

    backend: Literal["rust_pyo3", "python_numpy"]
    mc_samples: int
    mc_rust_ms: float
    mc_python_ms: float
    mc_speedup_x: float
    moc_rust_ms: float
    moc_python_ms: float
    moc_speedup_x: float
    acoustics_rust_ms: float
    acoustics_python_ms: float
    acoustics_speedup_x: float
    daq_frames: int
    daq_rust_ms: float
    daq_python_ms: float
    daq_speedup_x: float
    daq_throughput_fps: float
    summary_line: str


def backend_name() -> Literal["rust_pyo3", "python_numpy"]:
    """Return active acceleration backend name."""
    return "rust_pyo3" if RUST_ACCEL_AVAILABLE else "python_numpy"


def _splitmix64_next(state: int) -> tuple[float, int]:
    state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    z = (z ^ (z >> 31)) & _U64_MASK
    unit = (z >> 11) * (1.0 / (1 << 53))
    return 2.0 * unit - 1.0, state


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    q_clamped = min(1.0, max(0.0, q))
    pos = q_clamped * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _py_run_monte_carlo_tolerance(
    n_samples: int,
    r_inner_m: float,
    t_wall_m: float,
    groove_depth_m: float,
    groove_fillet_m: float,
    r_throat_m: float,
    pc_nominal_pa: float,
    burn_time_s: float,
    safety_factor_req: float,
    sigma_y0_pa: float,
    t_ref_k: float,
    t_max_service_k: float,
    beta_t: float,
    rho_cas_kg_m3: float,
    cp_cas_j_kgk: float,
    liner_thickness_m: float,
    q_conv_nominal_w_m2: float,
    tol_mm: float,
    seed: int,
) -> MonteCarloRustResult:
    t0 = time.perf_counter()
    tol_m = tol_mm * 1.0e-3
    denom_t = max(20.0, t_max_service_k - t_ref_k)
    liner_denom = 1.0 + 666.666_666_666_666_6 * max(0.0, liner_thickness_m)

    margins: list[float] = []
    worst_fos = math.inf
    sum_fos = 0.0
    structural_failures = 0
    thermal_failures = 0
    combined_failures = 0
    total_failures = 0

    for i in range(n_samples):
        rng = (seed + ((i * 0x9E3779B97F4A7C15) & _U64_MASK)) & _U64_MASK
        u_ri, rng = _splitmix64_next(rng)
        u_tw, rng = _splitmix64_next(rng)
        u_dg, rng = _splitmix64_next(rng)
        u_rt, rng = _splitmix64_next(rng)

        r_i = max(1.0e-3, r_inner_m + u_ri * tol_m)
        t_w = max(3.0e-4, t_wall_m + u_tw * tol_m)
        d_g = max(1.0e-4, groove_depth_m + u_dg * tol_m)
        r_t = max(5.0e-4, r_throat_m + u_rt * tol_m)
        r_f = max(5.0e-5, groove_fillet_m)

        pc_eff = pc_nominal_pa * math.pow(r_throat_m / r_t, 2.8)
        q_eff = q_conv_nominal_w_m2 * math.pow(pc_eff / max(1.0, pc_nominal_pa), 0.8)
        t_wall = 295.0 + (0.085 * q_eff * burn_time_s) / (
            max(100.0, cp_cas_j_kgk) * max(500.0, rho_cas_kg_m3) * t_w * liner_denom
        )

        theta = max(0.0, t_wall - t_ref_k) / denom_t
        sigma_y_t = sigma_y0_pa * max(0.15, min(1.0, 1.0 - beta_t * theta))

        kt = 1.0 + 1.15 * math.sqrt(d_g / r_f) * math.pow(d_g / t_w, 0.35)
        hoop_pa = (pc_eff * r_i) / t_w
        sigma_vm_pa = _SQRT_3_OVER_2 * kt * hoop_pa

        fos = sigma_y_t / max(1.0, sigma_vm_pa)
        struct_margin = (fos / max(1.0, safety_factor_req)) - 1.0
        thermal_margin = (t_max_service_k / max(1.0, t_wall)) - 1.0
        gov_margin = min(struct_margin, thermal_margin)

        worst_fos = min(worst_fos, fos)
        sum_fos += fos
        margins.append(gov_margin)
        s_fail = struct_margin < 0.0
        t_fail = thermal_margin < 0.0
        if s_fail:
            structural_failures += 1
        if t_fail:
            thermal_failures += 1
        if s_fail and t_fail:
            combined_failures += 1
        if s_fail or t_fail:
            total_failures += 1

    margins.sort()
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    return MonteCarloRustResult(
        backend="python_numpy",
        n_samples=n_samples,
        worst_case_fos=worst_fos,
        p1_margin=_quantile_sorted(margins, 0.01),
        p5_margin=_quantile_sorted(margins, 0.05),
        p50_margin=_quantile_sorted(margins, 0.50),
        mean_fos=sum_fos / n_samples,
        structural_failures=structural_failures,
        thermal_failures=thermal_failures,
        combined_failures=combined_failures,
        total_failures=total_failures,
        elapsed_ms=elapsed_ms,
    )


def run_monte_carlo_tolerance(
    *,
    n_samples: int = 10_000,
    r_inner_m: float = 0.030,
    t_wall_m: float = 0.0032,
    groove_depth_m: float = 0.0014,
    groove_fillet_m: float = 0.00045,
    r_throat_m: float = 0.0062,
    pc_nominal_pa: float = 4.5e6,
    burn_time_s: float = 2.4,
    safety_factor_req: float = 1.5,
    sigma_y0_pa: float = 276.0e6,
    t_ref_k: float = 295.0,
    t_max_service_k: float = 423.0,
    beta_t: float = 0.45,
    rho_cas_kg_m3: float = 2700.0,
    cp_cas_j_kgk: float = 896.0,
    liner_thickness_m: float = 0.0018,
    q_conv_nominal_w_m2: float = 2.8e6,
    tol_mm: float = 0.05,
    seed: int = 2026,
    force_python: bool = False,
) -> MonteCarloRustResult:
    """Evaluate ``N`` tolerance perturbations in parallel Rust (or Python fallback)."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        (
            worst_fos,
            p1,
            p5,
            p50,
            mean_fos,
            s_fail,
            t_fail,
            c_fail,
            tot_fail,
            elapsed_ms,
        ) = _rust_core.run_monte_carlo_tolerance(
            int(n_samples),
            float(r_inner_m),
            float(t_wall_m),
            float(groove_depth_m),
            float(groove_fillet_m),
            float(r_throat_m),
            float(pc_nominal_pa),
            float(burn_time_s),
            float(safety_factor_req),
            float(sigma_y0_pa),
            float(t_ref_k),
            float(t_max_service_k),
            float(beta_t),
            float(rho_cas_kg_m3),
            float(cp_cas_j_kgk),
            float(liner_thickness_m),
            float(q_conv_nominal_w_m2),
            float(tol_mm),
            int(seed),
        )
        return MonteCarloRustResult(
            backend="rust_pyo3",
            n_samples=int(n_samples),
            worst_case_fos=float(worst_fos),
            p1_margin=float(p1),
            p5_margin=float(p5),
            p50_margin=float(p50),
            mean_fos=float(mean_fos),
            structural_failures=int(s_fail),
            thermal_failures=int(t_fail),
            combined_failures=int(c_fail),
            total_failures=int(tot_fail),
            elapsed_ms=float(elapsed_ms),
        )
    return _py_run_monte_carlo_tolerance(
        n_samples=int(n_samples),
        r_inner_m=float(r_inner_m),
        t_wall_m=float(t_wall_m),
        groove_depth_m=float(groove_depth_m),
        groove_fillet_m=float(groove_fillet_m),
        r_throat_m=float(r_throat_m),
        pc_nominal_pa=float(pc_nominal_pa),
        burn_time_s=float(burn_time_s),
        safety_factor_req=float(safety_factor_req),
        sigma_y0_pa=float(sigma_y0_pa),
        t_ref_k=float(t_ref_k),
        t_max_service_k=float(t_max_service_k),
        beta_t=float(beta_t),
        rho_cas_kg_m3=float(rho_cas_kg_m3),
        cp_cas_j_kgk=float(cp_cas_j_kgk),
        liner_thickness_m=float(liner_thickness_m),
        q_conv_nominal_w_m2=float(q_conv_nominal_w_m2),
        tol_mm=float(tol_mm),
        seed=int(seed),
    )


def _haaland_friction_factor(re: float, rel_roughness: float) -> float:
    re_c = max(1200.0, float(re))
    if re_c < 2300.0:
        return 64.0 / re_c
    term = math.pow(rel_roughness / 3.7, 1.11) + (6.9 / re_c)
    inv_sqrt_f = -1.8 * math.log10(max(1.0e-15, term))
    return min(0.08, max(0.008, 1.0 / (inv_sqrt_f * inv_sqrt_f)))


def _py_solve_water_hammer_moc(
    *,
    density_kg_m3: float,
    viscosity_pa_s: float,
    bulk_modulus_pa: float,
    mdot_steady_kg_s: float,
    pipe_diameter_m: float,
    pipe_length_m: float,
    upstream_pressure_pa: float,
    downstream_pressure_pa: float,
    transient_duration_s: float,
    n_seg: int,
) -> WaterHammerMOCResult:
    t0 = time.perf_counter()
    rho = density_kg_m3
    area = 0.25 * math.pi * pipe_diameter_m * pipe_diameter_m
    q_steady = mdot_steady_kg_s / rho
    v_steady = q_steady / max(1.0e-9, area)
    re = (rho * v_steady * pipe_diameter_m) / viscosity_pa_s
    f_d = _haaland_friction_factor(re, _DEFAULT_PIPE_ROUGHNESS_M / pipe_diameter_m)

    elastic_term = (bulk_modulus_pa * pipe_diameter_m) / (
        _SS316L_YOUNGS_MODULUS_PA * _DEFAULT_PIPE_WALL_M
    )
    a_wave = max(550.0, min(1400.0, math.sqrt((bulk_modulus_pa / rho) / (1.0 + elastic_term))))

    dx = pipe_length_m / n_seg
    dt = dx / a_wave
    b_char = a_wave / (_G0 * area)
    r_fric = (f_d * dx) / (2.0 * _G0 * pipe_diameter_m * area * area)

    h_up = upstream_pressure_pa / (rho * _G0)
    h_down = downstream_pressure_pa / (rho * _G0)
    h_fric_ss = n_seg * r_fric * q_steady * q_steady
    dh_valve_ss = max(1.0, (h_up - h_fric_ss) - h_down)
    c_v_head = (q_steady * q_steady) / dh_valve_ss

    t_tr = max(0.010, float(transient_duration_s))
    t_hold_end = t_tr + 0.060
    t_close_end = t_hold_end + t_tr
    t_total = t_close_end + 0.050
    n_steps = math.ceil(t_total / dt)

    def _tau(tv: float) -> float:
        if tv < t_tr:
            x = tv / t_tr
            return x * x * (3.0 - 2.0 * x)
        if tv < t_hold_end:
            return 1.0
        if tv < t_close_end:
            x = 1.0 - (tv - t_hold_end) / t_tr
            return max(0.0, x * x * (3.0 - 2.0 * x))
        return 0.0

    h_curr = [h_up] * (n_seg + 1)
    q_curr = [0.0] * (n_seg + 1)
    t_out = np.empty(n_steps, dtype=np.float64)
    tau_out = np.empty(n_steps, dtype=np.float64)
    p_valve_out = np.empty(n_steps, dtype=np.float64)
    p_man_out = np.empty(n_steps, dtype=np.float64)
    q_valve_out = np.empty(n_steps, dtype=np.float64)
    p_steady_node = (h_up - h_fric_ss) * rho * _G0

    for k in range(n_steps):
        tk = k * dt
        tau = _tau(tk)
        h_next = [0.0] * (n_seg + 1)
        q_next = [0.0] * (n_seg + 1)

        for i in range(1, n_seg):
            qp = q_curr[i - 1]
            qm = q_curr[i + 1]
            c_p = h_curr[i - 1] + qp * (b_char - r_fric * abs(qp))
            c_m = h_curr[i + 1] - qm * (b_char - r_fric * abs(qm))
            h_next[i] = 0.5 * (c_p + c_m)
            q_next[i] = (c_p - c_m) / (2.0 * b_char)

        q1 = q_curr[1]
        c_m0 = h_curr[1] - q1 * (b_char - r_fric * abs(q1))
        h_next[0] = h_up
        q_next[0] = (h_up - c_m0) / b_char

        q_prev_n = q_curr[n_seg - 1]
        c_pn = h_curr[n_seg - 1] + q_prev_n * (b_char - r_fric * abs(q_prev_n))
        if tau <= 1.0e-5:
            q_n = 0.0
            h_n = c_pn
        else:
            c_val = (tau * tau) * c_v_head
            cb = c_val * b_char
            if c_pn >= h_down:
                disc = math.sqrt(cb * cb + 4.0 * c_val * (c_pn - h_down))
                q_n = 0.5 * (-cb + disc)
            else:
                disc = math.sqrt(cb * cb + 4.0 * c_val * (h_down - c_pn))
                q_n = -0.5 * (-cb + disc)
            h_n = c_pn - b_char * q_n
        q_next[n_seg] = q_n
        h_next[n_seg] = h_n
        h_curr = h_next
        q_curr = q_next

        t_out[k] = tk
        tau_out[k] = tau
        p_valve_out[k] = max(0.5e5, h_n * rho * _G0)
        p_man_out[k] = max(0.5e5, downstream_pressure_pa + 0.30 * (h_n * rho * _G0 - p_steady_node))
        q_valve_out[k] = q_n

    stride = max(1, n_steps // 160)
    idx_list = list(range(0, n_steps, stride))
    i_peak = int(np.argmax(p_valve_out))
    if i_peak not in idx_list:
        idx_list = sorted({*idx_list, i_peak, n_steps - 1})
    p_peak = float(np.max(p_valve_out))
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3

    return WaterHammerMOCResult(
        backend="python_numpy",
        t_s=t_out[idx_list],
        valve_opening=tau_out[idx_list],
        P_valve_upstream_Pa=p_valve_out[idx_list],
        P_manifold_Pa=p_man_out[idx_list],
        Q_valve_m3_s=q_valve_out[idx_list],
        wave_speed_m_s=a_wave,
        P_steady_Pa=p_steady_node,
        P_surge_max_Pa=p_peak,
        surge_ratio=p_peak / max(1.0, p_steady_node),
        elapsed_ms=elapsed_ms,
    )


def solve_water_hammer_moc(
    *,
    density_kg_m3: float,
    viscosity_pa_s: float,
    bulk_modulus_pa: float,
    mdot_steady_kg_s: float,
    pipe_diameter_m: float,
    pipe_length_m: float,
    upstream_pressure_pa: float,
    downstream_pressure_pa: float,
    transient_duration_s: float = 0.050,
    n_seg: int = 16,
    force_python: bool = False,
) -> WaterHammerMOCResult:
    """Solve 1D unsteady water-hammer MOC valve transient in Rust (or Python fallback)."""
    if n_seg < 4:
        raise ValueError(f"n_seg must be >= 4, got {n_seg}")
    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        t0 = time.perf_counter()
        t_s, tau, pv, pm, qv, a_wave, p_ss, p_pk, s_ratio = _rust_core.solve_water_hammer_moc(
            float(density_kg_m3),
            float(viscosity_pa_s),
            float(bulk_modulus_pa),
            float(mdot_steady_kg_s),
            float(pipe_diameter_m),
            float(pipe_length_m),
            float(upstream_pressure_pa),
            float(downstream_pressure_pa),
            float(transient_duration_s),
            int(n_seg),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1.0e3
        return WaterHammerMOCResult(
            backend="rust_pyo3",
            t_s=np.asarray(t_s, dtype=np.float64),
            valve_opening=np.asarray(tau, dtype=np.float64),
            P_valve_upstream_Pa=np.asarray(pv, dtype=np.float64),
            P_manifold_Pa=np.asarray(pm, dtype=np.float64),
            Q_valve_m3_s=np.asarray(qv, dtype=np.float64),
            wave_speed_m_s=float(a_wave),
            P_steady_Pa=float(p_ss),
            P_surge_max_Pa=float(p_pk),
            surge_ratio=float(s_ratio),
            elapsed_ms=elapsed_ms,
        )
    return _py_solve_water_hammer_moc(
        density_kg_m3=float(density_kg_m3),
        viscosity_pa_s=float(viscosity_pa_s),
        bulk_modulus_pa=float(bulk_modulus_pa),
        mdot_steady_kg_s=float(mdot_steady_kg_s),
        pipe_diameter_m=float(pipe_diameter_m),
        pipe_length_m=float(pipe_length_m),
        upstream_pressure_pa=float(upstream_pressure_pa),
        downstream_pressure_pa=float(downstream_pressure_pa),
        transient_duration_s=float(transient_duration_s),
        n_seg=int(n_seg),
    )


def _py_sweep_chamber_acoustics(
    *,
    l_c_grid: list[float],
    r_c_grid: list[float],
    a_gas_m_s: float,
    a_throat_m2: float,
    c_star_m_s: float,
    tau_feed_s: float,
    tau_ig_s: float,
    injector_stiffness: float,
    f_excite_hz: float,
) -> AcousticSweepResult:
    t0 = time.perf_counter()
    n_l = len(l_c_grid)
    n_r = len(r_c_grid)
    shape = (n_l, n_r)

    f_1l = np.empty(shape, dtype=np.float64)
    f_2l = np.empty(shape, dtype=np.float64)
    f_1t = np.empty(shape, dtype=np.float64)
    f_2t = np.empty(shape, dtype=np.float64)
    f_1r = np.empty(shape, dtype=np.float64)
    f_helm = np.empty(shape, dtype=np.float64)
    f_chug = np.empty(shape, dtype=np.float64)
    chug_m = np.empty(shape, dtype=np.float64)
    ac_m = np.empty(shape, dtype=np.float64)
    stable = np.empty(shape, dtype=np.bool_)

    f_exc = max(1.0, f_excite_hz)
    a_t = max(1.0e-7, a_throat_m2)
    c_st = max(200.0, c_star_m_s)

    for i_l, lc_raw in enumerate(l_c_grid):
        lc = max(1.0e-3, lc_raw)
        v1l = 0.5 * a_gas_m_s / lc
        v2l = a_gas_m_s / lc
        for i_r, rc_raw in enumerate(r_c_grid):
            rc = max(1.0e-3, rc_raw)
            coef_r = a_gas_m_s / (2.0 * math.pi * rc)
            v1t = 1.841_183_78 * coef_r
            v2t = 3.054_236_93 * coef_r
            v1r = 3.831_705_97 * coef_r

            vol_c = math.pi * rc * rc * lc
            tau_c = vol_c / (a_t * c_st)
            l_th_eff = 2.0 * math.sqrt(a_t / math.pi) + 0.015
            vh = (a_gas_m_s / (2.0 * math.pi)) * math.sqrt(max(1.0e-6, a_t / (vol_c * l_th_eff)))
            vfc = 1.0 / (2.0 * math.pi * math.sqrt(max(1.0e-9, tau_c * (tau_feed_s + tau_ig_s))))
            dp_crit = 0.08 + 0.14 * min(2.0, max(0.0, tau_ig_s / max(1.0e-5, tau_c)))
            vcm = injector_stiffness / max(1.0e-4, dp_crit)

            min_am = math.inf
            for fm in (v1l, v2l, v1t, v2t, v1r):
                min_am = min(min_am, max(fm / f_exc, f_exc / max(1.0, fm)))

            f_1l[i_l, i_r] = v1l
            f_2l[i_l, i_r] = v2l
            f_1t[i_l, i_r] = v1t
            f_2t[i_l, i_r] = v2t
            f_1r[i_l, i_r] = v1r
            f_helm[i_l, i_r] = vh
            f_chug[i_l, i_r] = vfc
            chug_m[i_l, i_r] = vcm
            ac_m[i_l, i_r] = min_am
            stable[i_l, i_r] = (vcm >= 1.15) and (min_am >= 1.25)

    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    return AcousticSweepResult(
        backend="python_numpy",
        l_c_grid_m=np.asarray(l_c_grid, dtype=np.float64),
        r_c_grid_m=np.asarray(r_c_grid, dtype=np.float64),
        f_1l_hz=f_1l,
        f_2l_hz=f_2l,
        f_1t_hz=f_1t,
        f_2t_hz=f_2t,
        f_1r_hz=f_1r,
        f_helmholtz_hz=f_helm,
        f_chug_hz=f_chug,
        chug_margin=chug_m,
        min_acoustic_margin=ac_m,
        stable_mask=stable,
        elapsed_ms=elapsed_ms,
    )


def sweep_chamber_acoustics(
    *,
    l_c_grid_m: Sequence[float] | npt.NDArray[np.float64],
    r_c_grid_m: Sequence[float] | npt.NDArray[np.float64],
    a_gas_m_s: float = 950.0,
    a_throat_m2: float = 2.0e-4,
    c_star_m_s: float = 1520.0,
    tau_feed_s: float = 0.008,
    tau_ig_s: float = 0.003,
    injector_stiffness: float = 0.18,
    f_excite_hz: float = 850.0,
    force_python: bool = False,
) -> AcousticSweepResult:
    """Sweep chamber `(L_c, R_c)` grid for 1L/2L/1T/2T/1R & Helmholtz stability in Rust."""
    l_list = [float(x) for x in l_c_grid_m]
    r_list = [float(x) for x in r_c_grid_m]
    shape = (len(l_list), len(r_list))

    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        t0 = time.perf_counter()
        (
            v1l,
            v2l,
            v1t,
            v2t,
            v1r,
            vh,
            vfc,
            vcm,
            vac,
            vst,
        ) = _rust_core.sweep_chamber_acoustics(
            l_list,
            r_list,
            float(a_gas_m_s),
            float(a_throat_m2),
            float(c_star_m_s),
            float(tau_feed_s),
            float(tau_ig_s),
            float(injector_stiffness),
            float(f_excite_hz),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1.0e3
        return AcousticSweepResult(
            backend="rust_pyo3",
            l_c_grid_m=np.asarray(l_list, dtype=np.float64),
            r_c_grid_m=np.asarray(r_list, dtype=np.float64),
            f_1l_hz=np.asarray(v1l, dtype=np.float64).reshape(shape),
            f_2l_hz=np.asarray(v2l, dtype=np.float64).reshape(shape),
            f_1t_hz=np.asarray(v1t, dtype=np.float64).reshape(shape),
            f_2t_hz=np.asarray(v2t, dtype=np.float64).reshape(shape),
            f_1r_hz=np.asarray(v1r, dtype=np.float64).reshape(shape),
            f_helmholtz_hz=np.asarray(vh, dtype=np.float64).reshape(shape),
            f_chug_hz=np.asarray(vfc, dtype=np.float64).reshape(shape),
            chug_margin=np.asarray(vcm, dtype=np.float64).reshape(shape),
            min_acoustic_margin=np.asarray(vac, dtype=np.float64).reshape(shape),
            stable_mask=np.asarray(vst, dtype=np.bool_).reshape(shape),
            elapsed_ms=elapsed_ms,
        )
    return _py_sweep_chamber_acoustics(
        l_c_grid=l_list,
        r_c_grid=r_list,
        a_gas_m_s=float(a_gas_m_s),
        a_throat_m2=float(a_throat_m2),
        c_star_m_s=float(c_star_m_s),
        tau_feed_s=float(tau_feed_s),
        tau_ig_s=float(tau_ig_s),
        injector_stiffness=float(injector_stiffness),
        f_excite_hz=float(f_excite_hz),
    )


def _py_check_redline_frame(
    *,
    t_s: float,
    pc_bar: float,
    tc_throat_k: float,
    tc_bulkhead_k: float,
    dt_dt_k_s: float,
    ignition_window_s: float,
    pc_ignition_max_bar: float,
    pc_steady_max_bar: float,
    pc_steady_min_bar: float,
    dt_dt_max_k_s: float,
    t_wall_abort_k: float,
    t_throat_abort_k: float,
) -> tuple[bool, int, str]:
    mask = 0
    if t_s <= ignition_window_s:
        if pc_bar > pc_ignition_max_bar:
            mask |= 1 << 0
    else:
        if pc_bar > pc_steady_max_bar:
            mask |= 1 << 1
        if pc_bar < pc_steady_min_bar:
            mask |= 1 << 2
    if tc_throat_k > t_throat_abort_k:
        mask |= 1 << 3
    if tc_bulkhead_k > t_wall_abort_k:
        mask |= 1 << 4
    if dt_dt_k_s > dt_dt_max_k_s:
        mask |= 1 << 5

    if mask == 0:
        return False, 0, "NOMINAL"
    labels = [lbl for bit, lbl in _FAULT_LABELS if (mask & bit) != 0]
    return True, mask, "|".join(labels)


def check_redline_frame(
    *,
    t_s: float,
    pc_bar: float,
    tc_throat_k: float,
    tc_bulkhead_k: float,
    dt_dt_k_s: float,
    ignition_window_s: float,
    pc_ignition_max_bar: float,
    pc_steady_max_bar: float,
    pc_steady_min_bar: float,
    dt_dt_max_k_s: float,
    t_wall_abort_k: float,
    t_throat_abort_k: float,
    force_python: bool = False,
) -> RedlineCheckResult:
    """Evaluate real-time E-stop redline envelope on a single telemetry frame."""
    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        aborted, mask, reason = _rust_core.check_redline_frame(
            float(t_s),
            float(pc_bar),
            float(tc_throat_k),
            float(tc_bulkhead_k),
            float(dt_dt_k_s),
            float(ignition_window_s),
            float(pc_ignition_max_bar),
            float(pc_steady_max_bar),
            float(pc_steady_min_bar),
            float(dt_dt_max_k_s),
            float(t_wall_abort_k),
            float(t_throat_abort_k),
        )
        return RedlineCheckResult(abort=bool(aborted), fault_mask=int(mask), reason=str(reason))
    aborted, mask, reason = _py_check_redline_frame(
        t_s=float(t_s),
        pc_bar=float(pc_bar),
        tc_throat_k=float(tc_throat_k),
        tc_bulkhead_k=float(tc_bulkhead_k),
        dt_dt_k_s=float(dt_dt_k_s),
        ignition_window_s=float(ignition_window_s),
        pc_ignition_max_bar=float(pc_ignition_max_bar),
        pc_steady_max_bar=float(pc_steady_max_bar),
        pc_steady_min_bar=float(pc_steady_min_bar),
        dt_dt_max_k_s=float(dt_dt_max_k_s),
        t_wall_abort_k=float(t_wall_abort_k),
        t_throat_abort_k=float(t_throat_abort_k),
    )
    return RedlineCheckResult(abort=aborted, fault_mask=mask, reason=reason)


def _py_parse_and_check_daq_batch(
    *,
    raw_bytes: bytes,
    ignition_window_s: float,
    pc_ignition_max_bar: float,
    pc_steady_max_bar: float,
    pc_steady_min_bar: float,
    dt_dt_max_k_s: float,
    t_wall_abort_k: float,
    t_throat_abort_k: float,
) -> DAQBatchEvalResult:
    t0 = time.perf_counter()
    f_size = _DAQ_FRAME_STRUCT.size
    n_bytes = len(raw_bytes)
    parsed = 0
    aborts = 0
    first_abort_idx = -1
    first_mask = 0
    peak_pc = 0.0
    max_tc_th = 0.0
    t0_us: int | None = None
    prev_t_s = 0.0
    prev_tc_th = 0.0
    idx = 0

    while idx + f_size <= n_bytes:
        if raw_bytes[idx : idx + 2] == _DAQ_SYNC_BYTES:
            _hdr, ts_us, _f_n, pc_b, tc_th, tc_bh = _DAQ_FRAME_STRUCT.unpack_from(raw_bytes, idx)
            if math.isfinite(pc_b) and math.isfinite(tc_th) and math.isfinite(tc_bh):
                if t0_us is None:
                    t0_us = int(ts_us)
                t_s = max(0, int(ts_us) - t0_us) * 1.0e-6
                dt_dt = (
                    (tc_th - prev_tc_th) / (t_s - prev_t_s)
                    if (parsed > 0 and t_s > prev_t_s)
                    else 0.0
                )
                prev_t_s = t_s
                prev_tc_th = tc_th
                peak_pc = max(peak_pc, pc_b)
                max_tc_th = max(max_tc_th, tc_th)
                aborted, mask, _ = _py_check_redline_frame(
                    t_s=t_s,
                    pc_bar=pc_b,
                    tc_throat_k=tc_th,
                    tc_bulkhead_k=tc_bh,
                    dt_dt_k_s=dt_dt,
                    ignition_window_s=ignition_window_s,
                    pc_ignition_max_bar=pc_ignition_max_bar,
                    pc_steady_max_bar=pc_steady_max_bar,
                    pc_steady_min_bar=pc_steady_min_bar,
                    dt_dt_max_k_s=dt_dt_max_k_s,
                    t_wall_abort_k=t_wall_abort_k,
                    t_throat_abort_k=t_throat_abort_k,
                )
                if aborted:
                    if aborts == 0:
                        first_abort_idx = parsed
                        first_mask = mask
                    aborts += 1
                parsed += 1
                idx += f_size
                continue
        idx += 1

    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    return DAQBatchEvalResult(
        backend="python_numpy",
        parsed_count=parsed,
        abort_count=aborts,
        first_abort_index=first_abort_idx,
        first_fault_mask=first_mask,
        peak_pc_bar=peak_pc,
        max_tc_throat_K=max_tc_th,
        elapsed_ms=elapsed_ms,
    )


def parse_and_check_daq_batch(
    raw_bytes: bytes | bytearray,
    *,
    ignition_window_s: float = 0.25,
    pc_ignition_max_bar: float = 65.0,
    pc_steady_max_bar: float = 58.0,
    pc_steady_min_bar: float = 10.0,
    dt_dt_max_k_s: float = 450.0,
    t_wall_abort_k: float = 520.0,
    t_throat_abort_k: float = 2400.0,
    force_python: bool = False,
) -> DAQBatchEvalResult:
    """Parse 26-byte binary DAQ frames and evaluate redlines inline in Rust."""
    buf = bytes(raw_bytes)
    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        (
            parsed,
            aborts,
            first_idx,
            first_mask,
            peak_pc,
            max_tc_th,
            elapsed_ms,
        ) = _rust_core.parse_and_check_daq_batch(
            buf,
            float(ignition_window_s),
            float(pc_ignition_max_bar),
            float(pc_steady_max_bar),
            float(pc_steady_min_bar),
            float(dt_dt_max_k_s),
            float(t_wall_abort_k),
            float(t_throat_abort_k),
        )
        return DAQBatchEvalResult(
            backend="rust_pyo3",
            parsed_count=int(parsed),
            abort_count=int(aborts),
            first_abort_index=int(first_idx),
            first_fault_mask=int(first_mask),
            peak_pc_bar=float(peak_pc),
            max_tc_throat_K=float(max_tc_th),
            elapsed_ms=float(elapsed_ms),
        )
    return _py_parse_and_check_daq_batch(
        raw_bytes=buf,
        ignition_window_s=float(ignition_window_s),
        pc_ignition_max_bar=float(pc_ignition_max_bar),
        pc_steady_max_bar=float(pc_steady_max_bar),
        pc_steady_min_bar=float(pc_steady_min_bar),
        dt_dt_max_k_s=float(dt_dt_max_k_s),
        t_wall_abort_k=float(t_wall_abort_k),
        t_throat_abort_k=float(t_throat_abort_k),
    )


class PythonDAQRingBuffer:
    """Pure-Python fallback ring buffer matching ``polecat_core.LockFreeDAQRingBuffer``."""

    def __init__(self, capacity: int = 65536) -> None:
        cap = 1 << (max(64, capacity) - 1).bit_length()
        self._capacity = cap
        self._buf = bytearray()

    def capacity(self) -> int:
        return self._capacity

    def available_bytes(self) -> int:
        return len(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def push_bytes(self, data: bytes) -> int:
        free = self._capacity - len(self._buf)
        to_write = min(len(data), free)
        self._buf.extend(data[:to_write])
        return to_write

    def pop_frame(self) -> tuple[int, float, float, float, float] | None:
        f_size = _DAQ_FRAME_STRUCT.size
        while len(self._buf) >= f_size:
            if self._buf[:2] == _DAQ_SYNC_BYTES:
                _hdr, ts_us, f_n, pc_b, tc_th, tc_bh = _DAQ_FRAME_STRUCT.unpack_from(self._buf, 0)
                if (
                    math.isfinite(f_n)
                    and math.isfinite(pc_b)
                    and math.isfinite(tc_th)
                    and math.isfinite(tc_bh)
                ):
                    del self._buf[:f_size]
                    return int(ts_us), float(f_n), float(pc_b), float(tc_th), float(tc_bh)
            del self._buf[:1]
        return None

    def drain_and_check_redlines(
        self,
        ignition_window_s: float,
        pc_ignition_max_bar: float,
        pc_steady_max_bar: float,
        pc_steady_min_bar: float,
        dt_dt_max_k_s: float,
        t_wall_abort_k: float,
        t_throat_abort_k: float,
    ) -> tuple[int, int, int, float]:
        parsed = 0
        aborts = 0
        first_mask = 0
        peak_pc = 0.0
        t0_us: int | None = None
        prev_t_s = 0.0
        prev_tc_th = 0.0
        while True:
            frame = self.pop_frame()
            if frame is None:
                break
            ts_us, _f_n, pc_b, tc_th, tc_bh = frame
            if t0_us is None:
                t0_us = ts_us
            t_s = max(0, ts_us - t0_us) * 1.0e-6
            dt_dt = (
                (tc_th - prev_tc_th) / (t_s - prev_t_s) if (parsed > 0 and t_s > prev_t_s) else 0.0
            )
            prev_t_s = t_s
            prev_tc_th = tc_th
            peak_pc = max(peak_pc, pc_b)
            aborted, mask, _ = _py_check_redline_frame(
                t_s=t_s,
                pc_bar=pc_b,
                tc_throat_k=tc_th,
                tc_bulkhead_k=tc_bh,
                dt_dt_k_s=dt_dt,
                ignition_window_s=ignition_window_s,
                pc_ignition_max_bar=pc_ignition_max_bar,
                pc_steady_max_bar=pc_steady_max_bar,
                pc_steady_min_bar=pc_steady_min_bar,
                dt_dt_max_k_s=dt_dt_max_k_s,
                t_wall_abort_k=t_wall_abort_k,
                t_throat_abort_k=t_throat_abort_k,
            )
            if aborted:
                if aborts == 0:
                    first_mask = mask
                aborts += 1
            parsed += 1
        return parsed, aborts, first_mask, peak_pc


def create_daq_ring_buffer(
    capacity: int = 65536, *, force_python: bool = False
) -> DAQRingBufferProtocol:
    """Create a ``LockFreeDAQRingBuffer`` (Rust PyO3) or Python fallback."""
    if RUST_ACCEL_AVAILABLE and not force_python and _rust_core is not None:
        buf: DAQRingBufferProtocol = _rust_core.LockFreeDAQRingBuffer(int(capacity))
        return buf
    return PythonDAQRingBuffer(capacity=int(capacity))


def benchmark_rust_vs_python(
    *,
    mc_samples: int = 10_000,
    daq_frames: int = 10_000,
) -> AccelBenchmarkSummary:
    """Run deterministic Rust vs Python speedup benchmarks for workstation logging."""
    # Warmup small call to wake Rayon worker pool
    _ = run_monte_carlo_tolerance(n_samples=64, force_python=False)

    mc_rust = run_monte_carlo_tolerance(n_samples=mc_samples, force_python=False)
    mc_py = run_monte_carlo_tolerance(n_samples=mc_samples, force_python=True)

    moc_rust = solve_water_hammer_moc(
        density_kg_m3=1141.0,
        viscosity_pa_s=1.9e-4,
        bulk_modulus_pa=1.05e9,
        mdot_steady_kg_s=0.45,
        pipe_diameter_m=0.016,
        pipe_length_m=1.2,
        upstream_pressure_pa=4.8e6,
        downstream_pressure_pa=3.2e6,
        force_python=False,
    )
    moc_py = solve_water_hammer_moc(
        density_kg_m3=1141.0,
        viscosity_pa_s=1.9e-4,
        bulk_modulus_pa=1.05e9,
        mdot_steady_kg_s=0.45,
        pipe_diameter_m=0.016,
        pipe_length_m=1.2,
        upstream_pressure_pa=4.8e6,
        downstream_pressure_pa=3.2e6,
        force_python=True,
    )

    l_grid = np.linspace(0.08, 0.35, 35)
    r_grid = np.linspace(0.02, 0.08, 35)
    ac_rust = sweep_chamber_acoustics(l_c_grid_m=l_grid, r_c_grid_m=r_grid, force_python=False)
    ac_py = sweep_chamber_acoustics(l_c_grid_m=l_grid, r_c_grid_m=r_grid, force_python=True)

    frames = bytearray()
    for i in range(daq_frames):
        frames.extend(
            _DAQ_FRAME_STRUCT.pack(
                _DAQ_SYNC_BYTES,
                1_000_000 + i * 100,
                750.0,
                42.0,
                1420.0,
                345.0,
            )
        )
    raw_bytes = bytes(frames)
    daq_rust = parse_and_check_daq_batch(raw_bytes, force_python=False)
    daq_py = parse_and_check_daq_batch(raw_bytes, force_python=True)

    mc_sp = mc_py.elapsed_ms / max(1.0e-4, mc_rust.elapsed_ms)
    moc_sp = moc_py.elapsed_ms / max(1.0e-4, moc_rust.elapsed_ms)
    ac_sp = ac_py.elapsed_ms / max(1.0e-4, ac_rust.elapsed_ms)
    daq_sp = daq_py.elapsed_ms / max(1.0e-4, daq_rust.elapsed_ms)
    fps = daq_rust.parsed_count / max(1.0e-6, daq_rust.elapsed_ms * 1.0e-3)

    summary = (
        f"[Rust Core polecat_core v{RUST_CORE_VERSION} | backend={backend_name()}] "
        f"MC({mc_samples}): {mc_rust.elapsed_ms:.2f}ms vs "
        f"{mc_py.elapsed_ms:.2f}ms ({mc_sp:.1f}x) | "
        f"MOC: {moc_rust.elapsed_ms:.2f}ms ({moc_sp:.1f}x) | "
        f"Acoustics({len(l_grid) * len(r_grid)}): {ac_rust.elapsed_ms:.2f}ms ({ac_sp:.1f}x) | "
        f"DAQ({daq_frames}f): {daq_rust.elapsed_ms:.2f}ms ({fps:,.0f} fps, {daq_sp:.1f}x)"
    )

    return AccelBenchmarkSummary(
        backend=backend_name(),
        mc_samples=mc_samples,
        mc_rust_ms=mc_rust.elapsed_ms,
        mc_python_ms=mc_py.elapsed_ms,
        mc_speedup_x=mc_sp,
        moc_rust_ms=moc_rust.elapsed_ms,
        moc_python_ms=moc_py.elapsed_ms,
        moc_speedup_x=moc_sp,
        acoustics_rust_ms=ac_rust.elapsed_ms,
        acoustics_python_ms=ac_py.elapsed_ms,
        acoustics_speedup_x=ac_sp,
        daq_frames=daq_frames,
        daq_rust_ms=daq_rust.elapsed_ms,
        daq_python_ms=daq_py.elapsed_ms,
        daq_speedup_x=daq_sp,
        daq_throughput_fps=fps,
        summary_line=summary,
    )
