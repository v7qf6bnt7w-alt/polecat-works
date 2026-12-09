"""Stage 42: Coupled 3D Conjugate Heat Transfer (CHT) & Closed-Loop Channel Auto-Tuner.

Wraps the native Rust 3D coupled gas-wall-coolant solver
(:func:`polecat_rt_core.solve_conjugate_cht`) and drives a closed-loop sensitivity
controller over axial channel width ``w_ch(x)``, channel height ``h_ch(x)``,
liner thickness ``t_liner(x)``, and local helix angle ``alpha(x)`` so:

1. Peak hot-wall temperature stays strictly below alloy creep/softening limits
   (``< 780 K`` for ``CuCrZr``, ``< 1050 K`` for ``Inconel_625``, ``< 920 K`` for ``SS_316L``).
2. Two-phase boiling margin satisfies ``max(q_wall / q_CHF) < 0.70``.
3. Total regenerative jacket pressure drop ``delta_P_jacket`` stays within the
   feed-system budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "ALLOY_TEMP_LIMITS_K",
    "CHTChannelSchedule",
    "CHTOptimizationConstraints",
    "CHTOptimizationIteration",
    "CHTOptimizationResult",
    "ConjugateCHTSolution",
    "optimize_regen_channels_cht",
    "resolve_wall_temp_limit_K",
    "solve_conjugate_cht_3d",
]

FloatArray = npt.NDArray[np.float64]

ALLOY_TEMP_LIMITS_K: Final[dict[str, float]] = {
    "CuCrZr": 780.0,
    "GRCop-42": 780.0,
    "CuCrZr_Inconel625_Bimetallic": 780.0,
    "Inconel_625": 1050.0,
    "SS_316L": 920.0,
    "SS_304L": 900.0,
    "SS_17_4_PH": 900.0,
    "Al6061_SiC_MMC": 620.0,
}


def resolve_wall_temp_limit_K(liner_material: str, override_K: float | None = None) -> float:
    """Resolve creep/softening hot-wall limit [K] for the selected liner alloy."""
    if override_K is not None:
        return float(override_K)
    if liner_material in ALLOY_TEMP_LIMITS_K:
        return float(ALLOY_TEMP_LIMITS_K[liner_material])
    upper = liner_material.upper()
    if "CUCRZR" in upper or "GRCOP" in upper:
        return 780.0
    if "INCONEL" in upper or "718" in upper or "625" in upper:
        return 1050.0
    if "316" in upper or "304" in upper or "17_4" in upper:
        return 920.0
    return 780.0


def _broadcast_axial(val: float | npt.ArrayLike, n: int, name: str) -> FloatArray:
    if np.ndim(val) == 0:
        return np.full(n, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).ravel()
    if len(arr) != n:
        if len(arr) >= 2:
            src_idx = np.linspace(0.0, 1.0, len(arr))
            dst_idx = np.linspace(0.0, 1.0, n)
            return np.interp(dst_idx, src_idx, arr)
        raise ValueError(f"{name} length {len(arr)} does not match axial station count {n}")
    return arr.copy()


@dataclass(frozen=True, slots=True)
class CHTChannelSchedule:
    """Axial cooling-channel geometric schedule driven by Stage 42 optimization."""

    x_m: FloatArray
    r_inner_m: FloatArray
    channel_count: int
    w_ch_m: FloatArray
    h_ch_m: FloatArray
    t_liner_m: FloatArray
    helix_angle_deg: FloatArray
    outer_shell_thickness_m: float

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "x_m": [round(float(v), 5) for v in self.x_m],
            "r_inner_m": [round(float(v), 5) for v in self.r_inner_m],
            "channel_count": int(self.channel_count),
            "w_ch_mm": [round(float(v) * 1.0e3, 3) for v in self.w_ch_m],
            "h_ch_mm": [round(float(v) * 1.0e3, 3) for v in self.h_ch_m],
            "t_liner_mm": [round(float(v) * 1.0e3, 3) for v in self.t_liner_m],
            "helix_angle_deg": [round(float(v), 2) for v in self.helix_angle_deg],
            "outer_shell_thickness_mm": round(float(self.outer_shell_thickness_m) * 1.0e3, 3),
        }


@dataclass(frozen=True, slots=True)
class CHTOptimizationConstraints:
    """Thermal, CHF, hydraulic, and LPBF geometric constraints for channel tuning."""

    max_wall_temp_K: float | None = None
    max_chf_ratio: float = 0.70
    max_pressure_drop_Pa: float = 1.25e6
    min_channel_width_m: float = 0.65e-3
    max_channel_width_m: float = 4.5e-3
    min_channel_height_m: float = 0.70e-3
    max_channel_height_m: float = 5.5e-3
    min_rib_width_m: float = 0.70e-3
    min_liner_thickness_m: float = 0.75e-3
    max_liner_thickness_m: float = 3.2e-3
    min_helix_angle_deg: float = 0.0
    max_helix_angle_deg: float = 45.0
    convergence_tol_K: float = 0.5
    max_opt_iters: int = 28


@dataclass(frozen=True, slots=True)
class ConjugateCHTSolution:
    """Coupled 3D gas-wall-coolant CHT field & margin diagnostics."""

    converged: bool
    iterations: int
    max_residual_K: float
    residual_history_K: tuple[float, ...]
    liner_material: str
    coolant_id: str
    nozzle_architecture: str
    material_temp_limit_K: float
    peak_wall_temp_K: float
    peak_coolant_wall_temp_K: float
    peak_outer_shell_temp_K: float
    coolant_outlet_temp_K: float
    wall_temp_margin_K: float
    peak_chf_ratio: float
    min_chf_margin_ratio: float
    max_vapor_quality: float
    total_pressure_drop_Pa: float
    wall_temp_ok: bool
    chf_margin_ok: bool
    aerospike_base_temp_K: float
    aerospike_base_heat_load_W: float
    aerospike_base_bleed_cooling_W: float
    aerospike_base_margin_ok: bool
    voxel_fem_coupled: bool
    voxel_fem_max_temp_K: float
    voxel_fem_min_temp_K: float
    voxel_fem_thermal_converged: bool
    voxel_fem_cell_count: int
    x_m: FloatArray
    r_inner_m: FloatArray
    h_g_W_m2K: FloatArray
    t_aw_eff_K: FloatArray
    eta_film: FloatArray
    t_wall_hot_K: FloatArray
    t_wall_cool_K: FloatArray
    t_outer_shell_K: FloatArray
    t_cool_K: FloatArray
    p_cool_Pa: FloatArray
    v_cool_m_s: FloatArray
    x_vapor: FloatArray
    h_c_W_m2K: FloatArray
    q_wall_W_m2: FloatArray
    q_chf_W_m2: FloatArray
    chf_ratio: FloatArray
    plume_impingement_q_W_m2: FloatArray
    centerbody_wall_temp_K: FloatArray

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "max_residual_K": round(self.max_residual_K, 4),
            "residual_history_K": [round(v, 4) for v in self.residual_history_K],
            "liner_material": self.liner_material,
            "coolant_id": self.coolant_id,
            "nozzle_architecture": self.nozzle_architecture,
            "material_temp_limit_K": round(self.material_temp_limit_K, 2),
            "peak_wall_temp_K": round(self.peak_wall_temp_K, 2),
            "peak_coolant_wall_temp_K": round(self.peak_coolant_wall_temp_K, 2),
            "peak_outer_shell_temp_K": round(self.peak_outer_shell_temp_K, 2),
            "coolant_outlet_temp_K": round(self.coolant_outlet_temp_K, 2),
            "wall_temp_margin_K": round(self.wall_temp_margin_K, 2),
            "peak_chf_ratio": round(self.peak_chf_ratio, 4),
            "min_chf_margin_ratio": round(self.min_chf_margin_ratio, 3),
            "max_vapor_quality": round(self.max_vapor_quality, 4),
            "total_pressure_drop_Pa": round(self.total_pressure_drop_Pa, 1),
            "wall_temp_ok": self.wall_temp_ok,
            "chf_margin_ok": self.chf_margin_ok,
            "aerospike_base_temp_K": round(self.aerospike_base_temp_K, 2),
            "aerospike_base_heat_load_W": round(self.aerospike_base_heat_load_W, 2),
            "aerospike_base_bleed_cooling_W": round(self.aerospike_base_bleed_cooling_W, 2),
            "aerospike_base_margin_ok": self.aerospike_base_margin_ok,
            "voxel_fem_coupled": self.voxel_fem_coupled,
            "voxel_fem_max_temp_K": round(self.voxel_fem_max_temp_K, 2),
            "voxel_fem_min_temp_K": round(self.voxel_fem_min_temp_K, 2),
            "voxel_fem_thermal_converged": self.voxel_fem_thermal_converged,
            "voxel_fem_cell_count": self.voxel_fem_cell_count,
            "profiles": {
                "x_m": [round(float(v), 5) for v in self.x_m],
                "t_wall_hot_K": [round(float(v), 2) for v in self.t_wall_hot_K],
                "t_wall_cool_K": [round(float(v), 2) for v in self.t_wall_cool_K],
                "t_cool_K": [round(float(v), 2) for v in self.t_cool_K],
                "p_cool_bar": [round(float(v) * 1.0e-5, 3) for v in self.p_cool_Pa],
                "v_cool_m_s": [round(float(v), 2) for v in self.v_cool_m_s],
                "q_wall_MW_m2": [round(float(v) * 1.0e-6, 3) for v in self.q_wall_W_m2],
                "q_chf_MW_m2": [round(float(v) * 1.0e-6, 3) for v in self.q_chf_W_m2],
                "chf_ratio": [round(float(v), 4) for v in self.chf_ratio],
                "eta_film": [round(float(v), 4) for v in self.eta_film],
                "plume_impingement_MW_m2": [
                    round(float(v) * 1.0e-6, 3) for v in self.plume_impingement_q_W_m2
                ],
                "centerbody_wall_temp_K": [
                    round(float(v), 2) for v in self.centerbody_wall_temp_K
                ],
            },
        }


def solve_conjugate_cht_3d(
    *,
    x_m: npt.ArrayLike,
    r_inner_m: npt.ArrayLike,
    channel_count: int,
    w_ch_m: float | npt.ArrayLike,
    h_ch_m: float | npt.ArrayLike,
    t_liner_m: float | npt.ArrayLike,
    helix_angle_deg: float | npt.ArrayLike = 18.0,
    outer_shell_thickness_m: float = 0.0028,
    liner_material: str = "CuCrZr",
    anisotropy_scales: tuple[float, float, float] | None = None,
    chamber_pressure_Pa: float = 3.5e6,
    chamber_temp_K: float = 3100.0,
    c_star_m_s: float = 1650.0,
    gamma: float = 1.21,
    gas_prandtl: float = 0.72,
    gas_viscosity_Pa_s: float = 8.5e-5,
    gas_cp_J_kgK: float = 2150.0,
    r_curv_throat_m: float | None = None,
    hot_gas_htc_scale: float = 1.0,
    film_cooling_fraction: float = 0.0,
    film_injection_x_m: float | None = None,
    film_coolant_temp_K: float = 340.0,
    mdot_coolant_kg_s: float = 1.0,
    coolant_inlet_temp_K: float = 293.15,
    coolant_inlet_pressure_Pa: float = 4.6e6,
    coolant_id: str = "Ethanol",
    surface_roughness_m: float = 6.0e-6,
    ambient_htc_W_m2K: float = 25.0,
    ambient_temp_K: float = 293.15,
    nozzle_architecture: str = "RAO_BELL",
    aerospike_truncation_fraction: float = 0.32,
    base_bleed_mass_fraction: float = 0.02,
    chf_limit_ratio: float = 0.70,
    convergence_tol_K: float = 0.5,
    max_outer_iters: int = 40,
    sparse_field: Any | None = None,
    voxel_fem_base_cell_mm: float | None = None,
) -> ConjugateCHTSolution:
    """Evaluate 3D coupled Bartz/film + anisotropic solid + two-phase coolant CHT in Rust."""
    import polecat_rt_core

    x_arr = np.asarray(x_m, dtype=np.float64).ravel()
    r_arr = np.asarray(r_inner_m, dtype=np.float64).ravel()
    n = len(x_arr)
    if len(r_arr) != n:
        raise ValueError(f"x_m length ({n}) != r_inner_m length ({len(r_arr)})")

    w_arr = _broadcast_axial(w_ch_m, n, "w_ch_m")
    h_arr = _broadcast_axial(h_ch_m, n, "h_ch_m")
    tl_arr = _broadcast_axial(t_liner_m, n, "t_liner_m")
    hx_arr = _broadcast_axial(helix_angle_deg, n, "helix_angle_deg")

    sol = polecat_rt_core.solve_conjugate_cht(
        x_arr.tolist(),
        r_arr.tolist(),
        int(channel_count),
        w_arr.tolist(),
        h_arr.tolist(),
        tl_arr.tolist(),
        outer_shell_thickness_m=float(outer_shell_thickness_m),
        helix_angle_deg=hx_arr.tolist(),
        liner_material=str(liner_material),
        anisotropy_scales=list(anisotropy_scales) if anisotropy_scales is not None else None,
        chamber_pressure_pa=float(chamber_pressure_Pa),
        chamber_temp_k=float(chamber_temp_K),
        c_star_m_s=float(c_star_m_s),
        gamma=float(gamma),
        gas_prandtl=float(gas_prandtl),
        gas_viscosity_pa_s=float(gas_viscosity_Pa_s),
        gas_cp_j_kgk=float(gas_cp_J_kgK),
        r_curv_throat_m=(float(r_curv_throat_m) if r_curv_throat_m is not None else None),
        hot_gas_htc_scale=float(hot_gas_htc_scale),
        film_cooling_fraction=float(film_cooling_fraction),
        film_injection_x_m=(
            float(film_injection_x_m) if film_injection_x_m is not None else None
        ),
        film_coolant_temp_k=float(film_coolant_temp_K),
        mdot_coolant_kg_s=float(mdot_coolant_kg_s),
        coolant_inlet_temp_k=float(coolant_inlet_temp_K),
        coolant_inlet_pressure_pa=float(coolant_inlet_pressure_Pa),
        coolant_id=str(coolant_id),
        surface_roughness_m=float(surface_roughness_m),
        ambient_htc_w_m2k=float(ambient_htc_W_m2K),
        ambient_temp_k=float(ambient_temp_K),
        nozzle_architecture=str(nozzle_architecture),
        aerospike_truncation_fraction=float(aerospike_truncation_fraction),
        base_bleed_mass_fraction=float(base_bleed_mass_fraction),
        chf_limit_ratio=float(chf_limit_ratio),
        convergence_tol_k=float(convergence_tol_K),
        max_outer_iters=int(max_outer_iters),
        sparse_field=sparse_field,
        voxel_fem_base_cell_mm=(
            float(voxel_fem_base_cell_mm) if voxel_fem_base_cell_mm is not None else None
        ),
    )

    return ConjugateCHTSolution(
        converged=bool(sol.converged),
        iterations=int(sol.iterations),
        max_residual_K=float(sol.max_residual_k),
        residual_history_K=tuple(float(v) for v in sol.residual_history_k),
        liner_material=str(sol.liner_material),
        coolant_id=str(sol.coolant_id),
        nozzle_architecture=str(sol.nozzle_architecture),
        material_temp_limit_K=float(sol.material_temp_limit_k),
        peak_wall_temp_K=float(sol.peak_wall_temp_k),
        peak_coolant_wall_temp_K=float(sol.peak_coolant_wall_temp_k),
        peak_outer_shell_temp_K=float(sol.peak_outer_shell_temp_k),
        coolant_outlet_temp_K=float(sol.coolant_outlet_temp_k),
        wall_temp_margin_K=float(sol.wall_temp_margin_k),
        peak_chf_ratio=float(sol.peak_chf_ratio),
        min_chf_margin_ratio=float(sol.min_chf_margin_ratio),
        max_vapor_quality=float(sol.max_vapor_quality),
        total_pressure_drop_Pa=float(sol.total_pressure_drop_pa),
        wall_temp_ok=bool(sol.wall_temp_ok),
        chf_margin_ok=bool(sol.chf_margin_ok),
        aerospike_base_temp_K=float(sol.aerospike_base_temp_k),
        aerospike_base_heat_load_W=float(sol.aerospike_base_heat_load_w),
        aerospike_base_bleed_cooling_W=float(sol.aerospike_base_bleed_cooling_w),
        aerospike_base_margin_ok=bool(sol.aerospike_base_margin_ok),
        voxel_fem_coupled=bool(sol.voxel_fem_coupled),
        voxel_fem_max_temp_K=float(sol.voxel_fem_max_temp_k),
        voxel_fem_min_temp_K=float(sol.voxel_fem_min_temp_k),
        voxel_fem_thermal_converged=bool(sol.voxel_fem_thermal_converged),
        voxel_fem_cell_count=int(sol.voxel_fem_cell_count),
        x_m=np.asarray(sol.x_m, dtype=np.float64),
        r_inner_m=np.asarray(sol.r_inner_m, dtype=np.float64),
        h_g_W_m2K=np.asarray(sol.h_g_w_m2k, dtype=np.float64),
        t_aw_eff_K=np.asarray(sol.t_aw_eff_k, dtype=np.float64),
        eta_film=np.asarray(sol.eta_film, dtype=np.float64),
        t_wall_hot_K=np.asarray(sol.t_wall_hot_k, dtype=np.float64),
        t_wall_cool_K=np.asarray(sol.t_wall_cool_k, dtype=np.float64),
        t_outer_shell_K=np.asarray(sol.t_outer_shell_k, dtype=np.float64),
        t_cool_K=np.asarray(sol.t_cool_k, dtype=np.float64),
        p_cool_Pa=np.asarray(sol.p_cool_pa, dtype=np.float64),
        v_cool_m_s=np.asarray(sol.v_cool_m_s, dtype=np.float64),
        x_vapor=np.asarray(sol.x_vapor, dtype=np.float64),
        h_c_W_m2K=np.asarray(sol.h_c_w_m2k, dtype=np.float64),
        q_wall_W_m2=np.asarray(sol.q_wall_w_m2, dtype=np.float64),
        q_chf_W_m2=np.asarray(sol.q_chf_w_m2, dtype=np.float64),
        chf_ratio=np.asarray(sol.chf_ratio, dtype=np.float64),
        plume_impingement_q_W_m2=np.asarray(sol.plume_impingement_q_w_m2, dtype=np.float64),
        centerbody_wall_temp_K=np.asarray(sol.centerbody_wall_temp_k, dtype=np.float64),
    )


@dataclass(frozen=True, slots=True)
class CHTOptimizationIteration:
    """Single closed-loop CHT optimizer step telemetry."""

    iteration: int
    peak_wall_temp_K: float
    peak_chf_ratio: float
    total_pressure_drop_Pa: float
    all_satisfied: bool
    objective: float


@dataclass(frozen=True, slots=True)
class CHTOptimizationResult:
    """Output of closed-loop CHT channel geometry optimization."""

    converged: bool
    all_constraints_satisfied: bool
    wall_temp_ok: bool
    chf_margin_ok: bool
    pressure_drop_ok: bool
    wall_temp_limit_K: float
    max_chf_ratio_limit: float
    max_pressure_drop_budget_Pa: float
    iterations: int
    initial_solution: ConjugateCHTSolution
    optimized_solution: ConjugateCHTSolution
    schedule: CHTChannelSchedule
    history: tuple[CHTOptimizationIteration, ...]
    summary: str

    def to_kernel_curves(self, n_out: int = 6) -> tuple[tuple[float, ...], float]:
        """Resample liner thickness curve & mean helix angle for monolithic CAD kernel routing."""
        src_u = np.linspace(0.0, 1.0, len(self.schedule.t_liner_m))
        dst_u = np.linspace(0.0, 1.0, max(2, int(n_out)))
        t_curve = np.interp(dst_u, src_u, self.schedule.t_liner_m)
        mean_helix = float(np.mean(self.schedule.helix_angle_deg))
        return tuple(round(float(v), 5) for v in t_curve), round(mean_helix, 2)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "all_constraints_satisfied": self.all_constraints_satisfied,
            "wall_temp_ok": self.wall_temp_ok,
            "chf_margin_ok": self.chf_margin_ok,
            "pressure_drop_ok": self.pressure_drop_ok,
            "wall_temp_limit_K": round(self.wall_temp_limit_K, 2),
            "max_chf_ratio_limit": round(self.max_chf_ratio_limit, 4),
            "max_pressure_drop_budget_Pa": round(self.max_pressure_drop_budget_Pa, 1),
            "iterations": self.iterations,
            "summary": self.summary,
            "initial": {
                "peak_wall_temp_K": round(self.initial_solution.peak_wall_temp_K, 2),
                "peak_chf_ratio": round(self.initial_solution.peak_chf_ratio, 4),
                "total_pressure_drop_Pa": round(
                    self.initial_solution.total_pressure_drop_Pa, 1
                ),
            },
            "optimized": self.optimized_solution.to_api_dict(),
            "schedule": self.schedule.to_api_dict(),
            "history": [
                {
                    "iteration": it.iteration,
                    "peak_wall_temp_K": round(it.peak_wall_temp_K, 2),
                    "peak_chf_ratio": round(it.peak_chf_ratio, 4),
                    "total_pressure_drop_Pa": round(it.total_pressure_drop_Pa, 1),
                    "all_satisfied": it.all_satisfied,
                    "objective": round(it.objective, 4),
                }
                for it in self.history
            ],
        }


def _smooth_preserving_extremes(arr: FloatArray, mask_pin: npt.NDArray[np.bool_]) -> FloatArray:
    """Light 3-point axial smoothing skipping stations actively pinched by hotspots."""
    if len(arr) < 3:
        return arr
    out = arr.copy()
    for i in range(1, len(arr) - 1):
        if mask_pin[i]:
            continue
        out[i] = 0.15 * arr[i - 1] + 0.70 * arr[i] + 0.15 * arr[i + 1]
    return out


def optimize_regen_channels_cht(
    *,
    x_m: npt.ArrayLike,
    r_inner_m: npt.ArrayLike,
    channel_count: int,
    initial_w_ch_m: float | npt.ArrayLike = 1.8e-3,
    initial_h_ch_m: float | npt.ArrayLike = 2.2e-3,
    initial_t_liner_m: float | npt.ArrayLike = 1.6e-3,
    initial_helix_angle_deg: float | npt.ArrayLike = 14.0,
    outer_shell_thickness_m: float = 0.0028,
    liner_material: str = "CuCrZr",
    anisotropy_scales: tuple[float, float, float] | None = None,
    chamber_pressure_Pa: float = 3.5e6,
    chamber_temp_K: float = 3100.0,
    c_star_m_s: float = 1650.0,
    gamma: float = 1.21,
    gas_prandtl: float = 0.72,
    gas_viscosity_Pa_s: float = 8.5e-5,
    gas_cp_J_kgK: float = 2150.0,
    r_curv_throat_m: float | None = None,
    hot_gas_htc_scale: float = 1.0,
    film_cooling_fraction: float = 0.0,
    film_injection_x_m: float | None = None,
    film_coolant_temp_K: float = 340.0,
    mdot_coolant_kg_s: float = 1.0,
    coolant_inlet_temp_K: float = 293.15,
    coolant_inlet_pressure_Pa: float = 4.6e6,
    coolant_id: str = "Ethanol",
    surface_roughness_m: float = 6.0e-6,
    ambient_htc_W_m2K: float = 25.0,
    ambient_temp_K: float = 293.15,
    nozzle_architecture: str = "RAO_BELL",
    aerospike_truncation_fraction: float = 0.32,
    base_bleed_mass_fraction: float = 0.02,
    constraints: CHTOptimizationConstraints | None = None,
    sparse_field: Any | None = None,
    voxel_fem_base_cell_mm: float | None = None,
) -> CHTOptimizationResult:
    """Closed-loop sensitivity tuner for regenerative cooling channels coupled to 3D CHT."""
    cfg = constraints or CHTOptimizationConstraints()
    x_arr = np.asarray(x_m, dtype=np.float64).ravel()
    r_arr = np.asarray(r_inner_m, dtype=np.float64).ravel()
    n = len(x_arr)
    if n < 3 or len(r_arr) != n:
        raise ValueError("x_m and r_inner_m must have matching lengths >= 3")

    t_limit = resolve_wall_temp_limit_K(liner_material, cfg.max_wall_temp_K)
    chf_limit = float(cfg.max_chf_ratio)
    dp_budget = float(cfg.max_pressure_drop_Pa)
    n_ch = max(4, int(channel_count))

    # Circumferential pitch constraint ensures adjacent ribs stay >= min_rib_width_m
    pitch_arr = (2.0 * math.pi * np.maximum(r_arr, 0.004)) / float(n_ch)
    w_max_arr = np.clip(
        pitch_arr - cfg.min_rib_width_m,
        cfg.min_channel_width_m,
        cfg.max_channel_width_m,
    )

    def _clamp_geometry(
        w_cur: FloatArray,
        h_cur: FloatArray,
        tl_cur: FloatArray,
        hx_cur: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        return (
            np.clip(w_cur, cfg.min_channel_width_m, w_max_arr),
            np.clip(h_cur, cfg.min_channel_height_m, cfg.max_channel_height_m),
            np.clip(tl_cur, cfg.min_liner_thickness_m, cfg.max_liner_thickness_m),
            np.clip(hx_cur, cfg.min_helix_angle_deg, cfg.max_helix_angle_deg),
        )

    w_ch = _broadcast_axial(initial_w_ch_m, n, "initial_w_ch_m")
    h_ch = _broadcast_axial(initial_h_ch_m, n, "initial_h_ch_m")
    t_liner = _broadcast_axial(initial_t_liner_m, n, "initial_t_liner_m")
    helix = _broadcast_axial(initial_helix_angle_deg, n, "initial_helix_angle_deg")
    w_ch, h_ch, t_liner, helix = _clamp_geometry(w_ch, h_ch, t_liner, helix)

    def _evaluate(
        w_cur: FloatArray,
        h_cur: FloatArray,
        tl_cur: FloatArray,
        hx_cur: FloatArray,
        sf: Any | None = None,
    ) -> ConjugateCHTSolution:
        return solve_conjugate_cht_3d(
            x_m=x_arr,
            r_inner_m=r_arr,
            channel_count=n_ch,
            w_ch_m=w_cur,
            h_ch_m=h_cur,
            t_liner_m=tl_cur,
            helix_angle_deg=hx_cur,
            outer_shell_thickness_m=outer_shell_thickness_m,
            liner_material=liner_material,
            anisotropy_scales=anisotropy_scales,
            chamber_pressure_Pa=chamber_pressure_Pa,
            chamber_temp_K=chamber_temp_K,
            c_star_m_s=c_star_m_s,
            gamma=gamma,
            gas_prandtl=gas_prandtl,
            gas_viscosity_Pa_s=gas_viscosity_Pa_s,
            gas_cp_J_kgK=gas_cp_J_kgK,
            r_curv_throat_m=r_curv_throat_m,
            hot_gas_htc_scale=hot_gas_htc_scale,
            film_cooling_fraction=film_cooling_fraction,
            film_injection_x_m=film_injection_x_m,
            film_coolant_temp_K=film_coolant_temp_K,
            mdot_coolant_kg_s=mdot_coolant_kg_s,
            coolant_inlet_temp_K=coolant_inlet_temp_K,
            coolant_inlet_pressure_Pa=coolant_inlet_pressure_Pa,
            coolant_id=coolant_id,
            surface_roughness_m=surface_roughness_m,
            ambient_htc_W_m2K=ambient_htc_W_m2K,
            ambient_temp_K=ambient_temp_K,
            nozzle_architecture=nozzle_architecture,
            aerospike_truncation_fraction=aerospike_truncation_fraction,
            base_bleed_mass_fraction=base_bleed_mass_fraction,
            chf_limit_ratio=chf_limit,
            convergence_tol_K=cfg.convergence_tol_K,
            max_outer_iters=40,
            sparse_field=sf,
            voxel_fem_base_cell_mm=voxel_fem_base_cell_mm,
        )

    def _constraints_ok(sol: ConjugateCHTSolution) -> tuple[bool, bool, bool, bool]:
        t_ok = sol.peak_wall_temp_K < t_limit
        c_ok = sol.peak_chf_ratio < chf_limit
        p_ok = sol.total_pressure_drop_Pa <= dp_budget
        base_ok = (
            sol.aerospike_base_temp_K < t_limit
            if "AEROSPIKE" in nozzle_architecture.upper()
            else True
        )
        return (t_ok and c_ok and p_ok and base_ok), t_ok, c_ok, p_ok

    def _objective(sol: ConjugateCHTSolution) -> float:
        p_t = max(0.0, (sol.peak_wall_temp_K - 0.98 * t_limit) / t_limit)
        p_c = max(0.0, (sol.peak_chf_ratio - 0.96 * chf_limit) / chf_limit)
        p_p = max(0.0, (sol.total_pressure_drop_Pa - dp_budget) / max(1.0e4, dp_budget))
        penalty = 25.0 * (p_t * p_t + p_c * p_c + p_p * p_p + 0.2 * (p_t + p_c + p_p))
        return float(
            penalty
            + 0.35 * (sol.total_pressure_drop_Pa / max(1.0e4, dp_budget))
            + 0.25 * (sol.peak_wall_temp_K / t_limit)
            + 0.20 * (sol.peak_chf_ratio / chf_limit)
        )

    initial_sol = _evaluate(w_ch, h_ch, t_liner, helix, sf=None)
    best_geom = (w_ch.copy(), h_ch.copy(), t_liner.copy(), helix.copy())
    best_sol = initial_sol
    best_obj = _objective(initial_sol)

    history: list[CHTOptimizationIteration] = []
    cur_sol = initial_sol

    for it in range(cfg.max_opt_iters):
        all_ok, _, _, p_ok = _constraints_ok(cur_sol)
        obj = _objective(cur_sol)
        history.append(
            CHTOptimizationIteration(
                iteration=it,
                peak_wall_temp_K=cur_sol.peak_wall_temp_K,
                peak_chf_ratio=cur_sol.peak_chf_ratio,
                total_pressure_drop_Pa=cur_sol.total_pressure_drop_Pa,
                all_satisfied=all_ok,
                objective=obj,
            )
        )
        if obj < best_obj or (all_ok and not _constraints_ok(best_sol)[0]):
            best_obj = obj
            best_sol = cur_sol
            best_geom = (w_ch.copy(), h_ch.copy(), t_liner.copy(), helix.copy())

        # Stop cleanly once all constraints are satisfied with healthy solver convergence
        if (
            all_ok
            and cur_sol.peak_wall_temp_K <= 0.985 * t_limit
            and cur_sol.peak_chf_ratio <= 0.975 * chf_limit
            and it >= 1
        ):
            break

        t_hot = cur_sol.t_wall_hot_K
        chf_r = cur_sol.chf_ratio
        dp_ratio = cur_sol.total_pressure_drop_Pa / max(1.0e4, dp_budget)
        dp_excess = max(0.0, dp_ratio - 0.94)
        dp_headroom = max(0.0, 0.94 - dp_ratio)

        # Station-wise closed-loop sensitivity update
        hot_pin = np.zeros(n, dtype=bool)
        for i in range(n):
            e_t = max(0.0, (t_hot[i] - 0.95 * t_limit) / t_limit)
            e_c = max(0.0, (chf_r[i] - 0.92 * chf_limit) / chf_limit)
            severity = max(e_t, e_c)

            if severity > 0.0:
                hot_pin[i] = True
                # 1. Thinning liner has zero hydraulic dP penalty and directly cuts dT_wall
                if e_t > 0.0:
                    tl_scale = 1.0 - min(0.32, 2.2 * e_t + 0.06)
                    t_liner[i] *= tl_scale
                # 2. Only tighten hydraulic area within remaining dP headroom (or for CHF burnout)
                if e_c > 0.0 or dp_headroom > 0.05:
                    eff_sev = severity if dp_headroom > 0.05 else e_c
                    area_scale = 1.0 - min(0.24, 0.65 * eff_sev + 0.03)
                    w_ch[i] *= math.sqrt(area_scale)
                    if dp_headroom > 0.10 or e_c > 0.0:
                        h_ch[i] *= math.sqrt(area_scale)
                    helix[i] += min(6.0, 18.0 * eff_sev + 1.0)
                else:
                    # Out of dP headroom: boost velocity gently at constant area if e_t > 0
                    w_ch[i] *= 0.96
                    h_ch[i] *= 1.04
            elif dp_excess > 0.0:
                # Cool margin exists here: open area & unwind helix to recover dP budget
                margin_t = max(0.0, (0.94 * t_limit - t_hot[i]) / t_limit)
                margin_c = max(0.0, (0.88 * chf_limit - chf_r[i]) / chf_limit)
                cool_slack = min(margin_t, margin_c)
                if cool_slack > 0.015:
                    relax = min(0.24, 0.50 * dp_excess * min(1.0, cool_slack * 8.0))
                    w_ch[i] *= 1.0 + 0.65 * relax
                    h_ch[i] *= 1.0 + relax
                    helix[i] -= min(6.0, 14.0 * dp_excess)
                else:
                    h_ch[i] *= 1.0 + min(0.10, 0.20 * dp_excess)
                    helix[i] -= min(3.0, 6.0 * dp_excess)
                    t_liner[i] *= 0.96
            elif dp_ratio > 0.78:
                # Gently widen cooler straight sections to keep dP headroom
                if t_hot[i] < 0.85 * t_limit and chf_r[i] < 0.72 * chf_limit:
                    h_ch[i] *= 1.04
                    w_ch[i] *= 1.02

        w_ch = _smooth_preserving_extremes(w_ch, hot_pin)
        h_ch = _smooth_preserving_extremes(h_ch, hot_pin)
        # Keep hot-station thinned liners from being pulled upward by cool neighbors
        if not np.any(cur_sol.t_wall_hot_K > 0.95 * t_limit):
            t_liner = _smooth_preserving_extremes(t_liner, hot_pin)
        helix = _smooth_preserving_extremes(helix, hot_pin)
        w_ch, h_ch, t_liner, helix = _clamp_geometry(w_ch, h_ch, t_liner, helix)

        cur_sol = _evaluate(w_ch, h_ch, t_liner, helix, sf=None)

    # Record final iteration if loop ran to max_opt_iters
    final_all_ok, _, _, _ = _constraints_ok(cur_sol)
    final_obj = _objective(cur_sol)
    if final_obj < best_obj or (final_all_ok and not _constraints_ok(best_sol)[0]):
        best_sol = cur_sol
        best_geom = (w_ch.copy(), h_ch.copy(), t_liner.copy(), helix.copy())

    w_best, h_best, tl_best, hx_best = best_geom
    if sparse_field is not None:
        best_sol = _evaluate(w_best, h_best, tl_best, hx_best, sf=sparse_field)

    sat_all, sat_t, sat_c, sat_p = _constraints_ok(best_sol)
    schedule = CHTChannelSchedule(
        x_m=x_arr.copy(),
        r_inner_m=r_arr.copy(),
        channel_count=n_ch,
        w_ch_m=w_best,
        h_ch_m=h_best,
        t_liner_m=tl_best,
        helix_angle_deg=hx_best,
        outer_shell_thickness_m=float(outer_shell_thickness_m),
    )

    summary = (
        f"{'SATISFIED' if sat_all else 'PARTIAL'}: {liner_material} "
        f"T_wall {best_sol.peak_wall_temp_K:.1f} K (< {t_limit:.0f} K), "
        f"q_wall/q_CHF {best_sol.peak_chf_ratio:.3f} (< {chf_limit:.2f}), "
        f"dP {best_sol.total_pressure_drop_Pa * 1.0e-5:.2f} bar "
        f"(<= {dp_budget * 1.0e-5:.2f} bar) in {len(history)} outer CHT tuner steps."
    )

    return CHTOptimizationResult(
        converged=bool(best_sol.converged),
        all_constraints_satisfied=sat_all,
        wall_temp_ok=sat_t,
        chf_margin_ok=sat_c,
        pressure_drop_ok=sat_p,
        wall_temp_limit_K=t_limit,
        max_chf_ratio_limit=chf_limit,
        max_pressure_drop_budget_Pa=dp_budget,
        iterations=len(history),
        initial_solution=initial_sol,
        optimized_solution=best_sol,
        schedule=schedule,
        history=tuple(history),
        summary=summary,
    )
