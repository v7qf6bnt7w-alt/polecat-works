"""Stage 41: End-to-End Monolithic Liquid / Hybrid / Aerospike Engine Synthesizer.

Unifies:
1. Thermochemical equilibrium, cycle balance, & 1D/MOC contour sizing
   (``solve_liquid_bipropellant``, ``solve_hybrid_motor``, ``solve_aerospike_moc``).
2. Injector pressure-drop & LPBF-safe orifice sizing (``dP_inj >= 0.15 * Pc``,
   ``d_orifice >= 0.65 mm``).
3. Regenerative cooling sizing (single/double pass or dual-circuit cowl + aerospike plug).
4. Monolithic negative-space SDF generation (``polecat_sk.MonolithicEngineBody``)
   routed cleanly through the unified :mod:`polecat_rt.cad_bridge.kernel_router`
   (``POLECAT_NATIVE``, ``PICOGK_OPENVDB``, or ``HYBRID_FUSION``).
5. ``polecat_gk`` DFM powder-escape / overhang / min-wall audit & ``voxel_fem.rs``
   coupled thermo-structural verification.
"""

from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from polecat_rt._paths import find_repo_root
from polecat_rt.config import (
    DesignRequirements,
    EngineCycle,
    EngineCycleResult,
    FeedArchitecture,
    HybridMotorConfig,
    InjectorType,
    LiquidEngineConfig,
    ManufacturingProfile,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import get_bipropellant_pair_info, get_bipropellant_thermochem
from polecat_rt.solvers.aerospike_moc import AerospikeMOCSolution, solve_aerospike_moc
from polecat_rt.solvers.base_propulsion import PropulsionSolution
from polecat_rt.solvers.engine_cycles import solve_engine_cycle
from polecat_rt.solvers.hybrid_motor import solve_hybrid_motor
from polecat_rt.solvers.liquid_bipropellant import (
    solve_liquid_bipropellant,
)

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.kernel_router import (
        GeometryKernelMode,
        KernelAssemblyResult,
    )

__all__ = [
    "AKL5_PRESET_SPEC",
    "MonolithicSynthesisRequest",
    "MonolithicSynthesisResult",
    "akl5_toroidal_aerospike_request",
    "synthesize_monolithic_engine",
]

_DEFAULT_OUTPUTS_ROOT: Final[Path] = find_repo_root(__file__) / "outputs"

#: Canonical **AKL-5 Style 5 kN CuCrZr Toroidal Aerospike** quick-load specification.
AKL5_PRESET_SPEC: Final[dict[str, Any]] = {
    "preset_id": "AKL5_5KN_CUCRZR_AEROSPIKE",
    "label": "AKL-5 Style 5 kN CuCrZr Toroidal Aerospike",
    "propulsion_regime": PropulsionRegime.LIQUID_REGEN.value,
    "nozzle_architecture": NozzleArchitecture.TOROIDAL_AEROSPIKE.value,
    "propellant_pair_id": PropellantPairId.LOX_ETHANOL_E100.value,
    "of_ratio": 1.65,
    "target_avg_thrust_N": 5000.0,
    "design_chamber_pressure_Pa": 3.5e6,
    "max_outer_diameter_m": 0.160,
    "burn_time_s": 12.0,
    "safety_factor": 1.5,
    "l_star_m": 1.05,
    "coolant_channel_count": 36,
    "helical_twist_deg": 20.0,
    "coolant_passes": 2,
    "aerospike_truncation_fraction": 0.32,
    "aerospike_expansion_ratio": 18.0,
    "injector_architecture": "COAXIAL_SWIRL",
    "ox_port_standard": "AN-8",
    "fuel_port_standard": "AN-6",
    "casing_material_id": MaterialId.CUCRZR_INCONEL625_BIMETALLIC.value,
    "liner_material": "CuCrZr_Inconel625_Bimetallic",
    "engine_cycle": EngineCycle.PRESSURE_FED.value,
    "manufacturing_profile": ManufacturingProfile.METAL_LPBF.value,
    "geometry_kernel": "POLECAT_NATIVE",
    "voxel_size_mm": 1.4,
}


@dataclass(frozen=True, slots=True)
class MonolithicSynthesisRequest:
    """High-level mission + routing inputs for :func:`synthesize_monolithic_engine`."""

    preset_name: str = "Custom Monolithic Engine"
    propulsion_regime: PropulsionRegime = PropulsionRegime.LIQUID_REGEN
    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.TOROIDAL_AEROSPIKE
    propellant_pair_id: PropellantPairId = PropellantPairId.LOX_ETHANOL_E100
    of_ratio: float = 1.65
    target_avg_thrust_N: float = 5000.0
    design_chamber_pressure_Pa: float = 3.5e6
    max_outer_diameter_m: float = 0.160
    burn_time_s: float = 12.0
    safety_factor: float = 1.5
    l_star_m: float = 1.05
    coolant_channel_count: int = 36
    helical_twist_deg: float = 20.0
    coolant_passes: int = 2
    aerospike_truncation_fraction: float = 0.32
    aerospike_expansion_ratio: float = 18.0
    injector_architecture: str = "COAXIAL_SWIRL"
    ox_port_standard: str = "AN-8"
    fuel_port_standard: str = "AN-6"
    casing_material_id: MaterialId = MaterialId.CUCRZR_INCONEL625_BIMETALLIC
    liner_material: str = "CuCrZr_Inconel625_Bimetallic"
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED
    geometry_kernel: GeometryKernelMode | str = "POLECAT_NATIVE"
    voxel_size_mm: float = 1.45
    run_fem: bool = True
    export_vdb: bool = True
    run_cht_optimization: bool = False
    film_cooling_fraction: float = 0.0
    base_bleed_mass_fraction: float = 0.02


def akl5_toroidal_aerospike_request(
    *,
    kernel_mode: GeometryKernelMode | str = "POLECAT_NATIVE",
    voxel_size_mm: float = 1.45,
) -> MonolithicSynthesisRequest:
    """Construct the built-in **AKL-5 Style 5 kN CuCrZr Toroidal Aerospike** request."""
    return MonolithicSynthesisRequest(
        preset_name=str(AKL5_PRESET_SPEC["label"]),
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        nozzle_architecture=NozzleArchitecture.TOROIDAL_AEROSPIKE,
        propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
        of_ratio=1.65,
        target_avg_thrust_N=5000.0,
        design_chamber_pressure_Pa=3.5e6,
        max_outer_diameter_m=0.160,
        burn_time_s=12.0,
        safety_factor=1.5,
        l_star_m=1.05,
        coolant_channel_count=36,
        helical_twist_deg=20.0,
        coolant_passes=2,
        aerospike_truncation_fraction=0.32,
        aerospike_expansion_ratio=18.0,
        injector_architecture="COAXIAL_SWIRL",
        ox_port_standard="AN-8",
        fuel_port_standard="AN-6",
        casing_material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        liner_material="CuCrZr_Inconel625_Bimetallic",
        engine_cycle=EngineCycle.PRESSURE_FED,
        geometry_kernel=kernel_mode,
        voxel_size_mm=voxel_size_mm,
        run_fem=True,
        export_vdb=True,
    )


@dataclass(frozen=True, slots=True)
class MonolithicSynthesisResult:
    """Complete thermo-fluid + monolithic 3D SDF + DFM + voxel_fem synthesis bundle."""

    synthesis_id: str
    preset_name: str
    propulsion_regime: PropulsionRegime
    nozzle_architecture: NozzleArchitecture
    propellant_pair_id: PropellantPairId
    chamber_pressure_Pa: float
    avg_thrust_N: float
    specific_impulse_s: float
    mdot_total_kg_s: float
    of_ratio: float
    injector_dp_Pa: float
    injector_stiffness_ratio: float
    orifice_d_ox_mm: float
    orifice_d_fuel_mm: float
    regen_peak_wall_temp_K: float
    regen_coolant_outlet_temp_K: float
    regen_pressure_drop_Pa: float
    regen_thermal_margin_ok: bool
    aerospike_sl_gain_pct: float | None
    aerospike_truncation_fraction: float | None
    aerospike_expansion_ratio: float | None
    t_s: tuple[float, ...]
    pc_bar: tuple[float, ...]
    f_thrust_n: tuple[float, ...]
    engine_cycle: EngineCycleResult | None
    kernel_result: KernelAssemblyResult
    cht_optimization: dict[str, Any] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        kdict = self.kernel_result.to_api_dict()
        return {
            "synthesis_id": self.synthesis_id,
            "preset_name": self.preset_name,
            "propulsion_regime": self.propulsion_regime.value,
            "nozzle_architecture": self.nozzle_architecture.value,
            "propellant_pair_id": self.propellant_pair_id.value,
            "chamber_pressure_Pa": round(self.chamber_pressure_Pa, 1),
            "avg_thrust_N": round(self.avg_thrust_N, 2),
            "specific_impulse_s": round(self.specific_impulse_s, 2),
            "mdot_total_kg_s": round(self.mdot_total_kg_s, 4),
            "of_ratio": round(self.of_ratio, 3),
            "injector": {
                "delta_p_inj_Pa": round(self.injector_dp_Pa, 1),
                "stiffness_ratio": round(self.injector_stiffness_ratio, 4),
                "orifice_d_ox_mm": round(self.orifice_d_ox_mm, 3),
                "orifice_d_fuel_mm": round(self.orifice_d_fuel_mm, 3),
            },
            "regen_cooling": {
                "peak_hot_wall_temp_K": round(self.regen_peak_wall_temp_K, 1),
                "coolant_outlet_temp_K": round(self.regen_coolant_outlet_temp_K, 1),
                "coolant_pressure_drop_Pa": round(self.regen_pressure_drop_Pa, 1),
                "thermal_margin_ok": bool(self.regen_thermal_margin_ok),
            },
            "aerospike": (
                {
                    "sl_thrust_gain_pct": round(self.aerospike_sl_gain_pct, 2),
                    "truncation_fraction": self.aerospike_truncation_fraction,
                    "expansion_ratio": self.aerospike_expansion_ratio,
                }
                if self.aerospike_sl_gain_pct is not None
                else None
            ),
            "curves": {
                "t_s": [round(v, 3) for v in self.t_s],
                "Pc_bar": [round(v, 3) for v in self.pc_bar],
                "F_thrust_N": [round(v, 2) for v in self.f_thrust_n],
            },
            "engine_cycle": (
                self.engine_cycle.model_dump() if self.engine_cycle is not None else None
            ),
            "cht_optimization": self.cht_optimization,
            "kernel": kdict,
        }


def _build_design_requirements(req: MonolithicSynthesisRequest) -> DesignRequirements:
    inj_type = (
        InjectorType.IMPINGING_DOUBLET
        if req.injector_architecture.upper() == "LIKE_DOUBLET"
        else InjectorType.COAXIAL_SWIRL
    )
    feed_arch = (
        FeedArchitecture.PRESSURE_FED
        if req.engine_cycle is EngineCycle.PRESSURE_FED
        else FeedArchitecture.GAS_GENERATOR_PUMP_FED
    )
    liquid_cfg: LiquidEngineConfig | None = None
    hybrid_cfg: HybridMotorConfig | None = None
    if req.propulsion_regime is PropulsionRegime.HYBRID:
        hybrid_cfg = HybridMotorConfig(
            propellant_pair_id=req.propellant_pair_id,
            of_ratio_target=min(4.5, max(1.2, float(req.of_ratio))),
            oxidizer_tank_pressure_Pa=max(req.design_chamber_pressure_Pa * 1.32, 3.0e6),
        )
    else:
        liquid_cfg = LiquidEngineConfig(
            propellant_pair_id=req.propellant_pair_id,
            of_ratio=req.of_ratio,
            l_star_m=req.l_star_m,
            coolant_channel_count=req.coolant_channel_count,
            helical_twist_deg=req.helical_twist_deg,
            injector_type=inj_type,
            liner_material=req.liner_material,
            feed_architecture=feed_arch,
            engine_cycle=req.engine_cycle,
        )
    return DesignRequirements(
        target_avg_thrust_N=req.target_avg_thrust_N,
        burn_time_s=req.burn_time_s,
        max_outer_diameter_m=req.max_outer_diameter_m,
        design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
        safety_factor=req.safety_factor,
        propellant_id=PropellantId.KNSO,
        casing_material_id=req.casing_material_id,
        nozzle_material_id=req.casing_material_id,
        propulsion_regime=(
            PropulsionRegime.HYBRID
            if req.propulsion_regime is PropulsionRegime.HYBRID
            else PropulsionRegime.LIQUID_REGEN
        ),
        nozzle_architecture=req.nozzle_architecture,
        liquid_config=liquid_cfg,
        hybrid_config=hybrid_cfg,
        engine_cycle=req.engine_cycle,
    )


def _sample_contour_stations(
    zs_src: list[float], rs_src: list[float], n_out: int = 6
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resample monotonic axial contour around Z=0 into ``n_out`` clean stations."""
    z0 = zs_src[0]
    z1 = zs_src[-1]
    z_mid = 0.5 * (z0 + z1)
    idxs = [round(i * (len(zs_src) - 1) / max(1, n_out - 1)) for i in range(n_out)]
    return (
        tuple(float(zs_src[i] - z_mid) for i in idxs),
        tuple(float(rs_src[i]) for i in idxs),
    )


def synthesize_monolithic_engine(
    request: MonolithicSynthesisRequest,
    *,
    output_root: str | os.PathLike[str] = _DEFAULT_OUTPUTS_ROOT,
    db_path: str | os.PathLike[str] | None = None,
) -> MonolithicSynthesisResult:
    """Synthesize a complete monolithic engine from propellant ports to DFM/FEM validation."""
    synth_id = f"mono_{uuid.uuid4().hex[:10]}"
    des_req = _build_design_requirements(request)

    # 1. Thermochemistry, 1D ballistics / contour & cycle balance
    if des_req.propulsion_regime is PropulsionRegime.HYBRID:
        prop_sol: PropulsionSolution = solve_hybrid_motor(des_req, db_path=db_path)
    else:
        prop_sol = solve_liquid_bipropellant(
            des_req, use_empirical_laws=False, db_path=db_path
        )

    cycle_res = prop_sol.state.engine_cycle or solve_engine_cycle(prop_sol.state, db_path=db_path)
    bal = prop_sol.state.ballistics
    assert bal is not None
    pc_val = float(bal.max_chamber_pressure_Pa)
    avg_thrust = float(bal.avg_thrust_N)
    isp_s = float(bal.specific_impulse_s)
    mdot_val = float(max(1.0e-3, avg_thrust / max(100.0, isp_s * 9.80665)))

    # 2. Enforce injector stiffness dP_inj >= 0.15 * Pc and LPBF orifice >= 0.65 mm
    inj_state = prop_sol.state.liquid_injector
    regen_state = prop_sol.state.regen_cooling
    if inj_state is not None:
        inj_dp = max(0.15 * pc_val, float(inj_state.delta_p_inj_Pa))
        stiffness = inj_dp / max(1.0, pc_val)
        d_ox_mm = max(0.65, float(inj_state.orifice_d_ox_m) * 1.0e3)
        d_fuel_mm = max(0.65, float(inj_state.orifice_d_fuel_m) * 1.0e3)
        elem_count = int(inj_state.element_count)
    else:
        inj_dp = max(0.18 * pc_val, 2.5e5)
        stiffness = inj_dp / max(1.0, pc_val)
        d_ox_mm = 1.25
        d_fuel_mm = 1.05
        elem_count = 24

    if regen_state is not None:
        peak_wall_k = float(regen_state.peak_hot_wall_temp_K)
        cool_out_k = float(regen_state.coolant_outlet_temp_K)
        cool_dp = float(regen_state.coolant_pressure_drop_Pa)
        thermal_ok = bool(regen_state.thermal_margin_ok)
    else:
        peak_wall_k = 680.0
        cool_out_k = 340.0
        cool_dp = 1.8e5
        thermal_ok = True

    # 3. Sizing contour & aerospike dual-circuit plug profile if TOROIDAL_AEROSPIKE
    spike_moc: AerospikeMOCSolution | None = None
    plug_z: tuple[float, ...] | None = None
    plug_r: tuple[float, ...] | None = None

    if request.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE:
        pair_info = get_bipropellant_pair_info(request.propellant_pair_id, db_path=db_path)
        tc_pts = get_bipropellant_thermochem(
            request.propellant_pair_id, request.of_ratio, db_path=db_path
        )
        spike_moc = solve_aerospike_moc(
            chamber_pressure_Pa=pc_val,
            expansion_ratio=request.aerospike_expansion_ratio,
            gamma=tc_pts.gamma,
            target_thrust_N=request.target_avg_thrust_N,
            c_star_m_s=pair_info.eta_c_star * tc_pts.c_star_ideal_m_s,
            truncation_fraction=request.aerospike_truncation_fraction,
        )
        summary_sp = spike_moc.summary
        r_cowl_in = min(
            max(0.016, 0.5 * request.max_outer_diameter_m - 0.008),
            max(0.018, summary_sp.outer_lip_radius_m),
        )
        l_ch = max(0.055, min(0.12, 0.45 * request.max_outer_diameter_m))
        ch_z = (-0.5 * l_ch, -0.15 * l_ch, 0.15 * l_ch, 0.5 * l_ch)
        ch_r = (r_cowl_in + 0.004, r_cowl_in + 0.004, r_cowl_in + 0.002, r_cowl_in)
        r_spk_0 = max(0.010, r_cowl_in - max(0.003, summary_sp.throat_gap_m))
        r_spk_base = max(0.006, min(r_spk_0 * 0.75, summary_sp.base_radius_m))
        l_spike = max(0.045, min(0.11, summary_sp.truncated_spike_length_m))
        plug_z = (-0.5 * l_ch, 0.0, 0.5 * l_ch, 0.5 * l_ch + 0.5 * l_spike, 0.5 * l_ch + l_spike)
        plug_r = (
            r_spk_0,
            r_spk_0 * 0.96,
            r_spk_0 * 0.90,
            0.5 * (r_spk_0 * 0.90 + r_spk_base),
            r_spk_base,
        )
        total_len = l_ch + l_spike
    else:
        ch_z, ch_r = _sample_contour_stations(
            [float(x) for x in prop_sol.x_axial_m],
            [float(r) for r in prop_sol.r_contour_m],
            n_out=6,
        )
        total_len = max(0.08, float(prop_sol.x_axial_m[-1] - prop_sol.x_axial_m[0]))

    # 4. Physics-graded liner + jacket thicknesses (optionally driven by Stage 42 CHT auto-tuner)
    helical_for_kernel = float(request.helical_twist_deg)
    cht_opt_dict: dict[str, Any] | None = None
    if request.run_cht_optimization:
        import numpy as np

        from polecat_rt.solvers.cht_optimizer import (
            CHTOptimizationConstraints,
            optimize_regen_channels_cht,
        )

        n_cht = 15
        if (
            request.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE
            and plug_z is not None
            and plug_r is not None
        ):
            x_cht = np.linspace(float(ch_z[0]), float(plug_z[-1]), n_cht)
            r_cowl_arr = np.interp(x_cht, ch_z, ch_r)
            r_plug_arr = np.interp(x_cht, plug_z, plug_r)
            r_cht = np.sqrt(np.maximum(r_cowl_arr**2 - r_plug_arr**2, 1.0e-5))
        else:
            src_u = [float(i) / max(1, len(ch_z) - 1) for i in range(len(ch_z))]
            dst_u = [float(i) / (n_cht - 1) for i in range(n_cht)]
            x_cht = np.interp(dst_u, src_u, list(ch_z))
            r_cht = np.interp(dst_u, src_u, list(ch_r))

        n_ch_cht = max(
            int(request.coolant_channel_count),
            min(96, int(round(2.0 * math.pi * float(np.mean(r_cht)) / 0.0038))),
        )
        pair_info_cht = get_bipropellant_pair_info(request.propellant_pair_id, db_path=db_path)
        tc_cht = get_bipropellant_thermochem(
            request.propellant_pair_id, request.of_ratio, db_path=db_path
        )
        coolant_name = "Methane" if "METHANE" in request.propellant_pair_id.value else (
            "RP-1" if "RP1" in request.propellant_pair_id.value or "KEROSENE" in request.propellant_pair_id.value
            else "Ethanol"
        )
        mdot_fuel_cool = mdot_val / (1.0 + max(0.3, float(request.of_ratio)))
        cht_res = optimize_regen_channels_cht(
            x_m=x_cht,
            r_inner_m=r_cht,
            channel_count=n_ch_cht,
            initial_helix_angle_deg=request.helical_twist_deg,
            liner_material=request.liner_material,
            chamber_pressure_Pa=pc_val,
            chamber_temp_K=float(tc_cht.flame_temp_K),
            c_star_m_s=float(pair_info_cht.eta_c_star * tc_cht.c_star_ideal_m_s),
            gamma=float(tc_cht.gamma),
            film_cooling_fraction=request.film_cooling_fraction,
            mdot_coolant_kg_s=max(0.25, mdot_fuel_cool),
            coolant_inlet_temp_K=(115.0 if coolant_name == "Methane" else 293.15),
            coolant_inlet_pressure_Pa=max(pc_val * 1.30, 4.5e6),
            coolant_id=coolant_name,
            nozzle_architecture=request.nozzle_architecture.value,
            aerospike_truncation_fraction=request.aerospike_truncation_fraction,
            base_bleed_mass_fraction=request.base_bleed_mass_fraction,
            constraints=CHTOptimizationConstraints(max_pressure_drop_Pa=max(1.2e6, 0.32 * pc_val)),
        )
        t_liner_curve, helical_for_kernel = cht_res.to_kernel_curves(n_out=len(ch_z))
        peak_wall_k = float(cht_res.optimized_solution.peak_wall_temp_K)
        cool_out_k = float(cht_res.optimized_solution.coolant_outlet_temp_K)
        cool_dp = float(cht_res.optimized_solution.total_pressure_drop_Pa)
        thermal_ok = bool(cht_res.all_constraints_satisfied)
        cht_opt_dict = cht_res.to_api_dict()
    else:
        t_liner_curve = tuple(
            round(0.0022 if i in (len(ch_z) - 2, len(ch_z) - 1) else 0.0018, 5)
            for i in range(len(ch_z))
        )

    t_jacket_curve = tuple(
        round(max(0.0026, (pc_val * ch_r[i] * request.safety_factor) / 2.2e8 + 0.0018), 5)
        for i in range(len(ch_z))
    )

    # 5. Route monolithic 3D SDF/DFM/voxel_fem via preserved kernel_router.py
    from polecat_rt.cad_bridge.kernel_router import (
        GeometryKernelMode,
        KernelAssemblyRequest,
        PicoGKPreset,
        route_geometry_kernel,
    )

    k_mode = (
        request.geometry_kernel
        if isinstance(request.geometry_kernel, GeometryKernelMode)
        else GeometryKernelMode(str(request.geometry_kernel))
    )
    k_req = KernelAssemblyRequest(
        kernel_mode=k_mode,
        preset=PicoGKPreset.MONOLITHIC_ENGINE,
        outer_diameter_m=request.max_outer_diameter_m,
        length_m=total_len,
        wall_thickness_m=max(t_jacket_curve),
        coolant_channel_count=request.coolant_channel_count,
        helical_twist_deg=helical_for_kernel,
        truncation_fraction=request.aerospike_truncation_fraction,
        voxel_size_mm=request.voxel_size_mm,
        material_id=request.casing_material_id,
        chamber_pressure_Pa=pc_val,
        propulsion_regime=des_req.propulsion_regime,
        nozzle_architecture=request.nozzle_architecture,
        run_fem=request.run_fem,
        export_vdb=request.export_vdb,
        injector_architecture=request.injector_architecture,
        ox_port_standard=request.ox_port_standard,
        fuel_port_standard=request.fuel_port_standard,
        coolant_passes=request.coolant_passes,
        chamber_z_m=ch_z,
        chamber_r_inner_m=ch_r,
        plug_z_m=plug_z,
        plug_r_outer_m=plug_r,
        t_liner_curve_m=t_liner_curve,
        t_jacket_curve_m=t_jacket_curve,
        ox_orifice_diameter_m=d_ox_mm * 1.0e-3,
        fuel_orifice_diameter_m=d_fuel_mm * 1.0e-3,
        n_injector_elements=elem_count,
    )
    k_res = route_geometry_kernel(k_req, output_root=output_root, db_path=db_path)

    return MonolithicSynthesisResult(
        synthesis_id=synth_id,
        preset_name=request.preset_name,
        propulsion_regime=des_req.propulsion_regime,
        nozzle_architecture=request.nozzle_architecture,
        propellant_pair_id=request.propellant_pair_id,
        chamber_pressure_Pa=pc_val,
        avg_thrust_N=avg_thrust,
        specific_impulse_s=isp_s,
        mdot_total_kg_s=mdot_val,
        of_ratio=float(request.of_ratio),
        injector_dp_Pa=inj_dp,
        injector_stiffness_ratio=stiffness,
        orifice_d_ox_mm=d_ox_mm,
        orifice_d_fuel_mm=d_fuel_mm,
        regen_peak_wall_temp_K=peak_wall_k,
        regen_coolant_outlet_temp_K=cool_out_k,
        regen_pressure_drop_Pa=cool_dp,
        regen_thermal_margin_ok=thermal_ok,
        aerospike_sl_gain_pct=(
            float(spike_moc.summary.sl_thrust_gain_pct) if spike_moc is not None else None
        ),
        aerospike_truncation_fraction=(
            float(request.aerospike_truncation_fraction)
            if spike_moc is not None
            else None
        ),
        aerospike_expansion_ratio=(
            float(request.aerospike_expansion_ratio) if spike_moc is not None else None
        ),
        t_s=tuple(float(v) for v in prop_sol.t_s[:32]),
        pc_bar=tuple(float(v) * 1.0e-5 for v in prop_sol.P_c_Pa[:32]),
        f_thrust_n=tuple(float(v) for v in prop_sol.F_thrust_N[:32]),
        engine_cycle=cycle_res,
        kernel_result=k_res,
        cht_optimization=cht_opt_dict,
    )
