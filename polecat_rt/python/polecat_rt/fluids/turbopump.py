"""Centrifugal turbopump and gas-generator cycle sizing module.

Sizes:
1. **Single-Stage Centrifugal Impellers** (oxidizer and fuel mounted on a shared
   high-speed shaft): specific speed ``Ns``, tip diameter ``D2``, inlet eye
   diameter ``D1``, blade exit width ``b2``, backward-curved exit angle ``beta_2``,
   Wiesner slip factor, hydraulic efficiency, required NPSH, and axial thrust.
2. **Gas-Generator Impulse Drive Turbine & Engine T/W Rollup:** Matches shaft RPM
   between suction cavitation margin and impeller tip-speed structural limit
   (``U2 <= 220 m/s``), balances back-to-back impeller axial loads, sizes the GG
   impulse turbine pitch diameter and bleed mass flow ``mdot_gg``, and updates
   :class:`~polecat_rt.config.EngineState` with pump mass, net engine ``T/W``, and
   net cycle ``Isp``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Final

from polecat_rt.config import (
    EngineState,
    FeedArchitecture,
    ImpellerStageSummary,
    LiquidEngineConfig,
    MassBudget,
    PropulsionRegime,
    TurbopumpResult,
)
from polecat_rt.fluids.feed_network import FeedNetworkAnalysis, analyze_feed_network
from polecat_rt.solvers.ballistics_1d import STANDARD_GRAVITY_M_S2
from polecat_rt.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "ImpellerStageDesign",
    "TurbopumpDesign",
    "size_centrifugal_impeller",
    "size_turbopump_gg_cycle",
]

_G0: Final[float] = STANDARD_GRAVITY_M_S2
_MAX_IMPELLER_TIP_SPEED_M_S: Final[float] = 220.0


@dataclass(frozen=True, slots=True)
class ImpellerStageDesign:
    """Internal mechanical & hydraulic sizing details for a single impeller stage."""

    summary: ImpellerStageSummary
    omega_rad_s: float
    shaft_diameter_m: float
    tip_speed_m_s: float
    volumetric_flow_m3_s: float
    volute_throat_radius_m: float
    estimated_stage_mass_kg: float


@dataclass(frozen=True, slots=True)
class TurbopumpDesign:
    """Complete Stage-17 turbopump + GG cycle result including updated :class:`EngineState`."""

    summary: TurbopumpResult
    state: EngineState
    oxidizer_stage: ImpellerStageDesign
    fuel_stage: ImpellerStageDesign


def size_centrifugal_impeller(
    *,
    fluid_name: str,
    mdot_kg_s: float,
    rho_kg_m3: float,
    delta_p_Pa: float,
    omega_rad_s: float,
    blade_exit_angle_deg: float = 24.0,
) -> ImpellerStageDesign:
    """Size a single-stage backward-curved centrifugal impeller in strict SI."""
    q_m3_s = float(mdot_kg_s) / float(rho_kg_m3)
    head_m = max(5.0, float(delta_p_Pa) / (float(rho_kg_m3) * _G0))

    # Dimensionless specific speed Ns = omega * sqrt(Q) / (g * H)^0.75
    ns = (omega_rad_s * math.sqrt(q_m3_s)) / math.pow(_G0 * head_m, 0.75)
    psi_head = 0.52  # typical backward-curved 24 deg centrifugal head coefficient
    u2 = math.sqrt((_G0 * head_m) / psi_head)
    d2 = max(0.018, (2.0 * u2) / omega_rad_s)

    z_blades = 7 if ns > 0.55 else 6
    beta2_rad = math.radians(blade_exit_angle_deg)
    _wiesner_slip = 1.0 - math.sqrt(math.sin(beta2_rad)) / math.pow(z_blades, 0.7)

    # Suction eye diameter D1 & blade exit width b2
    d_shaft = max(0.008, min(0.022, 0.20 * d2))
    c_m2 = 0.145 * u2
    b2 = max(1.8e-3, q_m3_s / (math.pi * d2 * c_m2 * 0.88))
    d1 = max(d_shaft + 5.0e-3, min(0.72 * d2, d2 * (0.40 + 0.18 * min(1.0, ns))))

    # Hydraulic efficiency curve peaking near Ns ~ 0.65 (Cordier-like envelope)
    ns_clamped = max(0.12, min(1.8, ns))
    eta_h = 0.78 - 0.16 * math.pow(math.log10(ns_clamped / 0.65), 2)
    eta_h = max(0.56, min(0.84, eta_h))

    p_shaft_w = (float(rho_kg_m3) * _G0 * q_m3_s * head_m) / eta_h

    # Suction specific speed Ss = 2.6 rad-SI (~11,500 US GPM units) -> NPSH_required
    s_suction = 2.60
    npsh_req_m = math.pow((omega_rad_s * math.sqrt(q_m3_s)) / s_suction, 4.0 / 3.0) / _G0

    # Shroud/backplate net axial hydraulic pressure force
    r2 = 0.5 * d2
    r1 = 0.5 * d1
    f_axial = 0.36 * float(delta_p_Pa) * math.pi * max(1.0e-6, r2 * r2 - r1 * r1)

    # Volute discharge scroll sizing from mean scroll velocity ~ 0.42 * U2
    c_vol = 0.42 * u2
    r_vol_throat = max(3.5e-3, math.sqrt(q_m3_s / (math.pi * c_vol)))

    # Mass estimate: impeller rotor + Inconel/Al spiral volute casing (wall >= 3.5 mm)
    vol_impeller = math.pi * r2 * r2 * (b2 + 3.0e-3) * 0.65
    rho_rotor = 4430.0 if "lox" not in fluid_name.lower() else 8440.0  # Ti-64 or Inconel/Monel
    vol_volute = 2.0 * math.pi * (r2 + 1.2 * r_vol_throat) * math.pi * r_vol_throat * 4.0e-3
    mass_stage = max(0.18, vol_impeller * rho_rotor + vol_volute * 8100.0 + 0.25)

    summary = ImpellerStageSummary(
        fluid_name=fluid_name,
        specific_speed_ns=float(ns),
        tip_diameter_m=float(d2),
        inlet_eye_diameter_m=float(d1),
        exit_blade_width_m=float(b2),
        blade_exit_angle_deg=float(blade_exit_angle_deg),
        blade_count=z_blades,
        head_rise_m=float(head_m),
        pressure_rise_Pa=float(delta_p_Pa),
        hydraulic_efficiency=float(eta_h),
        shaft_power_W=float(p_shaft_w),
        axial_thrust_net_N=float(f_axial),
        npsh_required_m=float(npsh_req_m),
    )
    return ImpellerStageDesign(
        summary=summary,
        omega_rad_s=float(omega_rad_s),
        shaft_diameter_m=float(d_shaft),
        tip_speed_m_s=float(u2),
        volumetric_flow_m3_s=float(q_m3_s),
        volute_throat_radius_m=float(r_vol_throat),
        estimated_stage_mass_kg=float(mass_stage),
    )


def _select_common_shaft_rpm(
    *,
    mdot_ox_kg_s: float,
    rho_ox: float,
    dp_ox_Pa: float,
    npsh_avail_ox_m: float,
    mdot_fuel_kg_s: float,
    rho_fuel: float,
    dp_fuel_Pa: float,
    npsh_avail_fuel_m: float,
) -> float:
    """Pick common shaft RPM balancing specific speed, tip speed, and NPSH margin."""
    best_rpm = 34000.0
    best_score = -1.0e9
    for rpm in (16000.0, 20000.0, 24000.0, 28000.0, 32000.0, 36000.0, 42000.0, 48000.0, 54000.0):
        omega = rpm * (2.0 * math.pi / 60.0)
        ox = size_centrifugal_impeller(
            fluid_name="LOX",
            mdot_kg_s=mdot_ox_kg_s,
            rho_kg_m3=rho_ox,
            delta_p_Pa=dp_ox_Pa,
            omega_rad_s=omega,
        )
        fu = size_centrifugal_impeller(
            fluid_name="Fuel",
            mdot_kg_s=mdot_fuel_kg_s,
            rho_kg_m3=rho_fuel,
            delta_p_Pa=dp_fuel_Pa,
            omega_rad_s=omega,
        )
        cav_ok = (
            npsh_avail_ox_m >= 1.3 * ox.summary.npsh_required_m
            and npsh_avail_fuel_m >= 1.3 * fu.summary.npsh_required_m
        )
        tip_ok = (
            ox.tip_speed_m_s <= _MAX_IMPELLER_TIP_SPEED_M_S
            and fu.tip_speed_m_s <= _MAX_IMPELLER_TIP_SPEED_M_S
        )
        # Prefer Ns near 0.40..0.95 and larger compact rotor >= 20 mm
        ns_penalty = abs(ox.summary.specific_speed_ns - 0.50) + abs(
            fu.summary.specific_speed_ns - 0.45
        )
        size_bonus = 20.0 * min(ox.summary.tip_diameter_m, fu.summary.tip_diameter_m)
        score = (
            (100.0 if cav_ok else -200.0)
            + (50.0 if tip_ok else -150.0)
            - 15.0 * ns_penalty
            + size_bonus
        )
        if score > best_score:
            best_score = score
            best_rpm = rpm
    return best_rpm


def size_turbopump_gg_cycle(
    solution: PropulsionSolution,
    *,
    feed_analysis: FeedNetworkAnalysis | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> TurbopumpDesign:
    """Size coupled oxidizer/fuel centrifugal impellers and GG drive turbine."""
    if solution.regime is not PropulsionRegime.LIQUID_REGEN:
        raise ValueError(f"Turbopump sizing requires LIQUID_REGEN solution, got {solution.regime}")

    fa = feed_analysis or analyze_feed_network(
        solution,
        feed_architecture=FeedArchitecture.GAS_GENERATOR_PUMP_FED,
        db_path=db_path,
    )
    state = solution.state
    inj = state.liquid_injector
    bal = state.ballistics
    mass_prev = state.mass
    assert inj is not None
    assert bal is not None
    assert mass_prev is not None

    # Determine pump discharge boost above suction pressure
    dp_ox = max(fa.oxidizer.pump_boost_Pa, 0.85 * fa.chamber_pressure_Pa)
    dp_fuel = max(fa.fuel.pump_boost_Pa, 0.90 * fa.chamber_pressure_Pa)

    rpm = _select_common_shaft_rpm(
        mdot_ox_kg_s=inj.mdot_ox_kg_s,
        rho_ox=fa.oxidizer.fluid.density_kg_m3,
        dp_ox_Pa=dp_ox,
        npsh_avail_ox_m=fa.oxidizer.summary.npsh_available_m,
        mdot_fuel_kg_s=inj.mdot_fuel_kg_s,
        rho_fuel=fa.fuel.fluid.density_kg_m3,
        dp_fuel_Pa=dp_fuel,
        npsh_avail_fuel_m=fa.fuel.summary.npsh_available_m,
    )
    omega = rpm * (2.0 * math.pi / 60.0)

    ox_stage = size_centrifugal_impeller(
        fluid_name=fa.oxidizer.fluid.fluid_name,
        mdot_kg_s=inj.mdot_ox_kg_s,
        rho_kg_m3=fa.oxidizer.fluid.density_kg_m3,
        delta_p_Pa=dp_ox,
        omega_rad_s=omega,
    )
    fuel_stage = size_centrifugal_impeller(
        fluid_name=fa.fuel.fluid.fluid_name,
        mdot_kg_s=inj.mdot_fuel_kg_s,
        rho_kg_m3=fa.fuel.fluid.density_kg_m3,
        delta_p_Pa=dp_fuel,
        omega_rad_s=omega,
    )

    # Back-to-back impeller orientation + balance piston reduces axial imbalance by 85%
    raw_imbalance = ox_stage.summary.axial_thrust_net_N - fuel_stage.summary.axial_thrust_net_N
    residual_imbalance = 0.15 * raw_imbalance
    axial_ok = abs(residual_imbalance) <= 1500.0

    # Gas-generator single-stage impulse drive turbine
    eta_mech = 0.96
    p_turb_w = (ox_stage.summary.shaft_power_W + fuel_stage.summary.shaft_power_W) / eta_mech
    t_gg_K = 950.0
    cp_gg = 2150.0
    gamma_gg = 1.28
    pr_gg = 12.0
    dh_isentropic = cp_gg * t_gg_K * (1.0 - math.pow(1.0 / pr_gg, (gamma_gg - 1.0) / gamma_gg))
    c0_spouting = math.sqrt(2.0 * dh_isentropic)
    u_turb = 0.40 * c0_spouting
    d_turb = max(0.032, (2.0 * u_turb) / omega)
    eta_turb = 0.66
    mdot_gg = p_turb_w / (eta_turb * dh_isentropic)

    # Turbine housing + GG preburner + shaft/bearings/seals mass
    m_turbine_and_gg = 0.55 + 0.0085 * (p_turb_w * 1.0e-3) + 1.8 * math.pow(d_turb / 0.08, 2)
    tp_mass = (
        ox_stage.estimated_stage_mass_kg + fuel_stage.estimated_stage_mass_kg + m_turbine_and_gg
    )

    dry_core_mass = mass_prev.casing_mass_kg + mass_prev.nozzle_mass_kg + mass_prev.closures_mass_kg
    dry_total = dry_core_mass + tp_mass
    net_tw = float(bal.avg_thrust_N) / (_G0 * max(1.0e-3, dry_total))

    lcfg = state.requirements.liquid_config or LiquidEngineConfig()
    mdot_core = inj.mdot_ox_kg_s + inj.mdot_fuel_kg_s
    isp_net = float(bal.specific_impulse_s) * (mdot_core / (mdot_core + mdot_gg))

    result = TurbopumpResult(
        feed_architecture=FeedArchitecture.GAS_GENERATOR_PUMP_FED,
        shaft_rpm=float(rpm),
        shaft_omega_rad_s=float(omega),
        oxidizer_impeller=ox_stage.summary,
        fuel_impeller=fuel_stage.summary,
        turbine_type="Single-Stage Axial Impulse GG Turbine",
        turbine_power_W=float(p_turb_w),
        turbine_mdot_gg_kg_s=float(mdot_gg),
        turbine_pitch_diameter_m=float(d_turb),
        turbine_efficiency=float(eta_turb),
        axial_thrust_imbalance_N=float(residual_imbalance),
        axial_balance_ok=bool(axial_ok),
        turbopump_mass_kg=float(tp_mass),
        engine_dry_mass_total_kg=float(dry_total),
        net_thrust_to_weight=float(net_tw),
        delivered_isp_net_s=float(isp_net),
    )

    updated_mass = MassBudget(
        propellant_mass_kg=mass_prev.propellant_mass_kg,
        casing_mass_kg=mass_prev.casing_mass_kg,
        nozzle_mass_kg=mass_prev.nozzle_mass_kg,
        closures_mass_kg=mass_prev.closures_mass_kg,
        other_mass_kg=float(tp_mass),
    )
    updated_state = state.with_log(
        "turbopump_gg",
        (
            f"RPM={rpm:.0f}, D2_ox={ox_stage.summary.tip_diameter_m * 1e3:.1f} mm, "
            f"P_turb={p_turb_w * 1e-3:.1f} kW, m_tp={tp_mass:.2f} kg, net T/W={net_tw:.1f}"
        ),
        mass=updated_mass,
        feed_network=fa.result,
        turbopump=result,
    )
    _ = lcfg
    return TurbopumpDesign(
        summary=result,
        state=updated_state,
        oxidizer_stage=ox_stage,
        fuel_stage=fuel_stage,
    )
