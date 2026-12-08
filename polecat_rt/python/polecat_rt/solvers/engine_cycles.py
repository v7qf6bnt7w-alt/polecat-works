"""Engine Power Cycle mass, energy & turbomachinery balance solver (Stage 38).

Supports Liquid Bipropellant and Hybrid propulsion regimes across all five cycles:
- ``PRESSURE_FED``: inert-gas tank pressurization, zero shaft power, lower Pc limit.
- ``OPEN_CYCLE_GG``: fuel-rich gas generator driving LOX+fuel turbopumps, turbine exhaust
  dumped overboard (Isp bleed penalty).
- ``CLOSED_CYCLE_ORSC``: closed oxidizer-rich staged combustion (100% flow routed to main
  injector, zero bleed penalty).
- ``CLOSED_CYCLE_FRSC``: closed fuel-rich staged combustion (zero bleed penalty).
- ``FULL_FLOW_STAGED_COMBUSTION`` (FFSC): dual parallel preburners (ox-rich preburner
  drives LOX pump, fuel-rich preburner drives fuel pump), lower turbine inlet temperature,
  highest chamber pressure capability (100-300 bar), zero bleed loss, highest Isp_system
  and engine Thrust-to-Weight ratio.
"""

from __future__ import annotations

import math
import os
from typing import Final

from polecat_rt.config import (
    CycleSchematicEdge,
    DesignRequirements,
    EngineCycle,
    EngineCycleResult,
    EngineState,
    HybridMotorConfig,
    LiquidEngineConfig,
    PropulsionRegime,
)
from polecat_rt.database import get_bipropellant_pair_info

__all__ = ["solve_engine_cycle"]

_G0: Final[float] = 9.80665
_CP_GAS_J_KGK: Final[float] = 2150.0


def _resolve_cycle_inputs(
    design: EngineState | DesignRequirements,
    *,
    db_path: str | os.PathLike[str] | None,
) -> tuple[
    DesignRequirements,
    EngineCycle,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Resolve core cycle inputs from ``EngineState`` or ``DesignRequirements``."""
    if isinstance(design, EngineState):
        req = design.requirements
        pc = (
            float(design.ballistics.max_chamber_pressure_Pa)
            if design.ballistics is not None
            else float(req.design_chamber_pressure_Pa)
        )
        f_avg = (
            float(design.ballistics.avg_thrust_N)
            if design.ballistics is not None
            else float(req.target_avg_thrust_N)
        )
        isp_main = (
            float(design.ballistics.specific_impulse_s)
            if design.ballistics is not None and design.ballistics.specific_impulse_s > 10.0
            else 290.0
        )
        mdot_tot = max(1.0e-3, f_avg / max(100.0, isp_main * _G0))
        dry_no_tp = (
            float(
                design.mass.casing_mass_kg
                + design.mass.nozzle_mass_kg
                + design.mass.closures_mass_kg
            )
            if design.mass is not None
            else max(1.2, 0.0012 * f_avg)
        )
    else:
        req = design
        pc = float(req.design_chamber_pressure_Pa)
        f_avg = float(req.target_avg_thrust_N)
        isp_main = 310.0 if req.propulsion_regime is PropulsionRegime.LIQUID_REGEN else 265.0
        mdot_tot = max(1.0e-3, f_avg / (isp_main * _G0))
        dry_no_tp = max(1.2, 0.0012 * f_avg)

    if req.propulsion_regime is PropulsionRegime.LIQUID_REGEN:
        lcfg = req.liquid_config or LiquidEngineConfig()
        pair = get_bipropellant_pair_info(lcfg.propellant_pair_id, db_path=db_path)
        of_ratio = float(lcfg.of_ratio)
        cycle = (
            req.engine_cycle
            if req.engine_cycle is not EngineCycle.PRESSURE_FED
            else lcfg.engine_cycle
        )
    elif req.propulsion_regime is PropulsionRegime.HYBRID:
        hcfg = req.hybrid_config or HybridMotorConfig()
        pair = get_bipropellant_pair_info(hcfg.propellant_pair_id, db_path=db_path)
        of_ratio = float(hcfg.of_ratio_target)
        cycle = (
            req.engine_cycle
            if req.engine_cycle is not EngineCycle.PRESSURE_FED
            else hcfg.engine_cycle
        )
    else:
        cycle = req.engine_cycle
        return (
            req,
            cycle,
            pc,
            f_avg,
            mdot_tot,
            2.0,
            isp_main,
            1141.0,
            810.0,
            dry_no_tp,
        )

    return (
        req,
        cycle,
        pc,
        f_avg,
        mdot_tot,
        of_ratio,
        isp_main,
        pair.oxidizer_density_kg_m3,
        pair.fuel_density_kg_m3,
        dry_no_tp,
    )


def solve_engine_cycle(
    design: EngineState | DesignRequirements,
    *,
    cycle: EngineCycle | None = None,
    turbine_efficiency: float = 0.78,
    pump_efficiency: float = 0.74,
    db_path: str | os.PathLike[str] | None = None,
) -> EngineCycleResult:
    """Solve mass, pressure, turbopump shaft power & net Isp/T-W for ``EngineCycle``."""
    (
        req,
        default_cycle,
        pc_req,
        f_avg,
        mdot_main,
        of_ratio,
        isp_main,
        rho_ox,
        rho_f,
        dry_no_tp,
    ) = _resolve_cycle_inputs(design, db_path=db_path)
    active_cycle = cycle or default_cycle

    mdot_fuel = mdot_main / (1.0 + of_ratio)
    mdot_ox = mdot_main - mdot_fuel
    is_hybrid = req.propulsion_regime is PropulsionRegime.HYBRID
    # Hybrid fuel stays as solid grain in chamber; only oxidizer is pressurized/pumped
    mdot_fuel_pumped = 0.0 if is_hybrid else mdot_fuel
    nodes: tuple[str, ...]
    edges: tuple[CycleSchematicEdge, ...]

    if active_cycle is EngineCycle.PRESSURE_FED:
        p_tank_ox = 1.38 * pc_req
        p_tank_f = 1.42 * pc_req if mdot_fuel_pumped > 0.0 else 1.0e5
        tank_penalty_kg = 0.015 * (p_tank_ox * 1e-6) * max(1.0, mdot_main * req.burn_time_s) * 0.15
        dry_mass = dry_no_tp + tank_penalty_kg
        tw = f_avg / (dry_mass * _G0)
        nodes = ("Propellant Tanks", "Pressurant Regulator", "Main Injector", "Main Chamber")
        edges = (
            CycleSchematicEdge(
                source="Propellant Tanks",
                target="Main Injector",
                stream_label="OX Supply",
                mass_flow_kg_s=mdot_ox,
                pressure_Pa=p_tank_ox,
                temp_K=95.0,
            ),
            CycleSchematicEdge(
                source="Propellant Tanks",
                target="Main Injector",
                stream_label="Fuel / Grain",
                mass_flow_kg_s=mdot_fuel,
                pressure_Pa=p_tank_f,
                temp_K=295.0,
            ),
            CycleSchematicEdge(
                source="Main Injector",
                target="Main Chamber",
                stream_label="Main Combustion",
                mass_flow_kg_s=mdot_main,
                pressure_Pa=pc_req,
                temp_K=3200.0,
            ),
        )
        return EngineCycleResult(
            cycle=active_cycle,
            propulsion_regime=req.propulsion_regime,
            chamber_pressure_Pa=pc_req,
            main_mdot_kg_s=mdot_main,
            ox_mdot_kg_s=mdot_ox,
            fuel_mdot_kg_s=mdot_fuel,
            ox_pump_discharge_Pa=p_tank_ox,
            fuel_pump_discharge_Pa=p_tank_f,
            ox_pump_power_W=0.0,
            fuel_pump_power_W=0.0,
            total_shaft_power_W=0.0,
            turbine_power_W=0.0,
            turbine_inlet_temp_K=295.0,
            bleed_mdot_kg_s=0.0,
            bleed_mass_fraction=0.0,
            isp_main_s=isp_main,
            isp_system_s=isp_main,
            engine_dry_mass_kg=dry_mass,
            engine_thrust_to_weight=tw,
            schematic_nodes=nodes,
            schematic_edges=edges,
            summary=(
                f"Pressure-Fed: tank={p_tank_ox * 1e-5:.1f} bar, "
                f"Isp_sys={isp_main:.1f} s, T/W={tw:.1f}."
            ),
        )

    # Pump-fed cycles adjust effective Pc pressure boost & discharge margins
    if active_cycle is EngineCycle.OPEN_CYCLE_GG:
        pc_eff = max(pc_req, min(pc_req * 1.05, 1.2e7))
        dp_ox = 1.32 * pc_eff - 3.5e5
        dp_f = 1.44 * pc_eff - 3.5e5
        p_ox_out = 1.32 * pc_eff
        p_f_out = 1.44 * pc_eff
        t_inlet_k = 980.0
        ox_pb_of: float | None = None
        f_pb_of: float | None = 0.36
        bleed_frac_est = 0.028
        # Open-cycle turbine dumps overboard (pressure ratio ~12, lower Isp)
        tp_mass_factor = 0.42
        isp_boost_pc = 1.00
    elif active_cycle is EngineCycle.CLOSED_CYCLE_ORSC:
        pc_eff = max(pc_req, min(max(pc_req, 1.0e7), 2.5e7))
        dp_ox = 1.58 * pc_eff - 4.0e5
        dp_f = 1.52 * pc_eff - 4.0e5
        p_ox_out = 1.58 * pc_eff
        p_f_out = 1.52 * pc_eff
        t_inlet_k = 1040.0
        ox_pb_of = 48.0
        f_pb_of = None
        bleed_frac_est = 0.0
        tp_mass_factor = 0.48
        isp_boost_pc = 1.022
    elif active_cycle is EngineCycle.CLOSED_CYCLE_FRSC:
        pc_eff = max(pc_req, min(max(pc_req, 1.0e7), 2.4e7))
        dp_ox = 1.50 * pc_eff - 4.0e5
        dp_f = 1.60 * pc_eff - 4.0e5
        p_ox_out = 1.50 * pc_eff
        p_f_out = 1.60 * pc_eff
        t_inlet_k = 1015.0
        ox_pb_of = None
        f_pb_of = 0.34
        bleed_frac_est = 0.0
        tp_mass_factor = 0.48
        isp_boost_pc = 1.020
    else:
        # FULL_FLOW_STAGED_COMBUSTION: dual parallel preburners, lower turbine inlet temp,
        # high-pressure (100-300 bar) gas-gas main chamber injection, highest T/W & Isp_system
        pc_eff = max(1.0e7, min(max(pc_req, 1.5e7), 3.0e7))
        dp_ox = 1.65 * pc_eff - 4.0e5
        dp_f = 1.72 * pc_eff - 4.0e5
        p_ox_out = 1.65 * pc_eff
        p_f_out = 1.72 * pc_eff
        t_inlet_k = 860.0  # Significantly cooler than single-preburner ORSC/FRSC!
        ox_pb_of = 55.0
        f_pb_of = 0.28
        bleed_frac_est = 0.0
        # High Pc yields smaller chamber/throat structural mass + higher thrust-to-weight
        tp_mass_factor = 0.36
        isp_boost_pc = 1.035

    w_ox = (mdot_ox * dp_ox) / max(100.0, rho_ox * pump_efficiency)
    w_f = (mdot_fuel_pumped * dp_f) / max(100.0, rho_f * pump_efficiency)
    w_total = w_ox + w_f
    # Balance turbine shaft power with required pump power
    w_turb = w_total / max(0.3, 0.98)

    if active_cycle is EngineCycle.OPEN_CYCLE_GG:
        pr_t = 12.0
        gamma_pb = 1.24
        dh_t = (
            turbine_efficiency
            * _CP_GAS_J_KGK
            * t_inlet_k
            * (1.0 - math.pow(pr_t, -(gamma_pb - 1.0) / gamma_pb))
        )
        bleed_mdot = max(w_turb / max(1.0e4, dh_t), bleed_frac_est * mdot_main)
        bleed_frac = bleed_mdot / (mdot_main + bleed_mdot)
        isp_gg_exhaust = 115.0
        isp_system = (mdot_main * isp_main * isp_boost_pc + bleed_mdot * isp_gg_exhaust) / (
            mdot_main + bleed_mdot
        )
    else:
        bleed_mdot = 0.0
        bleed_frac = 0.0
        isp_system = isp_main * isp_boost_pc

    # Turbopump dry mass scaling from shaft power [kW]
    tp_mass_kg = max(0.35, tp_mass_factor * (0.012 * w_total * 1e-3 + 0.35))
    # For high-Pc FFSC, compact nozzle/chamber offsets added turbopump mass
    structural_scale = 0.86 if active_cycle is EngineCycle.FULL_FLOW_STAGED_COMBUSTION else 1.0
    dry_mass = dry_no_tp * structural_scale + tp_mass_kg
    tw = f_avg / (dry_mass * _G0)

    if active_cycle is EngineCycle.FULL_FLOW_STAGED_COMBUSTION:
        nodes = (
            "LOX Pump",
            "Fuel Pump",
            "Ox-Rich Preburner",
            "Fuel-Rich Preburner",
            "Ox Turbine",
            "Fuel Turbine",
            "Main Chamber (Gas-Gas)",
        )
        edges = (
            CycleSchematicEdge(
                source="LOX Pump",
                target="Ox-Rich Preburner",
                stream_label="High-P LOX",
                mass_flow_kg_s=0.92 * mdot_ox,
                pressure_Pa=p_ox_out,
                temp_K=98.0,
            ),
            CycleSchematicEdge(
                source="Ox-Rich Preburner",
                target="Ox Turbine",
                stream_label="Ox-Rich Hot Gas",
                mass_flow_kg_s=0.92 * mdot_ox + (0.92 * mdot_ox / 55.0),
                pressure_Pa=1.42 * pc_eff,
                temp_K=t_inlet_k,
            ),
            CycleSchematicEdge(
                source="Fuel Pump",
                target="Fuel-Rich Preburner",
                stream_label="High-P Fuel (Post-Regen)",
                mass_flow_kg_s=0.95 * mdot_fuel,
                pressure_Pa=p_f_out,
                temp_K=380.0,
            ),
            CycleSchematicEdge(
                source="Fuel-Rich Preburner",
                target="Fuel Turbine",
                stream_label="Fuel-Rich Hot Gas",
                mass_flow_kg_s=0.95 * mdot_fuel * 1.28,
                pressure_Pa=1.42 * pc_eff,
                temp_K=t_inlet_k,
            ),
            CycleSchematicEdge(
                source="Ox Turbine",
                target="Main Chamber (Gas-Gas)",
                stream_label="Ox Vapor Exhaust",
                mass_flow_kg_s=mdot_ox,
                pressure_Pa=pc_eff,
                temp_K=720.0,
            ),
            CycleSchematicEdge(
                source="Fuel Turbine",
                target="Main Chamber (Gas-Gas)",
                stream_label="Fuel Vapor Exhaust",
                mass_flow_kg_s=mdot_fuel,
                pressure_Pa=pc_eff,
                temp_K=740.0,
            ),
        )
    elif active_cycle is EngineCycle.OPEN_CYCLE_GG:
        nodes = (
            "LOX Pump",
            "Fuel Pump",
            "Gas Generator (Fuel-Rich)",
            "GG Turbine",
            "Overboard Dump",
            "Main Chamber",
        )
        edges = (
            CycleSchematicEdge(
                source="LOX Pump",
                target="Main Chamber",
                stream_label="Main LOX",
                mass_flow_kg_s=mdot_ox - 0.25 * bleed_mdot,
                pressure_Pa=p_ox_out,
                temp_K=95.0,
            ),
            CycleSchematicEdge(
                source="Gas Generator (Fuel-Rich)",
                target="GG Turbine",
                stream_label="GG Drive Gas",
                mass_flow_kg_s=bleed_mdot,
                pressure_Pa=0.92 * pc_eff,
                temp_K=t_inlet_k,
            ),
            CycleSchematicEdge(
                source="GG Turbine",
                target="Overboard Dump",
                stream_label="Bleed Exhaust",
                mass_flow_kg_s=bleed_mdot,
                pressure_Pa=1.2e5,
                temp_K=710.0,
            ),
        )
    else:
        pb_name = (
            "Ox-Rich Preburner"
            if active_cycle is EngineCycle.CLOSED_CYCLE_ORSC
            else "Fuel-Rich Preburner"
        )
        nodes = ("LOX Pump", "Fuel Pump", pb_name, "Turbine", "Main Chamber")
        edges = (
            CycleSchematicEdge(
                source=pb_name,
                target="Turbine",
                stream_label="Closed Preburner Gas",
                mass_flow_kg_s=0.65 * mdot_main,
                pressure_Pa=1.36 * pc_eff,
                temp_K=t_inlet_k,
            ),
            CycleSchematicEdge(
                source="Turbine",
                target="Main Chamber",
                stream_label="100% Staged Injection",
                mass_flow_kg_s=mdot_main,
                pressure_Pa=pc_eff,
                temp_K=860.0,
            ),
        )

    return EngineCycleResult(
        cycle=active_cycle,
        propulsion_regime=req.propulsion_regime,
        chamber_pressure_Pa=pc_eff,
        main_mdot_kg_s=mdot_main,
        ox_mdot_kg_s=mdot_ox,
        fuel_mdot_kg_s=mdot_fuel,
        ox_pump_discharge_Pa=p_ox_out,
        fuel_pump_discharge_Pa=p_f_out,
        ox_pump_power_W=w_ox,
        fuel_pump_power_W=w_f,
        total_shaft_power_W=w_total,
        turbine_power_W=w_turb,
        turbine_inlet_temp_K=t_inlet_k,
        ox_preburner_of=ox_pb_of,
        fuel_preburner_of=f_pb_of,
        bleed_mdot_kg_s=bleed_mdot,
        bleed_mass_fraction=bleed_frac,
        isp_main_s=isp_main,
        isp_system_s=isp_system,
        engine_dry_mass_kg=dry_mass,
        engine_thrust_to_weight=tw,
        schematic_nodes=nodes,
        schematic_edges=edges,
        summary=(
            f"{active_cycle.value}: Pc={pc_eff * 1e-5:.1f} bar, shaft={w_total * 1e-3:.2f} kW, "
            f"Isp_sys={isp_system:.1f} s, T/W={tw:.1f}."
        ),
    )
