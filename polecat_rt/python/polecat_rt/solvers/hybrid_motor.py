"""Hybrid rocket internal ballistics solver (N2O self-pressurizing blowdown + fuel regression).

Couples:
1. Self-pressurizing Nitrous Oxide (``N2O``) run-tank blowdown with evaporative
   ullage cooling and injector orifice flow ``mdot_ox = Cd * A_inj * sqrt(2 * rho_ox * dP)``.
2. Marxman solid-fuel regression ``dr/dt = a_ox * G_ox^n_ox`` for either a
   ``SINGLE_PORT`` circular grain or a multi-port ``WAGON_WHEEL`` fuel grain
   (HTPB or liquefying Paraffin).
3. Interpolated RocketCEA thermochemistry ``c*(O/F), gamma(O/F), Tc(O/F)`` and
   axial Bartz convective wall heat flux ``q_wall(x)``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp

from polecat_rt.config import (
    BallisticsResult,
    CADGeometryDescriptor,
    DesignRequirements,
    EngineState,
    GrainGeometry,
    HybridMotorConfig,
    HybridMotorResult,
    HybridPortGeometry,
    MassBudget,
    PropulsionRegime,
)
from polecat_rt.database import (
    BipropellantPairInfo,
    get_bipropellant_pair_info,
    get_bipropellant_thermochem,
    get_material_props,
)
from polecat_rt.external_solvers.thermal_coupling import compute_bartz_htc
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_ORING_GROOVE_ALLOWANCE_M,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    STANDARD_GRAVITY_M_S2,
    size_casing_wall,
    size_nozzle,
)
from polecat_rt.solvers.base_propulsion import (
    PropulsionBackend,
    PropulsionSolution,
    build_rao_contour_points,
)
from polecat_rt.solvers.engine_cycles import solve_engine_cycle
from polecat_rt.solvers.fasteners_threads import solve_closure_mechanics

__all__ = [
    "HybridMotorBackend",
    "HybridSimulationResult",
    "port_geometry_metrics",
    "solve_hybrid_motor",
]

FloatArray = npt.NDArray[np.float64]

_DEFAULT_INJECTOR_CD: Final[float] = 0.68
_G0: Final[float] = STANDARD_GRAVITY_M_S2


@dataclass(frozen=True, slots=True)
class HybridSimulationResult:
    """Time-domain ODE arrays from the coupled N2O blowdown + fuel regression solver."""

    t_s: FloatArray
    P_tank_Pa: FloatArray
    P_c_Pa: FloatArray
    F_thrust_N: FloatArray
    mdot_ox_kg_s: FloatArray
    mdot_fuel_kg_s: FloatArray
    mdot_total_kg_s: FloatArray
    port_radius_m: FloatArray
    of_ratio: FloatArray
    g_ox_kg_m2s: FloatArray


def port_geometry_metrics(
    *,
    port_geometry: HybridPortGeometry,
    r_port_m: float,
    grain_outer_radius_m: float,
    grain_length_m: float,
    spoke_count: int = 6,
) -> tuple[float, float]:
    """Return ``(flow_area_m2, burning_area_m2)`` for Single-Port or Wagon-Wheel fuel grains."""
    r_eff = min(max(1.0e-4, float(r_port_m)), 0.94 * float(grain_outer_radius_m))
    if port_geometry is HybridPortGeometry.SINGLE_PORT:
        a_flow = math.pi * r_eff * r_eff
        a_burn = 2.0 * math.pi * r_eff * float(grain_length_m)
        return a_flow, a_burn

    # Wagon-wheel: 1 central port + N perimeter circular spoke ports
    n_ports = 1 + max(4, int(spoke_count))
    r_spoke = 0.42 * r_eff
    a_flow = math.pi * (r_eff * r_eff + (n_ports - 1) * r_spoke * r_spoke)
    a_burn = 2.0 * math.pi * (r_eff + (n_ports - 1) * r_spoke) * float(grain_length_m)
    return a_flow, a_burn


def _tank_pressure_blowdown(
    p_tank_0_Pa: float,
    m_ox_remaining_kg: float,
    m_ox_initial_kg: float,
) -> float:
    """Self-pressurizing saturated N2O tank pressure curve vs remaining oxidizer fraction.

    Captures two regimes:
    - Liquid discharge phase (``frac >= 0.12``): gradual cooling-driven vapor pressure drop
      from ``P_tank_0`` down to ``~0.76 * P_tank_0``.
    - Vapor blowdown tail (``frac < 0.12``): faster isentropic gas expansion decay.
    """
    frac = max(0.0, min(1.0, m_ox_remaining_kg / max(1.0e-6, m_ox_initial_kg)))
    liquid_cutoff = 0.12
    p_transition = 0.76 * p_tank_0_Pa
    if frac >= liquid_cutoff:
        liq_progress = (1.0 - frac) / (1.0 - liquid_cutoff)
        return p_tank_0_Pa * (1.0 - 0.24 * math.pow(liq_progress, 1.15))
    vap_ratio = frac / liquid_cutoff
    return max(AMBIENT_PRESSURE_PA * 1.1, p_transition * math.pow(vap_ratio, 1.25))


def _integrate_hybrid_ode(
    *,
    pair_info: BipropellantPairInfo,
    port_geometry: HybridPortGeometry,
    spoke_count: int,
    burn_time_s: float,
    p_tank_0_Pa: float,
    m_ox_initial_kg: float,
    a_inj_m2: float,
    r_port_0_m: float,
    r_grain_outer_m: float,
    l_grain_m: float,
    a_throat_m2: float,
    cf_nom: float,
    db_path: str | os.PathLike[str] | None,
) -> HybridSimulationResult:
    """Integrate coupled ``(r_port, m_ox_remaining)`` ODE over ``[0, burn_time_s]``."""
    rho_ox = pair_info.oxidizer_density_kg_m3
    rho_fuel = pair_info.fuel_density_kg_m3
    a_ox = pair_info.hybrid_a_ox
    n_ox = pair_info.hybrid_n_ox
    eta_cstar = pair_info.eta_c_star

    def eval_instant(r_p: float, m_ox: float) -> tuple[float, float, float, float, float, float]:
        r_clamped = min(max(1.0e-4, float(r_p)), 0.94 * r_grain_outer_m)
        p_tank = _tank_pressure_blowdown(p_tank_0_Pa, m_ox, m_ox_initial_kg)
        a_port, a_burn = port_geometry_metrics(
            port_geometry=port_geometry,
            r_port_m=r_clamped,
            grain_outer_radius_m=r_grain_outer_m,
            grain_length_m=l_grain_m,
            spoke_count=spoke_count,
        )
        web_exhausted = r_clamped >= 0.93 * r_grain_outer_m

        # Fixed-point solve for quasi-steady Pc, mdot_ox, mdot_fuel
        pc = 0.65 * p_tank
        mdot_ox = 0.0
        mdot_fuel = 0.0
        dr_dt = 0.0
        of_val = pair_info.of_nominal
        g_ox = 0.0
        for _ in range(8):
            dp = max(0.0, p_tank - pc)
            mdot_ox = (
                _DEFAULT_INJECTOR_CD * a_inj_m2 * math.sqrt(2.0 * rho_ox * dp)
                if m_ox > 1.0e-5
                else 0.0
            )
            g_ox = mdot_ox / max(1.0e-7, a_port)
            dr_dt = 0.0 if web_exhausted else a_ox * math.pow(max(1.0e-6, g_ox), n_ox)
            mdot_fuel = rho_fuel * a_burn * dr_dt
            if mdot_ox > 1.0e-6 and mdot_fuel > 1.0e-6:
                of_val = mdot_ox / mdot_fuel
            of_clamped = max(pair_info.of_min, min(pair_info.of_max, of_val))
            tc_pts = get_bipropellant_thermochem(pair_info.pair_id, of_clamped, db_path=db_path)
            cstar_eff = eta_cstar * tc_pts.c_star_ideal_m_s
            pc_new = ((mdot_ox + mdot_fuel) * cstar_eff) / max(1.0e-9, a_throat_m2)
            pc = 0.55 * pc + 0.45 * max(AMBIENT_PRESSURE_PA, pc_new)
        return dr_dt, p_tank, pc, mdot_ox, mdot_fuel, g_ox

    def rhs(_t: float, y: FloatArray) -> list[float]:
        r_p, m_ox = float(y[0]), float(y[1])
        dr_dt, _p_tank, _pc, mdot_ox, _mdot_f, _g = eval_instant(r_p, m_ox)
        return [dr_dt, -mdot_ox]

    t_eval = np.linspace(0.0, float(burn_time_s), 160, dtype=np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, float(burn_time_s)),
        [r_port_0_m, m_ox_initial_kg],
        t_eval=t_eval,
        method="RK45",
        rtol=1.0e-5,
        atol=1.0e-7,
    )

    n_pts = len(sol.t)
    p_tank_arr = np.empty(n_pts, dtype=np.float64)
    pc_arr = np.empty(n_pts, dtype=np.float64)
    f_arr = np.empty(n_pts, dtype=np.float64)
    mdot_ox_arr = np.empty(n_pts, dtype=np.float64)
    mdot_f_arr = np.empty(n_pts, dtype=np.float64)
    of_arr = np.empty(n_pts, dtype=np.float64)
    g_ox_arr = np.empty(n_pts, dtype=np.float64)

    for i in range(n_pts):
        _dr, pt, pc_i, m_ox_i, m_f_i, g_i = eval_instant(float(sol.y[0, i]), float(sol.y[1, i]))
        p_tank_arr[i] = pt
        pc_arr[i] = pc_i
        f_arr[i] = max(0.0, cf_nom * pc_i * a_throat_m2)
        mdot_ox_arr[i] = m_ox_i
        mdot_f_arr[i] = m_f_i
        of_arr[i] = m_ox_i / max(1.0e-6, m_f_i) if m_f_i > 1.0e-6 else pair_info.of_nominal
        g_ox_arr[i] = g_i

    return HybridSimulationResult(
        t_s=np.asarray(sol.t, dtype=np.float64),
        P_tank_Pa=p_tank_arr,
        P_c_Pa=pc_arr,
        F_thrust_N=f_arr,
        mdot_ox_kg_s=mdot_ox_arr,
        mdot_fuel_kg_s=mdot_f_arr,
        mdot_total_kg_s=mdot_ox_arr + mdot_f_arr,
        port_radius_m=np.asarray(sol.y[0], dtype=np.float64),
        of_ratio=of_arr,
        g_ox_kg_m2s=g_ox_arr,
    )


def solve_hybrid_motor(
    requirements: DesignRequirements,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> PropulsionSolution:
    """Size and simulate a coupled N2O blowdown + fuel regression hybrid rocket motor."""
    hcfg = requirements.hybrid_config or HybridMotorConfig()
    pair_info = get_bipropellant_pair_info(hcfg.propellant_pair_id, db_path=db_path)
    of_target = max(pair_info.of_min, min(pair_info.of_max, float(hcfg.of_ratio_target)))
    tc_nom = get_bipropellant_thermochem(pair_info.pair_id, of_target, db_path=db_path)

    # Ensure initial tank pressure stays well above target chamber pressure
    p_tank_0 = max(
        float(hcfg.oxidizer_tank_pressure_Pa),
        1.22 * float(requirements.design_chamber_pressure_Pa),
    )
    pc_nom = min(float(requirements.design_chamber_pressure_Pa), 0.80 * p_tank_0)
    cstar_nom = pair_info.eta_c_star * tc_nom.c_star_ideal_m_s

    noz = size_nozzle(
        design_chamber_pressure_Pa=pc_nom,
        target_avg_thrust_N=requirements.target_avg_thrust_N,
        gamma=tc_nom.gamma,
        c_star_ideal_m_s=tc_nom.c_star_ideal_m_s,
        eta_c_star=pair_info.eta_c_star,
        eta_nozzle=pair_info.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )

    mdot_total_nom = noz.mdot
    mdot_fuel_nom = mdot_total_nom / (1.0 + of_target)
    mdot_ox_nom = mdot_total_nom - mdot_fuel_nom

    # Constrain fuel grain OD inside max_outer_diameter_m after casing wall + thermal liner
    r_outer_max = 0.5 * float(requirements.max_outer_diameter_m)
    cas_mat = get_material_props(
        requirements.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=db_path
    )
    est_wall = max(
        2.5e-3,
        (pc_nom * r_outer_max * requirements.safety_factor) / cas_mat.yield_strength_Pa
        + DEFAULT_ORING_GROOVE_ALLOWANCE_M,
    )
    r_grain_outer = max(noz.r_t * 1.4, r_outer_max - est_wall - DEFAULT_THERMAL_LINER_THICKNESS_M)

    # Pick initial port radius so oxidizer mass flux starts in ~140-260 kg/(m^2*s)
    g_ox_target = 180.0
    a_port_target = mdot_ox_nom / g_ox_target
    if hcfg.port_geometry is HybridPortGeometry.SINGLE_PORT:
        r_port_0 = min(
            0.55 * r_grain_outer, max(0.35 * r_grain_outer, math.sqrt(a_port_target / math.pi))
        )
    else:
        n_spokes = int(hcfg.wagon_wheel_spokes)
        geom_fac = 1.0 + n_spokes * (0.42**2)
        r_port_0 = min(
            0.38 * r_grain_outer,
            max(0.20 * r_grain_outer, math.sqrt(a_port_target / (math.pi * geom_fac))),
        )

    _, a_burn_per_m = port_geometry_metrics(
        port_geometry=hcfg.port_geometry,
        r_port_m=r_port_0,
        grain_outer_radius_m=r_grain_outer,
        grain_length_m=1.0,
        spoke_count=hcfg.wagon_wheel_spokes,
    )
    dr_dt_0 = pair_info.hybrid_a_ox * math.pow(g_ox_target, pair_info.hybrid_n_ox)
    l_grain = max(
        0.08,
        mdot_fuel_nom / max(1.0e-7, pair_info.fuel_density_kg_m3 * a_burn_per_m * dr_dt_0),
    )

    # Size N2O injector orifice area from nominal dP = p_tank_0 - pc_nom
    dp_0 = max(3.5e5, 0.90 * p_tank_0 - pc_nom)
    a_inj = mdot_ox_nom / (
        _DEFAULT_INJECTOR_CD * math.sqrt(2.0 * pair_info.oxidizer_density_kg_m3 * dp_0)
    )
    m_ox_initial = 1.15 * mdot_ox_nom * float(requirements.burn_time_s)

    # 2-pass throat & injector trim so mean thrust converges close to target_avg_thrust_N
    a_throat = noz.A_t
    sim = _integrate_hybrid_ode(
        pair_info=pair_info,
        port_geometry=hcfg.port_geometry,
        spoke_count=hcfg.wagon_wheel_spokes,
        burn_time_s=requirements.burn_time_s,
        p_tank_0_Pa=p_tank_0,
        m_ox_initial_kg=m_ox_initial,
        a_inj_m2=a_inj,
        r_port_0_m=r_port_0,
        r_grain_outer_m=r_grain_outer,
        l_grain_m=l_grain,
        a_throat_m2=a_throat,
        cf_nom=noz.C_f,
        db_path=db_path,
    )
    f_mean = float(np.mean(sim.F_thrust_N))
    if f_mean > 1.0e-3:
        scale = float(requirements.target_avg_thrust_N) / f_mean
        a_inj *= scale
        m_ox_initial *= scale
        a_throat *= scale
        sim = _integrate_hybrid_ode(
            pair_info=pair_info,
            port_geometry=hcfg.port_geometry,
            spoke_count=hcfg.wagon_wheel_spokes,
            burn_time_s=requirements.burn_time_s,
            p_tank_0_Pa=p_tank_0,
            m_ox_initial_kg=m_ox_initial,
            a_inj_m2=a_inj,
            r_port_0_m=r_port_0,
            r_grain_outer_m=r_grain_outer,
            l_grain_m=l_grain,
            a_throat_m2=a_throat,
            cf_nom=noz.C_f,
            db_path=db_path,
        )

    r_t_final = math.sqrt(a_throat / math.pi)
    r_e_final = r_t_final * math.sqrt(noz.expansion_ratio)
    noz_scaled = size_nozzle(
        design_chamber_pressure_Pa=float(np.mean(sim.P_c_Pa)),
        target_avg_thrust_N=float(np.mean(sim.F_thrust_N)),
        gamma=tc_nom.gamma,
        c_star_ideal_m_s=tc_nom.c_star_ideal_m_s,
        eta_c_star=pair_info.eta_c_star,
        eta_nozzle=pair_info.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )
    casing_len = l_grain + 0.08
    casing_res = size_casing_wall(
        max_Pc_Pa=float(np.max(sim.P_c_Pa)),
        r_inner_m=r_grain_outer + DEFAULT_THERMAL_LINER_THICKNESS_M,
        safety_factor=requirements.safety_factor,
        casing_material_id=requirements.casing_material_id,
        wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
        length_m=casing_len,
        db_path=db_path,
    )

    x_m, r_m, z_throat = build_rao_contour_points(
        r_chamber_m=casing_res.r_inner_m,
        l_chamber_m=l_grain,
        r_throat_m=r_t_final,
        r_exit_m=r_e_final,
        theta_conv_rad=requirements.theta_conv_rad,
        r_fillet_factor=requirements.r_fillet,
        n_axial=72,
    )

    h_g = np.empty_like(x_m)
    q_wall = np.empty_like(x_m)
    pc_mean = float(np.mean(sim.P_c_Pa))
    for i, (xi, ri) in enumerate(zip(x_m, r_m, strict=True)):
        area_ratio = max(1.0, (math.pi * ri * ri) / a_throat)
        supersonic = bool(xi > z_throat)
        h_i, t_aw_i, _, _ = compute_bartz_htc(
            area_ratio_A_over_At=area_ratio,
            supersonic=supersonic,
            chamber_pressure_Pa=pc_mean,
            flame_temp_K=tc_nom.flame_temp_K,
            c_star_m_s=cstar_nom,
            gamma=tc_nom.gamma,
            molar_mass_kg_mol=tc_nom.molar_mass_kg_mol,
            throat_diameter_m=2.0 * r_t_final,
            throat_curvature_radius_m=requirements.r_fillet * r_t_final,
            wall_temp_K=DEFAULT_CASING_WALL_TEMP_K + 220.0,
        )
        h_g[i] = h_i
        q_wall[i] = max(0.0, h_i * (t_aw_i - (DEFAULT_CASING_WALL_TEMP_K + 220.0)))

    total_impulse = float(np.trapezoid(sim.F_thrust_N, sim.t_s))
    ox_used = float(np.trapezoid(sim.mdot_ox_kg_s, sim.t_s))
    fuel_used = float(np.trapezoid(sim.mdot_fuel_kg_s, sim.t_s))
    total_prop_used = max(1.0e-6, ox_used + fuel_used)
    isp = total_impulse / (total_prop_used * _G0)

    r_in = casing_res.r_inner_m
    r_out = casing_res.r_outer_m
    casing_vol = math.pi * (r_out**2 - r_in**2) * casing_len
    casing_mass = casing_vol * cas_mat.density_kg_m3
    noz_mass = 0.055 * (1.0 + casing_len)
    closures_mass = 0.14 * casing_mass + 0.12

    hybrid_summary = HybridMotorResult(
        propellant_pair_id=pair_info.pair_id,
        port_geometry=hcfg.port_geometry,
        initial_port_radius_m=float(sim.port_radius_m[0]),
        final_port_radius_m=float(sim.port_radius_m[-1]),
        grain_length_m=float(l_grain),
        initial_tank_pressure_Pa=float(sim.P_tank_Pa[0]),
        final_tank_pressure_Pa=float(sim.P_tank_Pa[-1]),
        avg_of_ratio=float(np.mean(sim.of_ratio)),
        peak_g_ox_kg_m2s=float(np.max(sim.g_ox_kg_m2s)),
        oxidizer_mass_kg=ox_used,
        fuel_mass_burned_kg=fuel_used,
        injector_orifice_area_m2=a_inj,
    )

    desc = CADGeometryDescriptor(
        regime=PropulsionRegime.HYBRID,
        chamber_inner_radius_m=r_in,
        chamber_outer_radius_m=r_out,
        chamber_length_m=casing_len,
        throat_radius_m=r_t_final,
        exit_radius_m=r_e_final,
        nozzle_length_m=float(x_m[-1] - l_grain),
        injector_element_count=1 if hcfg.port_geometry is HybridPortGeometry.SINGLE_PORT else 7,
    )

    state = EngineState(
        requirements=requirements,
        propulsion_regime=PropulsionRegime.HYBRID,
        grain=GrainGeometry(
            outer_diameter_m=2.0 * r_grain_outer,
            core_diameter_m=2.0 * r_port_0,
            segment_length_m=l_grain,
            segment_count=1,
            outer_surface_inhibited=True,
        ),
        nozzle=noz_scaled.to_nozzle_geometry(
            convergence_half_angle_rad=requirements.theta_conv_rad,
            throat_fillet_factor=requirements.r_fillet,
        ),
        casing=casing_res.to_casing_geometry(),
        ballistics=BallisticsResult(
            max_chamber_pressure_Pa=float(np.max(sim.P_c_Pa)),
            avg_chamber_pressure_Pa=float(np.mean(sim.P_c_Pa)),
            avg_thrust_N=float(np.mean(sim.F_thrust_N)),
            total_impulse_Ns=total_impulse,
            burn_time_s=float(requirements.burn_time_s),
            specific_impulse_s=isp,
            peak_mass_flow_kg_s=float(np.max(sim.mdot_total_kg_s)),
            initial_kn=max(1.0, (2.0 * math.pi * r_port_0 * l_grain) / a_throat),
        ),
        structural=casing_res.to_structural_result(),
        mass=MassBudget(
            propellant_mass_kg=total_prop_used,
            casing_mass_kg=casing_mass,
            nozzle_mass_kg=noz_mass,
            closures_mass_kg=closures_mass,
        ),
        hybrid_result=hybrid_summary,
        cad_descriptor=desc,
    )
    closure_res = solve_closure_mechanics(state, db_path=db_path)
    cycle_res = solve_engine_cycle(state, db_path=db_path)
    state = state.evolve(closure=closure_res, engine_cycle=cycle_res)

    return PropulsionSolution(
        regime=PropulsionRegime.HYBRID,
        state=state,
        t_s=sim.t_s,
        P_c_Pa=sim.P_c_Pa,
        F_thrust_N=sim.F_thrust_N,
        mdot_kg_s=sim.mdot_total_kg_s,
        x_axial_m=x_m,
        r_contour_m=r_m,
        q_wall_W_m2=q_wall,
        h_g_W_m2K=h_g,
        cad_descriptor=desc,
        extra={
            "pair_id": pair_info.pair_id.value,
            "P_tank_Pa": sim.P_tank_Pa,
            "of_ratio_t": sim.of_ratio,
            "g_ox_kg_m2s": sim.g_ox_kg_m2s,
            "mdot_ox_kg_s": sim.mdot_ox_kg_s,
            "mdot_fuel_kg_s": sim.mdot_fuel_kg_s,
            "port_radius_m": sim.port_radius_m,
            "port_geometry": hcfg.port_geometry.value,
            "z_throat_m": z_throat,
        },
    )


class HybridMotorBackend(PropulsionBackend):
    """Concrete :class:`PropulsionBackend` for hybrid N2O + solid-fuel motors."""

    @property
    def regime(self) -> PropulsionRegime:
        return PropulsionRegime.HYBRID

    def solve(
        self,
        requirements: DesignRequirements,
        *,
        db_path: str | os.PathLike[str] | None = None,
    ) -> PropulsionSolution:
        return solve_hybrid_motor(requirements, db_path=db_path)
