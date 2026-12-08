"""Pluggable multi-regime propulsion backend interface and solid motor adapter.

Unifies Solid, Liquid Bipropellant (regeneratively cooled), and Hybrid motor
solvers under :class:`PropulsionBackend`, returning a :class:`PropulsionSolution`
with a validated :class:`~polecat_rt.config.EngineState`, time-domain thrust/pressure/mass
flow curves, axial wall heat flux profile ``q_wall(x)``, and CAD geometry descriptors.
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from polecat_rt.config import (
    CADGeometryDescriptor,
    DesignRequirements,
    EngineState,
    PropulsionRegime,
)
from polecat_rt.external_solvers.thermal_coupling import compute_bartz_htc
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "PropulsionBackend",
    "PropulsionSolution",
    "SolidMotorBackend",
    "build_rao_contour_points",
    "get_propulsion_backend",
    "solve_propulsion",
]

FloatArray = npt.NDArray[np.float64]

_DEFAULT_CONVERGENT_HALF_ANGLE_RAD: Final[float] = math.radians(45.0)
_DEFAULT_DIVERGENT_HALF_ANGLE_RAD: Final[float] = math.radians(15.0)


@dataclass(frozen=True, slots=True)
class PropulsionSolution:
    """Unified multi-regime propulsion solver output (coherent SI units)."""

    regime: PropulsionRegime
    state: EngineState
    t_s: FloatArray
    P_c_Pa: FloatArray
    F_thrust_N: FloatArray
    mdot_kg_s: FloatArray
    x_axial_m: FloatArray
    r_contour_m: FloatArray
    q_wall_W_m2: FloatArray
    h_g_W_m2K: FloatArray
    cad_descriptor: CADGeometryDescriptor
    extra: Mapping[str, Any] = field(default_factory=dict)


class PropulsionBackend(ABC):
    """Abstract interface implemented by Solid, Liquid Regen, and Hybrid solvers."""

    @property
    @abstractmethod
    def regime(self) -> PropulsionRegime:
        """Propulsion regime handled by this backend."""

    @abstractmethod
    def solve(
        self,
        requirements: DesignRequirements,
        *,
        db_path: str | os.PathLike[str] | None = None,
    ) -> PropulsionSolution:
        """Size and simulate the engine from ``requirements``, returning unified state & curves."""


def build_rao_contour_points(
    *,
    r_chamber_m: float,
    l_chamber_m: float,
    r_throat_m: float,
    r_exit_m: float,
    theta_conv_rad: float = _DEFAULT_CONVERGENT_HALF_ANGLE_RAD,
    r_fillet_factor: float = 1.5,
    n_axial: int = 80,
) -> tuple[FloatArray, FloatArray, float]:
    """Generate smooth axial contour ``(x_m, r_m, z_throat_m)`` from injector face to exit.

    Uses a straight cylindrical combustion chamber followed by a conical
    convergent ramp at ``theta_conv_rad``, a smooth circular throat arc of
    radius ``r_fillet_factor * r_t``, and an 80% bell-length Rao quadratic
    parabola expanding to ``r_exit_m``.
    """
    r_t = float(r_throat_m)
    r_c = max(r_t * 1.15, float(r_chamber_m))
    r_e = max(r_t * 1.05, float(r_exit_m))
    r_fillet = max(0.35 * r_t, float(r_fillet_factor) * r_t)
    alpha = max(math.radians(10.0), min(math.radians(75.0), float(theta_conv_rad)))

    dr_arc = min(0.45 * (r_c - r_t), r_fillet * (1.0 - math.cos(alpha)))
    alpha_arc = math.acos(max(0.0, 1.0 - dr_arc / r_fillet))
    dz_conv_arc = r_fillet * math.sin(alpha_arc)
    r_join_conv = r_t + dr_arc
    dz_conv_cone = max(0.5e-3, (r_c - r_join_conv) / math.tan(alpha))

    z_conv_start = float(l_chamber_m)
    z_join_conv = z_conv_start + dz_conv_cone
    z_throat = z_join_conv + dz_conv_arc

    # 80% Rao bell nozzle length vs 15 deg reference cone
    eps = (r_e / r_t) ** 2
    l_cone_15 = (r_e - r_t) / math.tan(_DEFAULT_DIVERGENT_HALF_ANGLE_RAD)
    l_bell = max(1.2 * (r_e - r_t), 0.80 * l_cone_15)
    theta_n = math.radians(max(18.0, min(32.0, 20.0 + 2.5 * math.log10(max(1.5, eps)))))
    max_div_drop = min(0.45 * (r_e - r_t) / r_fillet, 1.0 - math.cos(theta_n))
    theta_arc_div = math.acos(max(0.1, 1.0 - max_div_drop))
    z_join_div = z_throat + r_fillet * math.sin(theta_arc_div)
    r_join_div = r_t + r_fillet * (1.0 - math.cos(theta_arc_div))
    z_exit = max(z_join_div + 1.0e-3, z_throat + l_bell)

    x_m = np.linspace(0.0, z_exit, int(n_axial), dtype=np.float64)
    r_m = np.empty_like(x_m)
    tan_half_e = math.tan(math.radians(9.5))
    dz_para = max(1.0e-6, z_exit - z_join_div)
    dr_para = max(1.0e-6, r_e - r_join_div)
    tan_theta_arc = math.tan(theta_arc_div)

    for i, z in enumerate(x_m):
        if z <= z_conv_start:
            r_m[i] = r_c
        elif z <= z_join_conv:
            frac = (z - z_conv_start) / max(1.0e-9, z_join_conv - z_conv_start)
            r_m[i] = r_c + frac * (r_join_conv - r_c)
        elif z <= z_throat:
            dz = z_throat - z
            inner = max(0.0, r_fillet * r_fillet - dz * dz)
            r_m[i] = r_t + (r_fillet - math.sqrt(inner))
        elif z <= z_join_div:
            dz = z - z_throat
            inner = max(0.0, r_fillet * r_fillet - dz * dz)
            r_m[i] = r_t + (r_fillet - math.sqrt(inner))
        else:
            s = (z - z_join_div) / dz_para
            # Smooth Hermite cubic matching inlet slope & modest exit divergence
            m0 = tan_theta_arc * dz_para / dr_para
            m1 = tan_half_e * dz_para / dr_para
            h10 = s**3 - 2.0 * s**2 + s
            h01 = -2.0 * s**3 + 3.0 * s**2
            h11 = s**3 - s**2
            y = min(1.0, max(0.0, h10 * m0 + h01 + h11 * m1))
            r_m[i] = r_join_div + dr_para * y

    return x_m, r_m, z_throat


class SolidMotorBackend(PropulsionBackend):
    """Adapter wrapping :func:`polecat_rt.solvers.ballistics_1d.solve_ballistics_1d`."""

    @property
    def regime(self) -> PropulsionRegime:
        return PropulsionRegime.SOLID

    def solve(
        self,
        requirements: DesignRequirements,
        *,
        db_path: str | os.PathLike[str] | None = None,
    ) -> PropulsionSolution:
        sol: Ballistics1DSolution = solve_ballistics_1d(requirements, db_path=db_path)
        state = sol.state
        assert state.grain is not None
        assert state.nozzle is not None
        assert state.casing is not None
        assert state.propellant is not None
        assert state.ballistics is not None

        r_c = 0.5 * state.casing.inner_diameter_m
        r_t = 0.5 * state.nozzle.throat_diameter_m
        r_e = 0.5 * state.nozzle.exit_diameter_m
        l_ch = max(0.02, state.grain.total_length_m)

        x_m, r_m, z_throat = build_rao_contour_points(
            r_chamber_m=r_c,
            l_chamber_m=l_ch,
            r_throat_m=r_t,
            r_exit_m=r_e,
            theta_conv_rad=state.theta_conv_rad,
            r_fillet_factor=state.r_fillet,
            n_axial=72,
        )

        area_t = math.pi * r_t * r_t
        h_g = np.empty_like(x_m)
        q_w = np.empty_like(x_m)
        pc_ref = float(state.ballistics.avg_chamber_pressure_Pa)
        tc_ref = float(state.propellant.flame_temp_K)
        cstar_ref = float(state.propellant.c_star_m_s)
        gamma_ref = float(state.propellant.gamma)
        molar_mass = float(state.propellant.molar_mass_kg_mol)
        r_curv = float(state.r_fillet * r_t)
        for i, (xi, ri) in enumerate(zip(x_m, r_m, strict=True)):
            area_ratio = max(1.0, (math.pi * ri * ri) / area_t)
            supersonic = bool(xi > z_throat)
            h_i, t_aw_i, _, _ = compute_bartz_htc(
                area_ratio_A_over_At=area_ratio,
                supersonic=supersonic,
                chamber_pressure_Pa=pc_ref,
                flame_temp_K=tc_ref,
                c_star_m_s=cstar_ref,
                gamma=gamma_ref,
                molar_mass_kg_mol=molar_mass,
                throat_diameter_m=2.0 * r_t,
                throat_curvature_radius_m=r_curv,
                wall_temp_K=DEFAULT_CASING_WALL_TEMP_K + 200.0,
            )
            h_g[i] = h_i
            q_w[i] = max(0.0, h_i * (t_aw_i - (DEFAULT_CASING_WALL_TEMP_K + 200.0)))

        mdot_arr = (sol.P_c * area_t) / max(1.0, cstar_ref)
        desc = CADGeometryDescriptor(
            regime=PropulsionRegime.SOLID,
            chamber_inner_radius_m=r_c,
            chamber_outer_radius_m=0.5 * state.casing.outer_diameter_m,
            chamber_length_m=state.casing.length_m,
            throat_radius_m=r_t,
            exit_radius_m=r_e,
            nozzle_length_m=float(x_m[-1] - l_ch),
        )
        updated_state = state.evolve(
            propulsion_regime=PropulsionRegime.SOLID,
            cad_descriptor=desc,
        )
        return PropulsionSolution(
            regime=PropulsionRegime.SOLID,
            state=updated_state,
            t_s=sol.t,
            P_c_Pa=sol.P_c,
            F_thrust_N=sol.F_thrust,
            mdot_kg_s=mdot_arr,
            x_axial_m=x_m,
            r_contour_m=r_m,
            q_wall_W_m2=q_w,
            h_g_W_m2K=h_g,
            cad_descriptor=desc,
            extra={
                "Kn": sol.K_n,
                "solid_solution": sol,
            },
        )


def get_propulsion_backend(regime: PropulsionRegime | str) -> PropulsionBackend:
    """Factory returning the concrete :class:`PropulsionBackend` for ``regime``."""
    reg = PropulsionRegime(regime)
    if reg is PropulsionRegime.SOLID:
        return SolidMotorBackend()
    if reg is PropulsionRegime.LIQUID_REGEN:
        from polecat_rt.solvers.liquid_bipropellant import LiquidBipropellantBackend

        return LiquidBipropellantBackend()
    if reg is PropulsionRegime.HYBRID:
        from polecat_rt.solvers.hybrid_motor import HybridMotorBackend

        return HybridMotorBackend()
    raise ValueError(f"Unsupported propulsion regime: {regime!r}")


def solve_propulsion(
    requirements: DesignRequirements,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> PropulsionSolution:
    """Dispatch ``requirements`` to its configured :class:`PropulsionBackend`."""
    backend = get_propulsion_backend(requirements.propulsion_regime)
    return backend.solve(requirements, db_path=db_path)
