"""Physics and geometry solvers for the CEM propulsion engine."""

from polecat.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    STANDARD_GRAVITY_M_S2,
    Ballistics1DSolution,
    BallisticsOdeResult,
    CasingSizingResult,
    NozzleSizingResult,
    plot_ballistics_preview,
    simulate_bates_ode,
    size_bates_grain,
    size_casing_wall,
    size_nozzle,
    solve_ballistics_1d,
    solve_expansion_ratio,
)

__all__ = [
    "AMBIENT_PRESSURE_PA",
    "STANDARD_GRAVITY_M_S2",
    "Ballistics1DSolution",
    "BallisticsOdeResult",
    "CasingSizingResult",
    "NozzleSizingResult",
    "plot_ballistics_preview",
    "simulate_bates_ode",
    "size_bates_grain",
    "size_casing_wall",
    "size_nozzle",
    "solve_ballistics_1d",
    "solve_expansion_ratio",
]
