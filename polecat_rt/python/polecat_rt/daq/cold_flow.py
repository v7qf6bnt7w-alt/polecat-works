"""Cold-flow water/GN2 qualification module closing the loop into Stages 16B and 17.

Qualifies liquid injectors and regenerative cooling jackets prior to hot-fire:
1. Ingests test-stand logs (``timestamp_s``, ``inlet_pressure_bar``,
   ``outlet_pressure_bar``, ``mass_flow_kg_s``, ``fluid_temp_K``) for
   ``WATER_293K`` (incompressible) or ``GN2_293K`` (compressible gas).
2. Extracts experimental orifice discharge coefficients (``Cd_ox``, ``Cd_fuel``)
   and regenerative jacket Darcy friction factors (``f_darcy_exp``), then scales
   to hot-fire fluid conditions via Reynolds & density similarity.
3. Flags manifold quadrant flow imbalances exceeding ``3.0%`` variance across
   injector quadrants before propellant is loaded.
4. Automatically updates :func:`~polecat_rt.solvers.liquid_bipropellant.solve_liquid_bipropellant`
   (Stage 16B) and :func:`~polecat_rt.fluids.feed_network.analyze_feed_network` (Stage 17)
   with measured hydraulic resistances and logs qualification runs to SQLite.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd

from polecat_rt.config import LiquidEngineConfig, PropulsionRegime
from polecat_rt.database import get_bipropellant_pair_info
from polecat_rt.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "COLD_FLOW_SCHEMA_SQL",
    "INJECTOR_IMBALANCE_LIMIT_PCT",
    "SIMULANT_PROPERTIES",
    "ColdFlowCalibrationRecord",
    "ColdFlowCurveData",
    "ColdFlowHydraulicCalibration",
    "ColdFlowQualificationResult",
    "ColdFlowSample",
    "ColdFlowSimulant",
    "SimulantProperties",
    "evaluate_quadrant_imbalance",
    "extract_jacket_darcy_friction",
    "extract_orifice_cd_cold",
    "generate_synthetic_cold_flow_log",
    "init_cold_flow_tables",
    "list_cold_flow_qualifications",
    "parse_cold_flow_log",
    "qualify_cold_flow_and_update_models",
    "record_cold_flow_qualification",
    "reynolds_cd_scaling_factor",
]

_BAR_TO_PA: Final[float] = 1.0e5
_PA_TO_BAR: Final[float] = 1.0e-5
INJECTOR_IMBALANCE_LIMIT_PCT: Final[float] = 3.0

COLD_FLOW_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS cold_flow_qualifications (
    id                           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                       TEXT NOT NULL,
    timestamp_utc                TEXT NOT NULL,
    simulant                     TEXT NOT NULL,
    cd_ox_cold                   REAL NOT NULL,
    cd_ox_hot                    REAL NOT NULL,
    cd_fuel_cold                 REAL NOT NULL,
    cd_fuel_hot                  REAL NOT NULL,
    f_darcy_exp                  REAL NOT NULL,
    f_darcy_predicted            REAL NOT NULL,
    jacket_friction_multiplier   REAL NOT NULL,
    ox_injector_dp_scale         REAL NOT NULL,
    fuel_injector_dp_scale       REAL NOT NULL,
    max_quadrant_imbalance_pct   REAL NOT NULL,
    quadrant_imbalance_flagged   INTEGER NOT NULL,
    qualified_for_hot_fire       INTEGER NOT NULL,
    imbalance_message            TEXT NOT NULL,
    quadrant_flows_json          TEXT NOT NULL
) STRICT;
"""


class ColdFlowSimulant(StrEnum):
    """Inert fluids used for pre-hot-fire cold-flow qualification."""

    WATER_293K = "WATER_293K"
    GN2_293K = "GN2_293K"


@dataclass(frozen=True, slots=True)
class SimulantProperties:
    """Thermophysical transport properties for cold-flow test simulants (SI)."""

    simulant: ColdFlowSimulant
    density_kg_m3: float
    viscosity_Pa_s: float
    compressible: bool
    gamma: float
    r_gas_J_kgK: float

    def effective_density(self, pressure_Pa: float, temp_K: float) -> float:
        if not self.compressible:
            return self.density_kg_m3
        return max(0.05, float(pressure_Pa) / (self.r_gas_J_kgK * max(150.0, float(temp_K))))


SIMULANT_PROPERTIES: Final[dict[ColdFlowSimulant, SimulantProperties]] = {
    ColdFlowSimulant.WATER_293K: SimulantProperties(
        simulant=ColdFlowSimulant.WATER_293K,
        density_kg_m3=998.2,
        viscosity_Pa_s=1.002e-3,
        compressible=False,
        gamma=1.0,
        r_gas_J_kgK=0.0,
    ),
    ColdFlowSimulant.GN2_293K: SimulantProperties(
        simulant=ColdFlowSimulant.GN2_293K,
        density_kg_m3=1.165,
        viscosity_Pa_s=1.76e-5,
        compressible=True,
        gamma=1.40,
        r_gas_J_kgK=296.8,
    ),
}


@dataclass(frozen=True, slots=True)
class ColdFlowSample:
    """Single cold-flow pressure/flow measurement sample."""

    timestamp_s: float
    inlet_pressure_bar: float
    outlet_pressure_bar: float
    mass_flow_kg_s: float
    fluid_temp_K: float
    circuit: Literal["ox_injector", "fuel_injector", "cooling_jacket"] = "ox_injector"
    quadrant: int = 0


@dataclass(frozen=True, slots=True)
class ColdFlowHydraulicCalibration:
    """Extracted experimental hydraulic coefficients scaled to hot-fire conditions."""

    cd_ox_cold: float
    cd_ox_hot: float
    cd_fuel_cold: float
    cd_fuel_hot: float
    f_darcy_exp: float
    f_darcy_predicted: float
    jacket_friction_multiplier: float
    ox_injector_dp_scale: float
    fuel_injector_dp_scale: float
    max_quadrant_imbalance_pct: float
    quadrant_imbalance_flagged: bool
    qualified_for_hot_fire: bool
    simulant: ColdFlowSimulant
    calibration_tag: str


@dataclass(frozen=True, slots=True)
class ColdFlowCurveData:
    """Predicted vs. measured ``Delta_P [bar]`` over ``mdot [kg/s]`` sweep."""

    mdot_kg_s: tuple[float, ...]
    predicted_dp_bar: tuple[float, ...]
    measured_dp_bar: tuple[float, ...]
    hot_scaled_dp_bar: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ColdFlowQualificationResult:
    """Complete qualification report & auto-updated Stage 16B/17 hydraulic models."""

    run_id: str
    simulant: ColdFlowSimulant
    calibration: ColdFlowHydraulicCalibration
    quadrant_flows_kg_s: dict[int, float]
    imbalance_message: str
    ox_curve: ColdFlowCurveData
    fuel_curve: ColdFlowCurveData
    jacket_curve: ColdFlowCurveData
    updated_liquid_solution: PropulsionSolution
    updated_feed_analysis: object | None = None


@dataclass(frozen=True, slots=True)
class ColdFlowCalibrationRecord:
    """Row read back from ``cold_flow_qualifications`` in ``polecat_memory.db``."""

    id: int
    run_id: str
    timestamp_utc: str
    simulant: str
    cd_ox_cold: float
    cd_ox_hot: float
    cd_fuel_cold: float
    cd_fuel_hot: float
    f_darcy_exp: float
    max_quadrant_imbalance_pct: float
    qualified_for_hot_fire: bool
    imbalance_message: str


def _open_wal(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_cold_flow_tables(db_path: str | os.PathLike[str]) -> Path:
    """Create ``cold_flow_qualifications`` table cleanly on ``polecat_memory.db``."""
    with _open_wal(db_path) as conn:
        conn.executescript(COLD_FLOW_SCHEMA_SQL)
        conn.commit()
    return Path(db_path)


def parse_cold_flow_log(
    source: str | os.PathLike[str] | pd.DataFrame | Sequence[ColdFlowSample],
) -> tuple[ColdFlowSample, ...]:
    """Parse and validate a cold-flow CSV, DataFrame, or sample sequence."""
    if not isinstance(source, (str, os.PathLike, pd.DataFrame)):
        out = tuple(source)
        if not out:
            raise ValueError("Cold-flow log contains zero samples")
        for s in out:
            if s.inlet_pressure_bar <= s.outlet_pressure_bar:
                raise ValueError(
                    f"Cold-flow sample has non-positive dP: P_in={s.inlet_pressure_bar}, "
                    f"P_out={s.outlet_pressure_bar}"
                )
            if s.mass_flow_kg_s <= 0.0:
                raise ValueError(f"mass_flow_kg_s must be positive, got {s.mass_flow_kg_s}")
        return out

    df = pd.read_csv(source) if isinstance(source, (str, os.PathLike)) else source.copy()
    required = {
        "timestamp_s",
        "inlet_pressure_bar",
        "outlet_pressure_bar",
        "mass_flow_kg_s",
        "fluid_temp_K",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cold-flow log missing required columns: {missing}")

    n_rows = len(df)
    t_arr = df["timestamp_s"].to_numpy(dtype=np.float64)
    p_in_arr = df["inlet_pressure_bar"].to_numpy(dtype=np.float64)
    p_out_arr = df["outlet_pressure_bar"].to_numpy(dtype=np.float64)
    mdot_arr = df["mass_flow_kg_s"].to_numpy(dtype=np.float64)
    temp_arr = df["fluid_temp_K"].to_numpy(dtype=np.float64)
    circuits_col = (
        [str(v) for v in df["circuit"].tolist()]
        if "circuit" in df.columns
        else ["ox_injector"] * n_rows
    )
    quad_arr = (
        df["quadrant"].to_numpy(dtype=np.int64)
        if "quadrant" in df.columns
        else np.zeros(n_rows, dtype=np.int64)
    )

    samples: list[ColdFlowSample] = []
    for idx in range(n_rows):
        t_s = float(t_arr[idx])
        p_in = float(p_in_arr[idx])
        p_out = float(p_out_arr[idx])
        mdot = float(mdot_arr[idx])
        temp_k = float(temp_arr[idx])
        if p_in <= p_out:
            raise ValueError(f"Row at t={t_s}: inlet_pressure_bar <= outlet_pressure_bar")
        if mdot <= 0.0:
            raise ValueError(f"Row at t={t_s}: mass_flow_kg_s must be positive")
        if not (150.0 <= temp_k <= 600.0):
            raise ValueError(f"Row at t={t_s}: implausible cold-flow temp {temp_k} K")
        raw_circuit = circuits_col[idx]
        if raw_circuit not in ("ox_injector", "fuel_injector", "cooling_jacket"):
            raise ValueError(f"Unsupported circuit {raw_circuit!r}")
        circuit: Literal["ox_injector", "fuel_injector", "cooling_jacket"] = raw_circuit  # type: ignore[assignment]
        quadrant = int(quad_arr[idx])
        samples.append(
            ColdFlowSample(
                timestamp_s=t_s,
                inlet_pressure_bar=p_in,
                outlet_pressure_bar=p_out,
                mass_flow_kg_s=mdot,
                fluid_temp_K=temp_k,
                circuit=circuit,
                quadrant=quadrant,
            )
        )
    if not samples:
        raise ValueError("Cold-flow log contains zero samples")
    return tuple(samples)


def reynolds_cd_scaling_factor(re_hot: float, re_cold: float) -> float:
    """Monotonic Reynolds-number orifice discharge similarity ratio ``f(Re_hot / Re_cold)``."""
    rh = max(500.0, float(re_hot))
    rc = max(500.0, float(re_cold))
    num = 1.0 - 0.19 * math.pow(rh, -0.20)
    den = 1.0 - 0.19 * math.pow(rc, -0.20)
    ratio = num / max(1.0e-4, den)
    return float(max(0.85, min(1.15, ratio)))


def _compressible_gas_flow_factor(p_out_Pa: float, p_in_Pa: float, gamma: float) -> float:
    """Saint-Venant / isentropic compressible orifice flow parameter including choking."""
    pr_crit = math.pow(2.0 / (gamma + 1.0), gamma / (gamma - 1.0))
    pr = max(0.05, min(0.9999, p_out_Pa / max(1.0, p_in_Pa)))
    if pr <= pr_crit:
        return math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0)))
    term = (2.0 / (gamma - 1.0)) * (math.pow(pr, 2.0 / gamma) - math.pow(pr, (gamma + 1.0) / gamma))
    return math.sqrt(max(1.0e-6, term))


def extract_orifice_cd_cold(
    samples: Sequence[ColdFlowSample],
    *,
    total_orifice_area_m2: float,
    single_orifice_d_m: float,
    simulant: ColdFlowSimulant,
) -> tuple[float, float]:
    """Extract experimental orifice ``Cd`` and mean cold ``Re`` from water or GN2 samples."""
    if not samples:
        raise ValueError("No orifice samples provided")
    props = SIMULANT_PROPERTIES[simulant]
    area = max(1.0e-10, float(total_orifice_area_m2))
    d_orf = max(1.0e-4, float(single_orifice_d_m))

    cds: list[float] = []
    res: list[float] = []
    for s in samples:
        p_in = s.inlet_pressure_bar * _BAR_TO_PA
        p_out = s.outlet_pressure_bar * _BAR_TO_PA
        dp = max(1.0, p_in - p_out)
        if props.compressible:
            phi = _compressible_gas_flow_factor(p_out, p_in, props.gamma)
            ideal_flux = p_in * math.sqrt(props.gamma / (props.r_gas_J_kgK * s.fluid_temp_K)) * phi
            cd_i = s.mass_flow_kg_s / max(1.0e-9, area * ideal_flux)
        else:
            cd_i = s.mass_flow_kg_s / max(1.0e-9, area * math.sqrt(2.0 * props.density_kg_m3 * dp))
        cds.append(float(max(0.25, min(0.99, cd_i))))
        vel = (s.mass_flow_kg_s / props.effective_density(p_in, s.fluid_temp_K)) / area
        re_i = (props.effective_density(p_in, s.fluid_temp_K) * vel * d_orf) / props.viscosity_Pa_s
        res.append(float(max(500.0, re_i)))

    return float(np.mean(cds)), float(np.mean(res))


def extract_jacket_darcy_friction(
    samples: Sequence[ColdFlowSample],
    *,
    hydraulic_diameter_m: float,
    channel_area_total_m2: float,
    effective_length_m: float,
    simulant: ColdFlowSimulant,
) -> tuple[float, float]:
    """Extract experimental Darcy friction factor ``f_darcy_exp`` & cold ``Re``."""
    if not samples:
        raise ValueError("No cooling-jacket samples provided")
    props = SIMULANT_PROPERTIES[simulant]
    dh = max(1.0e-4, float(hydraulic_diameter_m))
    area = max(1.0e-9, float(channel_area_total_m2))
    length = max(1.0e-3, float(effective_length_m))

    f_vals: list[float] = []
    re_vals: list[float] = []
    for s in samples:
        p_in = s.inlet_pressure_bar * _BAR_TO_PA
        p_out = s.outlet_pressure_bar * _BAR_TO_PA
        dp = max(1.0, p_in - p_out)
        rho = props.effective_density(0.5 * (p_in + p_out), s.fluid_temp_K)
        vel = (s.mass_flow_kg_s / rho) / area
        f_i = (2.0 * dp * dh) / max(1.0e-9, length * rho * vel * vel)
        re_i = (rho * vel * dh) / props.viscosity_Pa_s
        f_vals.append(float(max(0.005, min(0.25, f_i))))
        re_vals.append(float(max(500.0, re_i)))

    return float(np.mean(f_vals)), float(np.mean(re_vals))


def evaluate_quadrant_imbalance(
    samples: Sequence[ColdFlowSample],
    quadrant_flows_kg_s: Mapping[int, float] | None = None,
) -> tuple[dict[int, float], float, bool, str]:
    """Check quadrant flow variance against ``INJECTOR_IMBALANCE_LIMIT_PCT``."""
    flows_by_q: dict[int, float] = {}
    if quadrant_flows_kg_s:
        for q_id, mdot in quadrant_flows_kg_s.items():
            if int(q_id) > 0:
                flows_by_q[int(q_id)] = float(mdot)
        metric_by_q = flows_by_q
    else:
        # Normalize each sample by sqrt(dP) (hydraulic conductance) so ramped cold-flow
        # runs isolate true geometric quadrant orifice variance without ramp bias.
        grouped_cond: dict[int, list[float]] = {}
        grouped_flow: dict[int, list[float]] = {}
        for s in samples:
            if s.quadrant > 0:
                dp_bar = max(1.0e-5, float(s.inlet_pressure_bar - s.outlet_pressure_bar))
                grouped_cond.setdefault(int(s.quadrant), []).append(
                    float(s.mass_flow_kg_s) / math.sqrt(dp_bar)
                )
                grouped_flow.setdefault(int(s.quadrant), []).append(float(s.mass_flow_kg_s))
        metric_by_q = {}
        for q_id, vals in sorted(grouped_cond.items()):
            metric_by_q[q_id] = float(np.mean(vals))
            flows_by_q[q_id] = float(np.mean(grouped_flow[q_id]))

    if len(metric_by_q) < 2:
        return (
            flows_by_q,
            0.0,
            False,
            "Uniform manifold flow assumed (single/unpartitioned sensor)",
        )

    vals_arr = np.array(list(metric_by_q.values()), dtype=np.float64)
    mean_q = float(np.mean(vals_arr))
    max_dev_pct = (float(np.max(np.abs(vals_arr - mean_q))) / max(1.0e-9, mean_q)) * 100.0
    flagged = bool(max_dev_pct > INJECTOR_IMBALANCE_LIMIT_PCT)
    if flagged:
        msg = (
            f"HOLD HOT-FIRE: Injector quadrant flow variance {max_dev_pct:.2f}% "
            f"exceeds {INJECTOR_IMBALANCE_LIMIT_PCT:.1f}% limit across {len(flows_by_q)} quadrants."
        )
    else:
        msg = (
            f"PASS: Injector quadrant variance {max_dev_pct:.2f}% "
            f"<= {INJECTOR_IMBALANCE_LIMIT_PCT:.1f}% limit."
        )
    return flows_by_q, float(max_dev_pct), flagged, msg


def _jacket_geometry_from_solution(solution: PropulsionSolution) -> tuple[float, float, float]:
    """Return ``(hydraulic_diameter_m, total_flow_area_m2, effective_helix_length_m)``."""
    rc = solution.state.regen_cooling
    if rc is None:
        return 1.8e-3, 6.0e-5, 0.25
    w_ch = rc.channel_width_throat_m
    h_ch = rc.channel_height_m
    dh = (2.0 * w_ch * h_ch) / max(1.0e-6, w_ch + h_ch)
    area = rc.channel_count * w_ch * h_ch
    cos_h = max(0.35, math.cos(math.radians(rc.helical_twist_deg)))
    axial_len = (
        float(solution.x_axial_m[-1] - solution.x_axial_m[0]) if len(solution.x_axial_m) else 0.25
    )
    return dh, area, max(0.05, axial_len / cos_h)


def generate_synthetic_cold_flow_log(
    solution: PropulsionSolution,
    *,
    simulant: ColdFlowSimulant = ColdFlowSimulant.WATER_293K,
    cd_ox_factor: float = 0.96,
    cd_fuel_factor: float = 0.98,
    jacket_friction_factor: float = 1.18,
    quadrant_bias_pct: tuple[float, float, float, float] = (0.0, 0.6, -0.4, -0.2),
    n_points: int = 8,
) -> pd.DataFrame:
    """Generate a realistic cold-flow ramp DataFrame across ox, fuel, and cooling jacket."""
    inj = solution.state.liquid_injector
    if inj is None:
        raise ValueError("generate_synthetic_cold_flow_log requires a LIQUID_REGEN solution")

    props = SIMULANT_PROPERTIES[simulant]
    area_ox = inj.element_count * 0.25 * math.pi * (inj.orifice_d_ox_m**2)
    fuel_per_elem = 2 if inj.injector_type.value == "IMPINGING_DOUBLET" else 1
    area_fuel = inj.element_count * fuel_per_elem * 0.25 * math.pi * (inj.orifice_d_fuel_m**2)
    dh, area_jkt, len_jkt = _jacket_geometry_from_solution(solution)

    cd_ox_sim = max(0.30, min(0.95, inj.cd_ox * cd_ox_factor))
    cd_fuel_sim = max(0.30, min(0.95, inj.cd_fuel * cd_fuel_factor))

    p_out_bar = 1.01325
    p_out_pa = p_out_bar * _BAR_TO_PA
    temp_k = 293.15
    rows: list[dict[str, object]] = []
    fractions = np.linspace(0.45, 1.10, max(3, n_points))

    t_cursor = 0.0
    for idx, frac in enumerate(fractions):
        quad = (idx % 4) + 1
        q_bias = 1.0 + (quadrant_bias_pct[quad - 1] / 100.0)

        # Ox injector sample (ramp manifold dP, with quadrant bias at shared inlet pressure)
        mdot_ox_nom = inj.mdot_ox_kg_s * float(frac)
        mdot_ox = mdot_ox_nom * q_bias
        if props.compressible:
            phi = 0.55
            p_in_ox_pa = max(
                p_out_pa + 0.4e5,
                mdot_ox_nom
                / (
                    cd_ox_sim
                    * area_ox
                    * phi
                    * math.sqrt(props.gamma / (props.r_gas_J_kgK * temp_k))
                ),
            )
        else:
            dp_ox = (mdot_ox_nom / (cd_ox_sim * area_ox)) ** 2 / (2.0 * props.density_kg_m3)
            p_in_ox_pa = p_out_pa + dp_ox
        rows.append(
            {
                "timestamp_s": round(t_cursor, 4),
                "inlet_pressure_bar": round(p_in_ox_pa * _PA_TO_BAR, 5),
                "outlet_pressure_bar": p_out_bar,
                "mass_flow_kg_s": round(mdot_ox, 6),
                "fluid_temp_K": temp_k,
                "circuit": "ox_injector",
                "quadrant": quad,
            }
        )
        t_cursor += 0.1

        # Fuel injector sample
        mdot_fuel = inj.mdot_fuel_kg_s * float(frac) * q_bias
        if props.compressible:
            phi = 0.55
            p_in_f_pa = max(
                p_out_pa + 0.4e5,
                mdot_fuel
                / (
                    cd_fuel_sim
                    * area_fuel
                    * phi
                    * math.sqrt(props.gamma / (props.r_gas_J_kgK * temp_k))
                ),
            )
        else:
            dp_f = (mdot_fuel / (cd_fuel_sim * area_fuel)) ** 2 / (2.0 * props.density_kg_m3)
            p_in_f_pa = p_out_pa + dp_f
        rows.append(
            {
                "timestamp_s": round(t_cursor, 4),
                "inlet_pressure_bar": round(p_in_f_pa * _PA_TO_BAR, 5),
                "outlet_pressure_bar": p_out_bar,
                "mass_flow_kg_s": round(mdot_fuel, 6),
                "fluid_temp_K": temp_k,
                "circuit": "fuel_injector",
                "quadrant": 0,
            }
        )
        t_cursor += 0.1

        # Cooling jacket sample (water/GN2 through channels)
        mdot_jkt = inj.mdot_fuel_kg_s * float(frac)
        rho_j = props.effective_density(p_out_pa + 3.0e5, temp_k)
        vel_j = (mdot_jkt / rho_j) / area_jkt
        re_j = max(2500.0, (rho_j * vel_j * dh) / props.viscosity_Pa_s)
        f_sim = 0.3164 * math.pow(re_j, -0.25) * jacket_friction_factor
        dp_j = f_sim * (len_jkt / dh) * 0.5 * rho_j * vel_j * vel_j
        rows.append(
            {
                "timestamp_s": round(t_cursor, 4),
                "inlet_pressure_bar": round((p_out_pa + dp_j) * _PA_TO_BAR, 5),
                "outlet_pressure_bar": p_out_bar,
                "mass_flow_kg_s": round(mdot_jkt, 6),
                "fluid_temp_K": temp_k,
                "circuit": "cooling_jacket",
                "quadrant": 0,
            }
        )
        t_cursor += 0.1

    return pd.DataFrame(rows)


def record_cold_flow_qualification(
    result: ColdFlowQualificationResult,
    *,
    db_path: str | os.PathLike[str],
) -> int:
    """Persist cold-flow qualification calibration & imbalance state to ``polecat_memory.db``."""
    init_cold_flow_tables(db_path)
    cal = result.calibration
    now_utc = datetime.datetime.now(datetime.UTC).isoformat()
    with _open_wal(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO cold_flow_qualifications (
                run_id, timestamp_utc, simulant, cd_ox_cold, cd_ox_hot,
                cd_fuel_cold, cd_fuel_hot, f_darcy_exp, f_darcy_predicted,
                jacket_friction_multiplier, ox_injector_dp_scale,
                fuel_injector_dp_scale, max_quadrant_imbalance_pct,
                quadrant_imbalance_flagged, qualified_for_hot_fire,
                imbalance_message, quadrant_flows_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.run_id,
                now_utc,
                cal.simulant.value,
                cal.cd_ox_cold,
                cal.cd_ox_hot,
                cal.cd_fuel_cold,
                cal.cd_fuel_hot,
                cal.f_darcy_exp,
                cal.f_darcy_predicted,
                cal.jacket_friction_multiplier,
                cal.ox_injector_dp_scale,
                cal.fuel_injector_dp_scale,
                cal.max_quadrant_imbalance_pct,
                int(cal.quadrant_imbalance_flagged),
                int(cal.qualified_for_hot_fire),
                result.imbalance_message,
                json.dumps({str(k): v for k, v in result.quadrant_flows_kg_s.items()}),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_cold_flow_qualifications(
    db_path: str | os.PathLike[str],
) -> list[ColdFlowCalibrationRecord]:
    """List recorded cold-flow qualification runs ordered newest-first."""
    init_cold_flow_tables(db_path)
    with _open_wal(db_path) as conn:
        rows = conn.execute("SELECT * FROM cold_flow_qualifications ORDER BY id DESC").fetchall()
    return [
        ColdFlowCalibrationRecord(
            id=int(r["id"]),
            run_id=str(r["run_id"]),
            timestamp_utc=str(r["timestamp_utc"]),
            simulant=str(r["simulant"]),
            cd_ox_cold=float(r["cd_ox_cold"]),
            cd_ox_hot=float(r["cd_ox_hot"]),
            cd_fuel_cold=float(r["cd_fuel_cold"]),
            cd_fuel_hot=float(r["cd_fuel_hot"]),
            f_darcy_exp=float(r["f_darcy_exp"]),
            max_quadrant_imbalance_pct=float(r["max_quadrant_imbalance_pct"]),
            qualified_for_hot_fire=bool(
                int(r["quadrant_imbalance_flagged"]) == 0 and int(r["qualified_for_hot_fire"]) == 1
            ),
            imbalance_message=str(r["imbalance_message"]),
        )
        for r in rows
    ]


def _build_dp_curve(
    *,
    nominal_mdot: float,
    nominal_dp_Pa: float,
    measured_scale: float,
    hot_scale: float,
    samples: Sequence[ColdFlowSample],
) -> ColdFlowCurveData:
    if samples:
        sorted_s = sorted(samples, key=lambda x: x.mass_flow_kg_s)
        mdots = tuple(float(s.mass_flow_kg_s) for s in sorted_s)
        meas_bar = tuple(float(s.inlet_pressure_bar - s.outlet_pressure_bar) for s in sorted_s)
    else:
        grid = np.linspace(0.4 * nominal_mdot, 1.15 * nominal_mdot, 8)
        mdots = tuple(float(m) for m in grid)
        meas_bar = tuple(
            float(
                (nominal_dp_Pa * _PA_TO_BAR) * measured_scale * (m / max(1e-6, nominal_mdot)) ** 2
            )
            for m in mdots
        )

    pred_bar = tuple(
        float((nominal_dp_Pa * _PA_TO_BAR) * (m / max(1e-6, nominal_mdot)) ** 2) for m in mdots
    )
    hot_bar = tuple(
        float((nominal_dp_Pa * _PA_TO_BAR) * hot_scale * (m / max(1e-6, nominal_mdot)) ** 2)
        for m in mdots
    )
    return ColdFlowCurveData(
        mdot_kg_s=mdots,
        predicted_dp_bar=pred_bar,
        measured_dp_bar=meas_bar,
        hot_scaled_dp_bar=hot_bar,
    )


def qualify_cold_flow_and_update_models(
    solution: PropulsionSolution,
    samples_or_log: str | os.PathLike[str] | pd.DataFrame | Sequence[ColdFlowSample],
    *,
    simulant: ColdFlowSimulant | str = ColdFlowSimulant.WATER_293K,
    run_id: str = "cold-flow-qual",
    quadrant_flows_kg_s: Mapping[int, float] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ColdFlowQualificationResult:
    """Qualify injector/jacket hydraulics from cold-flow logs and update Stages 16B & 17."""
    if solution.regime is not PropulsionRegime.LIQUID_REGEN:
        raise ValueError(
            f"Cold-flow qualification requires LIQUID_REGEN solution, got {solution.regime}"
        )
    inj = solution.state.liquid_injector
    rc = solution.state.regen_cooling
    assert inj is not None
    assert rc is not None

    sim_enum = ColdFlowSimulant(simulant)
    samples = parse_cold_flow_log(samples_or_log)

    ox_samples = [s for s in samples if s.circuit == "ox_injector"] or list(samples)
    fuel_samples = [s for s in samples if s.circuit == "fuel_injector"] or list(samples)
    jacket_samples = [s for s in samples if s.circuit == "cooling_jacket"]

    area_ox = inj.element_count * 0.25 * math.pi * (inj.orifice_d_ox_m**2)
    fuel_per_elem = 2 if inj.injector_type.value == "IMPINGING_DOUBLET" else 1
    area_fuel = inj.element_count * fuel_per_elem * 0.25 * math.pi * (inj.orifice_d_fuel_m**2)

    cd_ox_cold, re_ox_cold = extract_orifice_cd_cold(
        ox_samples,
        total_orifice_area_m2=area_ox,
        single_orifice_d_m=inj.orifice_d_ox_m,
        simulant=sim_enum,
    )
    cd_fuel_cold, re_fuel_cold = extract_orifice_cd_cold(
        fuel_samples,
        total_orifice_area_m2=area_fuel,
        single_orifice_d_m=inj.orifice_d_fuel_m,
        simulant=sim_enum,
    )

    lcfg = solution.state.requirements.liquid_config or LiquidEngineConfig()
    pair_info = get_bipropellant_pair_info(lcfg.propellant_pair_id, db_path=db_path)

    # Estimate hot-fire orifice Reynolds numbers (water-simulant viscosity scale for LOX vs E100)
    vel_ox_hot = (inj.mdot_ox_kg_s / pair_info.oxidizer_density_kg_m3) / max(1.0e-10, area_ox)
    mu_ox_hot = 1.9e-4
    re_ox_hot = max(
        500.0, (pair_info.oxidizer_density_kg_m3 * vel_ox_hot * inj.orifice_d_ox_m) / mu_ox_hot
    )

    vel_fuel_hot = (inj.mdot_fuel_kg_s / pair_info.fuel_density_kg_m3) / max(1.0e-10, area_fuel)
    re_fuel_hot = max(
        500.0,
        (pair_info.fuel_density_kg_m3 * vel_fuel_hot * inj.orifice_d_fuel_m)
        / pair_info.coolant_mu_Pa_s,
    )

    cd_ox_hot = max(0.30, min(0.96, cd_ox_cold * reynolds_cd_scaling_factor(re_ox_hot, re_ox_cold)))
    cd_fuel_hot = max(
        0.30, min(0.96, cd_fuel_cold * reynolds_cd_scaling_factor(re_fuel_hot, re_fuel_cold))
    )

    # Extract cooling jacket experimental Darcy friction factor
    dh, area_jkt, len_jkt = _jacket_geometry_from_solution(solution)
    vel_hot_jkt = (inj.mdot_fuel_kg_s / pair_info.fuel_density_kg_m3) / max(1.0e-10, area_jkt)
    re_hot_jkt = max(
        2500.0,
        (pair_info.fuel_density_kg_m3 * vel_hot_jkt * dh) / pair_info.coolant_mu_Pa_s,
    )
    f_pred_hot = 0.3164 * math.pow(re_hot_jkt, -0.25)

    if jacket_samples:
        f_darcy_exp, re_jkt_cold = extract_jacket_darcy_friction(
            jacket_samples,
            hydraulic_diameter_m=dh,
            channel_area_total_m2=area_jkt,
            effective_length_m=len_jkt,
            simulant=sim_enum,
        )
        f_pred_cold = 0.3164 * math.pow(max(2500.0, re_jkt_cold), -0.25)
        jkt_mult = max(0.65, min(2.50, f_darcy_exp / max(1.0e-5, f_pred_cold)))
    else:
        f_darcy_exp = f_pred_hot
        jkt_mult = 1.0

    q_flows, max_imb_pct, flagged, imb_msg = evaluate_quadrant_imbalance(
        samples, quadrant_flows_kg_s=quadrant_flows_kg_s
    )

    ox_dp_scale = (inj.cd_ox / max(0.20, cd_ox_hot)) ** 2
    fuel_dp_scale = (inj.cd_fuel / max(0.20, cd_fuel_hot)) ** 2
    cal_tag = f"{run_id}_{sim_enum.value}"

    cal = ColdFlowHydraulicCalibration(
        cd_ox_cold=cd_ox_cold,
        cd_ox_hot=cd_ox_hot,
        cd_fuel_cold=cd_fuel_cold,
        cd_fuel_hot=cd_fuel_hot,
        f_darcy_exp=f_darcy_exp,
        f_darcy_predicted=f_pred_hot,
        jacket_friction_multiplier=jkt_mult,
        ox_injector_dp_scale=ox_dp_scale,
        fuel_injector_dp_scale=fuel_dp_scale,
        max_quadrant_imbalance_pct=max_imb_pct,
        quadrant_imbalance_flagged=flagged,
        qualified_for_hot_fire=not flagged,
        simulant=sim_enum,
        calibration_tag=cal_tag,
    )

    # Closed-loop update of Stage 16B & Stage 17 solvers
    from polecat_rt.fluids.feed_network import analyze_feed_network
    from polecat_rt.solvers.liquid_bipropellant import solve_liquid_bipropellant

    updated_sol = solve_liquid_bipropellant(
        solution.state.requirements,
        cold_flow_calibration=cal,
        db_path=db_path,
    )
    updated_feed = analyze_feed_network(
        updated_sol,
        cold_flow_calibration=cal,
        db_path=db_path,
    )

    # Build Delta_P vs mdot telemetry curves for plotting & inspection
    ox_curve = _build_dp_curve(
        nominal_mdot=inj.mdot_ox_kg_s,
        nominal_dp_Pa=inj.delta_p_inj_Pa,
        measured_scale=(inj.cd_ox / max(0.20, cd_ox_cold)) ** 2,
        hot_scale=ox_dp_scale,
        samples=ox_samples,
    )
    fuel_curve = _build_dp_curve(
        nominal_mdot=inj.mdot_fuel_kg_s,
        nominal_dp_Pa=inj.delta_p_inj_Pa,
        measured_scale=(inj.cd_fuel / max(0.20, cd_fuel_cold)) ** 2,
        hot_scale=fuel_dp_scale,
        samples=fuel_samples,
    )
    jkt_curve = _build_dp_curve(
        nominal_mdot=inj.mdot_fuel_kg_s,
        nominal_dp_Pa=rc.coolant_pressure_drop_Pa,
        measured_scale=jkt_mult,
        hot_scale=jkt_mult,
        samples=jacket_samples,
    )

    result = ColdFlowQualificationResult(
        run_id=run_id,
        simulant=sim_enum,
        calibration=cal,
        quadrant_flows_kg_s=q_flows,
        imbalance_message=imb_msg,
        ox_curve=ox_curve,
        fuel_curve=fuel_curve,
        jacket_curve=jkt_curve,
        updated_liquid_solution=updated_sol,
        updated_feed_analysis=updated_feed,
    )

    if memory_db_path is not None:
        record_cold_flow_qualification(result, db_path=memory_db_path)

    return result
