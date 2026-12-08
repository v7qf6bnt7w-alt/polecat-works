"""SQLite-backed material and propellant property database.

The database (default: ``<repo>/data/materials_propellants.db``) is a
*generated artifact*: it is rebuilt deterministically from the version-
controlled seed tables in this module. Every stored value is SI; handbook
values are transcribed in their customary units (MPa, GPa, mm/s/MPa^n) and
converted exactly once, at seed time, through the explicit constants below.

Public API
----------
* :func:`build_database` / :func:`ensure_database` - create and seed.
* :func:`get_material_props` - linear interpolation of temperature-dependent
  material properties (raises outside the tabulated range; never extrapolates).
* :func:`get_material_info` - static material metadata.
* :func:`get_propellant_props`, :func:`get_burn_rate_regime`,
  :func:`burn_rate_m_s` - propellant thermochemistry and ballistics.

.. warning::
   Seed values are representative handbook / literature data intended for
   conceptual design. Verify against certified, lot-specific material data
   and static-fire characterization before building flight hardware.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import math
import os
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from polecat_rt._paths import find_repo_root
from polecat_rt.config import MaterialId, PropellantId, PropellantPairId, PropulsionRegime

__all__ = [
    "APPLICATION_ID",
    "BIPROPELLANT_SEEDS",
    "DB_ENV_VAR",
    "DEFAULT_DB_PATH",
    "MATERIAL_SEEDS",
    "PROPELLANT_SEEDS",
    "SCHEMA_SQL",
    "SCHEMA_VERSION",
    "BipropellantPairInfo",
    "BipropellantThermochem",
    "BurnRateRegime",
    "MaterialInfo",
    "MaterialProperties",
    "PressureOutOfRangeError",
    "PropellantProperties",
    "PropertyDatabaseError",
    "R_UNIVERSAL_J_molK",
    "TemperatureOutOfRangeError",
    "UnknownMaterialError",
    "UnknownPropellantError",
    "build_database",
    "burn_rate_m_s",
    "check_cryogenic_embrittlement",
    "clear_cache",
    "connect",
    "ensure_database",
    "get_bipropellant_pair_info",
    "get_bipropellant_thermochem",
    "get_burn_rate_regime",
    "get_burn_rate_regimes",
    "get_material_info",
    "get_material_property_table",
    "get_material_props",
    "get_orthotropic_tensor",
    "get_propellant_props",
    "list_bipropellant_pairs",
    "list_materials",
    "list_propellants",
    "main",
    "material_temperature_range",
    "resolve_db_path",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SCHEMA_VERSION: Final[int] = 4
#: SQLite ``PRAGMA application_id`` tag ("CEMP"); guards against overwriting
#: an unrelated database that happens to sit at the configured path.
APPLICATION_ID: Final[int] = 0x43454D50
DB_ENV_VAR: Final[str] = "CEM_PROPULSION_DB"
DEFAULT_DB_PATH: Final[Path] = find_repo_root(__file__) / "data" / "materials_propellants.db"

# Exact unit-conversion factors used only while transcribing seed data.
_MPA_TO_PA: Final[float] = 1.0e6
_GPA_TO_PA: Final[float] = 1.0e9
_MM_TO_M: Final[float] = 1.0e-3
_G_MOL_TO_KG_MOL: Final[float] = 1.0e-3

#: Molar gas constant [J/(mol*K)] (CODATA 2018, exact).
R_UNIVERSAL_J_molK: Final[float] = 8.314462618

_INTERP_FIELDS: Final[tuple[str, ...]] = (
    "yield_strength_Pa",
    "ultimate_strength_Pa",
    "youngs_modulus_Pa",
    "poisson_ratio",
    "thermal_conductivity_W_mK",
    "density_kg_m3",
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class PropertyDatabaseError(Exception):
    """Base class for property-database errors."""


class UnknownMaterialError(PropertyDatabaseError, KeyError):
    """Requested material is not present in the database."""


class UnknownPropellantError(PropertyDatabaseError, KeyError):
    """Requested propellant is not present in the database."""


class TemperatureOutOfRangeError(PropertyDatabaseError, ValueError):
    """Requested temperature lies outside the tabulated range (no extrapolation)."""


class PressureOutOfRangeError(PropertyDatabaseError, ValueError):
    """Requested pressure lies outside the characterized burn-rate range."""


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
# CHECK constraints double as unit guards: e.g. a yield strength of 276 (MPa
# typed as Pa) or a molar mass of 39.9 (g/mol typed as kg/mol) is rejected.
SCHEMA_SQL: Final[str] = """
CREATE TABLE materials (
    material_id                 TEXT PRIMARY KEY,
    name                        TEXT NOT NULL,
    category                    TEXT NOT NULL CHECK (category IN ('metal', 'nonmetal')),
    is_brittle                  INTEGER NOT NULL CHECK (is_brittle IN (0, 1)),
    reference_temp_K            REAL NOT NULL CHECK (reference_temp_K > 0),
    reference_density_kg_m3     REAL NOT NULL CHECK (reference_density_kg_m3 BETWEEN 100 AND 25000),
    cte_mean_per_K              REAL NOT NULL CHECK (cte_mean_per_K > 0 AND cte_mean_per_K < 1e-4),
    max_service_temp_K          REAL NOT NULL CHECK (max_service_temp_K > 0),
    cryo_ductile_transition_K   REAL NOT NULL DEFAULT 20.0 CHECK (cryo_ductile_transition_K > 0),
    is_orthotropic              INTEGER NOT NULL DEFAULT 0 CHECK (is_orthotropic IN (0, 1)),
    e_hoop_ratio                REAL NOT NULL DEFAULT 1.0 CHECK (e_hoop_ratio > 0),
    e_axial_ratio               REAL NOT NULL DEFAULT 1.0 CHECK (e_axial_ratio > 0),
    e_radial_ratio              REAL NOT NULL DEFAULT 1.0 CHECK (e_radial_ratio > 0),
    g_rt_ratio                  REAL NOT NULL DEFAULT 0.38 CHECK (g_rt_ratio > 0),
    source                      TEXT NOT NULL
) STRICT;

CREATE TABLE material_properties (
    material_id                TEXT NOT NULL
                               REFERENCES materials (material_id) ON DELETE CASCADE,
    T_K                        REAL NOT NULL CHECK (T_K > 0),
    yield_strength_Pa          REAL NOT NULL CHECK (yield_strength_Pa >= 1e5),
    ultimate_strength_Pa       REAL NOT NULL CHECK (ultimate_strength_Pa >= yield_strength_Pa),
    youngs_modulus_Pa          REAL NOT NULL CHECK (youngs_modulus_Pa >= 1e8),
    poisson_ratio              REAL NOT NULL CHECK (poisson_ratio > 0 AND poisson_ratio < 0.5),
    thermal_conductivity_W_mK  REAL NOT NULL CHECK (thermal_conductivity_W_mK > 0
                                                    AND thermal_conductivity_W_mK < 5000),
    density_kg_m3              REAL NOT NULL CHECK (density_kg_m3 BETWEEN 100 AND 25000),
    PRIMARY KEY (material_id, T_K)
) STRICT, WITHOUT ROWID;

CREATE TABLE material_thermal_properties (
    material_id                TEXT NOT NULL
                               REFERENCES materials (material_id) ON DELETE CASCADE,
    T_K                        REAL NOT NULL CHECK (T_K > 0),
    thermal_expansion_per_K    REAL NOT NULL CHECK (thermal_expansion_per_K > 0
                                                    AND thermal_expansion_per_K < 1e-4),
    specific_heat_J_kgK        REAL NOT NULL CHECK (specific_heat_J_kgK > 50
                                                    AND specific_heat_J_kgK < 5000),
    PRIMARY KEY (material_id, T_K)
) STRICT, WITHOUT ROWID;

CREATE TABLE propellants (
    propellant_id           TEXT PRIMARY KEY,
    name                    TEXT NOT NULL,
    oxidizer_mass_fraction  REAL NOT NULL CHECK (oxidizer_mass_fraction > 0
                                                 AND oxidizer_mass_fraction < 1),
    burn_rate_coeff_a       REAL NOT NULL CHECK (burn_rate_coeff_a > 0),
    pressure_exponent_n     REAL NOT NULL CHECK (pressure_exponent_n > -1
                                                 AND pressure_exponent_n < 1),
    nominal_P_min_Pa        REAL NOT NULL CHECK (nominal_P_min_Pa >= 1e4),
    nominal_P_max_Pa        REAL NOT NULL CHECK (nominal_P_max_Pa > nominal_P_min_Pa),
    density_kg_m3           REAL NOT NULL CHECK (density_kg_m3 BETWEEN 500 AND 5000),
    c_star_ideal_m_s        REAL NOT NULL CHECK (c_star_ideal_m_s BETWEEN 100 AND 3000),
    gamma                   REAL NOT NULL CHECK (gamma > 1 AND gamma <= 1.6667),
    flame_temp_K            REAL NOT NULL CHECK (flame_temp_K BETWEEN 300 AND 5000),
    molar_mass_kg_mol       REAL NOT NULL CHECK (molar_mass_kg_mol > 0.001
                                                 AND molar_mass_kg_mol < 0.2),
    eta_c_star              REAL NOT NULL CHECK (eta_c_star > 0 AND eta_c_star <= 1),
    eta_nozzle              REAL NOT NULL CHECK (eta_nozzle > 0 AND eta_nozzle <= 1),
    density_ratio           REAL NOT NULL CHECK (density_ratio > 0 AND density_ratio <= 1),
    condensed_phase_fraction REAL NOT NULL DEFAULT 0.0 CHECK (condensed_phase_fraction >= 0
                                                            AND condensed_phase_fraction <= 0.8),
    source                  TEXT NOT NULL
) STRICT;

CREATE TABLE propellant_burn_rate_regimes (
    propellant_id        TEXT NOT NULL
                         REFERENCES propellants (propellant_id) ON DELETE CASCADE,
    P_min_Pa             REAL NOT NULL CHECK (P_min_Pa >= 1e4),
    P_max_Pa             REAL NOT NULL,
    burn_rate_coeff_a    REAL NOT NULL CHECK (burn_rate_coeff_a > 0),
    pressure_exponent_n  REAL NOT NULL CHECK (pressure_exponent_n > -1
                                              AND pressure_exponent_n < 1),
    PRIMARY KEY (propellant_id, P_min_Pa),
    CHECK (P_max_Pa > P_min_Pa)
) STRICT, WITHOUT ROWID;

CREATE TABLE bipropellant_pairs (
    pair_id                 TEXT PRIMARY KEY,
    name                    TEXT NOT NULL,
    regime                  TEXT NOT NULL CHECK (regime IN ('LIQUID_REGEN', 'HYBRID')),
    oxidizer_name           TEXT NOT NULL,
    fuel_name               TEXT NOT NULL,
    of_min                  REAL NOT NULL CHECK (of_min >= 0.5),
    of_max                  REAL NOT NULL CHECK (of_max > of_min),
    of_nominal              REAL NOT NULL CHECK (of_nominal BETWEEN of_min AND of_max),
    oxidizer_density_kg_m3  REAL NOT NULL CHECK (oxidizer_density_kg_m3 BETWEEN 400 AND 2000),
    fuel_density_kg_m3      REAL NOT NULL CHECK (fuel_density_kg_m3 BETWEEN 400 AND 2000),
    coolant_cp_J_kgK        REAL NOT NULL CHECK (coolant_cp_J_kgK BETWEEN 500 AND 6000),
    coolant_k_W_mK          REAL NOT NULL CHECK (coolant_k_W_mK BETWEEN 0.05 AND 1.0),
    coolant_mu_Pa_s         REAL NOT NULL CHECK (coolant_mu_Pa_s BETWEEN 1e-5 AND 0.05),
    coolant_t_boil_1bar_K   REAL NOT NULL CHECK (coolant_t_boil_1bar_K BETWEEN 100 AND 700),
    coolant_t_crit_K        REAL NOT NULL CHECK (coolant_t_crit_K > coolant_t_boil_1bar_K),
    coolant_p_crit_Pa       REAL NOT NULL CHECK (coolant_p_crit_Pa BETWEEN 1e6 AND 2e7),
    hybrid_a_ox             REAL NOT NULL CHECK (hybrid_a_ox >= 0),
    hybrid_n_ox             REAL NOT NULL CHECK (hybrid_n_ox >= 0 AND hybrid_n_ox < 1.5),
    eta_c_star              REAL NOT NULL CHECK (eta_c_star > 0 AND eta_c_star <= 1),
    eta_nozzle              REAL NOT NULL CHECK (eta_nozzle > 0 AND eta_nozzle <= 1),
    source                  TEXT NOT NULL
) STRICT;

CREATE TABLE bipropellant_thermochem (
    pair_id            TEXT NOT NULL
                       REFERENCES bipropellant_pairs (pair_id) ON DELETE CASCADE,
    of_ratio           REAL NOT NULL CHECK (of_ratio >= 0.5),
    c_star_ideal_m_s   REAL NOT NULL CHECK (c_star_ideal_m_s BETWEEN 800 AND 3000),
    gamma              REAL NOT NULL CHECK (gamma > 1 AND gamma <= 1.6667),
    flame_temp_K       REAL NOT NULL CHECK (flame_temp_K BETWEEN 1000 AND 4500),
    molar_mass_kg_mol  REAL NOT NULL CHECK (molar_mass_kg_mol > 0.005 AND molar_mass_kg_mol < 0.1),
    PRIMARY KEY (pair_id, of_ratio)
) STRICT, WITHOUT ROWID;
"""


# --------------------------------------------------------------------------- #
# Public record types (all SI)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MaterialProperties:
    """Material properties at a single temperature (SI units)."""

    material_id: MaterialId
    T_K: float
    yield_strength_Pa: float
    ultimate_strength_Pa: float
    youngs_modulus_Pa: float
    poisson_ratio: float
    thermal_conductivity_W_mK: float
    density_kg_m3: float
    thermal_expansion_per_K: float = 0.0
    specific_heat_J_kgK: float = 0.0

    @property
    def alpha_per_K(self) -> float:
        """Linear coefficient of thermal expansion ``alpha(T)`` [1/K]."""
        return self.thermal_expansion_per_K


@dataclass(frozen=True, slots=True)
class MaterialInfo:
    """Temperature-independent material metadata."""

    material_id: MaterialId
    name: str
    category: str
    is_brittle: bool
    reference_temp_K: float
    reference_density_kg_m3: float
    cte_mean_per_K: float
    max_service_temp_K: float
    T_min_K: float
    T_max_K: float
    source: str
    cryo_ductile_transition_K: float = 20.0
    is_orthotropic: bool = False
    e_hoop_ratio: float = 1.0
    e_axial_ratio: float = 1.0
    e_radial_ratio: float = 1.0
    g_rt_ratio: float = 0.38


@dataclass(frozen=True, slots=True)
class BurnRateRegime:
    """Saint-Robert/Vieille law ``r = a * P**n`` valid on ``[P_min_Pa, P_max_Pa]``.

    ``burn_rate_coeff_a`` is in m/(s*Pa^n) so that ``r`` is in m/s with ``P`` in Pa.
    """

    propellant_id: PropellantId
    P_min_Pa: float
    P_max_Pa: float
    burn_rate_coeff_a: float
    pressure_exponent_n: float

    def burn_rate_m_s(self, pressure_Pa: float) -> float:
        """Steady burn rate [m/s] at ``pressure_Pa`` (no range check)."""
        return self.burn_rate_coeff_a * math.pow(pressure_Pa, self.pressure_exponent_n)


@dataclass(frozen=True, slots=True)
class PropellantProperties:
    """Ballistic and thermochemical properties of a solid propellant (SI units).

    ``burn_rate_coeff_a``/``pressure_exponent_n`` are the *nominal* single-law
    fit valid on ``[nominal_P_min_Pa, nominal_P_max_Pa]``; use
    :func:`get_burn_rate_regime` for the full piecewise characterization.
    ``density_kg_m3`` is the ideal (theoretical maximum) density.
    """

    propellant_id: PropellantId
    name: str
    oxidizer_mass_fraction: float
    burn_rate_coeff_a: float
    pressure_exponent_n: float
    nominal_P_min_Pa: float
    nominal_P_max_Pa: float
    density_kg_m3: float
    c_star_ideal_m_s: float
    gamma: float
    flame_temp_K: float
    molar_mass_kg_mol: float
    eta_c_star: float
    eta_nozzle: float
    density_ratio: float
    source: str
    condensed_phase_fraction: float = 0.0

    @property
    def two_phase_nozzle_efficiency(self) -> float:
        """Nozzle efficiency with condensed-phase lag factor ``(1 - 0.18*X)``."""
        lag = 1.0 - 0.18 * self.condensed_phase_fraction
        return float(max(0.55, min(1.0, self.eta_nozzle * lag)))

    @property
    def c_star_delivered_m_s(self) -> float:
        """Delivered characteristic velocity ``eta_c* * c*_ideal`` [m/s]."""
        return self.eta_c_star * self.c_star_ideal_m_s

    @property
    def cast_density_kg_m3(self) -> float:
        """Expected as-cast density ``density_ratio * rho_ideal`` [kg/m^3]."""
        return self.density_ratio * self.density_kg_m3

    @property
    def specific_gas_constant_J_kgK(self) -> float:
        """Specific gas constant of the combustion products ``R_u / M`` [J/(kg*K)]."""
        return R_UNIVERSAL_J_molK / self.molar_mass_kg_mol


@dataclass(frozen=True, slots=True)
class BipropellantPairInfo:
    """Liquid bipropellant or hybrid oxidizer/fuel pair metadata and transport properties."""

    pair_id: PropellantPairId
    name: str
    regime: PropulsionRegime
    oxidizer_name: str
    fuel_name: str
    of_min: float
    of_max: float
    of_nominal: float
    oxidizer_density_kg_m3: float
    fuel_density_kg_m3: float
    coolant_cp_J_kgK: float
    coolant_k_W_mK: float
    coolant_mu_Pa_s: float
    coolant_t_boil_1bar_K: float
    coolant_t_crit_K: float
    coolant_p_crit_Pa: float
    hybrid_a_ox: float
    hybrid_n_ox: float
    eta_c_star: float
    eta_nozzle: float
    source: str

    def boiling_temp_K(self, pressure_Pa: float) -> float:
        """Clausius-Clapeyron / log-pressure saturation temperature estimate [K]."""
        p = max(1.0e5, float(pressure_Pa))
        if p >= self.coolant_p_crit_Pa:
            return self.coolant_t_crit_K
        frac = math.log(p / 1.01325e5) / max(1.0e-6, math.log(self.coolant_p_crit_Pa / 1.01325e5))
        frac = min(1.0, max(0.0, frac))
        return float(
            self.coolant_t_boil_1bar_K
            + (self.coolant_t_crit_K - self.coolant_t_boil_1bar_K) * math.pow(frac, 0.72)
        )


@dataclass(frozen=True, slots=True)
class BipropellantThermochem:
    """Interpolated thermochemical equilibrium point at a given ``O/F`` ratio (SI units)."""

    pair_id: PropellantPairId
    of_ratio: float
    c_star_ideal_m_s: float
    gamma: float
    flame_temp_K: float
    molar_mass_kg_mol: float

    @property
    def specific_gas_constant_J_kgK(self) -> float:
        """Specific gas constant ``R_u / M`` [J/(kg*K)]."""
        return R_UNIVERSAL_J_molK / self.molar_mass_kg_mol


# --------------------------------------------------------------------------- #
# Seed data (version controlled, transcribed in customary handbook units)
# --------------------------------------------------------------------------- #
# Material point tuple: (T_K, yield_MPa, ultimate_MPa, E_GPa, poisson, k_W_mK)
_MaterialPoint = tuple[float, float, float, float, float, float]
# Burn-rate regime tuple: (P_min_MPa, P_max_MPa, a_mm_s_MPa^-n, n)
_RegimePoint = tuple[float, float, float, float]
# Material thermal point tuple: (T_K, alpha_per_K, cp_J_kgK)
_MaterialThermalPoint = tuple[float, float, float]

MATERIAL_THERMAL_SEEDS: Final[dict[MaterialId, tuple[_MaterialThermalPoint, ...]]] = {
    MaterialId.AL_6061_T6: (
        (193.15, 21.2e-6, 795.0),
        (297.15, 23.6e-6, 896.0),
        (373.15, 24.4e-6, 938.0),
        (423.15, 25.0e-6, 965.0),
        (478.15, 25.6e-6, 992.0),
        (533.15, 26.1e-6, 1020.0),
        (588.15, 26.5e-6, 1046.0),
        (643.15, 26.9e-6, 1072.0),
    ),
    MaterialId.SS_304L: (
        (77.0, 13.8e-6, 210.0),
        (200.0, 15.4e-6, 440.0),
        (300.0, 17.2e-6, 500.0),
        (400.0, 17.8e-6, 515.0),
        (600.0, 18.6e-6, 555.0),
        (800.0, 19.2e-6, 585.0),
        (1000.0, 19.6e-6, 612.0),
        (1100.0, 19.9e-6, 628.0),
    ),
    MaterialId.SS_316L: (
        (77.0, 13.5e-6, 215.0),
        (293.15, 16.0e-6, 500.0),
        (600.0, 17.6e-6, 545.0),
        (900.0, 18.8e-6, 595.0),
        (1200.0, 19.6e-6, 640.0),
        (1400.0, 20.1e-6, 665.0),
    ),
    MaterialId.SS_17_4_PH: (
        (77.0, 9.5e-6, 220.0),
        (293.15, 10.8e-6, 460.0),
        (500.0, 11.4e-6, 500.0),
        (750.0, 12.1e-6, 540.0),
        (1000.0, 12.8e-6, 585.0),
    ),
    MaterialId.AISI_4130_CHROMOLY: (
        (77.0, 9.8e-6, 210.0),
        (200.0, 10.8e-6, 390.0),
        (293.15, 11.5e-6, 477.0),
        (500.0, 12.6e-6, 540.0),
        (700.0, 13.5e-6, 610.0),
        (900.0, 14.3e-6, 680.0),
    ),
    MaterialId.AISI_4340_STEEL: (
        (77.0, 9.6e-6, 210.0),
        (293.15, 11.3e-6, 475.0),
        (500.0, 12.4e-6, 535.0),
        (750.0, 13.4e-6, 615.0),
        (950.0, 14.1e-6, 690.0),
    ),
    MaterialId.MARAGING_STEEL_C300: (
        (77.0, 8.8e-6, 205.0),
        (293.15, 10.1e-6, 450.0),
        (550.0, 10.9e-6, 495.0),
        (800.0, 11.6e-6, 545.0),
        (1000.0, 12.2e-6, 595.0),
    ),
    MaterialId.CUCRZR_INCONEL625_BIMETALLIC: (
        (77.0, 13.2e-6, 240.0),
        (293.15, 15.1e-6, 395.0),
        (600.0, 16.0e-6, 445.0),
        (900.0, 16.9e-6, 495.0),
        (1200.0, 17.6e-6, 550.0),
        (1400.0, 18.2e-6, 590.0),
    ),
    MaterialId.AL6061_SIC_MMC: (
        (77.0, 13.0e-6, 410.0),
        (293.15, 16.2e-6, 820.0),
        (450.0, 17.4e-6, 900.0),
        (600.0, 18.5e-6, 960.0),
        (750.0, 19.3e-6, 1010.0),
    ),
    MaterialId.TI6AL4V_AL_CLAD: (
        (77.0, 8.2e-6, 310.0),
        (293.15, 9.6e-6, 565.0),
        (550.0, 10.4e-6, 635.0),
        (750.0, 11.0e-6, 705.0),
        (900.0, 11.4e-6, 760.0),
    ),
    MaterialId.CARBON_OVERWRAPPED_SS316L: (
        (77.0, 5.2e-6, 420.0),
        (293.15, 6.4e-6, 710.0),
        (420.0, 6.9e-6, 820.0),
        (550.0, 7.4e-6, 910.0),
    ),
    MaterialId.INCONEL_625: (
        (200.0, 11.8e-6, 385.0),
        (294.15, 12.8e-6, 410.0),
        (366.15, 13.1e-6, 427.0),
        (477.15, 13.5e-6, 456.0),
        (589.15, 13.9e-6, 481.0),
        (700.15, 14.4e-6, 511.0),
        (811.15, 14.9e-6, 536.0),
        (922.15, 15.5e-6, 565.0),
        (1033.15, 16.0e-6, 595.0),
        (1144.15, 16.4e-6, 620.0),
        (1255.15, 16.8e-6, 645.0),
    ),
    MaterialId.ISOMOLDED_GRAPHITE: (
        (200.0, 3.8e-6, 520.0),
        (293.15, 4.5e-6, 710.0),
        (773.15, 5.1e-6, 1580.0),
        (1273.15, 5.6e-6, 1900.0),
        (1773.15, 6.0e-6, 2050.0),
        (2273.15, 6.2e-6, 2130.0),
        (2773.15, 6.4e-6, 2180.0),
    ),
}


@dataclass(frozen=True, slots=True)
class _MaterialSeed:
    material_id: MaterialId
    name: str
    category: str
    is_brittle: bool
    reference_temp_K: float
    reference_density_kg_m3: float
    cte_mean_per_K: float
    max_service_temp_K: float
    source: str
    points: tuple[_MaterialPoint, ...]
    cryo_ductile_transition_K: float = 20.0
    is_orthotropic: bool = False
    e_hoop_ratio: float = 1.0
    e_axial_ratio: float = 1.0
    e_radial_ratio: float = 1.0
    g_rt_ratio: float = 0.38

    def density_at(self, T_K: float) -> float:
        """Isotropic thermal-expansion density ``rho_ref / (1 + alpha*dT)^3`` [kg/m^3]."""
        linear_strain = self.cte_mean_per_K * (T_K - self.reference_temp_K)
        return self.reference_density_kg_m3 / (1.0 + linear_strain) ** 3


@dataclass(frozen=True, slots=True)
class _PropellantSeed:
    propellant_id: PropellantId
    name: str
    oxidizer_mass_fraction: float
    density_kg_m3: float
    c_star_ideal_m_s: float
    gamma: float
    flame_temp_K: float
    molar_mass_g_mol: float
    eta_c_star: float
    eta_nozzle: float
    density_ratio: float
    nominal_regime_index: int
    regimes: tuple[_RegimePoint, ...]
    source: str
    condensed_phase_fraction: float = 0.0


MATERIAL_SEEDS: Final[tuple[_MaterialSeed, ...]] = (
    _MaterialSeed(
        material_id=MaterialId.AL_6061_T6,
        name="Aluminum 6061-T6",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=2700.0,
        cte_mean_per_K=23.6e-6,
        max_service_temp_K=423.15,  # T6 temper over-ages above ~150 C.
        source=(
            "ASM Handbook Vol.2 / Kaufman 'Properties of Aluminum Alloys' typical tensile "
            "properties at temperature (conservative long-exposure values); MMPDS E(T) trend."
        ),
        points=(
            (193.15, 290.0, 338.0, 72.0, 0.330, 155.0),
            (297.15, 276.0, 310.0, 68.9, 0.330, 167.0),
            (373.15, 262.0, 290.0, 66.2, 0.330, 172.0),
            (423.15, 214.0, 234.0, 63.4, 0.335, 175.0),
            (478.15, 103.0, 131.0, 59.3, 0.335, 177.0),
            (533.15, 34.0, 51.0, 54.5, 0.340, 179.0),
            (588.15, 19.0, 32.0, 49.0, 0.340, 180.0),
            (643.15, 12.0, 22.0, 43.0, 0.345, 181.0),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.SS_304L,
        name="Stainless steel 304L (annealed)",
        category="metal",
        is_brittle=False,
        reference_temp_K=300.0,
        reference_density_kg_m3=7900.0,
        cte_mean_per_K=17.8e-6,
        max_service_temp_K=1143.15,  # Scaling limit in air (~870 C).
        cryo_ductile_transition_K=20.0,
        source=(
            "ASTM A240 minimum RT strength; ASME BPVC II-D strength/E(T) trends; "
            "NIST cryogenic 304L toughness curve (77 K - 1100 K)."
        ),
        points=(
            (77.0, 290.0, 860.0, 207.0, 0.285, 8.2),
            (200.0, 172.0, 483.0, 200.0, 0.290, 12.6),
            (300.0, 172.0, 483.0, 193.0, 0.290, 14.9),
            (400.0, 140.0, 440.0, 186.0, 0.295, 16.6),
            (600.0, 108.0, 395.0, 172.0, 0.300, 19.8),
            (800.0, 97.0, 370.0, 157.0, 0.305, 22.6),
            (1000.0, 85.0, 230.0, 141.0, 0.310, 25.4),
            (1100.0, 65.0, 160.0, 133.0, 0.315, 26.7),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.SS_316L,
        name="Stainless Steel 316L (Cryogenic & High-Temp Austenitic)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=7990.0,
        cte_mean_per_K=16.5e-6,
        max_service_temp_K=1223.15,
        cryo_ductile_transition_K=20.0,
        source="ASTM A240 / ASME II-D / NIST cryogenic 316L curve (77 K - 1400 K).",
        points=(
            (77.0, 360.0, 910.0, 208.0, 0.285, 8.8),
            (293.15, 240.0, 560.0, 193.0, 0.295, 16.2),
            (600.0, 168.0, 460.0, 172.0, 0.302, 20.4),
            (900.0, 132.0, 375.0, 148.0, 0.310, 24.1),
            (1200.0, 74.0, 165.0, 122.0, 0.320, 27.6),
            (1400.0, 28.0, 62.0, 102.0, 0.328, 30.2),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.SS_17_4_PH,
        name="Stainless Steel 17-4 PH (H900 Condition)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=7750.0,
        cte_mean_per_K=11.0e-6,
        max_service_temp_K=780.0,
        cryo_ductile_transition_K=170.0,
        source="MMPDS / AMS 5643 17-4 PH H900 precipitation-hardened martensitic stainless.",
        points=(
            (77.0, 1280.0, 1460.0, 206.0, 0.270, 11.2),
            (293.15, 1050.0, 1310.0, 196.0, 0.272, 18.3),
            (500.0, 945.0, 1180.0, 182.0, 0.278, 21.6),
            (750.0, 690.0, 860.0, 158.0, 0.286, 24.8),
            (1000.0, 220.0, 310.0, 128.0, 0.295, 27.9),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.AISI_4130_CHROMOLY,
        name="AISI 4130 Chromoly Steel (Normalized / Q&T)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=7850.0,
        cte_mean_per_K=12.2e-6,
        max_service_temp_K=720.0,
        cryo_ductile_transition_K=180.0,  # BCC ferritic DBTT warning under cryogenic LOX.
        source="MMPDS AISI 4130 / MIL-T-6736 Normalized-Q&T pressure vessel curves (DBTT ~180 K).",
        points=(
            (77.0, 720.0, 840.0, 214.0, 0.285, 26.0),
            (200.0, 620.0, 760.0, 210.0, 0.288, 36.0),
            (293.15, 560.0, 710.0, 205.0, 0.290, 42.7),
            (500.0, 505.0, 660.0, 191.0, 0.296, 40.5),
            (700.0, 390.0, 515.0, 173.0, 0.304, 37.2),
            (900.0, 165.0, 245.0, 148.0, 0.312, 33.4),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.AISI_4340_STEEL,
        name="AISI 4340 Ni-Cr-Mo High-Strength Alloy Steel",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=7850.0,
        cte_mean_per_K=12.0e-6,
        max_service_temp_K=720.0,
        cryo_ductile_transition_K=165.0,
        source="ASM Handbook Vol.1 / MMPDS AISI 4340 tempered 540 C properties.",
        points=(
            (77.0, 1180.0, 1340.0, 215.0, 0.285, 24.5),
            (293.15, 980.0, 1110.0, 205.0, 0.290, 44.5),
            (500.0, 880.0, 1020.0, 190.0, 0.296, 41.2),
            (750.0, 590.0, 720.0, 165.0, 0.305, 36.5),
            (950.0, 210.0, 295.0, 135.0, 0.315, 31.8),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.MARAGING_STEEL_C300,
        name="Maraging Steel C300 (18Ni300 Ultra-High Strength)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=8000.0,
        cte_mean_per_K=10.3e-6,
        max_service_temp_K=750.0,
        cryo_ductile_transition_K=110.0,
        source="MIL-S-46850 / Vascomax C300 aerospace casing & bolt ultra-high strength curve.",
        points=(
            (77.0, 2150.0, 2280.0, 198.0, 0.295, 17.5),
            (293.15, 1930.0, 2010.0, 190.0, 0.300, 25.2),
            (550.0, 1690.0, 1780.0, 176.0, 0.306, 27.1),
            (800.0, 1050.0, 1180.0, 152.0, 0.315, 28.9),
            (1000.0, 310.0, 420.0, 126.0, 0.325, 30.6),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.CUCRZR_INCONEL625_BIMETALLIC,
        name="CuCrZr Inner Liner / Inconel 625 Structural Jacket (Bimetallic)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=8680.0,
        cte_mean_per_K=14.8e-6,
        max_service_temp_K=1200.0,
        cryo_ductile_transition_K=20.0,
        source="Copper-alloy hot-wall liner (k~295 W/mK bonded) + Inconel 625 outer jacket.",
        points=(
            (77.0, 540.0, 960.0, 176.0, 0.295, 310.0),
            (293.15, 440.0, 820.0, 168.0, 0.300, 295.0),
            (600.0, 390.0, 740.0, 154.0, 0.308, 265.0),
            (900.0, 345.0, 640.0, 138.0, 0.316, 228.0),
            (1200.0, 155.0, 240.0, 114.0, 0.326, 185.0),
            (1400.0, 65.0, 105.0, 92.0, 0.335, 145.0),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.AL6061_SIC_MMC,
        name="Al 6061 / SiC Particulate Metal Matrix Composite (25% SiC)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=2840.0,
        cte_mean_per_K=16.2e-6,
        max_service_temp_K=590.0,
        cryo_ductile_transition_K=20.0,
        source="DWA Aluminum Composites / Materion Al-SiC MMC high-specific-stiffness curves.",
        points=(
            (77.0, 425.0, 510.0, 118.0, 0.290, 182.0),
            (293.15, 385.0, 455.0, 112.0, 0.295, 175.0),
            (450.0, 320.0, 385.0, 104.0, 0.302, 168.0),
            (600.0, 145.0, 185.0, 92.0, 0.310, 159.0),
            (750.0, 48.0, 68.0, 76.0, 0.320, 148.0),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.TI6AL4V_AL_CLAD,
        name="Ti-6Al-4V Structural Shell / Aluminum Thermal Cladding",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=4150.0,
        cte_mean_per_K=9.6e-6,
        max_service_temp_K=780.0,
        cryo_ductile_transition_K=20.0,
        source="MMPDS Ti-6Al-4V ELI + AA1100 diffusion-bonded cladding composite.",
        points=(
            (77.0, 1280.0, 1390.0, 119.0, 0.335, 38.0),
            (293.15, 860.0, 950.0, 110.0, 0.340, 42.0),
            (550.0, 670.0, 765.0, 98.0, 0.345, 44.5),
            (750.0, 485.0, 575.0, 84.0, 0.352, 46.8),
            (900.0, 215.0, 290.0, 68.0, 0.360, 48.5),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.CARBON_OVERWRAPPED_SS316L,
        name="Carbon/Epoxy Filament-Overwrapped SS 316L Pressure Liner (COPV)",
        category="metal",
        is_brittle=False,
        reference_temp_K=293.15,
        reference_density_kg_m3=2650.0,
        cte_mean_per_K=6.4e-6,
        max_service_temp_K=450.0,
        cryo_ductile_transition_K=20.0,
        is_orthotropic=True,
        e_hoop_ratio=1.45,
        e_axial_ratio=0.48,
        e_radial_ratio=0.25,
        g_rt_ratio=0.14,
        source="T700S Carbon/Epoxy hoop overwrap on thin SS-316L metallic liner (orthotropic).",
        points=(
            (77.0, 1080.0, 1450.0, 118.0, 0.280, 7.2),
            (293.15, 960.0, 1320.0, 112.0, 0.285, 8.6),
            (420.0, 810.0, 1140.0, 101.0, 0.292, 9.5),
            (550.0, 420.0, 640.0, 78.0, 0.305, 10.4),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.INCONEL_625,
        name="Inconel 625 (annealed, Grade 1)",
        category="metal",
        is_brittle=False,
        reference_temp_K=294.15,
        reference_density_kg_m3=8440.0,
        cte_mean_per_K=12.8e-6,
        max_service_temp_K=1255.15,
        source=(
            "Special Metals INCONEL 625 datasheet (SMC-063): short-time tensile, dynamic "
            "modulus, Poisson ratio and conductivity vs temperature. 200 K strength held "
            "at RT (conservative)."
        ),
        points=(
            (200.0, 490.0, 930.0, 211.0, 0.276, 8.6),
            (294.15, 490.0, 930.0, 207.5, 0.278, 9.8),
            (366.15, 470.0, 905.0, 204.1, 0.280, 10.8),
            (477.15, 440.0, 870.0, 197.9, 0.286, 12.5),
            (589.15, 420.0, 850.0, 191.7, 0.290, 14.1),
            (700.15, 410.0, 840.0, 185.5, 0.295, 15.7),
            (811.15, 400.0, 830.0, 178.6, 0.305, 17.5),
            (922.15, 400.0, 800.0, 170.3, 0.315, 19.0),
            (1033.15, 380.0, 550.0, 160.6, 0.324, 20.8),
            (1144.15, 270.0, 310.0, 147.5, 0.333, 22.8),
            (1255.15, 130.0, 150.0, 135.0, 0.340, 25.2),
        ),
    ),
    _MaterialSeed(
        material_id=MaterialId.ISOMOLDED_GRAPHITE,
        name="Isomolded fine-grain graphite (IG-11 / 2020 class)",
        category="nonmetal",
        is_brittle=True,
        reference_temp_K=293.15,
        reference_density_kg_m3=1770.0,
        cte_mean_per_K=4.5e-6,
        max_service_temp_K=3000.0,  # Non-oxidizing; oxidation/erosion modeled separately.
        source=(
            "Toyo Tanso IG-11 / Mersen 2020 typical datasheet values; strength and modulus "
            "rise with temperature per ATJ/IG-series literature. Brittle: yield_strength_Pa "
            "is set equal to ultimate tensile strength (no plastic yield)."
        ),
        points=(
            (200.0, 25.0, 25.0, 9.8, 0.15, 120.0),
            (293.15, 25.0, 25.0, 9.8, 0.15, 120.0),
            (773.15, 27.0, 27.0, 10.3, 0.15, 80.0),
            (1273.15, 30.0, 30.0, 10.8, 0.16, 60.0),
            (1773.15, 33.0, 33.0, 11.5, 0.16, 48.0),
            (2273.15, 37.0, 37.0, 12.3, 0.17, 40.0),
            (2773.15, 40.0, 40.0, 12.5, 0.17, 35.0),
        ),
    ),
)

PROPELLANT_SEEDS: Final[tuple[_PropellantSeed, ...]] = (
    _PropellantSeed(
        propellant_id=PropellantId.KNSO,
        name="KNSO (KNSB) 65/35 KNO3/Sorbitol",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1841.0,
        c_star_ideal_m_s=908.0,
        gamma=1.137,
        flame_temp_K=1600.0,
        molar_mass_g_mol=39.90,
        eta_c_star=0.95,
        eta_nozzle=0.85,
        density_ratio=0.95,
        condensed_phase_fraction=0.435,
        nominal_regime_index=3,  # 3.79-7.03 MPa: typical amateur design band.
        regimes=(
            (0.101, 0.807, 10.708, 0.625),
            (0.807, 1.503, 8.763, -0.314),
            (1.503, 3.792, 7.852, -0.013),
            (3.792, 7.033, 3.907, 0.535),
            (7.033, 10.670, 9.653, 0.064),
        ),
        source=(
            "R. Nakka, Experimental Rocketry: PROPEP thermochemistry at 6.89 MPa (1000 psia); "
            "strand-burner burn-rate regimes. Efficiencies: Nakka SRM design defaults."
        ),
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNSB,
        name="KNSB 65/35 KNO3/Sorbitol",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1841.0,
        c_star_ideal_m_s=908.0,
        gamma=1.137,
        flame_temp_K=1600.0,
        molar_mass_g_mol=39.90,
        eta_c_star=0.95,
        eta_nozzle=0.85,
        density_ratio=0.95,
        condensed_phase_fraction=0.435,
        nominal_regime_index=3,
        regimes=(
            (0.101, 0.807, 10.708, 0.625),
            (0.807, 1.503, 8.763, -0.314),
            (1.503, 3.792, 7.852, -0.013),
            (3.792, 7.033, 3.907, 0.535),
            (7.033, 10.670, 9.653, 0.064),
        ),
        source=(
            "R. Nakka, Experimental Rocketry KNSB 65/35 PROPEP equilibrium & strand-burner fit."
        ),
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNDX,
        name="KNDX 65/35 KNO3/Dextrose",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1879.0,
        c_star_ideal_m_s=912.0,
        gamma=1.131,
        flame_temp_K=1710.0,
        molar_mass_g_mol=42.39,
        eta_c_star=0.95,
        eta_nozzle=0.85,
        density_ratio=0.95,
        condensed_phase_fraction=0.438,
        nominal_regime_index=2,  # 2.57-5.93 MPa: typical amateur design band.
        regimes=(
            (0.103, 0.779, 8.875, 0.619),
            (0.779, 2.572, 7.553, -0.009),
            (2.572, 5.930, 3.841, 0.688),
            (5.930, 8.502, 17.20, -0.148),
            (8.502, 11.20, 4.775, 0.442),
        ),
        source=(
            "R. Nakka, Experimental Rocketry: PROPEP thermochemistry at 6.89 MPa (1000 psia); "
            "strand-burner burn-rate regimes. Efficiencies: Nakka SRM design defaults."
        ),
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNSU,
        name="KNSU 65/35 KNO3/Sucrose",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1890.0,
        c_star_ideal_m_s=947.0,
        gamma=1.133,
        flame_temp_K=1623.0,
        molar_mass_g_mol=37.30,
        eta_c_star=0.94,
        eta_nozzle=0.85,
        density_ratio=0.94,
        condensed_phase_fraction=0.435,
        nominal_regime_index=1,
        regimes=(
            (0.100, 1.500, 8.2600, 0.42),
            (1.500, 4.500, 8.9577, 0.22),
            (4.500, 7.500, 4.7627, 0.64),
            (7.500, 11.500, 9.4487, 0.30),
        ),
        source="R. Nakka KNSU 65/35 KNO3/Sucrose PROPEP & Saint-Robert piecewise tables.",
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNER,
        name="KNER 65/35 KNO3/Erythritol",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1820.0,
        c_star_ideal_m_s=885.0,
        gamma=1.138,
        flame_temp_K=1520.0,
        molar_mass_g_mol=39.87,
        eta_c_star=0.94,
        eta_nozzle=0.85,
        density_ratio=0.95,
        condensed_phase_fraction=0.440,
        nominal_regime_index=1,
        regimes=(
            (0.100, 2.500, 4.8000, 0.38),
            (2.500, 6.500, 4.0702, 0.56),
            (6.500, 11.500, 8.6055, 0.16),
        ),
        source="Nakka/R-Candy KNER 65/35 KNO3/Erythritol PROPEP equilibrium & burn-rate data.",
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNMN,
        name="KNMN 65/35 KNO3/Mannitol",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1845.0,
        c_star_ideal_m_s=902.0,
        gamma=1.137,
        flame_temp_K=1580.0,
        molar_mass_g_mol=39.92,
        eta_c_star=0.945,
        eta_nozzle=0.85,
        density_ratio=0.95,
        condensed_phase_fraction=0.435,
        nominal_regime_index=1,
        regimes=(
            (0.100, 2.500, 5.2000, 0.40),
            (2.500, 6.800, 4.4093, 0.58),
            (6.800, 11.500, 9.4924, 0.18),
        ),
        source="KNMN 65/35 KNO3/Mannitol PROPEP thermochemical & strand-burner model.",
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNFR,
        name="KNFR 65/35 KNO3/Fructose",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1860.0,
        c_star_ideal_m_s=910.0,
        gamma=1.134,
        flame_temp_K=1640.0,
        molar_mass_g_mol=40.80,
        eta_c_star=0.945,
        eta_nozzle=0.855,
        density_ratio=0.94,
        condensed_phase_fraction=0.432,
        nominal_regime_index=1,
        regimes=(
            (0.100, 2.200, 6.1000, 0.35),
            (2.200, 6.500, 5.2101, 0.55),
            (6.500, 11.500, 10.4141, 0.18),
        ),
        source="KNFR 65/35 KNO3/Fructose PROPEP equilibrium & burn-rate regimes.",
    ),
    _PropellantSeed(
        propellant_id=PropellantId.KNPSB,
        name="KNPSB 35/30/35 KNO3/KClO4/Sorbitol (Perchlorate-Boosted)",
        oxidizer_mass_fraction=0.65,
        density_kg_m3=1920.0,
        c_star_ideal_m_s=1000.0,
        gamma=1.148,
        flame_temp_K=1783.0,
        molar_mass_g_mol=36.39,
        eta_c_star=0.96,
        eta_nozzle=0.905,
        density_ratio=0.95,
        condensed_phase_fraction=0.258,
        nominal_regime_index=1,
        regimes=(
            (0.100, 2.000, 7.4000, 0.44),
            (2.000, 6.500, 6.8094, 0.56),
            (6.500, 11.500, 12.8676, 0.22),
        ),
        source=(
            "KNPSB 35/30/35 KNO3/KClO4/Sorbitol (MW=36.39 g/mol, X_condensed=0.258 reduced "
            "two-phase slag loss, PROPEP @ 6.89 MPa)."
        ),
    ),
)


@dataclass(frozen=True)
class _BipropellantSeed:
    pair_id: PropellantPairId
    name: str
    regime: PropulsionRegime
    oxidizer_name: str
    fuel_name: str
    of_nominal: float
    oxidizer_density_kg_m3: float
    fuel_density_kg_m3: float
    coolant_cp_J_kgK: float
    coolant_k_W_mK: float
    coolant_mu_Pa_s: float
    coolant_t_boil_1bar_K: float
    coolant_t_crit_K: float
    coolant_p_crit_Pa: float
    hybrid_a_ox: float
    hybrid_n_ox: float
    eta_c_star: float
    eta_nozzle: float
    # Tuple of (of_ratio, gamma, flame_temp_K, molar_mass_g_mol)
    points: tuple[tuple[float, float, float, float], ...]
    source: str


def _ideal_c_star_from_gas(gamma: float, T_K: float, M_g_mol: float) -> float:
    m_kg_mol = M_g_mol * _G_MOL_TO_KG_MOL
    vandenkerckhove = math.sqrt(gamma) * math.pow(
        2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )
    return math.sqrt(R_UNIVERSAL_J_molK * T_K / m_kg_mol) / vandenkerckhove


BIPROPELLANT_SEEDS: Final[tuple[_BipropellantSeed, ...]] = (
    _BipropellantSeed(
        pair_id=PropellantPairId.LOX_ETHANOL_E100,
        name="LOX / Ethanol E100 (Cryogenic Bipropellant)",
        regime=PropulsionRegime.LIQUID_REGEN,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="Anhydrous Ethanol (C2H5OH)",
        of_nominal=1.6,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=789.0,
        coolant_cp_J_kgK=2650.0,
        coolant_k_W_mK=0.165,
        coolant_mu_Pa_s=9.2e-4,
        coolant_t_boil_1bar_K=351.5,
        coolant_t_crit_K=514.0,
        coolant_p_crit_Pa=6.14e6,
        hybrid_a_ox=0.0,
        hybrid_n_ox=0.0,
        eta_c_star=0.94,
        eta_nozzle=0.95,
        points=(
            (1.2, 1.230, 2860.0, 19.6),
            (1.5, 1.212, 3210.0, 21.1),
            (1.8, 1.202, 3335.0, 22.1),
            (2.0, 1.196, 3360.0, 22.8),
            (2.2, 1.192, 3325.0, 23.6),
            (2.5, 1.190, 3230.0, 24.7),
            (2.8, 1.192, 3120.0, 25.6),
            (3.1, 1.195, 3015.0, 26.4),
            (3.5, 1.198, 2890.0, 27.3),
        ),
        source="RocketCEA / Cantera GRI-C2H5OH equilibrium grid @ Pc = 5.0 MPa (O/F 1.2-3.5).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.LOX_RP1,
        name="LOX / RP-1 (Kerosene Bipropellant)",
        regime=PropulsionRegime.LIQUID_REGEN,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="RP-1 Rocket Kerosene",
        of_nominal=2.4,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=810.0,
        coolant_cp_J_kgK=2150.0,
        coolant_k_W_mK=0.135,
        coolant_mu_Pa_s=1.4e-3,
        coolant_t_boil_1bar_K=489.0,
        coolant_t_crit_K=680.0,
        coolant_p_crit_Pa=2.17e6,
        hybrid_a_ox=0.0,
        hybrid_n_ox=0.0,
        eta_c_star=0.95,
        eta_nozzle=0.96,
        points=(
            (1.2, 1.240, 2450.0, 17.8),
            (1.5, 1.225, 2940.0, 19.3),
            (1.8, 1.212, 3310.0, 20.6),
            (2.0, 1.206, 3455.0, 21.3),
            (2.2, 1.202, 3535.0, 21.9),
            (2.5, 1.200, 3585.0, 22.8),
            (2.8, 1.198, 3565.0, 23.8),
            (3.1, 1.198, 3505.0, 24.7),
            (3.5, 1.200, 3395.0, 25.8),
        ),
        source="RocketCEA equilibrium grid @ Pc = 5.0 MPa, Sutton Huzel RP-1 coolant table.",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.N2O_ETHANOL,
        name="N2O / Ethanol (Storable Bipropellant)",
        regime=PropulsionRegime.LIQUID_REGEN,
        oxidizer_name="Nitrous Oxide (N2O)",
        fuel_name="Anhydrous Ethanol (C2H5OH)",
        of_nominal=3.2,
        oxidizer_density_kg_m3=785.0,
        fuel_density_kg_m3=789.0,
        coolant_cp_J_kgK=2650.0,
        coolant_k_W_mK=0.165,
        coolant_mu_Pa_s=9.2e-4,
        coolant_t_boil_1bar_K=351.5,
        coolant_t_crit_K=514.0,
        coolant_p_crit_Pa=6.14e6,
        hybrid_a_ox=0.0,
        hybrid_n_ox=0.0,
        eta_c_star=0.93,
        eta_nozzle=0.94,
        points=(
            (1.2, 1.245, 2120.0, 20.4),
            (1.5, 1.235, 2360.0, 21.4),
            (1.8, 1.226, 2575.0, 22.3),
            (2.0, 1.220, 2705.0, 22.8),
            (2.2, 1.216, 2820.0, 23.3),
            (2.5, 1.210, 2945.0, 23.9),
            (2.8, 1.206, 3025.0, 24.4),
            (3.1, 1.204, 3070.0, 24.8),
            (3.5, 1.203, 3095.0, 25.2),
        ),
        source="RocketCEA / Cantera equilibrium grid @ Pc = 4.0 MPa (O/F 1.2-3.5).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.N2O_HTPB,
        name="N2O / HTPB (Classical Hybrid Motor)",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Nitrous Oxide (N2O)",
        fuel_name="HTPB Rubber Binder",
        of_nominal=2.8,
        oxidizer_density_kg_m3=785.0,
        fuel_density_kg_m3=930.0,
        coolant_cp_J_kgK=1800.0,
        coolant_k_W_mK=0.18,
        coolant_mu_Pa_s=2.0e-3,
        coolant_t_boil_1bar_K=550.0,
        coolant_t_crit_K=750.0,
        coolant_p_crit_Pa=4.0e6,
        hybrid_a_ox=1.55e-4,  # SI: m/s / (kg/(m^2 s))^0.50 -> ~1.55 mm/s @ G_ox=100
        hybrid_n_ox=0.50,
        eta_c_star=0.91,
        eta_nozzle=0.93,
        points=(
            (1.2, 1.255, 2280.0, 20.6),
            (1.5, 1.242, 2495.0, 21.3),
            (1.8, 1.230, 2680.0, 22.0),
            (2.0, 1.224, 2790.0, 22.4),
            (2.2, 1.219, 2885.0, 22.9),
            (2.5, 1.214, 2995.0, 23.4),
            (2.8, 1.210, 3075.0, 23.9),
            (3.1, 1.207, 3125.0, 24.3),
            (3.5, 1.205, 3165.0, 24.7),
        ),
        source="Stanford / Utah State N2O-HTPB Marxman regression & CEA grid (O/F 1.2-3.5).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.N2O_PARAFFIN,
        name="N2O / Paraffin Wax (Liquefying High-Regression Hybrid)",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Nitrous Oxide (N2O)",
        fuel_name="Microcrystalline Paraffin Wax (C32H66)",
        of_nominal=2.8,
        oxidizer_density_kg_m3=785.0,
        fuel_density_kg_m3=900.0,
        coolant_cp_J_kgK=2100.0,
        coolant_k_W_mK=0.22,
        coolant_mu_Pa_s=2.0e-3,
        coolant_t_boil_1bar_K=600.0,
        coolant_t_crit_K=800.0,
        coolant_p_crit_Pa=3.5e6,
        hybrid_a_ox=4.20e-4,  # SI: entrainment-enhanced ~2.7x higher regression
        hybrid_n_ox=0.58,
        eta_c_star=0.90,
        eta_nozzle=0.93,
        points=(
            (1.2, 1.252, 2310.0, 20.3),
            (1.5, 1.240, 2530.0, 21.0),
            (1.8, 1.228, 2715.0, 21.7),
            (2.0, 1.222, 2825.0, 22.2),
            (2.2, 1.217, 2920.0, 22.6),
            (2.5, 1.212, 3030.0, 23.2),
            (2.8, 1.209, 3105.0, 23.7),
            (3.1, 1.206, 3155.0, 24.1),
            (3.5, 1.204, 3190.0, 24.5),
        ),
        source="Karabeyoglu liquefying paraffin N2O correlation & RocketCEA equilibrium grid.",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.LOX_KEROSENE,
        name="LOX / Kerosene (Kerolox High-Pc Cycle)",
        regime=PropulsionRegime.LIQUID_REGEN,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="RP-1 Rocket Kerosene",
        of_nominal=2.56,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=810.0,
        coolant_cp_J_kgK=2150.0,
        coolant_k_W_mK=0.135,
        coolant_mu_Pa_s=1.4e-3,
        coolant_t_boil_1bar_K=489.0,
        coolant_t_crit_K=680.0,
        coolant_p_crit_Pa=2.17e6,
        hybrid_a_ox=0.0,
        hybrid_n_ox=0.0,
        eta_c_star=0.96,
        eta_nozzle=0.96,
        points=(
            (1.6, 1.260, 3120.0, 19.8),
            (2.0, 1.250, 3490.0, 21.1),
            (2.4, 1.242, 3650.0, 22.4),
            (2.56, 1.240, 3670.0, 23.0),
            (2.8, 1.236, 3625.0, 23.9),
            (3.1, 1.233, 3530.0, 24.8),
            (3.4, 1.231, 3410.0, 25.6),
        ),
        source="RocketCEA Kerolox equilibrium grid @ Pc = 10-20 MPa (O/F=2.56 vac Isp ~340 s).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.LOX_METHANE,
        name="LOX / LCH4 (Methalox Full-Flow Cryogenic)",
        regime=PropulsionRegime.LIQUID_REGEN,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="Liquid Methane (LCH4)",
        of_nominal=3.50,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=422.0,
        coolant_cp_J_kgK=3480.0,
        coolant_k_W_mK=0.190,
        coolant_mu_Pa_s=1.18e-4,
        coolant_t_boil_1bar_K=111.7,
        coolant_t_crit_K=190.6,
        coolant_p_crit_Pa=4.60e6,
        hybrid_a_ox=0.0,
        hybrid_n_ox=0.0,
        eta_c_star=0.97,
        eta_nozzle=0.97,
        points=(
            (2.4, 1.245, 3180.0, 17.5),
            (2.8, 1.234, 3380.0, 18.6),
            (3.2, 1.225, 3510.0, 19.7),
            (3.5, 1.220, 3550.0, 20.6),
            (3.8, 1.216, 3515.0, 21.4),
            (4.2, 1.212, 3420.0, 22.3),
        ),
        source="RocketCEA Methalox equilibrium grid (nominal O/F=3.50, Tc=3550 K, vac Isp ~380 s).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.HYBRID_LOX_HTPB,
        name="LOX / HTPB (Cryogenic Oxidizer Hybrid)",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="HTPB Rubber Binder",
        of_nominal=2.2,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=930.0,
        coolant_cp_J_kgK=1700.0,
        coolant_k_W_mK=0.15,
        coolant_mu_Pa_s=2.0e-4,
        coolant_t_boil_1bar_K=115.0,
        coolant_t_crit_K=180.0,
        coolant_p_crit_Pa=5.04e6,
        hybrid_a_ox=1.95e-4,
        hybrid_n_ox=0.52,
        eta_c_star=0.93,
        eta_nozzle=0.94,
        points=(
            (1.4, 1.250, 2890.0, 18.8),
            (1.8, 1.236, 3260.0, 20.3),
            (2.2, 1.225, 3480.0, 21.8),
            (2.6, 1.220, 3510.0, 23.0),
            (3.2, 1.218, 3390.0, 24.4),
        ),
        source="LOX/HTPB hybrid regression & CEA equilibrium grid (O/F 1.4-3.2).",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
        name="LOX / Paraffin Wax (Liquefying Cryogenic Hybrid)",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="Microcrystalline Paraffin Wax",
        of_nominal=2.5,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=900.0,
        coolant_cp_J_kgK=1700.0,
        coolant_k_W_mK=0.15,
        coolant_mu_Pa_s=2.0e-4,
        coolant_t_boil_1bar_K=115.0,
        coolant_t_crit_K=180.0,
        coolant_p_crit_Pa=5.04e6,
        hybrid_a_ox=5.10e-4,
        hybrid_n_ox=0.60,
        eta_c_star=0.92,
        eta_nozzle=0.94,
        points=(
            (1.5, 1.245, 2960.0, 18.6),
            (2.0, 1.230, 3360.0, 20.4),
            (2.5, 1.222, 3540.0, 22.0),
            (3.0, 1.218, 3500.0, 23.4),
            (3.5, 1.215, 3360.0, 24.6),
        ),
        source="SPG / Stanford LOX-Paraffin liquefying hybrid entrainment correlation.",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.HYBRID_LOX_METHANE_SOLID,
        name="LOX / Solid Cryogenic Methane Hybrid",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="Cryogenic Solid Methane Grain (CH4)",
        of_nominal=3.4,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=495.0,
        coolant_cp_J_kgK=1700.0,
        coolant_k_W_mK=0.15,
        coolant_mu_Pa_s=2.0e-4,
        coolant_t_boil_1bar_K=115.0,
        coolant_t_crit_K=180.0,
        coolant_p_crit_Pa=5.04e6,
        hybrid_a_ox=4.60e-4,
        hybrid_n_ox=0.58,
        eta_c_star=0.95,
        eta_nozzle=0.95,
        points=(
            (2.4, 1.240, 3150.0, 17.6),
            (3.0, 1.228, 3440.0, 19.2),
            (3.4, 1.220, 3530.0, 20.4),
            (3.8, 1.216, 3495.0, 21.4),
            (4.2, 1.212, 3390.0, 22.3),
        ),
        source="Cryogenic solid CH4 / LOX hybrid thermochemical & vapor-blowing regression model.",
    ),
    _BipropellantSeed(
        pair_id=PropellantPairId.HYBRID_LOX_KEROSENE_GEL,
        name="LOX / Gelled Kerosene Thixotropic Hybrid",
        regime=PropulsionRegime.HYBRID,
        oxidizer_name="Liquid Oxygen (LOX)",
        fuel_name="Gelled RP-1 / Polymer Matrix",
        of_nominal=2.5,
        oxidizer_density_kg_m3=1141.0,
        fuel_density_kg_m3=835.0,
        coolant_cp_J_kgK=1700.0,
        coolant_k_W_mK=0.15,
        coolant_mu_Pa_s=2.0e-4,
        coolant_t_boil_1bar_K=115.0,
        coolant_t_crit_K=180.0,
        coolant_p_crit_Pa=5.04e6,
        hybrid_a_ox=3.10e-4,
        hybrid_n_ox=0.56,
        eta_c_star=0.94,
        eta_nozzle=0.95,
        points=(
            (1.6, 1.255, 3080.0, 19.7),
            (2.1, 1.244, 3470.0, 21.4),
            (2.5, 1.238, 3620.0, 22.8),
            (2.9, 1.233, 3550.0, 24.0),
            (3.4, 1.230, 3380.0, 25.3),
        ),
        source="LOX / Gelled-Kerosene thixotropic hybrid fuel matrix & CEA grid.",
    ),
)


def _burn_coeff_to_si(a_mm_s_MPa: float, n: float) -> float:
    """Convert ``a`` from mm/(s*MPa^n) to m/(s*Pa^n).

    ``r = a_mm * (P/1 MPa)^n * 1e-3 = (a_mm * 1e-3 * 1e6^-n) * P_Pa^n``.
    """
    return a_mm_s_MPa * _MM_TO_M * math.pow(_MPA_TO_PA, -n)


# --------------------------------------------------------------------------- #
# Connection / path handling
# --------------------------------------------------------------------------- #
def resolve_db_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the database path: explicit argument > ``$CEM_PROPULSION_DB`` > default."""
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    env = os.environ.get(DB_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_DB_PATH


def connect(
    db_path: str | os.PathLike[str] | None = None, *, read_only: bool = True
) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced and ``sqlite3.Row`` rows."""
    path = resolve_db_path(db_path)
    if read_only:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _seed(conn: sqlite3.Connection) -> None:
    for m in MATERIAL_SEEDS:
        temps = [p[0] for p in m.points]
        conn.execute(
            "INSERT INTO materials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                m.material_id.value,
                m.name,
                m.category,
                int(m.is_brittle),
                m.reference_temp_K,
                m.reference_density_kg_m3,
                m.cte_mean_per_K,
                m.max_service_temp_K,
                m.cryo_ductile_transition_K,
                int(m.is_orthotropic),
                m.e_hoop_ratio,
                m.e_axial_ratio,
                m.e_radial_ratio,
                m.g_rt_ratio,
                m.source,
            ),
        )
        if temps != sorted(temps):
            raise PropertyDatabaseError(f"{m.material_id}: seed temperatures must be ascending")
        conn.executemany(
            "INSERT INTO material_properties VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    m.material_id.value,
                    T_K,
                    ys_MPa * _MPA_TO_PA,
                    uts_MPa * _MPA_TO_PA,
                    E_GPa * _GPA_TO_PA,
                    nu,
                    k,
                    m.density_at(T_K),
                )
                for (T_K, ys_MPa, uts_MPa, E_GPa, nu, k) in m.points
            ],
        )
        conn.executemany(
            "INSERT INTO material_thermal_properties VALUES (?, ?, ?, ?)",
            [
                (m.material_id.value, T_K, alpha_per_K, cp_J_kgK)
                for (T_K, alpha_per_K, cp_J_kgK) in MATERIAL_THERMAL_SEEDS[m.material_id]
            ],
        )

    for p in PROPELLANT_SEEDS:
        nom_lo, nom_hi, nom_a, nom_n = p.regimes[p.nominal_regime_index]
        conn.execute(
            "INSERT INTO propellants VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                p.propellant_id.value,
                p.name,
                p.oxidizer_mass_fraction,
                _burn_coeff_to_si(nom_a, nom_n),
                nom_n,
                nom_lo * _MPA_TO_PA,
                nom_hi * _MPA_TO_PA,
                p.density_kg_m3,
                p.c_star_ideal_m_s,
                p.gamma,
                p.flame_temp_K,
                p.molar_mass_g_mol * _G_MOL_TO_KG_MOL,
                p.eta_c_star,
                p.eta_nozzle,
                p.density_ratio,
                p.condensed_phase_fraction,
                p.source,
            ),
        )
        conn.executemany(
            "INSERT INTO propellant_burn_rate_regimes VALUES (?, ?, ?, ?, ?)",
            [
                (
                    p.propellant_id.value,
                    lo * _MPA_TO_PA,
                    hi * _MPA_TO_PA,
                    _burn_coeff_to_si(a, n),
                    n,
                )
                for (lo, hi, a, n) in p.regimes
            ],
        )

    for bp in BIPROPELLANT_SEEDS:
        ofs = [pt[0] for pt in bp.points]
        if ofs != sorted(ofs):
            raise PropertyDatabaseError(f"{bp.pair_id}: O/F grid must be ascending")
        conn.execute(
            "INSERT INTO bipropellant_pairs VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                bp.pair_id.value,
                bp.name,
                bp.regime.value,
                bp.oxidizer_name,
                bp.fuel_name,
                ofs[0],
                ofs[-1],
                bp.of_nominal,
                bp.oxidizer_density_kg_m3,
                bp.fuel_density_kg_m3,
                bp.coolant_cp_J_kgK,
                bp.coolant_k_W_mK,
                bp.coolant_mu_Pa_s,
                bp.coolant_t_boil_1bar_K,
                bp.coolant_t_crit_K,
                bp.coolant_p_crit_Pa,
                bp.hybrid_a_ox,
                bp.hybrid_n_ox,
                bp.eta_c_star,
                bp.eta_nozzle,
                bp.source,
            ),
        )
        conn.executemany(
            "INSERT INTO bipropellant_thermochem VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    bp.pair_id.value,
                    of_r,
                    _ideal_c_star_from_gas(gamma_val, tc_val, mw_g),
                    gamma_val,
                    tc_val,
                    mw_g * _G_MOL_TO_KG_MOL,
                )
                for (of_r, gamma_val, tc_val, mw_g) in bp.points
            ],
        )


def build_database(db_path: str | os.PathLike[str] | None = None) -> Path:
    """(Re)build and seed the database deterministically; returns its path.

    The database is written to a sibling temporary file and atomically moved
    into place, so readers never observe a partially seeded file. An existing
    file that is *not* a cem-propulsion database is never overwritten.
    """
    path = resolve_db_path(db_path)
    _assert_owned_or_absent(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)

    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.executescript(SCHEMA_SQL)
            _seed(conn)
            conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise PropertyDatabaseError(f"Foreign-key violations after seeding: {violations}")
    except BaseException:
        conn.close()
        tmp.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp, path)
    clear_cache()
    return path


def _read_header(path: Path) -> tuple[int, int]:
    """Return ``(application_id, user_version)`` of an existing SQLite file."""
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        app_id = int(conn.execute("PRAGMA application_id").fetchone()[0])
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()
    return app_id, version


def _assert_owned_or_absent(path: Path) -> None:
    if not path.exists():
        return
    try:
        app_id, _ = _read_header(path)
    except sqlite3.DatabaseError as exc:
        raise PropertyDatabaseError(
            f"{path} exists but is not a readable SQLite database; refusing to overwrite"
        ) from exc
    if app_id != APPLICATION_ID:
        raise PropertyDatabaseError(
            f"{path} is not a cem-propulsion database (application_id={app_id:#x}); "
            "refusing to overwrite"
        )


def ensure_database(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Build the database if it is missing or has an outdated schema version."""
    path = resolve_db_path(db_path)
    if not path.exists():
        return build_database(path)
    _assert_owned_or_absent(path)
    _, version = _read_header(path)
    if version != SCHEMA_VERSION:
        return build_database(path)
    return path


# --------------------------------------------------------------------------- #
# In-memory snapshot (immutable, cached per file identity)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _Snapshot:
    materials: Mapping[MaterialId, MaterialInfo]
    material_tables: Mapping[MaterialId, tuple[MaterialProperties, ...]]
    material_temps: Mapping[MaterialId, tuple[float, ...]]
    propellants: Mapping[PropellantId, PropellantProperties]
    regimes: Mapping[PropellantId, tuple[BurnRateRegime, ...]]
    bipropellant_pairs: Mapping[PropellantPairId, BipropellantPairInfo]
    bipropellant_tables: Mapping[PropellantPairId, tuple[BipropellantThermochem, ...]]
    bipropellant_ofs: Mapping[PropellantPairId, tuple[float, ...]]


@functools.lru_cache(maxsize=8)
def _load_snapshot(path_str: str, _mtime_ns: int, _size: int) -> _Snapshot:
    conn = connect(path_str, read_only=True)
    try:
        thermal_lookup: dict[tuple[str, float], tuple[float, float]] = {}
        has_thermal_tbl = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='material_thermal_properties'"
            ).fetchone()
            is not None
        )
        if has_thermal_tbl:
            for tr in conn.execute("SELECT * FROM material_thermal_properties"):
                thermal_lookup[(str(tr["material_id"]), float(tr["T_K"]))] = (
                    float(tr["thermal_expansion_per_K"]),
                    float(tr["specific_heat_J_kgK"]),
                )

        tables: dict[MaterialId, list[MaterialProperties]] = {}
        for r in conn.execute("SELECT * FROM material_properties ORDER BY material_id, T_K"):
            mid = MaterialId(r["material_id"])
            t_val = float(r["T_K"])
            alpha_val, cp_val = thermal_lookup.get((mid.value, t_val), (0.0, 0.0))
            tables.setdefault(mid, []).append(
                MaterialProperties(
                    material_id=mid,
                    T_K=t_val,
                    yield_strength_Pa=r["yield_strength_Pa"],
                    ultimate_strength_Pa=r["ultimate_strength_Pa"],
                    youngs_modulus_Pa=r["youngs_modulus_Pa"],
                    poisson_ratio=r["poisson_ratio"],
                    thermal_conductivity_W_mK=r["thermal_conductivity_W_mK"],
                    density_kg_m3=r["density_kg_m3"],
                    thermal_expansion_per_K=alpha_val,
                    specific_heat_J_kgK=cp_val,
                )
            )
        frozen_tables = {mid: tuple(rows) for mid, rows in tables.items()}

        materials: dict[MaterialId, MaterialInfo] = {}
        for r in conn.execute("SELECT * FROM materials ORDER BY material_id"):
            mid = MaterialId(r["material_id"])
            rows = frozen_tables.get(mid, ())
            if not rows:
                raise PropertyDatabaseError(f"Material {mid} has no property rows")
            materials[mid] = MaterialInfo(
                material_id=mid,
                name=r["name"],
                category=r["category"],
                is_brittle=bool(r["is_brittle"]),
                reference_temp_K=r["reference_temp_K"],
                reference_density_kg_m3=r["reference_density_kg_m3"],
                cte_mean_per_K=r["cte_mean_per_K"],
                max_service_temp_K=r["max_service_temp_K"],
                T_min_K=rows[0].T_K,
                T_max_K=rows[-1].T_K,
                source=r["source"],
                cryo_ductile_transition_K=float(r["cryo_ductile_transition_K"]),
                is_orthotropic=bool(r["is_orthotropic"]),
                e_hoop_ratio=float(r["e_hoop_ratio"]),
                e_axial_ratio=float(r["e_axial_ratio"]),
                e_radial_ratio=float(r["e_radial_ratio"]),
                g_rt_ratio=float(r["g_rt_ratio"]),
            )

        propellants: dict[PropellantId, PropellantProperties] = {}
        for r in conn.execute("SELECT * FROM propellants ORDER BY propellant_id"):
            pid = PropellantId(r["propellant_id"])
            propellants[pid] = PropellantProperties(
                propellant_id=pid,
                name=r["name"],
                oxidizer_mass_fraction=r["oxidizer_mass_fraction"],
                burn_rate_coeff_a=r["burn_rate_coeff_a"],
                pressure_exponent_n=r["pressure_exponent_n"],
                nominal_P_min_Pa=r["nominal_P_min_Pa"],
                nominal_P_max_Pa=r["nominal_P_max_Pa"],
                density_kg_m3=r["density_kg_m3"],
                c_star_ideal_m_s=r["c_star_ideal_m_s"],
                gamma=r["gamma"],
                flame_temp_K=r["flame_temp_K"],
                molar_mass_kg_mol=r["molar_mass_kg_mol"],
                eta_c_star=r["eta_c_star"],
                eta_nozzle=r["eta_nozzle"],
                density_ratio=r["density_ratio"],
                source=r["source"],
                condensed_phase_fraction=float(r["condensed_phase_fraction"]),
            )

        regimes: dict[PropellantId, list[BurnRateRegime]] = {}
        for r in conn.execute(
            "SELECT * FROM propellant_burn_rate_regimes ORDER BY propellant_id, P_min_Pa"
        ):
            pid = PropellantId(r["propellant_id"])
            regimes.setdefault(pid, []).append(
                BurnRateRegime(
                    propellant_id=pid,
                    P_min_Pa=r["P_min_Pa"],
                    P_max_Pa=r["P_max_Pa"],
                    burn_rate_coeff_a=r["burn_rate_coeff_a"],
                    pressure_exponent_n=r["pressure_exponent_n"],
                )
            )

        bp_pairs: dict[PropellantPairId, BipropellantPairInfo] = {}
        for r in conn.execute("SELECT * FROM bipropellant_pairs ORDER BY pair_id"):
            bpid = PropellantPairId(r["pair_id"])
            bp_pairs[bpid] = BipropellantPairInfo(
                pair_id=bpid,
                name=str(r["name"]),
                regime=PropulsionRegime(r["regime"]),
                oxidizer_name=str(r["oxidizer_name"]),
                fuel_name=str(r["fuel_name"]),
                of_min=float(r["of_min"]),
                of_max=float(r["of_max"]),
                of_nominal=float(r["of_nominal"]),
                oxidizer_density_kg_m3=float(r["oxidizer_density_kg_m3"]),
                fuel_density_kg_m3=float(r["fuel_density_kg_m3"]),
                coolant_cp_J_kgK=float(r["coolant_cp_J_kgK"]),
                coolant_k_W_mK=float(r["coolant_k_W_mK"]),
                coolant_mu_Pa_s=float(r["coolant_mu_Pa_s"]),
                coolant_t_boil_1bar_K=float(r["coolant_t_boil_1bar_K"]),
                coolant_t_crit_K=float(r["coolant_t_crit_K"]),
                coolant_p_crit_Pa=float(r["coolant_p_crit_Pa"]),
                hybrid_a_ox=float(r["hybrid_a_ox"]),
                hybrid_n_ox=float(r["hybrid_n_ox"]),
                eta_c_star=float(r["eta_c_star"]),
                eta_nozzle=float(r["eta_nozzle"]),
                source=str(r["source"]),
            )

        bp_tables: dict[PropellantPairId, list[BipropellantThermochem]] = {}
        for r in conn.execute("SELECT * FROM bipropellant_thermochem ORDER BY pair_id, of_ratio"):
            bpid = PropellantPairId(r["pair_id"])
            bp_tables.setdefault(bpid, []).append(
                BipropellantThermochem(
                    pair_id=bpid,
                    of_ratio=float(r["of_ratio"]),
                    c_star_ideal_m_s=float(r["c_star_ideal_m_s"]),
                    gamma=float(r["gamma"]),
                    flame_temp_K=float(r["flame_temp_K"]),
                    molar_mass_kg_mol=float(r["molar_mass_kg_mol"]),
                )
            )
        frozen_bp_tables = {k: tuple(v) for k, v in bp_tables.items()}
    finally:
        conn.close()

    return _Snapshot(
        materials=MappingProxyType(materials),
        material_tables=MappingProxyType(frozen_tables),
        material_temps=MappingProxyType(
            {mid: tuple(row.T_K for row in rows) for mid, rows in frozen_tables.items()}
        ),
        propellants=MappingProxyType(propellants),
        regimes=MappingProxyType({pid: tuple(rs) for pid, rs in regimes.items()}),
        bipropellant_pairs=MappingProxyType(bp_pairs),
        bipropellant_tables=MappingProxyType(frozen_bp_tables),
        bipropellant_ofs=MappingProxyType(
            {k: tuple(row.of_ratio for row in rows) for k, rows in frozen_bp_tables.items()}
        ),
    )


def _snapshot(db_path: str | os.PathLike[str] | None) -> _Snapshot:
    path = ensure_database(db_path)
    st = path.stat()
    return _load_snapshot(str(path), st.st_mtime_ns, st.st_size)


def clear_cache() -> None:
    """Drop cached in-memory snapshots (called automatically after a rebuild)."""
    _load_snapshot.cache_clear()


# --------------------------------------------------------------------------- #
# Query API
# --------------------------------------------------------------------------- #
def _coerce_material_id(material_id: MaterialId | str, snap: _Snapshot) -> MaterialId:
    try:
        mid = MaterialId(material_id)
    except ValueError:
        raise UnknownMaterialError(f"Unknown material_id {material_id!r}") from None
    if mid not in snap.materials:
        raise UnknownMaterialError(f"Material {mid.value!r} is not present in the database")
    return mid


def _coerce_propellant_id(propellant_id: PropellantId | str, snap: _Snapshot) -> PropellantId:
    try:
        pid = PropellantId(propellant_id)
    except ValueError:
        raise UnknownPropellantError(f"Unknown propellant_id {propellant_id!r}") from None
    if pid not in snap.propellants:
        raise UnknownPropellantError(f"Propellant {pid.value!r} is not present in the database")
    return pid


def _require_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def list_materials(db_path: str | os.PathLike[str] | None = None) -> tuple[MaterialId, ...]:
    """Material identifiers present in the database (sorted)."""
    return tuple(_snapshot(db_path).materials)


def list_propellants(db_path: str | os.PathLike[str] | None = None) -> tuple[PropellantId, ...]:
    """Propellant identifiers present in the database (sorted)."""
    return tuple(_snapshot(db_path).propellants)


def get_material_info(
    material_id: MaterialId | str, *, db_path: str | os.PathLike[str] | None = None
) -> MaterialInfo:
    """Static metadata for ``material_id``, including its tabulated temperature range."""
    snap = _snapshot(db_path)
    return snap.materials[_coerce_material_id(material_id, snap)]


def check_cryogenic_embrittlement(
    material_id: MaterialId | str,
    temp_K: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[bool, str]:
    """Check whether ``temp_K`` falls below the ductile-to-brittle transition temperature.

    Returns ``(safe, diagnostic_message)``. FCC alloys (``SS_304L``, ``SS_316L``,
    ``Inconel_625``, ``Al_6061_T6``) remain tough at 77-90 K; BCC ferritic steels
    (``AISI_4130_Chromoly``, ``AISI_4340_Steel``) risk cleavage embrittlement in LOX.
    """
    t_val = _require_real(temp_K, "temp_K")
    info = get_material_info(material_id, db_path=db_path)
    if t_val < info.cryo_ductile_transition_K:
        return (
            False,
            f"CRYO_EMBRITTLEMENT_RISK: {info.material_id.value} T={t_val:.1f} K < "
            f"DBTT={info.cryo_ductile_transition_K:.1f} K",
        )
    return (
        True,
        f"CRYO_OK: {info.material_id.value} remains ductile at {t_val:.1f} K "
        f"(DBTT={info.cryo_ductile_transition_K:.1f} K)",
    )


def get_orthotropic_tensor(
    material_id: MaterialId | str,
    temp_K: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[float, float, float, float, float, float, float, float, float] | None:
    """Return cylindrical orthotropic elasticity tensor for composites or ``None``.

    Components: ``(E_r, E_theta, E_z, nu_rt, nu_rz, nu_tz, G_rt, G_rz, G_tz)``.
    """
    info = get_material_info(material_id, db_path=db_path)
    if not info.is_orthotropic:
        return None
    props = get_material_props(material_id, temp_K, db_path=db_path)
    e_base = props.youngs_modulus_Pa
    e_r = e_base * info.e_radial_ratio
    e_theta = e_base * info.e_hoop_ratio
    e_z = e_base * info.e_axial_ratio
    nu_rt = min(0.35, 0.22)
    nu_rz = min(0.35, 0.26)
    nu_tz = min(0.35, 0.16)
    g_rt = e_base * info.g_rt_ratio
    g_rz = e_base * info.g_rt_ratio
    g_tz = e_base * (info.g_rt_ratio * 1.15)
    return (e_r, e_theta, e_z, nu_rt, nu_rz, nu_tz, g_rt, g_rz, g_tz)


def material_temperature_range(
    material_id: MaterialId | str, *, db_path: str | os.PathLike[str] | None = None
) -> tuple[float, float]:
    """Inclusive tabulated temperature range ``(T_min_K, T_max_K)``."""
    info = get_material_info(material_id, db_path=db_path)
    return info.T_min_K, info.T_max_K


def get_material_property_table(
    material_id: MaterialId | str, *, db_path: str | os.PathLike[str] | None = None
) -> tuple[MaterialProperties, ...]:
    """Return all tabulated temperature-dependent rows for ``material_id`` (ascending ``T_K``)."""
    snap = _snapshot(db_path)
    return snap.material_tables[_coerce_material_id(material_id, snap)]


def get_material_props(
    material_id: MaterialId | str,
    temp_K: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> MaterialProperties:
    """Material properties at ``temp_K`` by piecewise-linear interpolation.

    Args:
        material_id: A :class:`MaterialId` or its string value.
        temp_K: Temperature [K]; must lie within the tabulated range (inclusive).
        db_path: Optional database path override.

    Returns:
        A :class:`MaterialProperties` record. Tabulated nodes are returned
        exactly; intermediate temperatures are linearly interpolated per field.

    Raises:
        UnknownMaterialError: ``material_id`` is not in the database.
        TemperatureOutOfRangeError: ``temp_K`` is non-finite or outside the
            tabulated range. The function never extrapolates.
        TypeError: ``temp_K`` is not a real number.
    """
    T = _require_real(temp_K, "temp_K")
    snap = _snapshot(db_path)
    mid = _coerce_material_id(material_id, snap)
    temps = snap.material_temps[mid]
    rows = snap.material_tables[mid]

    if not math.isfinite(T) or T < temps[0] or T > temps[-1]:
        raise TemperatureOutOfRangeError(
            f"{mid.value}: temp_K={T!r} outside tabulated range "
            f"[{temps[0]:.2f}, {temps[-1]:.2f}] K (extrapolation is not permitted)"
        )

    i = bisect.bisect_left(temps, T)
    if temps[i] == T:
        return rows[i]

    lo, hi = rows[i - 1], rows[i]
    w = (T - lo.T_K) / (hi.T_K - lo.T_K)

    def lerp(a: float, b: float) -> float:
        return a + w * (b - a)

    return MaterialProperties(
        material_id=mid,
        T_K=T,
        yield_strength_Pa=lerp(lo.yield_strength_Pa, hi.yield_strength_Pa),
        ultimate_strength_Pa=lerp(lo.ultimate_strength_Pa, hi.ultimate_strength_Pa),
        youngs_modulus_Pa=lerp(lo.youngs_modulus_Pa, hi.youngs_modulus_Pa),
        poisson_ratio=lerp(lo.poisson_ratio, hi.poisson_ratio),
        thermal_conductivity_W_mK=lerp(lo.thermal_conductivity_W_mK, hi.thermal_conductivity_W_mK),
        density_kg_m3=lerp(lo.density_kg_m3, hi.density_kg_m3),
        thermal_expansion_per_K=lerp(lo.thermal_expansion_per_K, hi.thermal_expansion_per_K),
        specific_heat_J_kgK=lerp(lo.specific_heat_J_kgK, hi.specific_heat_J_kgK),
    )


def get_propellant_props(
    propellant_id: PropellantId | str, *, db_path: str | os.PathLike[str] | None = None
) -> PropellantProperties:
    """Ballistic/thermochemical properties and efficiency factors for a propellant."""
    snap = _snapshot(db_path)
    return snap.propellants[_coerce_propellant_id(propellant_id, snap)]


def get_burn_rate_regimes(
    propellant_id: PropellantId | str, *, db_path: str | os.PathLike[str] | None = None
) -> tuple[BurnRateRegime, ...]:
    """All characterized burn-rate regimes, ordered by ascending pressure."""
    snap = _snapshot(db_path)
    return snap.regimes.get(_coerce_propellant_id(propellant_id, snap), ())


def get_burn_rate_regime(
    propellant_id: PropellantId | str,
    pressure_Pa: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> BurnRateRegime:
    """Burn-rate regime governing ``pressure_Pa``.

    Regimes are half-open ``[P_min, P_max)`` except the highest, which includes
    its upper bound. Falls back to the nominal law if no regimes are stored.

    Raises:
        PressureOutOfRangeError: ``pressure_Pa`` is outside the characterized range.
    """
    P = _require_real(pressure_Pa, "pressure_Pa")
    snap = _snapshot(db_path)
    pid = _coerce_propellant_id(propellant_id, snap)
    regimes: Sequence[BurnRateRegime] = snap.regimes.get(pid, ())
    if not regimes:
        prop = snap.propellants[pid]
        regimes = (
            BurnRateRegime(
                propellant_id=pid,
                P_min_Pa=prop.nominal_P_min_Pa,
                P_max_Pa=prop.nominal_P_max_Pa,
                burn_rate_coeff_a=prop.burn_rate_coeff_a,
                pressure_exponent_n=prop.pressure_exponent_n,
            ),
        )

    if not math.isfinite(P) or P < regimes[0].P_min_Pa or P > regimes[-1].P_max_Pa:
        raise PressureOutOfRangeError(
            f"{pid.value}: pressure_Pa={P!r} outside characterized range "
            f"[{regimes[0].P_min_Pa:.6g}, {regimes[-1].P_max_Pa:.6g}] Pa"
        )
    idx = bisect.bisect_right([r.P_min_Pa for r in regimes], P) - 1
    return regimes[idx]


def burn_rate_m_s(
    propellant_id: PropellantId | str,
    pressure_Pa: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> float:
    """Steady-state burn rate [m/s] at chamber pressure ``pressure_Pa`` [Pa]."""
    regime = get_burn_rate_regime(propellant_id, pressure_Pa, db_path=db_path)
    return regime.burn_rate_m_s(float(pressure_Pa))


def _coerce_pair_id(pair_id: PropellantPairId | str, snap: _Snapshot) -> PropellantPairId:
    try:
        bpid = PropellantPairId(pair_id)
    except ValueError:
        raise UnknownPropellantError(f"Unknown propellant pair_id {pair_id!r}") from None
    if bpid not in snap.bipropellant_pairs:
        raise UnknownPropellantError(f"Propellant pair {bpid.value!r} not in database")
    return bpid


def list_bipropellant_pairs(
    regime: PropulsionRegime | str | None = None,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[BipropellantPairInfo, ...]:
    """List liquid bipropellant or hybrid oxidizer/fuel pairs in the database."""
    snap = _snapshot(db_path)
    if regime is None:
        return tuple(snap.bipropellant_pairs.values())
    target_regime = PropulsionRegime(regime)
    return tuple(p for p in snap.bipropellant_pairs.values() if p.regime is target_regime)


def get_bipropellant_pair_info(
    pair_id: PropellantPairId | str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> BipropellantPairInfo:
    """Metadata and coolant/regression constants for a liquid or hybrid pair."""
    snap = _snapshot(db_path)
    return snap.bipropellant_pairs[_coerce_pair_id(pair_id, snap)]


def get_bipropellant_thermochem(
    pair_id: PropellantPairId | str,
    of_ratio: float,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> BipropellantThermochem:
    """Linearly interpolate ``c*``, ``gamma``, ``Tc``, ``M`` along the O/F table."""
    of_val = _require_real(of_ratio, "of_ratio")
    snap = _snapshot(db_path)
    bpid = _coerce_pair_id(pair_id, snap)
    ofs = snap.bipropellant_ofs[bpid]
    rows = snap.bipropellant_tables[bpid]
    if not math.isfinite(of_val) or of_val < ofs[0] or of_val > ofs[-1]:
        raise ValueError(
            f"{bpid.value}: of_ratio={of_val!r} outside tabulated range "
            f"[{ofs[0]:.2f}, {ofs[-1]:.2f}]"
        )
    idx = bisect.bisect_left(ofs, of_val)
    if ofs[idx] == of_val:
        return rows[idx]
    lo, hi = rows[idx - 1], rows[idx]
    w = (of_val - lo.of_ratio) / (hi.of_ratio - lo.of_ratio)
    return BipropellantThermochem(
        pair_id=bpid,
        of_ratio=of_val,
        c_star_ideal_m_s=lo.c_star_ideal_m_s + w * (hi.c_star_ideal_m_s - lo.c_star_ideal_m_s),
        gamma=lo.gamma + w * (hi.gamma - lo.gamma),
        flame_temp_K=lo.flame_temp_K + w * (hi.flame_temp_K - lo.flame_temp_K),
        molar_mass_kg_mol=lo.molar_mass_kg_mol + w * (hi.molar_mass_kg_mol - lo.molar_mass_kg_mol),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``cem-seed-db`` / ``python -m polecat_rt.database``."""
    parser = argparse.ArgumentParser(description="Build and seed the CEM property database.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help=f"Output path (default: ${DB_ENV_VAR} or {DEFAULT_DB_PATH}).",
    )
    args = parser.parse_args(argv)

    path = build_database(args.db_path)
    conn = connect(path)
    try:
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "materials",
                "material_properties",
                "propellants",
                "propellant_burn_rate_regimes",
            )
        }
    finally:
        conn.close()
    print(f"Seeded {path} (schema v{SCHEMA_VERSION})")
    for table, n in counts.items():
        print(f"  {table:<30} {n:>4} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
