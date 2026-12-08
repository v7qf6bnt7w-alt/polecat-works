"""Strict-SI configuration and shared-state models for the CEM propulsion engine.

Unit policy
-----------
Every physical quantity in this package is expressed in **coherent SI base or
derived units** (Pa, K, m, kg, s, N, ...). There are no unit conversions at
runtime: values entering the engine must already be SI.

The policy is enforced at three levels:

1. **Naming** - every dimensional field carries its unit as a suffix
   (``design_chamber_pressure_Pa``, ``burn_time_s``, ...).
2. **Type metadata** - every float field is declared with an ``Annotated``
   SI alias (``Pascal``, ``Meter``, ...) carrying a :class:`Unit` marker, so the
   unit is machine-readable (see :func:`field_units`). The test-suite asserts
   that suffixes and markers agree.
3. **Plausibility bounds** - fields carry physically motivated limits that
   reject the most common unit slips (MPa given as Pa, mm given as m, ...).

Floats are validated in *strict* mode: strings such as ``"5e6"`` are rejected,
``int`` is accepted (lossless promotion), and ``NaN``/``inf`` are refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

__all__ = [
    "BRITTLE_MATERIALS",
    "AerospikeResult",
    "AreaM2",
    "BallisticsResult",
    "BurnRateCoefficient",
    "CADGeometryDescriptor",
    "CasingGeometry",
    "ClosureAnalysisResult",
    "ClosureType",
    "CycleSchematicEdge",
    "DFMValidationSummary",
    "Degree",
    "DesignRequirements",
    "Dimensionless",
    "EngineCycle",
    "EngineCycleResult",
    "EngineState",
    "FeedArchitecture",
    "FeedLineSummary",
    "FeedNetworkResult",
    "GrainGeometry",
    "HybridMotorConfig",
    "HybridMotorResult",
    "HybridPortGeometry",
    "ImpellerStageSummary",
    "InjectorType",
    "Joule",
    "Kelvin",
    "Kilogram",
    "KilogramPerCubicMeter",
    "KilogramPerMole",
    "KilogramPerSecond",
    "LiquidEngineConfig",
    "LiquidInjectorGeometry",
    "ManufacturingProfile",
    "MassBudget",
    "MaterialId",
    "Meter",
    "MeterPerSecond",
    "Newton",
    "NewtonMeter",
    "NewtonSecond",
    "NozzleArchitecture",
    "NozzleGeometry",
    "Pascal",
    "PropellantId",
    "PropellantPairId",
    "PropellantState",
    "PropulsionRegime",
    "Radian",
    "RadianPerSecond",
    "RegenCoolingResult",
    "Second",
    "SolverLogEntry",
    "StructuralResult",
    "ThermalStructuralResult",
    "TopologyOptimizationResult",
    "TurbopumpResult",
    "Unit",
    "Watt",
    "WattPerSquareMeter",
    "WattPerSquareMeterKelvin",
    "field_units",
]


# --------------------------------------------------------------------------- #
# Identifiers (single source of truth shared with ``database.py``)
# --------------------------------------------------------------------------- #
class MaterialId(StrEnum):
    """Structural / thermal materials available in the property database."""

    AL_6061_T6 = "Al_6061_T6"
    AL6061_SIC_MMC = "Al6061_SiC_MMC"
    AISI_4130_CHROMOLY = "AISI_4130_Chromoly"
    AISI_4340_STEEL = "AISI_4340_Steel"
    MARAGING_STEEL_C300 = "Maraging_Steel_C300"
    SS_304L = "SS_304L"
    SS_316L = "SS_316L"
    SS_17_4_PH = "SS_17_4_PH"
    INCONEL_625 = "Inconel_625"
    CUCRZR_INCONEL625_BIMETALLIC = "CuCrZr_Inconel625_Bimetallic"
    TI6AL4V_AL_CLAD = "Ti6Al4V_Al_Clad"
    CARBON_OVERWRAPPED_SS316L = "Carbon_Overwrapped_SS316L"
    ISOMOLDED_GRAPHITE = "Isomolded_Graphite"


class PropellantId(StrEnum):
    """Solid propellants available in the property database."""

    KNSO = "KNSO"  # 65/35 KNO3 / Sorbitol (alias of KNSB)
    KNSB = "KNSB"  # 65/35 KNO3 / Sorbitol
    KNDX = "KNDX"  # 65/35 KNO3 / Dextrose
    KNSU = "KNSU"  # 65/35 KNO3 / Sucrose
    KNER = "KNER"  # 65/35 KNO3 / Erythritol
    KNMN = "KNMN"  # 65/35 KNO3 / Mannitol
    KNFR = "KNFR"  # 65/35 KNO3 / Fructose
    KNPSB = "KNPSB"  # 35/30/35 KNO3 / KClO4 / Sorbitol


class ManufacturingProfile(StrEnum):
    """Selectable manufacturing process rulesets for pre-release DFM inspection."""

    CNC_LATHE_MILL = "CNC_LATHE_MILL"
    METAL_LPBF = "METAL_LPBF"


class PropulsionRegime(StrEnum):
    """Selectable propulsion regime across Solid, Liquid Bipropellant, and Hybrid motors."""

    SOLID = "SOLID"
    LIQUID_REGEN = "LIQUID_REGEN"
    HYBRID = "HYBRID"


class PropellantPairId(StrEnum):
    """Seeded liquid bipropellant and hybrid oxidizer/fuel pairs."""

    LOX_ETHANOL_E100 = "LOX/Ethanol_E100"
    LOX_RP1 = "LOX/RP1"
    LOX_KEROSENE = "LOX_KEROSENE"
    LOX_METHANE = "LOX_METHANE"
    N2O_ETHANOL = "N2O/Ethanol"
    N2O_HTPB = "N2O/HTPB"
    N2O_PARAFFIN = "N2O/Paraffin"
    HYBRID_LOX_HTPB = "HYBRID_LOX_HTPB"
    HYBRID_LOX_PARAFFIN = "HYBRID_LOX_PARAFFIN"
    HYBRID_LOX_METHANE_SOLID = "HYBRID_LOX_METHANE_SOLID"
    HYBRID_LOX_KEROSENE_GEL = "HYBRID_LOX_KEROSENE_GEL"


class ClosureType(StrEnum):
    """Mechanical bulkhead and aft nozzle closure retention joint architecture."""

    THREADED_CLOSURE = "THREADED_CLOSURE"
    RADIAL_SCREW_RING = "RADIAL_SCREW_RING"
    BOLTED_FLANGE = "BOLTED_FLANGE"
    SNAP_RING = "SNAP_RING"


class EngineCycle(StrEnum):
    """Propellant feed & turbomachinery power cycle for Liquid / Hybrid engines."""

    PRESSURE_FED = "PRESSURE_FED"
    OPEN_CYCLE_GG = "OPEN_CYCLE_GG"
    CLOSED_CYCLE_ORSC = "CLOSED_CYCLE_ORSC"
    CLOSED_CYCLE_FRSC = "CLOSED_CYCLE_FRSC"
    FULL_FLOW_STAGED_COMBUSTION = "FULL_FLOW_STAGED_COMBUSTION"


class InjectorType(StrEnum):
    """Liquid bipropellant injector plate element architecture."""

    IMPINGING_DOUBLET = "IMPINGING_DOUBLET"
    COAXIAL_SWIRL = "COAXIAL_SWIRL"


class HybridPortGeometry(StrEnum):
    """Hybrid solid-fuel grain port cross-section."""

    SINGLE_PORT = "SINGLE_PORT"
    WAGON_WHEEL = "WAGON_WHEEL"


class FeedArchitecture(StrEnum):
    """Propellant feed-system cycle architecture."""

    PRESSURE_FED = "PRESSURE_FED"
    GAS_GENERATOR_PUMP_FED = "GAS_GENERATOR_PUMP_FED"


class NozzleArchitecture(StrEnum):
    """Selectable exhaust nozzle topology across bell and plug engines."""

    CONICAL = "CONICAL"
    RAO_BELL = "RAO_BELL"
    TOROIDAL_AEROSPIKE = "TOROIDAL_AEROSPIKE"


#: Brittle materials have no plastic yield and are unsuitable for a pressure
#: casing loaded in hoop tension. Mirrors ``materials.is_brittle`` in the DB.
BRITTLE_MATERIALS: Final[frozenset[MaterialId]] = frozenset({MaterialId.ISOMOLDED_GRAPHITE})


# --------------------------------------------------------------------------- #
# Unit metadata and SI type aliases
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Unit:
    """Machine-readable SI unit marker attached to ``Annotated`` field types.

    Attributes:
        symbol: Human-readable SI symbol, e.g. ``"Pa"`` or ``"kg/m^3"``.
        suffix: Required field-name suffix (without the leading underscore),
            or ``""`` for dimensionless / exponent-dependent quantities that
            carry no suffix.
    """

    symbol: str
    suffix: str


PA: Final = Unit("Pa", "Pa")
K: Final = Unit("K", "K")
M: Final = Unit("m", "m")
M2: Final = Unit("m^2", "m2")
KG: Final = Unit("kg", "kg")
S: Final = Unit("s", "s")
N: Final = Unit("N", "N")
NS: Final = Unit("N*s", "Ns")
NM: Final = Unit("N*m", "Nm")
J: Final = Unit("J", "J")
M_S: Final = Unit("m/s", "m_s")
KG_S: Final = Unit("kg/s", "kg_s")
KG_M3: Final = Unit("kg/m^3", "kg_m3")
KG_MOL: Final = Unit("kg/mol", "kg_mol")
WATT: Final = Unit("W", "W")
W_M2: Final = Unit("W/m^2", "W_m2")
W_M2K: Final = Unit("W/(m^2*K)", "W_m2K")
KG_M2S: Final = Unit("kg/(m^2*s)", "kg_m2s")
RAD: Final = Unit("rad", "rad")
RAD_S: Final = Unit("rad/s", "rad_s")
DEG: Final = Unit("deg", "")
ONE: Final = Unit("1", "")
#: Saint-Robert/Vieille coefficient: r[m/s] = a * P[Pa]**n  ->  m s^-1 Pa^-n.
BURN_COEFF: Final = Unit("m/(s*Pa^n)", "")

_STRICT_FINITE: Final = Field(strict=True, allow_inf_nan=False)

Pascal = Annotated[float, PA, _STRICT_FINITE]
Kelvin = Annotated[float, K, _STRICT_FINITE]
Meter = Annotated[float, M, _STRICT_FINITE]
AreaM2 = Annotated[float, M2, _STRICT_FINITE]
Kilogram = Annotated[float, KG, _STRICT_FINITE]
Second = Annotated[float, S, _STRICT_FINITE]
Newton = Annotated[float, N, _STRICT_FINITE]
NewtonMeter = Annotated[float, NM, _STRICT_FINITE]
NewtonSecond = Annotated[float, NS, _STRICT_FINITE]
Joule = Annotated[float, J, _STRICT_FINITE]
MeterPerSecond = Annotated[float, M_S, _STRICT_FINITE]
KilogramPerSecond = Annotated[float, KG_S, _STRICT_FINITE]
KilogramPerCubicMeter = Annotated[float, KG_M3, _STRICT_FINITE]
KilogramPerSquareMeterSecond = Annotated[float, KG_M2S, _STRICT_FINITE]
KilogramPerMole = Annotated[float, KG_MOL, _STRICT_FINITE]
Watt = Annotated[float, WATT, _STRICT_FINITE]
WattPerSquareMeter = Annotated[float, W_M2, _STRICT_FINITE]
WattPerSquareMeterKelvin = Annotated[float, W_M2K, _STRICT_FINITE]
Radian = Annotated[float, RAD, _STRICT_FINITE]
RadianPerSecond = Annotated[float, RAD_S, _STRICT_FINITE]
Degree = Annotated[float, DEG, _STRICT_FINITE]
Dimensionless = Annotated[float, ONE, _STRICT_FINITE]
BurnRateCoefficient = Annotated[float, BURN_COEFF, _STRICT_FINITE]


def field_units(model: type[BaseModel]) -> dict[str, Unit]:
    """Return ``{field_name: Unit}`` for every unit-annotated field of ``model``."""
    units: dict[str, Unit] = {}
    for name, info in model.model_fields.items():
        for meta in info.metadata:
            if isinstance(meta, Unit):
                units[name] = meta
                break
    return units


# --------------------------------------------------------------------------- #
# Base models
# --------------------------------------------------------------------------- #
class _FrozenSIModel(BaseModel):
    """Immutable, closed-schema base model. All engine data objects derive from it."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_default=True,
        use_enum_values=False,
        ser_json_inf_nan="strings",
    )


# --------------------------------------------------------------------------- #
# Liquid / Hybrid regime configuration & state models (strict SI)
# --------------------------------------------------------------------------- #
class LiquidEngineConfig(_FrozenSIModel):
    """Configuration overrides when ``propulsion_regime == LIQUID_REGEN``."""

    propellant_pair_id: PropellantPairId = PropellantPairId.LOX_ETHANOL_E100
    of_ratio: Dimensionless = Field(default=1.6, ge=1.0, le=4.5)
    l_star_m: Meter = Field(default=1.1, ge=0.4, le=3.0)
    contraction_ratio: Dimensionless = Field(default=6.5, ge=2.0, le=12.0)
    coolant_channel_count: PositiveInt = Field(default=36, ge=12, le=180)
    helical_twist_deg: Degree = Field(default=15.0, ge=0.0, le=45.0)
    injector_type: InjectorType = InjectorType.IMPINGING_DOUBLET
    liner_material: str = Field(default="CuCrZr", min_length=1)
    coolant_inlet_temp_K: Kelvin = Field(default=295.0, ge=180.0, le=360.0)
    feed_architecture: FeedArchitecture = FeedArchitecture.PRESSURE_FED
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED


class FeedLineSummary(_FrozenSIModel):
    """1D steady hydraulic loss, NPSH cavitation, MOC water-hammer, and chug stability."""

    line_name: str = Field(min_length=1)
    required_tank_pressure_Pa: Pascal = Field(gt=0.0)
    total_line_dp_Pa: Pascal = Field(ge=0.0)
    valve_dp_Pa: Pascal = Field(ge=0.0)
    venturi_dp_Pa: Pascal = Field(ge=0.0)
    jacket_dp_Pa: Pascal = Field(ge=0.0)
    injector_dp_Pa: Pascal = Field(ge=0.0)
    npsh_available_m: Meter = Field(gt=0.0)
    npsh_required_m: Meter = Field(gt=0.0)
    npsh_margin_ratio: Dimensionless = Field(gt=0.0)
    cavitation_ok: bool
    peak_surge_pressure_Pa: Pascal = Field(gt=0.0)
    surge_ratio: Dimensionless = Field(ge=1.0)
    tau_feed_s: Second = Field(gt=0.0)
    tau_c_star_s: Second = Field(gt=0.0)
    chugging_stable: bool


class FeedNetworkResult(_FrozenSIModel):
    """System-level coupled oxidizer/fuel feed-network and MOC transient summary."""

    feed_architecture: FeedArchitecture
    oxidizer_line: FeedLineSummary
    fuel_line: FeedLineSummary
    chugging_margin_ratio: Dimensionless = Field(gt=0.0)
    all_checks_passed: bool


class ImpellerStageSummary(_FrozenSIModel):
    """Sized single-stage centrifugal pump impeller (strict SI)."""

    fluid_name: str = Field(min_length=1)
    specific_speed_ns: Dimensionless = Field(gt=0.0)
    tip_diameter_m: Meter = Field(gt=0.0)
    inlet_eye_diameter_m: Meter = Field(gt=0.0)
    exit_blade_width_m: Meter = Field(gt=0.0)
    blade_exit_angle_deg: Degree = Field(gt=5.0, lt=85.0)
    blade_count: PositiveInt
    head_rise_m: Meter = Field(gt=0.0)
    pressure_rise_Pa: Pascal = Field(gt=0.0)
    hydraulic_efficiency: Dimensionless = Field(gt=0.0, le=1.0)
    shaft_power_W: Watt = Field(gt=0.0)
    axial_thrust_net_N: Newton
    npsh_required_m: Meter = Field(gt=0.0)


class TurbopumpResult(_FrozenSIModel):
    """Coupled oxidizer/fuel centrifugal turbopump and gas-generator cycle summary."""

    feed_architecture: FeedArchitecture
    shaft_rpm: Dimensionless = Field(gt=0.0)
    shaft_omega_rad_s: RadianPerSecond = Field(gt=0.0)
    oxidizer_impeller: ImpellerStageSummary
    fuel_impeller: ImpellerStageSummary
    turbine_type: str = Field(min_length=1)
    turbine_power_W: Watt = Field(gt=0.0)
    turbine_mdot_gg_kg_s: KilogramPerSecond = Field(gt=0.0)
    turbine_pitch_diameter_m: Meter = Field(gt=0.0)
    turbine_efficiency: Dimensionless = Field(gt=0.0, le=1.0)
    axial_thrust_imbalance_N: Newton
    axial_balance_ok: bool
    turbopump_mass_kg: Kilogram = Field(gt=0.0)
    engine_dry_mass_total_kg: Kilogram = Field(gt=0.0)
    net_thrust_to_weight: Dimensionless = Field(gt=0.0)
    delivered_isp_net_s: Second = Field(gt=0.0)


class AerospikeResult(_FrozenSIModel):
    """Axisymmetric MOC truncated toroidal aerospike performance & geometry summary."""

    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.TOROIDAL_AEROSPIKE
    expansion_ratio: Dimensionless = Field(gt=1.0)
    truncation_fraction: Dimensionless = Field(gt=0.05, le=1.0)
    outer_lip_radius_m: Meter = Field(gt=0.0)
    throat_gap_m: Meter = Field(gt=0.0)
    throat_cant_angle_deg: Degree = Field(gt=0.0, lt=90.0)
    design_mach: Dimensionless = Field(gt=1.0)
    full_spike_length_m: Meter = Field(gt=0.0)
    truncated_spike_length_m: Meter = Field(gt=0.0)
    base_radius_m: Meter = Field(ge=0.0)
    sea_level_thrust_N: Newton = Field(gt=0.0)
    vacuum_thrust_N: Newton = Field(gt=0.0)
    base_bleed_thrust_sl_N: Newton
    sea_level_cf: Dimensionless = Field(gt=0.0)
    vacuum_cf: Dimensionless = Field(gt=0.0)
    rao_sea_level_thrust_N: Newton = Field(gt=0.0)
    sl_thrust_gain_pct: Dimensionless


class HybridMotorConfig(_FrozenSIModel):
    """Configuration overrides when ``propulsion_regime == HYBRID``."""

    propellant_pair_id: PropellantPairId = PropellantPairId.N2O_HTPB
    oxidizer_tank_pressure_Pa: Pascal = Field(default=5.5e6, ge=2.5e6, le=9.0e6)
    port_geometry: HybridPortGeometry = HybridPortGeometry.SINGLE_PORT
    wagon_wheel_spokes: PositiveInt = Field(default=6, ge=4, le=8)
    of_ratio_target: Dimensionless = Field(default=2.8, ge=1.0, le=4.5)
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED


class LiquidInjectorGeometry(_FrozenSIModel):
    """Sized liquid bipropellant injector plate meeting chug-stiffness margin."""

    injector_type: InjectorType
    element_count: PositiveInt
    orifice_d_ox_m: Meter = Field(gt=0.0)
    orifice_d_fuel_m: Meter = Field(gt=0.0)
    delta_p_inj_Pa: Pascal = Field(gt=0.0)
    stiffness_ratio: Dimensionless = Field(gt=0.0, lt=1.0)
    mdot_ox_kg_s: KilogramPerSecond = Field(gt=0.0)
    mdot_fuel_kg_s: KilogramPerSecond = Field(gt=0.0)
    cd_ox: Dimensionless = Field(gt=0.0, le=1.0)
    cd_fuel: Dimensionless = Field(gt=0.0, le=1.0)


class RegenCoolingResult(_FrozenSIModel):
    """1D counter-flow regenerative cooling thermal-hydraulic convergence summary."""

    channel_count: PositiveInt
    channel_width_throat_m: Meter = Field(gt=0.0)
    channel_height_m: Meter = Field(gt=0.0)
    min_rib_thickness_m: Meter = Field(gt=0.0)
    liner_wall_thickness_m: Meter = Field(gt=0.0)
    helical_twist_deg: Degree = Field(ge=0.0, le=60.0)
    coolant_inlet_temp_K: Kelvin = Field(gt=0.0)
    coolant_outlet_temp_K: Kelvin = Field(gt=0.0)
    coolant_boiling_temp_K: Kelvin = Field(gt=0.0)
    coolant_boiling_margin_K: Kelvin
    peak_hot_wall_temp_K: Kelvin = Field(gt=0.0)
    liner_melt_temp_K: Kelvin = Field(gt=0.0)
    hot_wall_temp_ratio: Dimensionless = Field(gt=0.0)
    peak_heat_flux_W_m2: WattPerSquareMeter = Field(gt=0.0)
    coolant_pressure_drop_Pa: Pascal = Field(ge=0.0)
    max_coolant_velocity_m_s: MeterPerSecond = Field(gt=0.0)
    thermal_margin_ok: bool
    max_vapor_quality: Dimensionless = Field(default=0.0, ge=0.0, le=1.0)
    min_chf_margin_ratio: Dimensionless = Field(default=2.0, gt=0.0)
    peak_chf_utilization: Dimensionless = Field(default=0.0, ge=0.0)
    nucleate_boiling_onset_detected: bool = False
    chf_burnout_risk: bool = False
    chf_mitigation_recommendation: str = ""


class HybridMotorResult(_FrozenSIModel):
    """Coupled N2O blowdown and hybrid fuel grain regression summary."""

    propellant_pair_id: PropellantPairId
    port_geometry: HybridPortGeometry
    initial_port_radius_m: Meter = Field(gt=0.0)
    final_port_radius_m: Meter = Field(gt=0.0)
    grain_length_m: Meter = Field(gt=0.0)
    initial_tank_pressure_Pa: Pascal = Field(gt=0.0)
    final_tank_pressure_Pa: Pascal = Field(gt=0.0)
    avg_of_ratio: Dimensionless = Field(gt=0.0)
    peak_g_ox_kg_m2s: KilogramPerSquareMeterSecond = Field(gt=0.0)
    oxidizer_mass_kg: Kilogram = Field(gt=0.0)
    fuel_mass_burned_kg: Kilogram = Field(gt=0.0)
    injector_orifice_area_m2: AreaM2 = Field(gt=0.0)


class CADGeometryDescriptor(_FrozenSIModel):
    """Unified CAD envelope descriptors produced by every PropulsionBackend."""

    regime: PropulsionRegime
    chamber_inner_radius_m: Meter = Field(gt=0.0)
    chamber_outer_radius_m: Meter = Field(gt=0.0)
    chamber_length_m: Meter = Field(gt=0.0)
    throat_radius_m: Meter = Field(gt=0.0)
    exit_radius_m: Meter = Field(gt=0.0)
    nozzle_length_m: Meter = Field(gt=0.0)
    channel_count: NonNegativeInt = 0
    channel_width_m: Meter = Field(default=0.0, ge=0.0)
    channel_height_m: Meter = Field(default=0.0, ge=0.0)
    rib_thickness_m: Meter = Field(default=0.0, ge=0.0)
    helical_twist_deg: Degree = Field(default=0.0, ge=0.0, le=60.0)
    injector_element_count: NonNegativeInt = 0


# --------------------------------------------------------------------------- #
# Design requirements (user input)
# --------------------------------------------------------------------------- #
class DesignRequirements(_FrozenSIModel):
    """Top-level mission/design requirements for a solid rocket motor.

    Bounds are deliberately generous for the design space but tight enough to
    catch order-of-magnitude unit errors (e.g. ``5.0`` passed for 5 MPa, or
    ``75`` passed for a 75 mm diameter).
    """

    target_avg_thrust_N: Newton = Field(
        gt=0.0, le=1.0e7, description="Target burn-averaged thrust [N]."
    )
    burn_time_s: Second = Field(gt=0.0, le=600.0, description="Target action/burn time [s].")
    max_outer_diameter_m: Meter = Field(
        ge=5.0e-3, le=5.0, description="Maximum motor outer diameter envelope [m]."
    )
    design_chamber_pressure_Pa: Pascal = Field(
        ge=2.0e5,
        le=3.0e7,
        description="Design (nominal maximum expected operating) chamber pressure [Pa].",
    )
    safety_factor: Dimensionless = Field(
        ge=1.0, le=10.0, description="Structural factor of safety on yield [-]."
    )
    propellant_id: PropellantId
    casing_material_id: MaterialId
    nozzle_material_id: MaterialId
    theta_conv: Degree = Field(
        default=45.0,
        gt=5.0,
        lt=85.0,
        description="Nozzle convergent half-angle [deg].",
    )
    r_fillet: Dimensionless = Field(
        default=1.5,
        gt=0.1,
        le=10.0,
        description="Nozzle throat fillet radius multiplier R / r_t [-].",
    )
    propulsion_regime: PropulsionRegime = Field(
        default=PropulsionRegime.SOLID,
        description="Active propulsion regime (SOLID, LIQUID_REGEN, or HYBRID).",
    )
    nozzle_architecture: NozzleArchitecture = Field(
        default=NozzleArchitecture.RAO_BELL,
        description="Selected nozzle architecture (CONICAL, RAO_BELL, or TOROIDAL_AEROSPIKE).",
    )
    closure_type: ClosureType = Field(
        default=ClosureType.SNAP_RING,
        description="Mechanical forward/aft closure retention joint architecture.",
    )
    engine_cycle: EngineCycle = Field(
        default=EngineCycle.PRESSURE_FED,
        description="Propellant feed & turbomachinery power cycle (Liquid/Hybrid).",
    )
    liquid_config: LiquidEngineConfig | None = Field(
        default=None,
        description="Optional configuration overrides when propulsion_regime == LIQUID_REGEN.",
    )
    hybrid_config: HybridMotorConfig | None = Field(
        default=None,
        description="Optional configuration overrides when propulsion_regime == HYBRID.",
    )

    @model_validator(mode="after")
    def _check_material_roles(self) -> Self:
        if self.casing_material_id in BRITTLE_MATERIALS:
            raise ValueError(
                f"casing_material_id={self.casing_material_id.value!r} is brittle and "
                "cannot be used for a pressure casing loaded in hoop tension"
            )
        return self

    @property
    def target_total_impulse_Ns(self) -> float:
        """Target total impulse ``I_t = F_avg * t_b`` [N*s]."""
        return self.target_avg_thrust_N * self.burn_time_s

    @property
    def theta_conv_rad(self) -> float:
        """Nozzle convergent half-angle converted to coherent SI radians [rad]."""
        return math.radians(self.theta_conv)


# --------------------------------------------------------------------------- #
# Solver sub-states (immutable; solvers publish new instances)
# --------------------------------------------------------------------------- #
class PropellantState(_FrozenSIModel):
    """Delivered propellant properties resolved for the current design."""

    propellant_id: PropellantId
    density_kg_m3: KilogramPerCubicMeter = Field(gt=500.0, le=5000.0)
    burn_rate_coeff_a: BurnRateCoefficient = Field(gt=0.0)
    pressure_exponent_n: Dimensionless = Field(gt=-1.0, lt=1.0)
    c_star_m_s: MeterPerSecond = Field(gt=100.0, le=3000.0)
    gamma: Dimensionless = Field(gt=1.0, le=5.0 / 3.0)
    flame_temp_K: Kelvin = Field(gt=300.0, le=5000.0)
    molar_mass_kg_mol: KilogramPerMole = Field(gt=1.0e-3, le=0.2)
    eta_c_star: Dimensionless = Field(gt=0.0, le=1.0)
    eta_nozzle: Dimensionless = Field(gt=0.0, le=1.0)


class GrainGeometry(_FrozenSIModel):
    """Cylindrical (BATES-style) grain stack geometry."""

    outer_diameter_m: Meter = Field(gt=0.0)
    core_diameter_m: Meter = Field(ge=0.0)
    segment_length_m: Meter = Field(gt=0.0)
    segment_count: PositiveInt = 1
    outer_surface_inhibited: bool = True

    @model_validator(mode="after")
    def _check_core(self) -> Self:
        if self.core_diameter_m >= self.outer_diameter_m:
            raise ValueError("core_diameter_m must be smaller than outer_diameter_m")
        return self

    @property
    def web_thickness_m(self) -> float:
        return 0.5 * (self.outer_diameter_m - self.core_diameter_m)

    @property
    def total_length_m(self) -> float:
        return self.segment_length_m * self.segment_count


class NozzleGeometry(_FrozenSIModel):
    """Conical/parabolic converging-diverging nozzle geometry."""

    throat_diameter_m: Meter = Field(gt=0.0)
    exit_diameter_m: Meter = Field(gt=0.0)
    convergence_half_angle_rad: Radian = Field(default=0.25 * math.pi, gt=0.0, lt=0.5 * math.pi)
    divergence_half_angle_rad: Radian = Field(default=math.radians(15.0), gt=0.0, lt=0.5 * math.pi)
    throat_fillet_factor: Dimensionless = Field(
        default=1.5,
        gt=0.1,
        le=10.0,
        description="Throat circular fillet multiplier R / r_t [-].",
    )

    @model_validator(mode="after")
    def _check_expansion(self) -> Self:
        if self.exit_diameter_m <= self.throat_diameter_m:
            raise ValueError("exit_diameter_m must exceed throat_diameter_m")
        return self

    @property
    def throat_area_m2(self) -> float:
        return 0.25 * math.pi * self.throat_diameter_m**2

    @property
    def expansion_ratio(self) -> float:
        """Area ratio ``A_e / A_t`` [-]."""
        return (self.exit_diameter_m / self.throat_diameter_m) ** 2


class CasingGeometry(_FrozenSIModel):
    """Thin/thick-walled cylindrical pressure casing."""

    inner_diameter_m: Meter = Field(gt=0.0)
    wall_thickness_m: Meter = Field(gt=0.0)
    length_m: Meter = Field(gt=0.0)

    @property
    def outer_diameter_m(self) -> float:
        return self.inner_diameter_m + 2.0 * self.wall_thickness_m


class BallisticsResult(_FrozenSIModel):
    """Integrated internal-ballistics results."""

    max_chamber_pressure_Pa: Pascal = Field(gt=0.0)
    avg_chamber_pressure_Pa: Pascal = Field(gt=0.0)
    avg_thrust_N: Newton = Field(ge=0.0)
    total_impulse_Ns: NewtonSecond = Field(ge=0.0)
    burn_time_s: Second = Field(gt=0.0)
    specific_impulse_s: Second = Field(ge=0.0)
    peak_mass_flow_kg_s: KilogramPerSecond = Field(ge=0.0)
    initial_kn: Dimensionless = Field(gt=0.0, description="Burning-to-throat area ratio.")

    @model_validator(mode="after")
    def _check_pressures(self) -> Self:
        if self.avg_chamber_pressure_Pa > self.max_chamber_pressure_Pa:
            raise ValueError("avg_chamber_pressure_Pa cannot exceed max_chamber_pressure_Pa")
        return self


class StructuralResult(_FrozenSIModel):
    """Casing structural evaluation at the governing load case."""

    governing_pressure_Pa: Pascal = Field(gt=0.0)
    wall_temperature_K: Kelvin = Field(gt=0.0)
    hoop_stress_Pa: Pascal = Field(ge=0.0)
    axial_stress_Pa: Pascal = Field(ge=0.0)
    von_mises_stress_Pa: Pascal = Field(ge=0.0)
    allowable_stress_Pa: Pascal = Field(gt=0.0, description="Yield strength at wall_temperature_K.")
    burst_pressure_Pa: Pascal = Field(gt=0.0)
    margin_of_safety: Dimensionless = Field(
        description="MS = allowable / (SF * sigma_vm) - 1; must be >= 0."
    )


class MassBudget(_FrozenSIModel):
    """Component-level mass breakdown."""

    propellant_mass_kg: Kilogram = Field(ge=0.0)
    casing_mass_kg: Kilogram = Field(ge=0.0)
    nozzle_mass_kg: Kilogram = Field(ge=0.0)
    closures_mass_kg: Kilogram = Field(ge=0.0)
    other_mass_kg: Kilogram = Field(default=0.0, ge=0.0)

    @property
    def total_mass_kg(self) -> float:
        return (
            self.propellant_mass_kg
            + self.casing_mass_kg
            + self.nozzle_mass_kg
            + self.closures_mass_kg
            + self.other_mass_kg
        )

    @property
    def propellant_mass_fraction(self) -> float:
        total = self.total_mass_kg
        return self.propellant_mass_kg / total if total > 0.0 else 0.0


class SolverLogEntry(_FrozenSIModel):
    """Immutable audit-trail record emitted by a solver."""

    iteration: NonNegativeInt
    solver: str = Field(min_length=1)
    message: str


class TopologyOptimizationResult(_FrozenSIModel):
    """BESO topology optimization summary for non-pressure-boundary structural features."""

    target_volume_fraction: Dimensionless = Field(gt=0.0, le=1.0)
    achieved_volume_fraction: Dimensionless = Field(gt=0.0, le=1.0)
    filter_radius_m: Meter = Field(gt=0.0)
    initial_design_mass_kg: Kilogram = Field(gt=0.0)
    optimized_design_mass_kg: Kilogram = Field(gt=0.0)
    initial_component_mass_kg: Kilogram = Field(gt=0.0)
    optimized_component_mass_kg: Kilogram = Field(gt=0.0)
    initial_compliance_J: Joule = Field(gt=0.0)
    peak_compliance_J: Joule = Field(gt=0.0)
    final_compliance_J: Joule = Field(gt=0.0)
    iterations: PositiveInt
    stl_path: str = Field(min_length=1)
    step_path: str = Field(min_length=1)

    @property
    def design_mass_reduction_fraction(self) -> float:
        return 1.0 - (self.optimized_design_mass_kg / self.initial_design_mass_kg)


class ThermalStructuralResult(_FrozenSIModel):
    """Coupled Bartz + CalculiX transient heat-transfer and thermo-structural summary."""

    burn_time_s: Second = Field(gt=0.0)
    post_burn_soak_s: Second = Field(ge=0.0)
    peak_throat_htc_W_m2K: WattPerSquareMeterKelvin = Field(gt=0.0)
    peak_nozzle_temp_K: Kelvin = Field(gt=0.0)
    peak_casing_temp_K: Kelvin = Field(gt=0.0)
    peak_casing_von_mises_Pa: Pascal = Field(ge=0.0)
    peak_nozzle_von_mises_Pa: Pascal = Field(ge=0.0)
    casing_allowable_stress_Pa: Pascal = Field(gt=0.0)
    nozzle_allowable_stress_Pa: Pascal = Field(gt=0.0)
    casing_thermal_margin: Dimensionless
    nozzle_thermal_margin: Dimensionless
    thermal_soak_margin: Dimensionless = Field(
        description="Relative margin to casing max service temperature (T_service / T_peak - 1)."
    )
    passed: bool


class DFMValidationSummary(_FrozenSIModel):
    """Pre-release Design-for-Manufacturing & surrogate Monte Carlo tolerance check summary."""

    profile: ManufacturingProfile
    passed: bool
    geometry_checks_passed: bool
    tolerance_mc_passed: bool
    mc_samples: PositiveInt
    mc_worst_case_safety_factor: Dimensionless = Field(gt=0.0)
    mc_p99_von_mises_Pa: Pascal = Field(ge=0.0)
    violation_count: NonNegativeInt
    violations: tuple[str, ...] = ()


class ClosureAnalysisResult(_FrozenSIModel):
    """Mechanical bulkhead/nozzle joint & fastener closure verification summary (SI units)."""

    closure_type: ClosureType
    axial_blowoff_load_N: Newton = Field(gt=0.0)
    governing_safety_factor: Dimensionless = Field(gt=0.0)
    passed: bool
    thread_pitch_m: Meter = Field(default=0.0, ge=0.0)
    engagement_length_m: Meter = Field(default=0.0, ge=0.0)
    thread_tensile_area_m2: AreaM2 = Field(default=0.0, ge=0.0)
    internal_shear_area_m2: AreaM2 = Field(default=0.0, ge=0.0)
    external_shear_area_m2: AreaM2 = Field(default=0.0, ge=0.0)
    relief_undercut_width_m: Meter = Field(default=0.0, ge=0.0)
    galling_factor: Dimensionless = Field(default=1.0, ge=0.0)
    galling_risk: bool = False
    screw_count: NonNegativeInt = 0
    screw_diameter_m: Meter = Field(default=0.0, ge=0.0)
    edge_margin_m: Meter = Field(default=0.0, ge=0.0)
    bearing_stress_Pa: Pascal = Field(default=0.0, ge=0.0)
    shear_stress_Pa: Pascal = Field(default=0.0, ge=0.0)
    bolt_preload_N: Newton = Field(default=0.0, ge=0.0)
    bolt_preload_torque_Nm: NewtonMeter = Field(default=0.0, ge=0.0)
    joint_stiffness_ratio: Dimensionless = Field(default=0.0, ge=0.0, le=1.0)
    gasket_seating_load_N: Newton = Field(default=0.0, ge=0.0)
    separation_margin: Dimensionless = Field(default=0.0)
    recommendation: str = ""


class CycleSchematicEdge(_FrozenSIModel):
    """Single propellant/exhaust flow path inside an engine power-cycle schematic."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    stream_label: str = Field(min_length=1)
    mass_flow_kg_s: KilogramPerSecond = Field(ge=0.0)
    pressure_Pa: Pascal = Field(gt=0.0)
    temp_K: Kelvin = Field(gt=0.0)


class EngineCycleResult(_FrozenSIModel):
    """Full turbomachinery, preburner O/F, and net Isp/T-W cycle mass-energy balance."""

    cycle: EngineCycle
    propulsion_regime: PropulsionRegime
    chamber_pressure_Pa: Pascal = Field(gt=0.0)
    main_mdot_kg_s: KilogramPerSecond = Field(gt=0.0)
    ox_mdot_kg_s: KilogramPerSecond = Field(ge=0.0)
    fuel_mdot_kg_s: KilogramPerSecond = Field(ge=0.0)
    ox_pump_discharge_Pa: Pascal = Field(ge=0.0)
    fuel_pump_discharge_Pa: Pascal = Field(ge=0.0)
    ox_pump_power_W: Watt = Field(ge=0.0)
    fuel_pump_power_W: Watt = Field(ge=0.0)
    total_shaft_power_W: Watt = Field(ge=0.0)
    turbine_power_W: Watt = Field(ge=0.0)
    turbine_inlet_temp_K: Kelvin = Field(gt=0.0)
    ox_preburner_of: Dimensionless | None = None
    fuel_preburner_of: Dimensionless | None = None
    bleed_mdot_kg_s: KilogramPerSecond = Field(default=0.0, ge=0.0)
    bleed_mass_fraction: Dimensionless = Field(default=0.0, ge=0.0, lt=1.0)
    isp_main_s: Second = Field(gt=0.0)
    isp_system_s: Second = Field(gt=0.0)
    engine_dry_mass_kg: Kilogram = Field(gt=0.0)
    engine_thrust_to_weight: Dimensionless = Field(gt=0.0)
    schematic_nodes: tuple[str, ...] = ()
    schematic_edges: tuple[CycleSchematicEdge, ...] = ()
    summary: str = ""


# --------------------------------------------------------------------------- #
# Shared engine state
# --------------------------------------------------------------------------- #
class EngineState(_FrozenSIModel):
    """Single shared state object threaded through the solver pipeline.

    The state is **immutable**. Each solver is a pure function
    ``EngineState -> EngineState`` that publishes its results with
    :meth:`evolve`, which re-runs full validation. This keeps every design
    iteration reproducible, diffable and safe to cache.

    Hard geometric invariants (e.g. core < outer diameter) raise on
    construction. *Requirement* constraints (envelope, margins) are reported
    by :meth:`constraint_violations` instead, so optimizers can evaluate and
    rank infeasible candidates.
    """

    requirements: DesignRequirements
    propellant: PropellantState | None = None
    grain: GrainGeometry | None = None
    nozzle: NozzleGeometry | None = None
    casing: CasingGeometry | None = None
    ballistics: BallisticsResult | None = None
    structural: StructuralResult | None = None
    mass: MassBudget | None = None
    topology: TopologyOptimizationResult | None = None
    thermal: ThermalStructuralResult | None = None
    dfm: DFMValidationSummary | None = None
    propulsion_regime: PropulsionRegime = PropulsionRegime.SOLID
    liquid_injector: LiquidInjectorGeometry | None = None
    regen_cooling: RegenCoolingResult | None = None
    hybrid_result: HybridMotorResult | None = None
    feed_network: FeedNetworkResult | None = None
    turbopump: TurbopumpResult | None = None
    aerospike: AerospikeResult | None = None
    closure: ClosureAnalysisResult | None = None
    engine_cycle: EngineCycleResult | None = None
    cad_descriptor: CADGeometryDescriptor | None = None
    theta_conv: Degree = Field(
        default=45.0,
        gt=5.0,
        lt=85.0,
        description="Active nozzle convergent half-angle [deg].",
    )
    r_fillet: Dimensionless = Field(
        default=1.5,
        gt=0.1,
        le=10.0,
        description="Active nozzle throat fillet radius multiplier R / r_t [-].",
    )
    iteration: NonNegativeInt = 0
    converged: bool = False
    log: tuple[SolverLogEntry, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _inherit_nozzle_tunables_from_requirements(cls, data: object) -> object:
        if isinstance(data, dict):
            req = data.get("requirements")
            if isinstance(req, DesignRequirements):
                if "theta_conv" not in data or data["theta_conv"] is None:
                    data = {**data, "theta_conv": req.theta_conv}
                if "r_fillet" not in data or data["r_fillet"] is None:
                    data = {**data, "r_fillet": req.r_fillet}
                if "propulsion_regime" not in data or data["propulsion_regime"] is None:
                    data = {**data, "propulsion_regime": req.propulsion_regime}
        return data

    @property
    def theta_conv_rad(self) -> float:
        """Active nozzle convergent half-angle in radians [rad]."""
        return math.radians(self.theta_conv)

    @model_validator(mode="after")
    def _check_propellant_matches_requirements(self) -> Self:
        if (
            self.propellant is not None
            and self.propellant.propellant_id is not self.requirements.propellant_id
        ):
            raise ValueError(
                f"propellant state ({self.propellant.propellant_id.value}) does not match "
                f"requirements ({self.requirements.propellant_id.value})"
            )
        return self

    def evolve(self, **changes: object) -> Self:
        """Return a new, fully re-validated state with ``changes`` applied."""
        fields = type(self).model_fields
        unknown = changes.keys() - fields.keys()
        if unknown:
            raise AttributeError(f"Unknown EngineState field(s): {sorted(unknown)}")
        data: dict[str, object] = {name: getattr(self, name) for name in fields}
        data.update(changes)
        return type(self).model_validate(data)

    def with_log(self, solver: str, message: str, **changes: object) -> Self:
        """Apply ``changes`` and append an audit-trail entry in one step."""
        entry = SolverLogEntry(iteration=self.iteration, solver=solver, message=message)
        return self.evolve(log=(*self.log, entry), **changes)

    def constraint_violations(self) -> tuple[str, ...]:
        """Return human-readable descriptions of violated design constraints."""
        req = self.requirements
        issues: list[str] = []
        if self.casing is not None:
            if self.casing.outer_diameter_m > req.max_outer_diameter_m:
                issues.append(
                    f"casing OD {self.casing.outer_diameter_m:.6g} m exceeds envelope "
                    f"{req.max_outer_diameter_m:.6g} m"
                )
            if self.grain is not None:
                if self.grain.outer_diameter_m > self.casing.inner_diameter_m:
                    issues.append("grain OD exceeds casing ID")
                if self.grain.total_length_m > self.casing.length_m:
                    issues.append("grain stack length exceeds casing length")
        if self.structural is not None and self.structural.margin_of_safety < 0.0:
            issues.append(
                f"negative structural margin of safety ({self.structural.margin_of_safety:.4g})"
            )
        if self.thermal is not None and not self.thermal.passed:
            issues.append(
                "coupled thermal-structural margin violated "
                f"(casing={self.thermal.casing_thermal_margin:.4g}, "
                f"soak={self.thermal.thermal_soak_margin:.4g})"
            )
        if self.dfm is not None and not self.dfm.passed:
            issues.append(
                f"DFM validation failed for {self.dfm.profile.value} "
                f"({self.dfm.violation_count} violation(s))"
            )
        return tuple(issues)

    @property
    def is_feasible(self) -> bool:
        return not self.constraint_violations()
