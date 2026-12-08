"""Tests for the strict-SI Pydantic models in :mod:`polecat_rt.config`."""

from __future__ import annotations

import math
from typing import Any

import pytest
from polecat_rt.config import (
    CasingGeometry,
    DesignRequirements,
    EngineState,
    GrainGeometry,
    MaterialId,
    NozzleGeometry,
    PropellantId,
    StructuralResult,
)
from pydantic import BaseModel, ValidationError

from polecat_rt import config as cfg

ALL_MODELS: tuple[type[BaseModel], ...] = (
    cfg.DesignRequirements,
    cfg.PropellantState,
    cfg.GrainGeometry,
    cfg.NozzleGeometry,
    cfg.CasingGeometry,
    cfg.BallisticsResult,
    cfg.StructuralResult,
    cfg.MassBudget,
    cfg.TopologyOptimizationResult,
    cfg.ThermalStructuralResult,
    cfg.DFMValidationSummary,
)


def _req(**overrides: Any) -> DesignRequirements:
    data: dict[str, Any] = {
        "target_avg_thrust_N": 250.0,
        "burn_time_s": 2.0,
        "max_outer_diameter_m": 0.054,
        "design_chamber_pressure_Pa": 5.0e6,
        "safety_factor": 1.5,
        "propellant_id": "KNSO",
        "casing_material_id": "Al_6061_T6",
        "nozzle_material_id": "Isomolded_Graphite",
    }
    data.update(overrides)
    return DesignRequirements(**data)


# --------------------------------------------------------------------------- #
# Unit metadata consistency
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_every_float_field_carries_a_unit(model: type[BaseModel]) -> None:
    units = cfg.field_units(model)
    for name, info in model.model_fields.items():
        if info.annotation is float:
            assert name in units, f"{model.__name__}.{name} has no SI Unit annotation"


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_field_suffix_matches_unit(model: type[BaseModel]) -> None:
    for name, unit in cfg.field_units(model).items():
        if unit.suffix:
            assert name.endswith("_" + unit.suffix), (model.__name__, name, unit)


def test_requirement_units() -> None:
    units = {k: v.symbol for k, v in cfg.field_units(DesignRequirements).items()}
    assert units == {
        "target_avg_thrust_N": "N",
        "burn_time_s": "s",
        "max_outer_diameter_m": "m",
        "design_chamber_pressure_Pa": "Pa",
        "safety_factor": "1",
        "theta_conv": "deg",
        "r_fillet": "1",
    }


# --------------------------------------------------------------------------- #
# DesignRequirements
# --------------------------------------------------------------------------- #
class TestDesignRequirements:
    def test_valid_and_enum_coercion(self) -> None:
        r = _req()
        assert r.propellant_id is PropellantId.KNSO
        assert r.casing_material_id is MaterialId.AL_6061_T6
        assert r.target_total_impulse_Ns == pytest.approx(500.0)

    def test_int_promoted_to_float(self) -> None:
        r = _req(burn_time_s=3)
        assert isinstance(r.burn_time_s, float)

    @pytest.mark.parametrize(
        ("field", "bad"),
        [
            ("design_chamber_pressure_Pa", 5.0),  # MPa typed as Pa
            ("design_chamber_pressure_Pa", 725.0),  # psi typed as Pa
            ("max_outer_diameter_m", 54.0),  # mm typed as m
            ("burn_time_s", 0.0),
            ("target_avg_thrust_N", -1.0),
            ("safety_factor", 0.9),
        ],
    )
    def test_rejects_implausible_units(self, field: str, bad: float) -> None:
        with pytest.raises(ValidationError):
            _req(**{field: bad})

    @pytest.mark.parametrize("bad", ["5e6", math.nan, math.inf, None])
    def test_strict_finite_floats(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            _req(design_chamber_pressure_Pa=bad)

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            _req(chamber_pressure_psi=725.0)

    def test_rejects_unknown_ids(self) -> None:
        with pytest.raises(ValidationError):
            _req(propellant_id="APCP")
        with pytest.raises(ValidationError):
            _req(nozzle_material_id="Unobtainium")

    def test_rejects_brittle_casing(self) -> None:
        with pytest.raises(ValidationError, match="brittle"):
            _req(casing_material_id="Isomolded_Graphite")

    def test_frozen(self) -> None:
        r = _req()
        with pytest.raises(ValidationError):
            r.burn_time_s = 5.0  # type: ignore[misc]

    def test_json_round_trip(self) -> None:
        r = _req()
        assert DesignRequirements.model_validate_json(r.model_dump_json()) == r


# --------------------------------------------------------------------------- #
# Geometry invariants
# --------------------------------------------------------------------------- #
def test_grain_core_must_be_smaller_than_outer() -> None:
    with pytest.raises(ValidationError):
        GrainGeometry(outer_diameter_m=0.04, core_diameter_m=0.04, segment_length_m=0.07)


def test_nozzle_exit_must_exceed_throat() -> None:
    with pytest.raises(ValidationError):
        NozzleGeometry(
            throat_diameter_m=0.01,
            exit_diameter_m=0.009,
            convergence_half_angle_rad=math.radians(30),
            divergence_half_angle_rad=math.radians(12),
        )


def test_nozzle_derived_quantities() -> None:
    n = NozzleGeometry(
        throat_diameter_m=0.01,
        exit_diameter_m=0.025,
        convergence_half_angle_rad=math.radians(30),
        divergence_half_angle_rad=math.radians(12),
    )
    assert n.expansion_ratio == pytest.approx(6.25)
    assert n.throat_area_m2 == pytest.approx(math.pi * 0.005**2)


# --------------------------------------------------------------------------- #
# EngineState
# --------------------------------------------------------------------------- #
class TestEngineState:
    def test_evolve_returns_new_validated_state(self) -> None:
        s0 = EngineState(requirements=_req())
        casing = CasingGeometry(inner_diameter_m=0.048, wall_thickness_m=0.002, length_m=0.3)
        s1 = s0.evolve(casing=casing, iteration=1)
        assert s0.casing is None
        assert s1.casing == casing
        assert s1.iteration == 1

    def test_evolve_rejects_unknown_fields(self) -> None:
        with pytest.raises(AttributeError):
            EngineState(requirements=_req()).evolve(thrust=1.0)

    def test_evolve_revalidates(self) -> None:
        with pytest.raises(ValidationError):
            EngineState(requirements=_req()).evolve(iteration=-1)

    def test_with_log_appends_audit_entry(self) -> None:
        s = EngineState(requirements=_req()).with_log("geometry", "initial sizing", iteration=0)
        s = s.with_log("ballistics", "converged", converged=True)
        assert [e.solver for e in s.log] == ["geometry", "ballistics"]
        assert s.converged

    def test_propellant_state_must_match_requirements(self) -> None:
        prop = cfg.PropellantState(
            propellant_id=PropellantId.KNDX,
            density_kg_m3=1785.0,
            burn_rate_coeff_a=1.0e-5,
            pressure_exponent_n=0.3,
            c_star_m_s=866.0,
            gamma=1.131,
            flame_temp_K=1710.0,
            molar_mass_kg_mol=0.04239,
            eta_c_star=0.95,
            eta_nozzle=0.85,
        )
        with pytest.raises(ValidationError, match="does not match"):
            EngineState(requirements=_req(propellant_id="KNSO"), propellant=prop)

    def test_constraint_violations(self) -> None:
        s = EngineState(
            requirements=_req(max_outer_diameter_m=0.050),
            casing=CasingGeometry(inner_diameter_m=0.048, wall_thickness_m=0.002, length_m=0.2),
            grain=GrainGeometry(
                outer_diameter_m=0.049,
                core_diameter_m=0.016,
                segment_length_m=0.07,
                segment_count=3,
            ),
            structural=StructuralResult(
                governing_pressure_Pa=5e6,
                wall_temperature_K=320.0,
                hoop_stress_Pa=6.0e7,
                axial_stress_Pa=3.0e7,
                von_mises_stress_Pa=5.2e7,
                allowable_stress_Pa=2.7e8,
                burst_pressure_Pa=2.0e7,
                margin_of_safety=-0.1,
            ),
        )
        issues = s.constraint_violations()
        assert len(issues) == 4
        assert not s.is_feasible

    def test_feasible_state(self) -> None:
        s = EngineState(
            requirements=_req(),
            casing=CasingGeometry(inner_diameter_m=0.048, wall_thickness_m=0.002, length_m=0.3),
            grain=GrainGeometry(
                outer_diameter_m=0.046,
                core_diameter_m=0.016,
                segment_length_m=0.07,
                segment_count=3,
            ),
        )
        assert s.is_feasible

    def test_json_round_trip(self) -> None:
        s = EngineState(requirements=_req()).with_log("init", "created")
        assert EngineState.model_validate_json(s.model_dump_json()) == s

    def test_theta_conv_and_r_fillet_defaults_and_overrides(self) -> None:
        r_default = _req()
        assert r_default.theta_conv == pytest.approx(45.0)
        assert r_default.r_fillet == pytest.approx(1.5)
        s_default = EngineState(requirements=r_default)
        assert s_default.theta_conv == pytest.approx(45.0)
        assert s_default.r_fillet == pytest.approx(1.5)

        r_custom = _req(theta_conv=36.0, r_fillet=1.85)
        s_inherited = EngineState(requirements=r_custom)
        assert s_inherited.theta_conv == pytest.approx(36.0)
        assert s_inherited.r_fillet == pytest.approx(1.85)

        s_evolved = s_inherited.evolve(theta_conv=42.5, r_fillet=1.2)
        assert s_evolved.theta_conv == pytest.approx(42.5)
        assert s_evolved.r_fillet == pytest.approx(1.2)
