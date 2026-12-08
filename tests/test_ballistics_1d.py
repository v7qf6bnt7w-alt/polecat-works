"""Validation suite for the 1D internal ballistics, nozzle, BATES ODE, and casing solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from polecat_rt.config import DesignRequirements, EngineState, MaterialId, PropellantId
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_ORING_GROOVE_ALLOWANCE_M,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    STANDARD_GRAVITY_M_S2,
    bates_burning_area_m2,
    bates_propellant_volume_m3,
    plot_ballistics_preview,
    size_casing_wall,
    size_nozzle,
    solve_ballistics_1d,
    solve_expansion_ratio,
)
from scipy.integrate import trapezoid

REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_requirements(
    *,
    propellant_id: PropellantId = PropellantId.KNSO,
    casing_material_id: MaterialId = MaterialId.AL_6061_T6,
    target_avg_thrust_N: float = 800.0,
    burn_time_s: float = 2.0,
    max_outer_diameter_m: float = 0.075,
    design_chamber_pressure_Pa: float = 5.0e6,
    safety_factor: float = 1.5,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=target_avg_thrust_N,
        burn_time_s=burn_time_s,
        max_outer_diameter_m=max_outer_diameter_m,
        design_chamber_pressure_Pa=design_chamber_pressure_Pa,
        safety_factor=safety_factor,
        propellant_id=propellant_id,
        casing_material_id=casing_material_id,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


# --------------------------------------------------------------------------- #
# 1. Nozzle sizing tests
# --------------------------------------------------------------------------- #
class TestNozzleSizing:
    @pytest.mark.parametrize("propellant_id", tuple(PropellantId))
    def test_brentq_expansion_ratio_matches_isentropic_relation(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        prop = get_propellant_props(propellant_id, db_path=db_path)
        pc = 5.0e6
        pa = AMBIENT_PRESSURE_PA
        eps = solve_expansion_ratio(pc, prop.gamma, pa)
        assert eps > 1.0

        # Independent check via exit Mach number from isentropic pressure ratio
        g = prop.gamma
        mach_e = math.sqrt((2.0 / (g - 1.0)) * (math.pow(pc / pa, (g - 1.0) / g) - 1.0))
        eps_from_mach = (1.0 / mach_e) * math.pow(
            (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * mach_e * mach_e),
            (g + 1.0) / (2.0 * (g - 1.0)),
        )
        assert eps == pytest.approx(eps_from_mach, rel=1.0e-11)

    @pytest.mark.parametrize("propellant_id", tuple(PropellantId))
    def test_size_nozzle_geometry_and_mass_flow(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        prop = get_propellant_props(propellant_id, db_path=db_path)
        pc = 5.0e6
        thrust = 800.0
        res = size_nozzle(
            design_chamber_pressure_Pa=pc,
            target_avg_thrust_N=thrust,
            gamma=prop.gamma,
            c_star_ideal_m_s=prop.c_star_ideal_m_s,
            eta_c_star=prop.eta_c_star,
            eta_nozzle=prop.eta_nozzle,
            ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
        )
        assert res.C_f == pytest.approx(prop.eta_nozzle * res.C_f_ideal, rel=1.0e-12)
        assert res.A_t == pytest.approx(thrust / (res.C_f * pc), rel=1.0e-12)
        assert res.A_e == pytest.approx(res.expansion_ratio * res.A_t, rel=1.0e-12)
        assert res.r_t == pytest.approx(math.sqrt(res.A_t / math.pi), rel=1.0e-12)
        assert res.r_e == pytest.approx(math.sqrt(res.A_e / math.pi), rel=1.0e-12)
        assert (res.r_e / res.r_t) ** 2 == pytest.approx(res.expansion_ratio, rel=1.0e-12)
        assert res.c_star_actual_m_s == pytest.approx(
            prop.eta_c_star * prop.c_star_ideal_m_s, rel=1.0e-12
        )
        assert res.mdot == pytest.approx((pc * res.A_t) / res.c_star_actual_m_s, rel=1.0e-12)
        assert res.mdot * res.c_star_actual_m_s * res.C_f == pytest.approx(thrust, rel=1.0e-12)

        geom = res.to_nozzle_geometry()
        assert geom.throat_area_m2 == pytest.approx(res.A_t, rel=1.0e-12)
        assert geom.expansion_ratio == pytest.approx(res.expansion_ratio, rel=1.0e-12)

    def test_rejects_unchoked_chamber_pressure(self) -> None:
        with pytest.raises(ValueError, match="choked supersonic threshold"):
            solve_expansion_ratio(1.2e5, 1.137, AMBIENT_PRESSURE_PA)


# --------------------------------------------------------------------------- #
# 2. BATES grain ODE & mass conservation tests
# --------------------------------------------------------------------------- #
class TestBatesBallisticsOde:
    def test_fundamental_volume_burning_area_identity(self) -> None:
        # Integral of A_b(r) dr from r_i0 to r_o equals initial propellant volume V_p(r_i0).
        r_o = 0.032
        r_i0 = 0.012
        seg_len0 = 0.110
        seg_count = 3
        v0 = bates_propellant_volume_m3(
            r_i0,
            outer_radius_m=r_o,
            initial_core_radius_m=r_i0,
            initial_segment_length_m=seg_len0,
            segment_count=seg_count,
        )
        r_grid = np.linspace(r_i0, math.nextafter(r_o, r_i0), 2001)
        ab_grid = np.array(
            [
                bates_burning_area_m2(
                    float(r),
                    outer_radius_m=r_o,
                    initial_core_radius_m=r_i0,
                    initial_segment_length_m=seg_len0,
                    segment_count=seg_count,
                )
                for r in r_grid
            ]
        )
        integrated_vol = float(trapezoid(ab_grid, r_grid))
        assert integrated_vol == pytest.approx(v0, rel=1.0e-6)

    @pytest.mark.parametrize("propellant_id", tuple(PropellantId))
    @pytest.mark.parametrize(
        "casing_material_id",
        [MaterialId.AL_6061_T6, MaterialId.SS_304L, MaterialId.INCONEL_625],
    )
    def test_mass_conservation_and_impulse_within_one_percent(
        self,
        db_path: Path,
        propellant_id: PropellantId,
        casing_material_id: MaterialId,
    ) -> None:
        req = _default_requirements(
            propellant_id=propellant_id,
            casing_material_id=casing_material_id,
        )
        sol = solve_ballistics_1d(req, db_path=db_path)

        # 1. Verify mass burned * Isp * g0 matches integrated total_impulse_Ns within 1%
        m_burned = sol.ode.propellant_mass_burned_kg
        m_initial = sol.ode.initial_propellant_mass_kg
        m_integrated = float(trapezoid(sol.ode.mass_flow_kg_s, sol.t))
        isp_nozzle = sol.nozzle_sizing.specific_impulse_s

        assert m_burned == pytest.approx(m_initial, rel=1.0e-3)
        assert m_integrated == pytest.approx(m_burned, rel=1.0e-3)

        expected_impulse_from_burned_mass = m_burned * isp_nozzle * STANDARD_GRAVITY_M_S2
        expected_impulse_from_initial_mass = m_initial * isp_nozzle * STANDARD_GRAVITY_M_S2
        rel_error_burned = (
            abs(expected_impulse_from_burned_mass - sol.total_impulse_Ns) / sol.total_impulse_Ns
        )
        rel_error_initial = (
            abs(expected_impulse_from_initial_mass - sol.total_impulse_Ns) / sol.total_impulse_Ns
        )
        assert rel_error_burned < 0.01
        assert rel_error_initial < 0.01
        assert sol.total_impulse_Ns == pytest.approx(req.target_total_impulse_Ns, rel=0.01)

    def test_time_series_arrays_and_state_equations(self, db_path: Path) -> None:
        req = _default_requirements()
        sol = solve_ballistics_1d(req, db_path=db_path)
        prop = get_propellant_props(req.propellant_id, db_path=db_path)

        n_pts = len(sol.t)
        assert n_pts == 401
        for arr in (sol.P_c, sol.F_thrust, sol.K_n, sol.web_remaining):
            assert arr.shape == (n_pts,)
            assert np.all(np.isfinite(arr))

        assert sol.t[0] == 0.0
        assert sol.t[-1] == pytest.approx(req.burn_time_s, rel=1.0e-12)
        assert np.all(np.diff(sol.t) > 0.0)

        # Web remaining decreases monotonically from web_thickness_m to 0 at burn_time_s
        assert sol.web_remaining[0] == pytest.approx(sol.grain.web_thickness_m, rel=1.0e-12)
        assert sol.web_remaining[-1] == pytest.approx(0.0, abs=1.0e-6)
        assert np.all(np.diff(sol.web_remaining) <= 0.0)

        # Verify P_c(t) = (rho_p * A_b(t) * a * c_star_actual / A_t)**(1 / (1 - n)) everywhere
        expected_pc = np.power(
            prop.density_kg_m3
            * sol.ode.burning_area_m2
            * prop.burn_rate_coeff_a
            * sol.nozzle_sizing.c_star_actual_m_s
            / sol.nozzle_sizing.A_t,
            1.0 / (1.0 - prop.pressure_exponent_n),
        )
        np.testing.assert_allclose(sol.P_c, expected_pc, rtol=1.0e-12)
        np.testing.assert_allclose(
            sol.K_n, sol.ode.burning_area_m2 / sol.nozzle_sizing.A_t, rtol=1.0e-12
        )
        np.testing.assert_allclose(
            sol.F_thrust, sol.nozzle_sizing.C_f * sol.P_c * sol.nozzle_sizing.A_t, rtol=1.0e-12
        )
        assert sol.max_Pc_Pa == pytest.approx(float(np.max(sol.P_c)), rel=1.0e-12)
        assert sol.max_thrust_N == pytest.approx(float(np.max(sol.F_thrust)), rel=1.0e-12)

    def test_grain_fits_inside_casing_and_liner_envelope(self, db_path: Path) -> None:
        req = _default_requirements()
        sol = solve_ballistics_1d(req, db_path=db_path)

        assert sol.state.casing is not None
        assert sol.state.casing.outer_diameter_m == pytest.approx(
            req.max_outer_diameter_m, rel=1.0e-12
        )
        assert sol.state.casing.outer_diameter_m <= req.max_outer_diameter_m

        expected_grain_od = (
            req.max_outer_diameter_m
            - 2.0 * sol.casing_sizing.total_wall_thickness_m
            - 2.0 * DEFAULT_THERMAL_LINER_THICKNESS_M
        )
        assert sol.grain.outer_diameter_m == pytest.approx(expected_grain_od, rel=1.0e-9)
        assert sol.state.is_feasible
        assert sol.state.constraint_violations() == ()


# --------------------------------------------------------------------------- #
# 3. Preliminary structural wall sizing tests
# --------------------------------------------------------------------------- #
class TestStructuralWallSizing:
    @pytest.mark.parametrize(
        "material_id",
        [MaterialId.AL_6061_T6, MaterialId.SS_304L, MaterialId.INCONEL_625],
    )
    def test_barlow_formula_and_oring_allowance(
        self, db_path: Path, material_id: MaterialId
    ) -> None:
        max_pc = 5.5e6
        r_inner = 0.034
        fos = 1.5
        temp_K = DEFAULT_CASING_WALL_TEMP_K
        o_ring = DEFAULT_ORING_GROOVE_ALLOWANCE_M

        mat = get_material_props(material_id, temp_K, db_path=db_path)
        res = size_casing_wall(
            max_Pc_Pa=max_pc,
            r_inner_m=r_inner,
            safety_factor=fos,
            casing_material_id=material_id,
            wall_temperature_K=temp_K,
            o_ring_groove_allowance_m=o_ring,
            db_path=db_path,
        )

        expected_barlow = (max_pc * r_inner * fos) / mat.yield_strength_Pa
        assert res.barlow_thickness_m == pytest.approx(expected_barlow, rel=1.0e-12)
        assert res.total_wall_thickness_m == pytest.approx(expected_barlow + o_ring, rel=1.0e-12)
        assert res.hoop_stress_Pa == pytest.approx(mat.yield_strength_Pa / fos, rel=1.0e-12)
        assert res.margin_of_safety == pytest.approx(0.0, abs=1.0e-12)

    def test_temperature_derating_increases_wall_thickness(self, db_path: Path) -> None:
        cold = size_casing_wall(
            max_Pc_Pa=5.0e6,
            r_inner_m=0.030,
            safety_factor=1.5,
            casing_material_id=MaterialId.AL_6061_T6,
            wall_temperature_K=297.15,
            db_path=db_path,
        )
        hot = size_casing_wall(
            max_Pc_Pa=5.0e6,
            r_inner_m=0.030,
            safety_factor=1.5,
            casing_material_id=MaterialId.AL_6061_T6,
            wall_temperature_K=423.15,
            db_path=db_path,
        )
        assert hot.yield_strength_Pa < cold.yield_strength_Pa
        assert hot.barlow_thickness_m > cold.barlow_thickness_m


# --------------------------------------------------------------------------- #
# 4. Preview plot generation & EngineState integration
# --------------------------------------------------------------------------- #
def test_generates_ballistics_preview_png(db_path: Path) -> None:
    req = _default_requirements()
    sol = solve_ballistics_1d(EngineState(requirements=req), db_path=db_path)

    output_file = REPO_ROOT / "outputs" / "ballistics_preview.png"
    written = plot_ballistics_preview(sol, output_file)
    assert written == output_file
    assert output_file.is_file()
    data = output_file.read_bytes()
    assert len(data) > 5_000
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
