"""End-to-end validation suite for Stage 20 Combustion Stability & Autonomous Damping."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from polecat.cad.generator import validate_step_file
from polecat.cad.liquid_generator import (
    Build123dLiquidRegenBuilder,
    derive_liquid_regen_cad_spec,
    generate_liquid_regen_cad,
)
from polecat.config import (
    DesignRequirements,
    HybridMotorConfig,
    HybridPortGeometry,
    InjectorType,
    LiquidEngineConfig,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat.fluids.feed_network import analyze_feed_network
from polecat.solvers.ballistics_1d import solve_ballistics_1d
from polecat.solvers.combustion_stability import (
    ACOUSTIC_MARGIN_THRESHOLD,
    BESSEL_ROOTS_ALPHA_MN,
    AcousticExcitationBand,
    analyze_combustion_stability,
    check_chugging_stability,
    list_combustion_stability_runs,
    solve_chamber_acoustics,
)
from polecat.solvers.hybrid_motor import solve_hybrid_motor
from polecat.solvers.liquid_bipropellant import solve_liquid_bipropellant

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

_QAPP_HOLDER: list[object] = []


def _get_qapp() -> QApplication:
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        if not _QAPP_HOLDER:
            _QAPP_HOLDER.append(existing)
        return existing
    app = QApplication([])
    _QAPP_HOLDER.append(app)
    return app


def _solid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=900.0,
        burn_time_s=2.4,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def _liquid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=1500.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.095,
        design_chamber_pressure_Pa=3.2e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=PropellantPairId.LOX_ETHANOL_E100,
            of_ratio=1.6,
            injector_type=InjectorType.IMPINGING_DOUBLET,
            coolant_channel_count=12,
        ),
    )


def _hybrid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=1100.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.085,
        design_chamber_pressure_Pa=2.8e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=PropulsionRegime.HYBRID,
        hybrid_config=HybridMotorConfig(
            propellant_pair_id=PropellantPairId.N2O_HTPB,
            port_geometry=HybridPortGeometry.SINGLE_PORT,
            of_ratio_target=2.8,
        ),
    )


def test_chugging_stability_nominal_vs_low_stiffness_liquid(db_path: Path) -> None:
    liq_sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    feed = analyze_feed_network(liq_sol, db_path=db_path)

    # Nominal 18% injector stiffness passes Crocco-Cheng Nyquist stability check
    res_nom = check_chugging_stability(liq_sol, feed_analysis=feed, db_path=db_path)
    assert res_nom.regime == "liquid"
    assert res_nom.status == "STABLE"
    assert res_nom.injector_stiffness_ratio >= res_nom.critical_stiffness_boundary
    assert res_nom.gain_margin_dB >= 6.0
    assert res_nom.phase_margin_deg >= 30.0
    assert res_nom.L_feed_Pa_s2_per_kg > 0.0
    assert res_nom.C_feed_kg_per_Pa > 0.0

    # Deliberately soft injector (4% of Pc) must trigger CHUGGING_UNSTABLE
    pc = float(liq_sol.state.requirements.design_chamber_pressure_Pa)
    res_soft = check_chugging_stability(
        liq_sol,
        feed_analysis=feed,
        injector_delta_p_Pa=0.04 * pc,
        db_path=db_path,
    )
    assert res_soft.status == "CHUGGING_UNSTABLE"
    assert res_soft.injector_stiffness_ratio < res_soft.critical_stiffness_boundary


def test_eigenmode_solver_matches_exact_bessel_formula_across_regimes(db_path: Path) -> None:
    solid_sol = solve_ballistics_1d(_solid_req(), db_path=db_path)
    liq_sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    hyb_sol = solve_hybrid_motor(_hybrid_req(), db_path=db_path)

    for sol in (solid_sol, liq_sol, hyb_sol):
        ac = solve_chamber_acoustics(sol, db_path=db_path)
        expected_a = math.sqrt(ac.gamma * ac.R_specific_J_kgK * ac.Tc_K)
        assert ac.a_gas_m_s == pytest.approx(expected_a, rel=1.0e-9)
        mode_map = {m.mode_name: m for m in ac.modes}
        for name, (m, n, q, alpha_mn) in BESSEL_ROOTS_ALPHA_MN.items():
            assert name in mode_map
            mode = mode_map[name]
            expected_f = (ac.a_gas_m_s / (2.0 * math.pi)) * math.hypot(
                alpha_mn / ac.chamber_radius_m,
                (q * math.pi) / ac.chamber_length_m,
            )
            assert mode.frequency_Hz == pytest.approx(expected_f, rel=1.0e-7)
            assert mode.m == m
            assert mode.n == n
            assert mode.q == q

        # Physical mode frequency ordering in finite chambers: 2L = 2*1L and 1R > 2T > 1T
        assert mode_map["2L"].frequency_Hz == pytest.approx(2.0 * mode_map["1L"].frequency_Hz)
        assert mode_map["1R"].frequency_Hz > mode_map["2T"].frequency_Hz
        assert mode_map["2T"].frequency_Hz > mode_map["1T"].frequency_Hz

        # Solid/hybrid ports widen during burn -> Campbell 1T drops cleanly from t=0 to t=tb
        if ac.regime in {"solid", "hybrid"}:
            t1_traj = ac.campbell.mode_frequencies_Hz["1T"]
            assert t1_traj[0] > t1_traj[-1]


def test_liquid_autonomous_quarter_wave_cavities_and_baffles_in_cad(
    tmp_path: Path, db_path: Path
) -> None:
    liq_sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    base_ac = solve_chamber_acoustics(liq_sol, db_path=db_path)
    f_1t = next(m.frequency_Hz for m in base_ac.modes if m.mode_name == "1T")

    # Align excitation band directly with 1T screech mode so min margin drops below 1.25
    screech_band = (
        AcousticExcitationBand(
            name="1T Transverse Screech Lock-In",
            low_Hz=0.88 * f_1t,
            peak_Hz=f_1t,
            high_Hz=1.12 * f_1t,
        ),
    )
    mem_db = tmp_path / "polecat_memory.db"
    report = analyze_combustion_stability(
        liq_sol,
        run_id="liq_screech_01",
        excitation_bands_override=screech_band,
        auto_damp=True,
        memory_db_path=mem_db,
        db_path=db_path,
    )
    assert report.acoustics.critical_mode == "1T"
    assert report.acoustics.min_stability_margin < ACOUSTIC_MARGIN_THRESHOLD
    assert report.damping_applied is True
    assert report.liquid_damping is not None
    assert report.post_damping_margin >= ACOUSTIC_MARGIN_THRESHOLD

    d = report.liquid_damping
    assert d.L_cavity_m == pytest.approx(d.a_cavity_m_s / (4.0 * d.target_frequency_Hz), rel=1e-9)
    assert d.baffle_count >= 3
    assert d.baffle_length_m > 0.0

    # Compare undamped vs damped injector plate B-Rep geometry directly (<1 s)
    builder = Build123dLiquidRegenBuilder()
    plate_undamped = builder.build_injector_plate(derive_liquid_regen_cad_spec(liq_sol))
    # Inject damping cavities + radial baffles into full generate_liquid_regen_cad STEP/GLB pipeline
    cad_damped = generate_liquid_regen_cad(
        liq_sol,
        output_dir=tmp_path / "damped",
        acoustic_damping=d,
    )
    step_rep = validate_step_file(cad_damped.injector_plate.step_path)
    assert step_rep.is_valid_solid is True
    assert cad_damped.injector_plate.volume_m3 > 0.0
    assert (cad_damped.injector_plate.volume_m3 * 1.0e9) != pytest.approx(
        float(plate_undamped.volume), rel=1e-4
    )

    # Verify SQLite memory persistence
    runs = list_combustion_stability_runs(db_path=mem_db)
    assert len(runs) == 1
    assert runs[0].run_id == "liq_screech_01"
    assert runs[0].post_damping_acoustic_margin >= ACOUSTIC_MARGIN_THRESHOLD
    assert "QW_CAVITIES" in runs[0].remedy_applied
    assert "BAFFLES" in runs[0].remedy_applied


def test_solid_autonomous_ap_at_and_segment_shift(tmp_path: Path, db_path: Path) -> None:
    solid_sol = solve_ballistics_1d(_solid_req(), db_path=db_path)
    base_ac = solve_chamber_acoustics(solid_sol, db_path=db_path)
    f_1l = next(m.frequency_Hz for m in base_ac.modes if m.mode_name == "1L")

    lock_band = (
        AcousticExcitationBand(
            name="KNSO 1L Response Coupling",
            low_Hz=0.88 * f_1l,
            peak_Hz=f_1l,
            high_Hz=1.12 * f_1l,
        ),
    )
    mem_db = tmp_path / "solid_mem.db"
    report = analyze_combustion_stability(
        solid_sol,
        run_id="solid_1l_remedy",
        excitation_bands_override=lock_band,
        auto_damp=True,
        memory_db_path=mem_db,
        db_path=db_path,
    )
    assert report.acoustics.min_stability_margin < ACOUSTIC_MARGIN_THRESHOLD
    assert report.damping_applied is True
    assert report.solid_remedy is not None
    assert report.post_damping_margin >= ACOUSTIC_MARGIN_THRESHOLD
    sr = report.solid_remedy
    assert (sr.adjusted_ap_at != pytest.approx(sr.original_ap_at)) or (
        sr.adjusted_segment_count != sr.original_segment_count
    )
    assert sr.shifted_1l_Hz != pytest.approx(sr.original_1l_Hz)


def test_campbell_panel_renders_and_closes_cleanly(tmp_path: Path, db_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from polecat.gui.stability_panel import PolecatStabilityCampbellPanel
    from polecat.gui.telemetry_tabs import PolecatTelemetryTabs

    app = _get_qapp()
    liq_sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    report = analyze_combustion_stability(
        liq_sol,
        run_id="gui_campbell_01",
        memory_db_path=tmp_path / "gui_mem.db",
        db_path=db_path,
    )

    tabs = PolecatTelemetryTabs(memory_db_path=tmp_path / "gui_mem.db")
    tabs.update_combustion_stability(report)
    panel: PolecatStabilityCampbellPanel = tabs.stability_panel
    assert panel.last_report is not None
    assert panel.last_report.run_id == "gui_campbell_01"
    # Chugging row + 6 eigenmodes = 7 rows
    assert panel._table.rowCount() == 7

    tabs.close()
    app.processEvents()
