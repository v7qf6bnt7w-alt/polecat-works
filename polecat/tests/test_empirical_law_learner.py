"""End-to-end validation suite for Stage 24 Empirical Law Learner & Experimental Lab."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from polecat import (
    DesignRequirements,
    EmpiricalLawBundle,
    ExperimentalEntry,
    MaterialId,
    PropellantId,
    compute_buckingham_pi_groups,
    discover_physical_laws,
    list_experimental_observations,
    load_active_empirical_laws,
    record_experimental_entry,
)
from polecat.config import (
    InjectorType,
    LiquidEngineConfig,
    PropellantPairId,
    PropulsionRegime,
)
from polecat.fea.structural_check import evaluate_empirical_structural_margin
from polecat.fea.thermal_coupling import evaluate_bartz_profile
from polecat.gui.experimental_lab import ExperimentalWorkshopLabDialog
from polecat.gui.main_window import PolecatMainWindow
from polecat.learning import optimizer as opt_mod
from polecat.solvers.ballistics_1d import solve_ballistics_1d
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


def _seed_synthetic_workshop_db(db_path: Path) -> EmpiricalLawBundle:
    """Populate isolated SQLite DB with observations from known ground-truth physical laws."""
    samples = [
        # (Pc_bar, tb_s, l_star_m, dt_mm, d_g_mm, r_f_mm, t_w_mm, tc_K, t_melt_K, tc_ext_K)
        (25.0, 1.4, 0.70, 11.0, 1.2, 0.50, 2.8, 1720.0, 3300.0, 338.0),
        (35.0, 2.0, 0.85, 12.0, 1.5, 0.40, 3.0, 1750.0, 3300.0, 365.0),
        (45.0, 2.5, 1.00, 12.0, 1.5, 0.30, 3.2, 1780.0, 3300.0, 392.0),
        (55.0, 3.2, 1.15, 13.0, 1.8, 0.25, 3.5, 1810.0, 3000.0, 418.0),
        (65.0, 4.0, 1.30, 14.0, 2.0, 0.20, 3.8, 1840.0, 2800.0, 445.0),
        (75.0, 4.8, 1.45, 14.5, 2.2, 0.18, 4.0, 1860.0, 2700.0, 468.0),
    ]
    bundle: EmpiricalLawBundle | None = None
    for idx, row in enumerate(samples):
        pc_bar, tb_s, l_star, dt_mm, dg_mm, rf_mm, tw_mm, tc_k, tmelt_k, t_ext_k = row
        pc_pa = pc_bar * 1.0e5
        dt_m = dt_mm * 1.0e-3
        # Ground-truth power laws
        dr_true_mm = (
            0.035
            * math.pow(pc_bar / 10.0, 0.80)
            * math.pow(tb_s, 0.90)
            * math.pow(tc_k / tmelt_k, 1.60)
        )
        kt_true = 1.0 + 0.45 * math.pow(dg_mm / rf_mm, 0.55) * math.pow(dg_mm / tw_mm, 0.30)

        # Compute realistic eta_c* decreasing smoothly with smaller L*/Dt and lower Re
        mdot_est = 0.22 + 0.008 * pc_bar
        mu_gas = 6.5e-5 * math.pow(tc_k / 1800.0, 0.65)
        re_est = (4.0 * mdot_est) / (math.pi * dt_m * mu_gas)
        eta_true = 1.0 - 0.85 * math.pow(l_star / dt_m, -0.45) * math.pow(re_est, -0.12)
        eta_true = min(0.99, max(0.75, eta_true))

        entry = ExperimentalEntry(
            design_run_id=f"parent-run-{idx:02d}",
            propellant_id="KNSO",
            casing_material_id="Al_6061_T6",
            nozzle_material_id="Isomolded_Graphite",
            measured_grain_mass_kg=mdot_est * tb_s,
            measured_grain_density_kg_m3=1840.0,
            throat_diameter_initial_m=dt_m,
            post_burn_throat_erosion_mm=dr_true_mm,
            peak_chamber_pressure_Pa=pc_pa,
            avg_chamber_pressure_Pa=0.90 * pc_pa,
            burn_duration_s=tb_s,
            total_impulse_Ns=1180.0 * mdot_est * tb_s,
            external_thermocouple_peak_K=t_ext_k,
            chamber_l_star_m=l_star,
            expansion_ratio=6.5,
            kn_avg=195.0,
            flame_temp_K=tc_k,
            nozzle_melt_temp_K=tmelt_k,
            c_star_ideal_m_s=1050.0,
            c_star_measured_m_s=1050.0 * eta_true,
            measured_eta_c_star=eta_true,
            groove_depth_m=dg_mm * 1.0e-3,
            groove_fillet_m=rf_mm * 1.0e-3,
            casing_wall_thickness_m=tw_mm * 1.0e-3,
            measured_hoop_strain=0.0014,
            hydrostatic_proof_pressure_Pa=1.5 * pc_pa,
            measured_stress_concentration_kt=kt_true,
            soot_slag_deposition=(idx % 2 == 1),
            oring_scorching=(idx >= 4),
            machining_tolerance_dev_mm=0.02,
            inspection_notes=f"Workshop static fire #{idx + 1}; calibrated calipers.",
        )
        _, bundle = record_experimental_entry(entry, db_path=db_path, auto_discover=False)

    assert bundle is not None
    return discover_physical_laws(db_path=db_path)


def test_experimental_ingestion_buckingham_pi_and_symbolic_law_discovery(tmp_path: Path) -> None:
    """Verify manual SQLite ingestion, Pi-groups, SymPy equation recovery, and R^2 accuracy."""
    db_file = tmp_path / "polecat_memory.db"
    # Non-existent DB must return None without side-effect file creation
    assert load_active_empirical_laws(db_file) is None
    assert not db_file.exists()

    bundle = _seed_synthetic_workshop_db(db_file)
    assert db_file.exists()
    assert bundle.observation_count == 6
    assert len(bundle.all_laws()) == 4

    obs = list_experimental_observations(db_path=db_file)
    assert len(obs) == 6
    assert any(o.design_run_id == "parent-run-00" for o in obs)

    pi0 = compute_buckingham_pi_groups(obs[0])
    assert pi0.Re > 1.0e4
    assert 0.65 <= pi0.Pr <= 0.85
    assert pi0.L_star_over_Dt > 10.0
    assert pi0.Ae_over_At > 1.0
    assert pi0.Bi > 0.0

    # Verify explicit symbolic laws recover smooth relationships with high R^2 & zero NN weights
    assert bundle.throat_erosion is not None
    assert bundle.throat_erosion.r_squared > 0.90
    assert "P_c" in bundle.throat_erosion.sympy_expr
    assert "Δr_t" in bundle.throat_erosion.unicode_equation
    assert r"\Delta r_t" in bundle.throat_erosion.latex_equation

    assert bundle.discharge_efficiency is not None
    assert bundle.discharge_efficiency.r_squared > 0.85
    assert "L_star_over_Dt" in bundle.discharge_efficiency.sympy_expr
    assert "Re" in bundle.discharge_efficiency.sympy_expr

    assert bundle.stress_concentration is not None
    assert bundle.stress_concentration.r_squared > 0.92
    assert "d_groove" in bundle.stress_concentration.sympy_expr
    kt_eval = bundle.predict_stress_concentration_kt(1.8e-3, 0.25e-3, 3.5e-3)
    assert kt_eval > 1.8

    assert bundle.thermal_biot_soak is not None
    assert "Bi" in bundle.thermal_biot_soak.sympy_expr

    # Reload persisted laws cleanly from SQLite
    reloaded = load_active_empirical_laws(db_file)
    assert reloaded is not None
    assert len(reloaded.all_laws()) == 4
    assert math.isclose(
        reloaded.predict_throat_erosion_m(5.5e6, 3.2, 1810.0, 3000.0),
        bundle.predict_throat_erosion_m(5.5e6, 3.2, 1810.0, 3000.0),
        rel_tol=1.0e-9,
    )


def test_deterministic_solvers_self_update_across_all_four_physics_modules(
    tmp_path: Path,
) -> None:
    """Verify Stage 24 active symbolic laws automatically update all 4 core physics solvers."""
    db_file = tmp_path / "polecat_memory.db"
    _seed_synthetic_workshop_db(db_file)

    solid_req = DesignRequirements(
        target_avg_thrust_N=700.0,
        burn_time_s=2.4,
        max_outer_diameter_m=0.072,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )

    # 1. ballistics_1d.py: empirical eta_c*, throat erosion dr_t(t), and calibrated Kt
    bal_base = solve_ballistics_1d(solid_req, use_empirical_laws=False)
    bal_emp = solve_ballistics_1d(solid_req, use_empirical_laws=True, memory_db_path=db_file)

    assert bal_base.state.propellant is not None
    assert bal_emp.state.propellant is not None
    assert bal_emp.state.propellant.eta_c_star != pytest.approx(
        bal_base.state.propellant.eta_c_star, abs=1.0e-5
    )
    assert (
        bal_emp.casing_sizing.total_wall_thickness_m > bal_base.casing_sizing.total_wall_thickness_m
    )
    assert any("empirical_laws(" in entry.message for entry in bal_emp.state.log)

    # 2. liquid_bipropellant.py: empirical eta_c* and thermal Biot hg multiplier
    liq_req = DesignRequirements(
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
    liq_base = solve_liquid_bipropellant(liq_req, use_empirical_laws=False)
    liq_emp = solve_liquid_bipropellant(liq_req, use_empirical_laws=True, memory_db_path=db_file)
    assert liq_emp.extra["eta_c_star_eff"] != pytest.approx(
        liq_base.extra["eta_c_star_eff"], abs=1.0e-5
    )

    # 3. thermal_coupling.py: calibrated Bartz HTC profile multiplier
    bartz_base = evaluate_bartz_profile(bal_base, use_empirical_laws=False)
    bartz_emp = evaluate_bartz_profile(bal_base, use_empirical_laws=True, memory_db_path=db_file)
    assert bartz_emp.throat_htc_W_m2K != pytest.approx(bartz_base.throat_htc_W_m2K, abs=1.0e-3)

    # 4. structural_check.py: empirical groove/casing Kt lowers stress margin vs nominal Barlow
    m_base = evaluate_empirical_structural_margin(bal_base, use_empirical_laws=False)
    m_emp = evaluate_empirical_structural_margin(
        bal_base, use_empirical_laws=True, memory_db_path=db_file
    )
    assert m_base["stress_concentration_kt"] == pytest.approx(1.0)
    assert m_emp["stress_concentration_kt"] > 1.5
    assert m_emp["margin_of_safety"] < m_base["margin_of_safety"]


def test_pure_analytical_symbolic_mode_bypasses_neural_surrogate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 100% Pure Analytical + Symbolic Mode runs NSGA-II with zero surrogate calls."""
    db_file = tmp_path / "polecat_memory.db"
    _seed_synthetic_workshop_db(db_file)

    solid_req = DesignRequirements(
        target_avg_thrust_N=650.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.070,
        design_chamber_pressure_Pa=4.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )

    def _forbid_neural(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("PolecatPhysicsSurrogate must NOT be trained in pure analytical mode")

    monkeypatch.setattr(opt_mod, "train_surrogate_model", _forbid_neural)
    monkeypatch.setattr(opt_mod, "generate_synthetic_fea_runs", _forbid_neural)

    cycle = opt_mod.optimize_engine_architecture(
        solid_req,
        output_dir=tmp_path / "opt_pure",
        pop_size=100,
        n_generations=20,
        pure_analytical_symbolic_mode=True,
        db_path=db_file,
    )
    assert cycle.solver_mode == "PURE_ANALYTICAL_SYMBOLIC"
    assert cycle.surrogate is None
    assert cycle.total_candidates_evaluated >= 2000
    assert cycle.best_verified.record.status is not None


def test_experimental_workshop_lab_gui_dialog_and_main_window_sync(tmp_path: Path) -> None:
    """Headless PySide6 test for ExperimentalWorkshopLabDialog & Pure Analytical sync."""
    app = _get_qapp()
    db_file = tmp_path / "polecat_memory.db"

    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=db_file,
    )
    assert win.experimental_lab_action.text() == "Experimental && Workshop Lab"
    assert not win.pure_analytical_checkbox.isChecked()

    dlg: ExperimentalWorkshopLabDialog = win.open_experimental_lab_dialog()
    lab = dlg.lab_widget

    entries = [
        (30.0, 1.5, 0.14, 0.89, 1.65, 345.0, "Cold soak run A"),
        (45.0, 2.5, 0.25, 0.91, 1.92, 375.0, "Minor soot ring; O-ring nominal"),
        (60.0, 3.6, 0.42, 0.93, 2.24, 412.0, "Noticeable throat glazing + minor hoop stretch"),
    ]
    for pc_bar, tb_s, dr_mm, eta_v, kt_v, t_ext, notes in entries:
        lab.design_run_id_combo.setEditText("gui-parent-run-01")
        lab.peak_pressure_bar_spin.setValue(pc_bar)
        lab.burn_duration_spin.setValue(tb_s)
        lab.throat_erosion_mm_spin.setValue(dr_mm)
        lab.measured_eta_cstar_spin.setValue(eta_v)
        lab.measured_kt_spin.setValue(kt_v)
        lab.thermocouple_peak_k_spin.setValue(t_ext)
        lab.inspection_notes_edit.setPlainText(notes)
        lab.submit_observation()

    html_text = lab.laws_browser.toHtml()
    assert "Thermochemical Nozzle Throat Erosion Law" in html_text
    assert "Characteristic Velocity Efficiency Law" in html_text
    assert "R^2 =" in html_text
    assert lab.observations_table.rowCount() == 3

    # Bidirectional sync of 100% Pure Analytical + Symbolic Mode
    lab.pure_analytical_checkbox.setChecked(True)
    app.processEvents()
    assert win.pure_analytical_checkbox.isChecked()

    win.pure_analytical_checkbox.setChecked(False)
    app.processEvents()
    assert not lab.pure_analytical_checkbox.isChecked()

    dlg.close()
    win.close()
    app.processEvents()
