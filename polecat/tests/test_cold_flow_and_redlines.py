"""End-to-end validation suite for Stage 19 Cold-Flow Qualification & Redline Compiler."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from polecat.config import (
    DesignRequirements,
    EngineState,
    InjectorType,
    LiquidEngineConfig,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat.daq.cold_flow import (
    ColdFlowSimulant,
    generate_synthetic_cold_flow_log,
    list_cold_flow_qualifications,
    parse_cold_flow_log,
    qualify_cold_flow_and_update_models,
    reynolds_cd_scaling_factor,
)
from polecat.daq.redline_compiler import (
    compile_and_export_redlines,
    list_compiled_redlines,
)
from polecat.fluids.feed_network import FeedLineAnalysis, analyze_feed_network
from polecat.learning.surrogate_model import SurrogatePrediction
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
            coolant_channel_count=36,
        ),
    )


@pytest.mark.parametrize("simulant", [ColdFlowSimulant.WATER_293K, ColdFlowSimulant.GN2_293K])
def test_cold_flow_water_and_gn2_reynolds_scaling_and_csv_parsing(
    tmp_path: Path, db_path: Path, simulant: ColdFlowSimulant
) -> None:
    assert reynolds_cd_scaling_factor(2.5e5, 2.5e5) == pytest.approx(1.0)
    assert reynolds_cd_scaling_factor(3.0e5, 4.0e4) > 1.0

    sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    df = generate_synthetic_cold_flow_log(
        sol,
        simulant=simulant,
        cd_ox_factor=0.94,
        cd_fuel_factor=0.96,
        jacket_friction_factor=1.22,
    )
    csv_path = tmp_path / f"cold_flow_{simulant.value}.csv"
    df.to_csv(csv_path, index=False)

    parsed = parse_cold_flow_log(csv_path)
    assert len(parsed) == len(df)

    res = qualify_cold_flow_and_update_models(
        sol,
        csv_path,
        simulant=simulant,
        run_id=f"cf_{simulant.value}",
        db_path=db_path,
    )
    assert 0.35 < res.calibration.cd_ox_cold < 0.96
    assert 0.35 < res.calibration.cd_ox_hot < 0.96
    assert 0.35 < res.calibration.cd_fuel_cold < 0.96
    assert 0.35 < res.calibration.cd_fuel_hot < 0.96
    assert res.calibration.f_darcy_exp > res.calibration.f_darcy_predicted
    assert res.calibration.jacket_friction_multiplier > 1.05
    assert len(res.ox_curve.mdot_kg_s) >= 5
    assert len(res.ox_curve.predicted_dp_bar) == len(res.ox_curve.measured_dp_bar)


def test_cold_flow_closed_loop_updates_stage16b_and_stage17_without_double_scaling(
    tmp_path: Path, db_path: Path
) -> None:
    sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)
    base_feed = analyze_feed_network(sol, db_path=db_path)

    df = generate_synthetic_cold_flow_log(
        sol,
        simulant=ColdFlowSimulant.WATER_293K,
        cd_ox_factor=0.88,
        cd_fuel_factor=0.90,
        jacket_friction_factor=1.40,
    )
    mem_db = tmp_path / "cf_mem.db"
    qual = qualify_cold_flow_and_update_models(
        sol,
        df,
        simulant=ColdFlowSimulant.WATER_293K,
        run_id="loop_test",
        memory_db_path=mem_db,
        db_path=db_path,
    )

    assert sol.state.regen_cooling is not None
    assert qual.updated_liquid_solution.state.regen_cooling is not None
    assert (
        qual.updated_liquid_solution.state.regen_cooling.coolant_pressure_drop_Pa
        > sol.state.regen_cooling.coolant_pressure_drop_Pa
    )
    assert qual.updated_liquid_solution.extra["cold_flow_calibrated"] is True

    # Ensure closed-loop Stage 17 increases required tank pressure and never double-applies scaling
    updated_feed = analyze_feed_network(
        qual.updated_liquid_solution,
        cold_flow_calibration=qual.calibration,
        db_path=db_path,
    )
    assert (
        updated_feed.fuel.summary.required_tank_pressure_Pa
        > base_feed.fuel.summary.required_tank_pressure_Pa
    )
    direct_from_updated = qual.updated_feed_analysis
    assert isinstance(direct_from_updated, type(updated_feed))
    assert updated_feed.fuel.summary.required_tank_pressure_Pa == pytest.approx(
        direct_from_updated.fuel.summary.required_tank_pressure_Pa
    )
    assert isinstance(updated_feed.fuel, FeedLineAnalysis)

    rows = list_cold_flow_qualifications(mem_db)
    assert len(rows) == 1
    assert rows[0].run_id == "loop_test"
    assert rows[0].qualified_for_hot_fire is True


def test_quadrant_imbalance_flagged_above_three_percent(db_path: Path) -> None:
    sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)

    df_ok = generate_synthetic_cold_flow_log(
        sol,
        quadrant_bias_pct=(0.0, 0.8, -0.5, -0.3),
    )
    res_ok = qualify_cold_flow_and_update_models(sol, df_ok, db_path=db_path)
    assert res_ok.calibration.max_quadrant_imbalance_pct <= 3.0
    assert res_ok.calibration.quadrant_imbalance_flagged is False
    assert res_ok.calibration.qualified_for_hot_fire is True

    df_bad = generate_synthetic_cold_flow_log(
        sol,
        quadrant_bias_pct=(0.0, -7.5, 2.5, 5.0),
    )
    res_bad = qualify_cold_flow_and_update_models(sol, df_bad, db_path=db_path)
    assert res_bad.calibration.max_quadrant_imbalance_pct > 3.0
    assert res_bad.calibration.quadrant_imbalance_flagged is True
    assert res_bad.calibration.qualified_for_hot_fire is False
    assert "HOLD" in res_bad.imbalance_message


def test_redline_compiler_surrogate_3sigma_cpp_compile_and_micropython_exec(
    tmp_path: Path, db_path: Path
) -> None:
    sol = solve_liquid_bipropellant(_liquid_req(), db_path=db_path)

    class _StubSurrogate:
        def predict_one(
            self,
            requirements: DesignRequirements,
            state: EngineState | None = None,
            *,
            mode: str = "ensemble",
            wall_temperature_K: float = 380.0,
            propellant_db_path: str | os.PathLike[str] | None = None,
        ) -> SurrogatePrediction:
            _ = (requirements, state, mode, wall_temperature_K, propellant_db_path)
            return SurrogatePrediction(
                S_vm_max_mean_Pa=1.4e8,
                S_vm_max_std_Pa=1.2e7,
                max_radial_deflection_mean_m=2.0e-4,
                max_radial_deflection_std_m=2.0e-5,
                dry_mass_mean_kg=2.1,
                dry_mass_std_kg=0.05,
                total_impulse_mean_Ns=6000.0,
                total_impulse_std_Ns=240.0,
            )

    mem_db = tmp_path / "redline_mem.db"
    artifacts = compile_and_export_redlines(
        sol.state,
        run_id="stage19_e2e",
        surrogate=_StubSurrogate(),  # type: ignore[arg-type]
        t_s=sol.t_s.tolist(),
        pc_Pa=sol.P_c_Pa.tolist(),
        output_dir=tmp_path / "daq",
        memory_db_path=mem_db,
        db_path=db_path,
    )

    assert artifacts.cpp_header_path.is_file()
    assert artifacts.micropython_path.is_file()

    env = artifacts.envelope
    assert env.ignition_window_s == pytest.approx(0.25)
    assert env.pc_ignition_max_bar > env.pc_steady_max_bar > env.pc_steady_min_bar > 0.0
    assert len(env.t_knots_s) == 32
    assert env.pc_low_bar[0] == 0.0
    assert any(p > 0.0 for p in env.pc_low_bar)
    assert env.dt_dt_max_K_s > 0.0
    assert env.t_wall_abort_K > 400.0
    assert env.t_valve_ack_max_ms >= 95.0

    # 1. Verify C++17 header compiles cleanly via #include with -Wall -Wextra -Werror
    gpp = shutil.which("g++")
    if gpp is not None:
        driver_cpp = tmp_path / "check_redlines.cpp"
        driver_cpp.write_text(
            f'#include "{artifacts.cpp_header_path.name}"\n'
            "int main() {\n"
            "  auto c = polecat_redlines::check_abort(1.0f, 30.0f, 350.0f, 5.0f, 10.0f);\n"
            "  return (c == polecat_redlines::AbortCode::NOMINAL) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        bin_path = tmp_path / "check_redlines"
        proc = subprocess.run(
            [
                gpp,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(artifacts.cpp_header_path.parent),
                str(driver_cpp),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert run_proc.returncode == 0

    # 2. Load and execute exported MicroPython abort logic
    spec = importlib.util.spec_from_file_location("polecat_mpy_test", artifacts.micropython_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    nom_pc_bar = float(sol.state.requirements.design_chamber_pressure_Pa) * 1.0e-5
    assert mod.check_abort(1.5, nom_pc_bar, 340.0, 12.0, 20.0) == mod.AbortCode.NOMINAL
    assert (
        mod.check_abort(0.10, env.pc_ignition_max_bar + 5.0, 340.0, 12.0, 10.0)
        == mod.AbortCode.IGNITION_HARD_START
    )
    assert (
        mod.check_abort(1.5, env.pc_steady_max_bar + 10.0, 340.0, 12.0, 20.0)
        == mod.AbortCode.STEADY_OVER_PRESSURE
    )
    assert (
        mod.check_abort(1.5, env.pc_steady_min_bar * 0.4, 340.0, 12.0, 20.0)
        == mod.AbortCode.FLAMEOUT_UNDER_PRESSURE
    )
    assert (
        mod.check_abort(1.5, nom_pc_bar, env.t_wall_abort_K + 25.0, 12.0, 20.0)
        == mod.AbortCode.WALL_OVER_TEMP
    )
    assert (
        mod.check_abort(1.5, nom_pc_bar, 340.0, env.dt_dt_max_K_s + 25.0, 20.0)
        == mod.AbortCode.THERMAL_RUNAWAY_DT_DT
    )
    assert (
        mod.check_abort(0.8, 0.5, 310.0, 2.0, env.t_valve_ack_max_ms + 50.0)
        == mod.AbortCode.VALVE_ACK_TIMEOUT
    )

    rec_list = list_compiled_redlines(mem_db)
    assert len(rec_list) == 1
    assert rec_list[0].run_id == "stage19_e2e"


def test_gui_cold_flow_and_redline_export_panel(
    tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from polecat.gui.main_window import PolecatMainWindow

    app: QApplication = _get_qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_s19_out",
        memory_db_path=tmp_path / "gui_s19_mem.db",
        propellant_db_path=db_path,
    )
    panel = win.telemetry_tabs.cold_flow_panel
    panel._output_dir = tmp_path / "gui_daq"
    assert win.telemetry_tabs.tabText(3) == "Cold-Flow & Redline Export"
    assert "background-color: #000000" in panel.styleSheet().lower()

    qual_res = panel.run_cold_flow_qualification()
    assert qual_res.calibration.cd_ox_hot > 0.3
    x_pred, y_pred = panel.pred_inj_curve.getData()
    x_meas, y_meas = panel.meas_inj_curve.getData()
    assert x_pred is not None
    assert y_pred is not None
    assert len(x_pred) >= 3
    assert x_meas is not None
    assert y_meas is not None
    assert len(x_meas) == len(x_pred)

    artifacts = panel.export_microcontroller_redlines(tmp_path / "gui_daq")
    assert artifacts.cpp_header_path.is_file()
    assert artifacts.micropython_path.is_file()
    assert panel.metrics_table.rowCount() >= 8
    assert artifacts.cpp_header_path.name in win.console_log.toPlainText()

    win.close()
    app.processEvents()
