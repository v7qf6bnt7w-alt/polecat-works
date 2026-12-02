"""Pure-black obsidian Cold-Flow Qualification & Microcontroller Redline Export panel."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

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
    ColdFlowQualificationResult,
    ColdFlowSimulant,
    generate_synthetic_cold_flow_log,
    qualify_cold_flow_and_update_models,
)
from polecat.daq.redline_compiler import (
    DEFAULT_DAQ_OUTPUT_DIR,
    CompiledRedlineArtifacts,
    RedlineEnvelope,
    compile_and_export_redlines,
    compile_redline_envelope,
)
from polecat.gui.theme import ACCENT_AMBER, ACCENT_CRIMSON, ACCENT_WHITE, PURE_BLACK, TEXT_PRIMARY
from polecat.solvers.base_propulsion import PropulsionSolution
from polecat.solvers.liquid_bipropellant import solve_liquid_bipropellant

__all__ = [
    "PolecatColdFlowRedlinePanel",
]


def _default_liquid_requirements() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=1200.0,
        burn_time_s=4.0,
        max_outer_diameter_m=0.090,
        design_chamber_pressure_Pa=3.0e6,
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


class PolecatColdFlowRedlinePanel(QWidget):
    """Pure-black ``#000000`` Cold-Flow Qualification & E-Stop Redline Export panel."""

    qualificationCompleted = Signal(object)
    redlinesExported = Signal(object)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        propellant_db_path: str | os.PathLike[str] | None = None,
        output_dir: str | os.PathLike[str] = DEFAULT_DAQ_OUTPUT_DIR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path = Path(memory_db_path) if memory_db_path is not None else None
        self._propellant_db_path = propellant_db_path
        self._output_dir = Path(output_dir)

        self._active_run_id: str = "polecat_default"
        self._active_state: EngineState | None = None
        self._active_t_s: tuple[float, ...] | None = None
        self._active_pc_pa: tuple[float, ...] | None = None
        self._liquid_solution: PropulsionSolution | None = None
        self._loaded_csv_path: Path | None = None
        self._last_qualification: ColdFlowQualificationResult | None = None
        self._last_envelope: RedlineEnvelope | None = None

        self.setStyleSheet(f"background-color: {PURE_BLACK}; color: {TEXT_PRIMARY};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Controls Row
        controls = QHBoxLayout()
        controls.setSpacing(6)
        sim_lbl = QLabel("Simulant:")
        sim_lbl.setObjectName("secondaryLabel")
        controls.addWidget(sim_lbl)

        self.simulant_combo = QComboBox()
        for sim in ColdFlowSimulant:
            self.simulant_combo.addItem(sim.value, sim)
        controls.addWidget(self.simulant_combo)

        self.load_csv_btn = QPushButton("Load Cold-Flow CSV")
        self.load_csv_btn.clicked.connect(self._on_load_csv_clicked)
        controls.addWidget(self.load_csv_btn)

        self.run_qual_btn = QPushButton("Qualify Cold-Flow")
        self.run_qual_btn.clicked.connect(lambda: self.run_cold_flow_qualification())
        controls.addWidget(self.run_qual_btn)

        self.export_redlines_btn = QPushButton("Export Microcontroller Redlines")
        self.export_redlines_btn.setStyleSheet(
            f"border: 1px solid {ACCENT_CRIMSON}; color: {ACCENT_WHITE}; font-weight: bold;"
        )
        self.export_redlines_btn.clicked.connect(self._on_export_redlines_clicked)
        controls.addWidget(self.export_redlines_btn)
        controls.addStretch(1)
        layout.addLayout(controls)

        # Predicted vs. Measured Delta_P vs mdot Plot (#000000 pure-black canvas)
        pg.setConfigOption("background", PURE_BLACK)
        pg.setConfigOption("foreground", TEXT_PRIMARY)
        self.dp_plot = pg.PlotWidget(title="Predicted vs. Cold-Flow Delta_P vs. mdot")
        self.dp_plot.setBackground(PURE_BLACK)
        self.dp_plot.setLabel("bottom", "Mass Flow Rate mdot", units="kg/s")
        self.dp_plot.setLabel("left", "Pressure Drop Delta_P", units="bar")
        self.dp_plot.showGrid(x=True, y=True, alpha=0.22)
        self.dp_plot.addLegend()

        self.pred_inj_curve = self.dp_plot.plot(
            pen=pg.mkPen(ACCENT_WHITE, width=2.0, style=Qt.PenStyle.DashLine),
            name="Predicted Injector dP [bar]",
        )
        self.meas_inj_curve = self.dp_plot.plot(
            pen=pg.mkPen(ACCENT_AMBER, width=2.2),
            symbol="o",
            symbolSize=5,
            symbolBrush=ACCENT_AMBER,
            name="Cold-Flow Measured Injector dP [bar]",
        )
        self.jkt_meas_curve = self.dp_plot.plot(
            pen=pg.mkPen(ACCENT_CRIMSON, width=2.0),
            symbol="t",
            symbolSize=5,
            symbolBrush=ACCENT_CRIMSON,
            name="Cold-Flow Jacket dP [bar]",
        )
        layout.addWidget(self.dp_plot, stretch=3)

        # Calibration & Redline Summary Table
        self.metrics_table = QTableWidget(0, 3)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Cold-Flow / Redline Metric", "Value", "Gate"]
        )
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.metrics_table, stretch=2)

    def _ensure_liquid_solution(self) -> PropulsionSolution:
        if self._liquid_solution is not None:
            return self._liquid_solution
        if (
            self._active_state is not None
            and self._active_state.propulsion_regime is PropulsionRegime.LIQUID_REGEN
        ):
            self._liquid_solution = solve_liquid_bipropellant(
                self._active_state.requirements, db_path=self._propellant_db_path
            )
            return self._liquid_solution
        self._liquid_solution = solve_liquid_bipropellant(
            _default_liquid_requirements(), db_path=self._propellant_db_path
        )
        return self._liquid_solution

    def set_active_engine_state(
        self,
        state: EngineState,
        *,
        run_id: str,
        t_s: Sequence[float] | None = None,
        pc_Pa: Sequence[float] | None = None,
    ) -> None:
        """Bind a converged ``EngineState`` for cold-flow checks & redline export."""
        self._active_state = state
        self._active_run_id = run_id
        self._active_t_s = tuple(float(v) for v in t_s) if t_s is not None else None
        self._active_pc_pa = tuple(float(v) for v in pc_Pa) if pc_Pa is not None else None
        if state.propulsion_regime is PropulsionRegime.LIQUID_REGEN:
            self._liquid_solution = solve_liquid_bipropellant(
                state.requirements, db_path=self._propellant_db_path
            )
        self._last_envelope = compile_redline_envelope(
            state,
            run_id=run_id,
            t_s=self._active_t_s,
            pc_Pa=self._active_pc_pa,
            db_path=self._propellant_db_path,
        )
        self._refresh_table()

    def _on_load_csv_clicked(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select Cold-Flow Qualification CSV",
            ".",
            "CSV Files (*.csv);;All Files (*)",
        )
        if chosen:
            self._loaded_csv_path = Path(chosen)
            self.run_cold_flow_qualification(self._loaded_csv_path)

    def run_cold_flow_qualification(
        self,
        csv_path: str | os.PathLike[str] | None = None,
    ) -> ColdFlowQualificationResult:
        """Run cold-flow hydraulic extraction, update Stages 16B/17 curves & table."""
        sol = self._ensure_liquid_solution()
        simulant = ColdFlowSimulant(self.simulant_combo.currentText())
        src_path = Path(csv_path) if csv_path is not None else self._loaded_csv_path
        log_input = (
            src_path
            if src_path is not None and src_path.is_file()
            else generate_synthetic_cold_flow_log(sol, simulant=simulant)
        )
        res = qualify_cold_flow_and_update_models(
            sol,
            log_input,
            simulant=simulant,
            run_id=self._active_run_id,
            memory_db_path=self._memory_db_path,
            db_path=self._propellant_db_path,
        )
        self._last_qualification = res
        self._liquid_solution = res.updated_liquid_solution
        if self._active_state is None:
            self._active_state = res.updated_liquid_solution.state

        self.pred_inj_curve.setData(
            np.asarray(res.ox_curve.mdot_kg_s, dtype=np.float64),
            np.asarray(res.ox_curve.predicted_dp_bar, dtype=np.float64),
        )
        self.meas_inj_curve.setData(
            np.asarray(res.ox_curve.mdot_kg_s, dtype=np.float64),
            np.asarray(res.ox_curve.measured_dp_bar, dtype=np.float64),
        )
        self.jkt_meas_curve.setData(
            np.asarray(res.jacket_curve.mdot_kg_s, dtype=np.float64),
            np.asarray(res.jacket_curve.measured_dp_bar, dtype=np.float64),
        )
        self._refresh_table()
        self.qualificationCompleted.emit(res)
        return res

    def _on_export_redlines_clicked(self) -> None:
        self.export_microcontroller_redlines()

    def export_microcontroller_redlines(
        self,
        output_dir: str | os.PathLike[str] | None = None,
    ) -> CompiledRedlineArtifacts:
        """Compile ``+/- 3*sigma`` thresholds and write C++ ``.h`` + MicroPython ``.py``."""
        target_state = self._active_state
        t_seq = self._active_t_s
        pc_seq = self._active_pc_pa
        if target_state is None:
            sol = self._ensure_liquid_solution()
            target_state = sol.state
            t_seq = tuple(float(v) for v in sol.t_s)
            pc_seq = tuple(float(v) for v in sol.P_c_Pa)

        artifacts = compile_and_export_redlines(
            target_state,
            run_id=self._active_run_id,
            t_s=t_seq,
            pc_Pa=pc_seq,
            output_dir=Path(output_dir) if output_dir is not None else self._output_dir,
            memory_db_path=self._memory_db_path,
            db_path=self._propellant_db_path,
        )
        self._last_envelope = artifacts.envelope
        self._refresh_table(exported=artifacts)
        self.redlinesExported.emit(artifacts)
        return artifacts

    def _refresh_table(self, *, exported: CompiledRedlineArtifacts | None = None) -> None:
        rows: list[tuple[str, str, bool]] = []
        if self._last_qualification is not None:
            cal = self._last_qualification.calibration
            rows.extend(
                [
                    (
                        "Cd_ox (Cold / Hot Scaled)",
                        f"{cal.cd_ox_cold:.3f} / {cal.cd_ox_hot:.3f}",
                        True,
                    ),
                    (
                        "Cd_fuel (Cold / Hot Scaled)",
                        f"{cal.cd_fuel_cold:.3f} / {cal.cd_fuel_hot:.3f}",
                        True,
                    ),
                    (
                        "Jacket f_darcy_exp vs. Predicted",
                        f"{cal.f_darcy_exp:.4f} (pred {cal.f_darcy_predicted:.4f})",
                        True,
                    ),
                    (
                        "Quadrant Flow Imbalance (<= 3.0%)",
                        f"{cal.max_quadrant_imbalance_pct:.2f}%",
                        not cal.quadrant_imbalance_flagged,
                    ),
                ]
            )
        if self._last_envelope is not None:
            env = self._last_envelope
            rows.extend(
                [
                    (
                        "Ignition Ceiling (0..0.25s)",
                        f"{env.pc_ignition_max_bar:.2f} bar",
                        True,
                    ),
                    (
                        "Steady Pc Envelope [Low .. High]",
                        f"{env.pc_steady_min_bar:.2f} .. {env.pc_steady_max_bar:.2f} bar",
                        True,
                    ),
                    (
                        "Thermal Rate / Wall Abort",
                        f"{env.dt_dt_max_K_s:.1f} K/s | {env.t_wall_abort_K:.1f} K",
                        True,
                    ),
                    (
                        "Valve-to-Pc Ack Timeout",
                        f"{env.t_valve_ack_max_ms:.1f} ms",
                        True,
                    ),
                ]
            )
        if exported is not None:
            rows.append(
                (
                    "Firmware Files Exported",
                    f"{exported.cpp_header_path.name} + {exported.micropython_path.name}",
                    True,
                )
            )

        self.metrics_table.setRowCount(len(rows))
        for r_idx, (name, val, ok) in enumerate(rows):
            self.metrics_table.setItem(r_idx, 0, QTableWidgetItem(name))
            self.metrics_table.setItem(r_idx, 1, QTableWidgetItem(val))
            gate_item = QTableWidgetItem("PASS / ARMED" if ok else "HOLD (>3%)")
            gate_item.setForeground(QColor("#22C55E") if ok else QColor(ACCENT_CRIMSON))
            self.metrics_table.setItem(r_idx, 2, gate_item)
