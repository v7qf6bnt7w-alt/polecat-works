"""Dark-mode engineering workstation main window for Polecat Works — TAS Engineering."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.dfm_validator import validate_dfm
from polecat.cad.generator import generate_motor_cad
from polecat.cad.mesh_exporter import export_cad_and_fea_glb
from polecat.config import (
    BRITTLE_MATERIALS,
    DesignRequirements,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
)
from polecat.database import list_materials, list_propellants
from polecat.gui.telemetry_tabs import PolecatTelemetryTabs
from polecat.gui.viewport_3d import Polecat3DViewport
from polecat.gui.worker import GUIWorkerPayload, PipelineSolverWorker
from polecat.memory.design_store import get_design_run, resolve_memory_db_path
from polecat.solvers.ballistics_1d import solve_ballistics_1d

__all__ = [
    "DARK_WORKSTATION_QSS",
    "PolecatMainWindow",
]

DARK_WORKSTATION_QSS: Final[str] = """
QMainWindow, QWidget {
    background-color: #0B0F19;
    color: #E2E8F0;
    font-family: "JetBrains Mono", "Ubuntu Mono", monospace;
    font-size: 12px;
}
QDockWidget {
    background-color: #111827;
    border: 1px solid #1E293B;
    titlebar-close-icon: none;
}
QDockWidget::title {
    background-color: #111827;
    color: #38BDF8;
    padding: 6px 10px;
    font-weight: bold;
    border-bottom: 1px solid #1E293B;
}
QDoubleSpinBox, QComboBox, QPlainTextEdit, QTableWidget {
    background-color: #111827;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 6px;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #38BDF8;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #0284C7;
    color: #FFFFFF;
}
QPushButton:checked {
    background-color: #0369A1;
    color: #FFFFFF;
}
QProgressBar {
    background-color: #111827;
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    color: #F8FAFC;
}
QProgressBar::chunk {
    background-color: #38BDF8;
}
"""


class PolecatMainWindow(QMainWindow):
    """Top-level QMainWindow for Polecat Works — TAS Engineering."""

    def __init__(
        self,
        *,
        output_dir: str | os.PathLike[str] = "outputs/gui_session",
        memory_db_path: str | os.PathLike[str] | None = None,
        propellant_db_path: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._output_dir = Path(output_dir)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._propellant_db_path = propellant_db_path
        self._active_worker: PipelineSolverWorker | None = None

        self.setWindowTitle("Polecat Works — TAS Engineering | Solid Propulsion CEM Workstation")
        self.resize(1540, 940)
        self.setStyleSheet(DARK_WORKSTATION_QSS)

        # Center 3D Viewport
        self.viewport_3d = Polecat3DViewport(self)
        self.setCentralWidget(self.viewport_3d)

        # Left Parameter Dock bound to DesignRequirements
        self._build_left_control_dock()

        # Right Telemetry & Memory Dock
        self.telemetry_tabs = PolecatTelemetryTabs(
            memory_db_path=self._memory_db_path,
            parent=self,
        )
        self.telemetry_tabs.runSelected.connect(self.load_historical_run)
        right_dock = QDockWidget("Propulsion Telemetry, DFM Audit & Lineage Memory", self)
        right_dock.setWidget(self.telemetry_tabs)
        right_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right_dock)

        # Bottom Live Solver Console Drawer
        self._build_bottom_console_dock()

    def _build_left_control_dock(self) -> None:
        panel = QWidget(self)
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        brand = QLabel("POLECAT WORKS — TAS ENGINEERING")
        brand.setStyleSheet("color: #38BDF8; font-weight: 800; font-size: 13px;")
        vbox.addWidget(brand)

        form = QFormLayout()
        form.setSpacing(6)

        self.thrust_spin = QDoubleSpinBox()
        self.thrust_spin.setRange(10.0, 250_000.0)
        self.thrust_spin.setValue(800.0)
        self.thrust_spin.setSuffix(" N")
        form.addRow("Target Thrust:", self.thrust_spin)

        self.burn_time_spin = QDoubleSpinBox()
        self.burn_time_spin.setRange(0.2, 120.0)
        self.burn_time_spin.setValue(2.0)
        self.burn_time_spin.setDecimals(2)
        self.burn_time_spin.setSuffix(" s")
        form.addRow("Burn Time:", self.burn_time_spin)

        self.max_od_mm_spin = QDoubleSpinBox()
        self.max_od_mm_spin.setRange(15.0, 1000.0)
        self.max_od_mm_spin.setValue(75.0)
        self.max_od_mm_spin.setDecimals(1)
        self.max_od_mm_spin.setSuffix(" mm")
        form.addRow("Max Outer Diameter:", self.max_od_mm_spin)

        self.pressure_bar_spin = QDoubleSpinBox()
        self.pressure_bar_spin.setRange(5.0, 250.0)
        self.pressure_bar_spin.setValue(50.0)
        self.pressure_bar_spin.setDecimals(1)
        self.pressure_bar_spin.setSuffix(" bar")
        form.addRow("Chamber Pressure:", self.pressure_bar_spin)

        self.safety_factor_spin = QDoubleSpinBox()
        self.safety_factor_spin.setRange(1.1, 5.0)
        self.safety_factor_spin.setValue(1.5)
        self.safety_factor_spin.setDecimals(2)
        form.addRow("Safety Factor:", self.safety_factor_spin)

        self.propellant_combo = QComboBox()
        for pid in list_propellants(self._propellant_db_path):
            self.propellant_combo.addItem(pid.value, pid)
        form.addRow("Propellant:", self.propellant_combo)

        all_mats = list_materials(self._propellant_db_path)
        self.casing_mat_combo = QComboBox()
        for mid in all_mats:
            if mid not in BRITTLE_MATERIALS:
                self.casing_mat_combo.addItem(mid.value, mid)
        form.addRow("Casing Material:", self.casing_mat_combo)

        self.nozzle_mat_combo = QComboBox()
        for mid in all_mats:
            self.nozzle_mat_combo.addItem(mid.value, mid)
        idx_graph = self.nozzle_mat_combo.findText(MaterialId.ISOMOLDED_GRAPHITE.value)
        if idx_graph >= 0:
            self.nozzle_mat_combo.setCurrentIndex(idx_graph)
        form.addRow("Nozzle Material:", self.nozzle_mat_combo)

        self.mfg_profile_combo = QComboBox()
        for prof in ManufacturingProfile:
            self.mfg_profile_combo.addItem(prof.value, prof)
        form.addRow("DFM Profile:", self.mfg_profile_combo)

        vbox.addLayout(form)

        self.self_learn_checkbox = QCheckBox("Self-Learn / Bayesian NSGA-II Optimize")
        self.self_learn_checkbox.setChecked(False)
        vbox.addWidget(self.self_learn_checkbox)

        self.run_button = QPushButton("Execute CEM + CAD + FEA Pipeline")
        self.run_button.clicked.connect(self.trigger_pipeline_run)
        vbox.addWidget(self.run_button)
        vbox.addStretch(1)

        left_dock = QDockWidget("Mission & Manufacturing Parameters", self)
        left_dock.setWidget(panel)
        left_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left_dock)

    def _build_bottom_console_dock(self) -> None:
        drawer = QWidget(self)
        vbox = QVBoxLayout(drawer)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(4)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        vbox.addWidget(self.progress_bar)

        self.console_log = QPlainTextEdit()
        self.console_log.setReadOnly(True)
        self.console_log.setMaximumBlockCount(1000)
        self.console_log.appendPlainText("[Polecat Works — TAS Engineering] Workstation ready.")
        vbox.addWidget(self.console_log)

        bottom_dock = QDockWidget("Live Solver & CalculiX Console", self)
        bottom_dock.setWidget(drawer)
        bottom_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom_dock)

    def current_design_requirements(self) -> DesignRequirements:
        """Build strict-SI :class:`DesignRequirements` from the left control panel widgets."""
        return DesignRequirements(
            target_avg_thrust_N=float(self.thrust_spin.value()),
            burn_time_s=float(self.burn_time_spin.value()),
            max_outer_diameter_m=float(self.max_od_mm_spin.value()) * 1.0e-3,
            design_chamber_pressure_Pa=float(self.pressure_bar_spin.value()) * 1.0e5,
            safety_factor=float(self.safety_factor_spin.value()),
            propellant_id=PropellantId(self.propellant_combo.currentText()),
            casing_material_id=MaterialId(self.casing_mat_combo.currentText()),
            nozzle_material_id=MaterialId(self.nozzle_mat_combo.currentText()),
        )

    def current_manufacturing_profile(self) -> ManufacturingProfile:
        return ManufacturingProfile(self.mfg_profile_combo.currentText())

    def trigger_pipeline_run(
        self,
        *,
        run_fea: bool = True,
        run_thermal: bool = True,
    ) -> PipelineSolverWorker:
        """Launch the non-blocking ``PipelineSolverWorker`` thread."""
        req = self.current_design_requirements()
        prof = self.current_manufacturing_profile()
        self.run_button.setEnabled(False)
        self.progress_bar.setValue(0)

        worker = PipelineSolverWorker(
            req,
            manufacturing_profile=prof,
            self_learn=bool(self.self_learn_checkbox.isChecked()),
            run_fea=run_fea,
            run_thermal=run_thermal,
            output_dir=self._output_dir,
            memory_db_path=self._memory_db_path,
            propellant_db_path=self._propellant_db_path,
            parent=self,
        )
        worker.progressChanged.connect(self._on_worker_progress)
        worker.runCompleted.connect(self._on_worker_completed)
        worker.runFailed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()
        return worker

    def _on_worker_progress(self, stage: str, pct: int, log_line: str) -> None:
        self.progress_bar.setValue(pct)
        self.progress_bar.setFormat(f"{stage} ({pct}%)")
        self.console_log.appendPlainText(log_line)

    def _on_worker_completed(self, payload_obj: object) -> None:
        self.run_button.setEnabled(True)
        assert isinstance(payload_obj, GUIWorkerPayload)
        p = payload_obj

        self.viewport_3d.load_mesh_bundle(p.mesh_bundle)
        self.telemetry_tabs.update_ballistics_plot(
            p.ballistics.t,
            p.ballistics.P_c,
            p.ballistics.F_thrust,
            p.ballistics.K_n,
        )

        barlow_pa = p.record.solved_metrics.get("barlow_hoop_stress_Pa", 8.0e7)
        vm_pa = p.record.solved_metrics.get("peak_von_mises_stress_Pa", 9.5e7)
        allow_pa = (
            p.fea.allowable_stress_Pa
            if p.fea is not None
            else (
                p.state.structural.allowable_stress_Pa / p.state.requirements.safety_factor
                if p.state.structural is not None
                else 1.75e8
            )
        )
        dfm_rows = tuple(
            (
                c.check_name,
                f"{c.observed_value:.4g} {c.units}",
                f"{c.limit_value:.4g} {c.units}",
                c.passed,
            )
            for c in p.dfm.checks
        )
        self.telemetry_tabs.update_dfm_and_safety_audit(
            barlow_stress_pa=barlow_pa,
            fea_von_mises_pa=vm_pa,
            allowable_stress_pa=allow_pa,
            thermal_soak_margin=p.record.thermal_soak_margin,
            mc_worst_case_fos=p.dfm.monte_carlo.worst_case_safety_factor,
            required_fos=p.state.requirements.safety_factor,
            dfm_profile=p.dfm.profile.value,
            dfm_passed=p.dfm.passed,
            dfm_checks=dfm_rows,
        )
        self.telemetry_tabs.refresh_memory_table()

    def _on_worker_failed(self, err_msg: str) -> None:
        self.run_button.setEnabled(True)
        self.console_log.appendPlainText(f"[ERROR] {err_msg}")

    def load_historical_run(self, run_id: str) -> None:
        """Reload a historical design run from ``polecat_memory.db`` into the 3D view & plots."""
        rec = get_design_run(run_id, db_path=self._memory_db_path)
        req = rec.requirements

        self.thrust_spin.setValue(req.target_avg_thrust_N)
        self.burn_time_spin.setValue(req.burn_time_s)
        self.max_od_mm_spin.setValue(req.max_outer_diameter_m * 1.0e3)
        self.pressure_bar_spin.setValue(req.design_chamber_pressure_Pa * 1.0e-5)
        self.safety_factor_spin.setValue(req.safety_factor)

        sol = solve_ballistics_1d(req, db_path=self._propellant_db_path)
        reload_dir = self._output_dir / f"reloaded_{run_id}"
        cad = generate_motor_cad(sol.state, output_dir=reload_dir, db_path=self._propellant_db_path)
        dfm = validate_dfm(
            cad,
            profile=rec.dfm_profile,
            memory_db_path=self._memory_db_path,
            db_path=self._propellant_db_path,
        )
        bundle = export_cad_and_fea_glb(cad, output_dir=reload_dir / "meshes")

        self.viewport_3d.load_mesh_bundle(bundle)
        self.telemetry_tabs.update_ballistics_plot(sol.t, sol.P_c, sol.F_thrust, sol.K_n)
        self.telemetry_tabs.update_dfm_and_safety_audit(
            barlow_stress_pa=rec.solved_metrics.get("barlow_hoop_stress_Pa", 8.0e7),
            fea_von_mises_pa=rec.solved_metrics.get("peak_von_mises_stress_Pa", 9.5e7),
            allowable_stress_pa=1.75e8,
            thermal_soak_margin=rec.thermal_soak_margin,
            mc_worst_case_fos=dfm.monte_carlo.worst_case_safety_factor,
            required_fos=req.safety_factor,
            dfm_profile=rec.dfm_profile,
            dfm_passed=rec.dfm_passed,
        )
        self.console_log.appendPlainText(f"[Memory] Reloaded historical run {run_id}.")
