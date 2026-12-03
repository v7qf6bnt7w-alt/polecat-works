"""Telemetry tabs: pyqtgraph ballistics plot, DFM/safety audit table, & SQLite memory browser."""

from __future__ import annotations

import os

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.dfm_validator import DFMValidationReport
from polecat.cad.generator import CADAssemblyResult
from polecat.cad.gimbal_generator import GimbalCadResult
from polecat.config import EngineState
from polecat.daq.as_built_verifier import PreFireCertificate
from polecat.fea.thermal_coupling import ThermalCouplingResult
from polecat.fea.topology_opt import BESOTopologySolution
from polecat.gui.campaign_panel import PolecatCampaignMonitorPanel
from polecat.gui.causal_inspector_panel import PolecatCausalInspectorPanel
from polecat.gui.cold_flow_panel import PolecatColdFlowRedlinePanel
from polecat.gui.metrology_panel import PolecatAsBuiltMetrologyPanel
from polecat.gui.revision_diff_panel import PolecatRevisionDiffVaultPanel
from polecat.gui.stability_panel import PolecatStabilityCampbellPanel
from polecat.gui.tvc_gnc_panel import PolecatTvcGncPanel
from polecat.learning.retroactive_engine import get_pareto_champions
from polecat.memory.design_store import (
    DesignRunRecord,
    list_design_runs,
    resolve_memory_db_path,
)
from polecat.memory.revision_vault import RevisionDiffReport
from polecat.reasoning.causal_engine import CausalAnalysisBundle
from polecat.solvers.combustion_stability import CombustionStabilityReport
from polecat.solvers.tvc_dynamics import TvcGncAnalysisBundle

__all__ = [
    "PolecatTelemetryTabs",
]

FloatArray = npt.NDArray[np.float64]


class PolecatTelemetryTabs(QTabWidget):
    """Right/bottom engineering telemetry dock with Ballistics, DFM/Safety, and Memory tabs."""

    runSelected = Signal(str)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self.tabBar().setUsesScrollButtons(True)
        self.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
        self.tabBar().setExpanding(False)

        # Configure pyqtgraph pure-black obsidian theme
        pg.setConfigOption("background", "#000000")
        pg.setConfigOption("foreground", "#F5F5F5")
        pg.setConfigOptions(antialias=True)

        # 1. Ballistics Plot Tab (Pc(t) [bar], Thrust(t) [N], Kn(t))
        self._ballistics_tab = QWidget()
        bal_layout = QVBoxLayout(self._ballistics_tab)
        bal_layout.setContentsMargins(6, 6, 6, 6)
        self._plot_widget = pg.PlotWidget(title="1D Internal Ballistics: Pc(t), F(t), & Kn(t)")
        self._plot_widget.setBackground("#000000")
        self._plot_widget.setLabel("bottom", "Time t", units="s")
        self._plot_widget.setLabel("left", "Thrust F [N] / Kn [-]")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.22)
        self._plot_widget.addLegend()

        # Right-hand ViewBox for chamber pressure Pc(t) [bar]
        self._pc_viewbox = pg.ViewBox()
        plot_item = self._plot_widget.getPlotItem()
        plot_item.showAxis("right")
        plot_item.getAxis("right").setLabel("Chamber Pressure Pc [bar]", color="#FFFFFF")
        plot_item.scene().addItem(self._pc_viewbox)
        plot_item.getAxis("right").linkToView(self._pc_viewbox)
        self._pc_viewbox.setXLink(plot_item)
        plot_item.vb.sigResized.connect(self._sync_dual_axis_views)

        self._thrust_curve = self._plot_widget.plot(
            pen=pg.mkPen("#E11D48", width=2.4),
            name="Thrust F(t) [N]",
        )
        self._kn_curve = self._plot_widget.plot(
            pen=pg.mkPen("#F59E0B", width=1.8, style=Qt.PenStyle.DashLine),
            name="Kn(t) [-]",
        )
        self._pc_curve = pg.PlotCurveItem(
            pen=pg.mkPen("#FFFFFF", width=2.2),
            name="Pc(t) [bar]",
        )
        self._pc_viewbox.addItem(self._pc_curve)
        bal_layout.addWidget(self._plot_widget)
        self.addTab(self._ballistics_tab, "Ballistics Telemetry")

        # 2. DFM & Safety Audit Tab
        self._dfm_tab = QWidget()
        dfm_layout = QVBoxLayout(self._dfm_tab)
        dfm_layout.setContentsMargins(6, 6, 6, 6)
        self._audit_table = QTableWidget(0, 4)
        self._audit_table.setHorizontalHeaderLabels(
            ["Engineering Gate / Metric", "Observed", "Allowable / Limit", "Status"]
        )
        self._audit_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        dfm_layout.addWidget(self._audit_table)
        self.addTab(self._dfm_tab, "DFM & Safety Audit")

        # 3. Pareto & Retroactive Memory Tab
        self._memory_tab = QWidget()
        mem_layout = QVBoxLayout(self._memory_tab)
        mem_layout.setContentsMargins(6, 6, 6, 6)
        self._memory_table = QTableWidget(0, 7)
        self._memory_table.setHorizontalHeaderLabels(
            [
                "Run ID",
                "Status",
                "PMF",
                "Peak S_vm [MPa]",
                "Thermal Soak Margin",
                "DFM Gate",
                "Champion Class",
            ]
        )
        self._memory_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._memory_table.cellClicked.connect(self._on_memory_row_clicked)
        mem_layout.addWidget(self._memory_table)
        self.addTab(self._memory_tab, "Pareto & Retroactive Memory")

        # 4. Cold-Flow & Redline Export Tab
        self.cold_flow_panel = PolecatColdFlowRedlinePanel(
            memory_db_path=self._memory_db_path,
            parent=self,
        )
        self.addTab(self.cold_flow_panel, "Cold-Flow & Redline Export")

        # 5. Campbell / Acoustic Stability Map Tab
        self.stability_panel = PolecatStabilityCampbellPanel(parent=self)
        self.addTab(self.stability_panel, "Acoustic & Campbell Map")

        # 6. Workstation Trade-Study Campaign Monitor Tab (Stage 22)
        self.campaign_panel = PolecatCampaignMonitorPanel(
            memory_db_path=self._memory_db_path,
            parent=self,
        )
        self.addTab(self.campaign_panel, "Trade-Study Campaign")

        # 7. Engineering Rationale & Causal Inspector Tab (Stage 25)
        self.causal_inspector_panel = PolecatCausalInspectorPanel(
            memory_db_path=self._memory_db_path,
            parent=self,
        )
        self.addTab(self.causal_inspector_panel, "Engineering Rationale & Causal Inspector")

        # 8. Thrust Vector Control & Closed-Loop GNC Stability Tab (Stage 33)
        self.tvc_gnc_panel = PolecatTvcGncPanel(parent=self)
        self.addTab(self.tvc_gnc_panel, "TVC & GNC Stability")

        # 9. Revision Diff & Team Vault Inspector Tab (Stage 34)
        self.revision_diff_panel = PolecatRevisionDiffVaultPanel(
            memory_db_path=self._memory_db_path,
            parent=self,
        )
        self.addTab(self.revision_diff_panel, "Revision Diff & Team Vault")

        # 10. As-Built Metrology & Pre-Fire Re-Qualification Tab (Stage 36)
        self.metrology_panel = PolecatAsBuiltMetrologyPanel(parent=self)
        self.addTab(self.metrology_panel, "As-Built Metrology")

        self.refresh_memory_table()

    def update_as_built_metrology(self, certificate: PreFireCertificate) -> None:
        """Update the Stage 36 As-Built Metrology pre-fire clearance certificate tab."""
        self.metrology_panel.update_certificate(certificate)

    def update_revision_diff(self, report: RevisionDiffReport) -> None:
        """Update the Stage 34 Revision Diff & Team Vault telemetry tab."""
        self.revision_diff_panel.update_revision_diff(report)

    def update_tvc_gnc(
        self,
        bundle: TvcGncAnalysisBundle,
        *,
        gimbal_cad: GimbalCadResult | None = None,
    ) -> None:
        """Update the Stage 33 TVC & GNC Stability telemetry tab."""
        self.tvc_gnc_panel.update_tvc_analysis(bundle, gimbal_cad=gimbal_cad)

    def update_causal_inspector(
        self,
        bundle: CausalAnalysisBundle,
        *,
        state: EngineState | None = None,
        cad_result: CADAssemblyResult | None = None,
        thermal_result: ThermalCouplingResult | None = None,
        dfm_report: DFMValidationReport | None = None,
        topology: BESOTopologySolution | None = None,
        run_id: str | None = None,
    ) -> None:
        """Update the Stage 25 Engineering Rationale & Causal Inspector tab."""
        self.causal_inspector_panel.update_causal_analysis(
            bundle,
            state=state,
            cad_result=cad_result,
            thermal_result=thermal_result,
            dfm_report=dfm_report,
            topology=topology,
            run_id=run_id,
        )

    def update_combustion_stability(self, report: CombustionStabilityReport) -> None:
        """Update the Stage 20 Campbell / Acoustic Stability Map telemetry tab."""
        self.stability_panel.update_stability_report(report)

    def _sync_dual_axis_views(self) -> None:
        plot_item = self._plot_widget.getPlotItem()
        self._pc_viewbox.setGeometry(plot_item.vb.sceneBoundingRect())
        self._pc_viewbox.linkedViewChanged(plot_item.vb, self._pc_viewbox.XAxis)

    def update_ballistics_plot(
        self,
        t_s: FloatArray,
        pc_pa: FloatArray,
        thrust_n: FloatArray,
        kn: FloatArray,
    ) -> None:
        """Render ``Pc(t)`` [bar], ``Thrust(t)`` [N], and ``Kn(t)`` [-] curves."""
        t_arr = np.asarray(t_s, dtype=np.float64)
        pc_bar = np.asarray(pc_pa, dtype=np.float64) * 1.0e-5
        f_arr = np.asarray(thrust_n, dtype=np.float64)
        kn_arr = np.asarray(kn, dtype=np.float64)

        self._thrust_curve.setData(t_arr, f_arr)
        self._kn_curve.setData(t_arr, kn_arr)
        self._pc_curve.setData(t_arr, pc_bar)
        self._pc_viewbox.autoRange()

    def update_dfm_and_safety_audit(
        self,
        *,
        barlow_stress_pa: float,
        fea_von_mises_pa: float,
        allowable_stress_pa: float,
        thermal_soak_margin: float,
        mc_worst_case_fos: float,
        required_fos: float,
        dfm_profile: str,
        dfm_passed: bool,
        dfm_checks: tuple[tuple[str, str, str, bool], ...] = (),
        topology_rows: tuple[tuple[str, str, str, bool], ...] = (),
    ) -> None:
        """Populate the structured DFM & Safety Audit pass/fail table."""
        rows: list[tuple[str, str, str, bool]] = [
            (
                "Barlow Analytical Hoop Stress",
                f"{barlow_stress_pa * 1e-6:.2f} MPa",
                f"{allowable_stress_pa * 1e-6:.2f} MPa",
                barlow_stress_pa <= allowable_stress_pa,
            ),
            (
                "CalculiX 3D FEA Peak Von Mises Stress",
                f"{fea_von_mises_pa * 1e-6:.2f} MPa",
                f"{allowable_stress_pa * 1e-6:.2f} MPa",
                fea_von_mises_pa <= allowable_stress_pa,
            ),
            (
                "Transient Post-Burn Thermal Soak Margin",
                f"{thermal_soak_margin * 100.0:+.1f}%",
                ">= 0.0%",
                thermal_soak_margin >= 0.0,
            ),
            (
                "200-Sample +/-0.05 mm Surrogate MC Worst FoS",
                f"{mc_worst_case_fos:.3f}",
                f">= {required_fos:.2f}",
                mc_worst_case_fos >= required_fos,
            ),
            (
                f"Overall DFM Gate ({dfm_profile})",
                "READY FOR RELEASE" if dfm_passed else "HOLD / VIOLATION",
                "0 Violations",
                dfm_passed,
            ),
            *topology_rows,
            *dfm_checks,
        ]

        self._audit_table.setRowCount(len(rows))
        for r_idx, (metric, obs, lim, ok) in enumerate(rows):
            self._audit_table.setItem(r_idx, 0, QTableWidgetItem(metric))
            self._audit_table.setItem(r_idx, 1, QTableWidgetItem(obs))
            self._audit_table.setItem(r_idx, 2, QTableWidgetItem(lim))
            status_item = QTableWidgetItem("PASS" if ok else "FAIL")
            status_item.setForeground(QColor("#22C55E") if ok else QColor("#EF4444"))
            self._audit_table.setItem(r_idx, 3, status_item)

    def refresh_memory_table(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
    ) -> list[DesignRunRecord]:
        """Reload historical ``design_runs`` and ``pareto_champions`` from SQLite3."""
        if memory_db_path is not None:
            self._memory_db_path = resolve_memory_db_path(memory_db_path)

        records = list(reversed(list_design_runs(db_path=self._memory_db_path)))
        champions = get_pareto_champions(db_path=self._memory_db_path)
        champ_by_run: dict[str, str] = {
            c.run_id: f"Class {c.impulse_class} Champion" for c in champions.values()
        }

        self._memory_table.setRowCount(len(records))
        for idx, rec in enumerate(records):
            pmf = rec.solved_metrics.get("propellant_mass_fraction", 0.0)
            s_vm_mpa = rec.solved_metrics.get("peak_von_mises_stress_Pa", 0.0) * 1.0e-6
            dfm_txt = f"{rec.dfm_profile}: {'PASS' if rec.dfm_passed else 'FAIL'}"
            champ_txt = champ_by_run.get(rec.run_id, "-")

            cells = (
                rec.run_id,
                rec.status.value,
                f"{pmf:.4f}",
                f"{s_vm_mpa:.2f}",
                f"{rec.thermal_soak_margin * 100.0:+.1f}%",
                dfm_txt,
                champ_txt,
            )
            for c_idx, val in enumerate(cells):
                item = QTableWidgetItem(val)
                if c_idx == 1:
                    is_ok = rec.status.value in ("CONVERGED", "STATIC_FIRE_VERIFIED")
                    item.setForeground(QColor("#22C55E") if is_ok else QColor("#F97316"))
                self._memory_table.setItem(idx, c_idx, item)
        return records

    def _on_memory_row_clicked(self, row: int, _col: int) -> None:
        item = self._memory_table.item(row, 0)
        if item is not None:
            self.runSelected.emit(item.text())
