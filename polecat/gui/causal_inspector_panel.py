"""Pure-black obsidian Engineering Rationale & Causal Inspector GUI tab (Stage 25)."""

from __future__ import annotations

import html
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.dfm_validator import DFMValidationReport
from polecat.cad.generator import CADAssemblyResult
from polecat.config import EngineState, ManufacturingProfile
from polecat.fea.thermal_coupling import ThermalCouplingResult
from polecat.fea.topology_opt import BESOTopologySolution
from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    PANEL_BORDER,
    POLECAT_OBSIDIAN_QSS,
    PURE_BLACK,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from polecat.memory.design_store import resolve_memory_db_path
from polecat.reasoning.causal_engine import (
    CAUSAL_NODE_ORDER,
    CausalAnalysisBundle,
    ImprovabilityTier,
)
from polecat.reasoning.engineering_dossier import (
    EngineeringDossierResult,
    generate_engineering_dossier,
)

__all__ = [
    "PolecatCausalInspectorPanel",
]


class PolecatCausalInspectorPanel(QWidget):
    """Interactive Causal Physics Tree, Perfection Gauges & Dossier Exporter."""

    dossierExported = Signal(object)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        output_dir: str | os.PathLike[str] = "outputs/dossiers",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._output_dir = Path(output_dir)
        self._bundle: CausalAnalysisBundle | None = None
        self._state: EngineState | None = None
        self._cad: CADAssemblyResult | None = None
        self._thermal: ThermalCouplingResult | None = None
        self._dfm: DFMValidationReport | None = None
        self._topology: BESOTopologySolution | None = None
        self._run_id: str = "polecat_active"

        self.setStyleSheet(POLECAT_OBSIDIAN_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Header + One-Click Complete Dossier Export Action
        top_row = QHBoxLayout()
        title = QLabel("ENGINEERING RATIONALE & CAUSAL INSPECTOR")
        title.setStyleSheet("color: #FFFFFF; font-weight: 800; font-size: 13px;")
        top_row.addWidget(title, stretch=1)

        self.export_dossier_button = QPushButton(
            "Export Complete Manufacturing && Engineering Dossier (.zip)"
        )
        self.export_dossier_button.clicked.connect(self._on_export_clicked)
        top_row.addWidget(self.export_dossier_button)
        root.addLayout(top_row)

        # Perfection Index Gauges + Improvability Verdict Card
        gauges_box = QGroupBox("Theoretical Ceilings & Perfection Index Gauges", self)
        gauges_layout = QVBoxLayout(gauges_box)
        gauges_layout.setContentsMargins(8, 12, 8, 8)
        gauges_layout.setSpacing(6)

        overall_row = QHBoxLayout()
        self.overall_perfection_bar = QProgressBar(self)
        self.overall_perfection_bar.setRange(0, 100)
        self.overall_perfection_bar.setValue(0)
        self.overall_perfection_bar.setFormat("Overall Perfection Index: %p%")
        overall_row.addWidget(self.overall_perfection_bar, stretch=2)

        self.verdict_label = QLabel("Improvability Verdict: Pending Solver Run")
        self.verdict_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-weight: 700;")
        overall_row.addWidget(self.verdict_label, stretch=1)
        gauges_layout.addLayout(overall_row)

        self._sub_form = QFormLayout()
        self._sub_form.setSpacing(4)
        self.subsystem_gauges: dict[str, QProgressBar] = {}
        gauges_layout.addLayout(self._sub_form)

        self.loss_summary_label = QLabel(
            "Execute a motor pipeline run or reload a memory design to inspect physical ceilings."
        )
        self.loss_summary_label.setWordWrap(True)
        self.loss_summary_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        gauges_layout.addWidget(self.loss_summary_label)
        root.addWidget(gauges_box)

        # Interactive Causal Physics Tree + Node Details Browser
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.causal_tree = QTreeWidget(self)
        self.causal_tree.setHeaderLabels(["Causal Physics Chain / Diagnostics", "Summary"])
        self.causal_tree.setColumnWidth(0, 260)
        self.causal_tree.currentItemChanged.connect(self._on_tree_item_changed)
        splitter.addWidget(self.causal_tree)

        self.detail_browser = QTextBrowser(self)
        self.detail_browser.setOpenExternalLinks(False)
        self.detail_browser.setHtml(
            f"<div style='background:{PURE_BLACK}; color:{TEXT_SECONDARY}; padding:10px;'>"
            "Select any causal physics stage or root-cause diagnostic node on the left to "
            "inspect governing SymPy equations, active assumptions, 5-Whys traces, and "
            "sensitivity derivatives.</div>"
        )
        splitter.addWidget(self.detail_browser)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 6)
        root.addWidget(splitter, stretch=1)

        self.export_status_label = QLabel("Dossier status: Ready")
        self.export_status_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        root.addWidget(self.export_status_label)

    def update_causal_analysis(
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
        """Populate causal physics tree, perfection gauges, and cached export context."""
        self._bundle = bundle
        self._state = state
        self._cad = cad_result
        self._thermal = thermal_result
        self._dfm = dfm_report
        self._topology = topology
        if run_id is not None:
            self._run_id = run_id

        limits = bundle.limits
        pct = round(max(0.0, min(100.0, limits.overall_perfection_index_pct)))
        self.overall_perfection_bar.setValue(pct)
        self.overall_perfection_bar.setFormat(
            f"Overall Perfection Index: {limits.overall_perfection_index_pct:.1f}%"
        )

        tier = limits.overall_tier
        if tier is ImprovabilityTier.HIGHLY_IMPROVABLE:
            t_color = ACCENT_CRIMSON
        elif tier is ImprovabilityTier.DIMINISHING_RETURNS:
            t_color = ACCENT_AMBER
        else:
            t_color = "#10B981"
        self.verdict_label.setText(f"Improvability Verdict: {tier.value}")
        self.verdict_label.setStyleSheet(f"color: {t_color}; font-weight: 800;")

        # Rebuild subsystem gauges cleanly
        while self._sub_form.rowCount() > 0:
            self._sub_form.removeRow(0)
        self.subsystem_gauges.clear()
        for sub in limits.subsystems:
            bar = QProgressBar(self)
            bar.setRange(0, 100)
            bar.setValue(round(max(0.0, min(100.0, sub.perfection_index_pct))))
            bar.setFormat(
                f"{sub.perfection_index_pct:.1f}%  ({sub.achieved_value:.3g} / "
                f"{sub.theoretical_limit_value:.3g} {sub.units})"
            )
            self.subsystem_gauges[sub.subsystem] = bar
            self._sub_form.addRow(f"{sub.subsystem}:", bar)

        isp_b = limits.isp_ceiling
        mb = limits.mass_ceiling
        self.loss_summary_label.setText(
            f"Isp: {isp_b.isp_actual_s:.1f} s / {isp_b.isp_ideal_s:.1f} s ceiling "
            f"(loss {isp_b.total_loss_s:.1f} s)  |  "
            f"Dry Mass: {mb.actual_dry_mass_kg:.3f} kg / {mb.ideal_thin_wall_mass_kg:.3f} kg "
            f"thin-wall ceiling (+{mb.total_overhead_kg:.3f} kg overhead)"
        )

        # Populate Interactive Causal Physics Tree
        self.causal_tree.clear()
        for idx, nid in enumerate(CAUSAL_NODE_ORDER, start=1):
            node = bundle.graph.nodes[nid]
            n_item = QTreeWidgetItem([f"{idx}. {node.title}", f"{len(node.outputs)} outputs"])
            n_html = self._format_node_html(nid, bundle)
            n_item.setData(0, Qt.ItemDataRole.UserRole, n_html)

            eq_branch = QTreeWidgetItem(["Governing Equations", str(len(node.symbolic_equations))])
            eq_branch.setData(0, Qt.ItemDataRole.UserRole, n_html)
            for eq_k, eq_v in node.symbolic_equations.items():
                eq_child = QTreeWidgetItem([eq_k, eq_v])
                eq_child.setData(0, Qt.ItemDataRole.UserRole, n_html)
                eq_branch.addChild(eq_child)
            n_item.addChild(eq_branch)

            out_branch = QTreeWidgetItem(["Solved State", str(len(node.outputs))])
            out_branch.setData(0, Qt.ItemDataRole.UserRole, n_html)
            for o_k, o_v in node.outputs.items():
                out_child = QTreeWidgetItem([o_k, f"{o_v:.5g}"])
                out_child.setData(0, Qt.ItemDataRole.UserRole, n_html)
                out_branch.addChild(out_child)
            n_item.addChild(out_branch)

            self.causal_tree.addTopLevelItem(n_item)

        diag_root = QTreeWidgetItem(
            ["7. Root-Cause Diagnostics & 5-Whys", bundle.diagnosis.overall_health]
        )
        diag_root_html = self._format_diagnosis_html(bundle)
        diag_root.setData(0, Qt.ItemDataRole.UserRole, diag_root_html)
        for d in bundle.diagnosis.diagnoses:
            c_item = QTreeWidgetItem(
                [d.constraint_name, f"{d.status} ({d.observed_margin * 100.0:+.1f}%)"]
            )
            c_item.setData(0, Qt.ItemDataRole.UserRole, self._format_single_diag_html(d))
            for step in d.five_whys_trace:
                w_item = QTreeWidgetItem(
                    [f"Why {step.level}: {step.node_id}", step.quantified_value]
                )
                w_item.setData(0, Qt.ItemDataRole.UserRole, self._format_single_diag_html(d))
                c_item.addChild(w_item)
            diag_root.addChild(c_item)
        self.causal_tree.addTopLevelItem(diag_root)

        if self.causal_tree.topLevelItemCount() > 0:
            first_item = self.causal_tree.topLevelItem(0)
            if first_item is not None:
                self.causal_tree.setCurrentItem(first_item)
                first_item.setExpanded(True)

    def _format_node_html(self, nid: str, bundle: CausalAnalysisBundle) -> str:
        node = bundle.graph.nodes[nid]
        parts: list[str] = [
            f"<div style='background:{PURE_BLACK}; color:{TEXT_PRIMARY}; padding:8px;'>",
            f"<div style='color:#FFFFFF; font-weight:bold; font-size:13px;'>"
            f"{html.escape(node.title)} (<code>{html.escape(nid)}</code>)</div>",
            f"<div style='color:{ACCENT_AMBER}; font-weight:bold; margin-top:8px;'>"
            "Governing Symbolic Equations</div>",
        ]
        for eq_name, sym_str in node.symbolic_equations.items():
            parts.append(
                f"<div style='background:#0D0D0D; border:1px solid {PANEL_BORDER}; "
                "padding:4px 6px; margin-top:4px;'>"
                f"<b>{html.escape(eq_name)}</b>: <code>{html.escape(sym_str)}</code></div>"
            )
        parts.append(
            f"<div style='color:{ACCENT_AMBER}; font-weight:bold; margin-top:8px;'>"
            "Active Physics Assumptions</div><ul>"
        )
        for assump in node.assumptions:
            parts.append(f"<li>{html.escape(assump)}</li>")
        parts.append("</ul>")
        parts.append(
            f"<div style='color:{ACCENT_AMBER}; font-weight:bold; margin-top:6px;'>"
            "Solved Numerical State</div><ul>"
        )
        for o_k, o_v in node.outputs.items():
            parts.append(f"<li><code>{html.escape(o_k)}</code> = <b>{o_v:.6g}</b></li>")
        parts.append("</ul></div>")
        return "\n".join(parts)

    def _format_diagnosis_html(self, bundle: CausalAnalysisBundle) -> str:
        diag = bundle.diagnosis
        parts: list[str] = [
            f"<div style='background:{PURE_BLACK}; color:{TEXT_PRIMARY}; padding:8px;'>",
            f"<div style='color:#FFFFFF; font-weight:bold; font-size:13px;'>"
            f"Causal Health: {html.escape(diag.overall_health)}</div>",
            f"<div style='color:{ACCENT_AMBER}; margin-top:4px;'>"
            f"Governing Constraint: <code>{html.escape(diag.governing_constraint)}</code>"
            "</div><ul>",
        ]
        for d in diag.diagnoses:
            parts.append(
                f"<li><b>{html.escape(d.constraint_name)}</b> [{html.escape(d.status)}, "
                f"{d.observed_margin * 100.0:+.1f}%]: {html.escape(d.root_cause_summary)}</li>"
            )
        parts.append("</ul></div>")
        return "\n".join(parts)

    def _format_single_diag_html(self, diag_item: object) -> str:
        from polecat.reasoning.causal_engine import FailureBottleneckDiagnosis

        assert isinstance(diag_item, FailureBottleneckDiagnosis)
        parts: list[str] = [
            f"<div style='background:{PURE_BLACK}; color:{TEXT_PRIMARY}; padding:8px;'>",
            f"<div style='color:#FFFFFF; font-weight:bold; font-size:13px;'>"
            f"{html.escape(diag_item.constraint_name)} [{html.escape(diag_item.status)}]</div>",
            f"<p>{html.escape(diag_item.root_cause_summary)}</p>",
            f"<div style='color:{ACCENT_AMBER}; font-weight:bold;'>5-Whys Causal Trace</div><ol>",
        ]
        for st in diag_item.five_whys_trace:
            parts.append(
                f"<li><b>{html.escape(st.node_id)}</b>: {html.escape(st.statement)} "
                f"(<code>{html.escape(st.quantified_value)}</code>)</li>"
            )
        parts.append("</ol>")
        if diag_item.corrective_actions:
            parts.append(
                f"<div style='color:{ACCENT_AMBER}; font-weight:bold;'>"
                "Top Ranked Corrective Actions</div><ul>"
            )
            for act in diag_item.corrective_actions:
                parts.append(
                    f"<li>#{act.rank} Adjust <code>{html.escape(act.parameter_name)}</code>: "
                    f"{act.current_value:.4g} -> {act.recommended_value:.4g} "
                    f"{html.escape(act.units)} "
                    f"(Margin +{act.expected_margin_delta * 100.0:.1f}%)</li>"
                )
            parts.append("</ul>")
        parts.append("</div>")
        return "\n".join(parts)

    def _on_tree_item_changed(
        self,
        current: QTreeWidgetItem | None,
        _previous: QTreeWidgetItem | None,
    ) -> None:
        if current is None:
            return
        payload = current.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(payload, str) and payload:
            self.detail_browser.setHtml(payload)

    def export_complete_dossier(
        self,
        *,
        output_dir: str | os.PathLike[str] | None = None,
        manufacturing_profile: ManufacturingProfile = ManufacturingProfile.CNC_LATHE_MILL,
    ) -> EngineeringDossierResult | None:
        """Compile and export Markdown + PDF + STEP + DXF + ZIP dossier package."""
        if self._state is None:
            return None
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else (self._output_dir / f"dossier_{self._run_id}")
        )
        res = generate_engineering_dossier(
            self._state,
            run_id=self._run_id,
            output_dir=target_dir,
            cad_result=self._cad,
            thermal_result=self._thermal,
            dfm_report=self._dfm,
            topology=self._topology,
            manufacturing_profile=manufacturing_profile,
            include_cad_and_dxf=True,
            create_zip_bundle=True,
            memory_db_path=self._memory_db_path,
        )
        self.export_status_label.setText(
            f"Exported complete dossier ZIP: {res.zip_path}"
            if res.zip_path is not None
            else f"Exported Markdown & PDF dossier: {res.markdown_path}"
        )
        self.dossierExported.emit(res)
        return res

    def _on_export_clicked(self) -> None:
        if self._state is None:
            QMessageBox.information(
                self,
                "Polecat Works",
                "Run or reload a motor design before exporting a complete engineering dossier.",
            )
            return
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder for Complete Engineering Dossier (.zip)",
            str(self._output_dir),
        )
        if not chosen:
            return
        self.export_complete_dossier(output_dir=chosen)
