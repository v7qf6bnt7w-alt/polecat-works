"""Pure-black obsidian Trade-Study Campaign Monitor & Interactive Pareto Explorer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import pyqtgraph as pg
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    PANEL_BORDER,
    PURE_BLACK,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from polecat.learning.campaign_runner import (
    DEFAULT_CAMPAIGNS_OUTPUT_DIR,
    CampaignManifest,
    CampaignRunResult,
    PughDecisionMatrix,
    TradeStudyCandidate,
    TradeStudyReportArtifacts,
    compute_pugh_decision_matrix,
    generate_trade_study_report,
    list_campaign_candidates,
    list_campaign_checkpoints,
    run_trade_study_campaign,
)
from polecat.memory.design_store import resolve_memory_db_path

__all__ = [
    "PolecatCampaignMonitorPanel",
]

_ALL_OPTION: Final[str] = "All"


class _CampaignBackgroundWorker(QThread):
    """Non-blocking Qt worker running overnight trade-study sweeps with pause support."""

    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        *,
        manifest: CampaignManifest,
        resume_campaign_id: str | None,
        memory_db_path: Path,
        output_dir: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manifest = manifest
        self._resume_id = resume_campaign_id
        self._memory_db_path = memory_db_path
        self._output_dir = output_dir
        self._pause_requested = False

    def request_pause(self) -> None:
        self._pause_requested = True

    def run(self) -> None:
        try:
            res = run_trade_study_campaign(
                self._manifest,
                resume_campaign_id=self._resume_id,
                output_dir=self._output_dir,
                pause_check=lambda: self._pause_requested,
                progress_callback=lambda cur, tot, cid: self.progress.emit(cur, tot, cid),
                memory_db_path=self._memory_db_path,
            )
            self.completed.emit(res)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class PolecatCampaignMonitorPanel(QWidget):
    """Pure-black ``#000000`` Workstation Campaign Monitor & Pareto Filter Explorer."""

    campaignUpdated = Signal(object)
    reportExported = Signal(object)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        output_dir: str | os.PathLike[str] = DEFAULT_CAMPAIGNS_OUTPUT_DIR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._output_dir = Path(output_dir)
        self._active_campaign_id: str | None = None
        self._campaign_status: str = "IDLE"
        self._active_manifest: CampaignManifest = CampaignManifest()
        self._all_candidates: list[TradeStudyCandidate] = []
        self._filtered_candidates: list[TradeStudyCandidate] = []
        self._pugh_matrix: PughDecisionMatrix | None = None
        self._worker: _CampaignBackgroundWorker | None = None

        pg.setConfigOption("background", PURE_BLACK)
        pg.setConfigOption("foreground", TEXT_PRIMARY)
        pg.setConfigOptions(antialias=True)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # 1. Campaign Control & Checkpoint Bar
        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        self.start_btn = QPushButton("Start Overnight Campaign")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.reload_btn = QPushButton("Reload Checkpoint")
        self.export_btn = QPushButton("Export PDF/HTML")

        self.start_btn.clicked.connect(self.start_default_campaign)
        self.pause_btn.clicked.connect(self.pause_campaign)
        self.resume_btn.clicked.connect(self.resume_campaign)
        self.reload_btn.clicked.connect(lambda: self.load_campaign_from_db())
        self.export_btn.clicked.connect(lambda: self.export_active_report())

        for b in (
            self.start_btn,
            self.pause_btn,
            self.resume_btn,
            self.reload_btn,
            self.export_btn,
        ):
            ctrl.addWidget(b)

        self.status_badge = QLabel("Status: IDLE")
        self.status_badge.setStyleSheet(
            f"background: {PURE_BLACK}; border: 1px solid {PANEL_BORDER}; "
            f"border-radius: 4px; padding: 3px 8px; color: {TEXT_PRIMARY}; font-weight: 700;"
        )
        ctrl.addWidget(self.status_badge)
        ctrl.addStretch(1)
        root.addLayout(ctrl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        # 2. Live Interactive Pareto Filters (Material, Propellant, Impulse Class, Pareto Only)
        filt = QHBoxLayout()
        filt.setSpacing(8)
        filt.addWidget(QLabel("Propellant:"))
        self.propellant_filter_combo = QComboBox()
        self.propellant_filter_combo.addItem(_ALL_OPTION)
        self.propellant_filter_combo.currentTextChanged.connect(lambda _t: self.apply_filters())
        filt.addWidget(self.propellant_filter_combo)

        filt.addWidget(QLabel("Material:"))
        self.material_filter_combo = QComboBox()
        self.material_filter_combo.addItem(_ALL_OPTION)
        self.material_filter_combo.currentTextChanged.connect(lambda _t: self.apply_filters())
        filt.addWidget(self.material_filter_combo)

        filt.addWidget(QLabel("Impulse Class:"))
        self.impulse_class_filter_combo = QComboBox()
        self.impulse_class_filter_combo.addItem(_ALL_OPTION)
        self.impulse_class_filter_combo.currentTextChanged.connect(lambda _t: self.apply_filters())
        filt.addWidget(self.impulse_class_filter_combo)

        self.pareto_only_checkbox = QCheckBox("Pareto Front Only")
        self.pareto_only_checkbox.toggled.connect(lambda _c: self.apply_filters())
        filt.addWidget(self.pareto_only_checkbox)
        filt.addStretch(1)
        root.addLayout(filt)

        # 3. Interactive Pareto Scatter Plot
        self._pareto_plot = pg.PlotWidget(
            title="Active-Learning Propulsion Trade Space (PMF vs. Isp)"
        )
        self._pareto_plot.setBackground(PURE_BLACK)
        self._pareto_plot.setLabel("bottom", "Propellant Mass Fraction [-]")
        self._pareto_plot.setLabel("left", "Specific Impulse Isp", units="s")
        self._pareto_plot.showGrid(x=True, y=True, alpha=0.22)
        self._pareto_plot.addLegend()

        self._all_scatter = pg.ScatterPlotItem(
            size=8,
            brush=pg.mkBrush(148, 163, 184, 180),
            pen=pg.mkPen(PANEL_BORDER, width=1.0),
            name="Explored Architectures",
        )
        self._pareto_scatter = pg.ScatterPlotItem(
            size=12,
            symbol="d",
            brush=pg.mkBrush(ACCENT_AMBER),
            pen=pg.mkPen("#FFFFFF", width=1.0),
            name="Pareto Front",
        )
        self._baseline_scatter = pg.ScatterPlotItem(
            size=15,
            symbol="star",
            brush=pg.mkBrush(ACCENT_CRIMSON),
            pen=pg.mkPen("#FFFFFF", width=1.2),
            name="Pugh Rank #1 Baseline",
        )
        self._pareto_plot.addItem(self._all_scatter)
        self._pareto_plot.addItem(self._pareto_scatter)
        self._pareto_plot.addItem(self._baseline_scatter)
        root.addWidget(self._pareto_plot, stretch=3)

        # 4. Ranked Pugh Decision Matrix & Trade-Study Candidate Table
        self._table = QTableWidget(0, 11)
        self._table.setHorizontalHeaderLabels(
            [
                "Pugh #",
                "Propellant",
                "Material",
                "Nozzle",
                "Pc [bar]",
                "Class",
                "PMF",
                "Isp [s]",
                "DFM",
                "Pugh Score",
                "Truth",
            ]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._table, stretch=2)

    @property
    def active_campaign_id(self) -> str | None:
        return self._active_campaign_id

    @property
    def campaign_status(self) -> str:
        return self._campaign_status

    @property
    def filtered_candidates(self) -> tuple[TradeStudyCandidate, ...]:
        return tuple(self._filtered_candidates)

    def _populate_filter_options(self) -> None:
        props = sorted({c.propellant_label for c in self._all_candidates})
        mats = sorted({c.casing_material for c in self._all_candidates})
        classes = sorted({c.impulse_class for c in self._all_candidates})

        for combo, vals in (
            (self.propellant_filter_combo, props),
            (self.material_filter_combo, mats),
            (self.impulse_class_filter_combo, classes),
        ):
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(_ALL_OPTION)
            for v in vals:
                combo.addItem(v)
            idx = combo.findText(cur)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

    def load_campaign_result(self, result: CampaignRunResult) -> None:
        """Load an executed or paused :class:`CampaignRunResult` into the monitor."""
        self._active_campaign_id = result.campaign_id
        self._campaign_status = result.status
        self._active_manifest = result.manifest
        self._all_candidates = list(result.candidates)
        self._pugh_matrix = result.pugh_matrix
        self._populate_filter_options()
        self.progress_bar.setValue(100 if result.status == "COMPLETED" else 50)
        self.status_badge.setText(
            f"Status: {result.status} | Verified: {result.verified_count} | "
            f"Retrains: {result.surrogate_retrain_count}"
        )
        self.apply_filters()

    def load_campaign_from_db(
        self,
        campaign_id: str | None = None,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
    ) -> list[TradeStudyCandidate]:
        """Reload a campaign checkpoint and its evaluated candidates from SQLite3 WAL."""
        db_target = (
            resolve_memory_db_path(memory_db_path)
            if memory_db_path is not None
            else self._memory_db_path
        )
        ckpts = list_campaign_checkpoints(limit=50, db_path=db_target)
        if not ckpts:
            self._all_candidates = []
            self._filtered_candidates = []
            self.status_badge.setText("Status: NO CHECKPOINTS")
            return []

        selected = (
            next((c for c in ckpts if c.campaign_id == campaign_id), None)
            if campaign_id is not None
            else ckpts[0]
        )
        if selected is None:
            return []

        self._active_campaign_id = selected.campaign_id
        self._campaign_status = selected.status
        self._active_manifest = selected.manifest
        self._all_candidates = list_campaign_candidates(selected.campaign_id, db_path=db_target)
        self._pugh_matrix = compute_pugh_decision_matrix(
            self._all_candidates, weights=selected.manifest.pugh_weights
        )
        pct = (
            round(100.0 * selected.cursor_index / max(1, selected.total_combinations))
            if selected.total_combinations > 0
            else 0
        )
        self.progress_bar.setValue(pct)
        self.status_badge.setText(
            f"Status: {selected.status} ({selected.cursor_index}/{selected.total_combinations}) | "
            f"Verified: {selected.verified_count} | Retrains: {selected.surrogate_retrain_count}"
        )
        self._populate_filter_options()
        return self.apply_filters()

    def apply_filters(self) -> list[TradeStudyCandidate]:
        """Apply material, propellant, impulse class, and Pareto filters live."""
        prop_f = self.propellant_filter_combo.currentText()
        mat_f = self.material_filter_combo.currentText()
        cls_f = self.impulse_class_filter_combo.currentText()
        pareto_only = self.pareto_only_checkbox.isChecked()

        filtered = [
            c
            for c in self._all_candidates
            if (prop_f in {"", _ALL_OPTION} or c.propellant_label == prop_f)
            and (mat_f in {"", _ALL_OPTION} or c.casing_material == mat_f)
            and (cls_f in {"", _ALL_OPTION} or c.impulse_class == cls_f)
            and (not pareto_only or c.is_pareto)
        ]
        filtered.sort(key=lambda c: c.pugh_score, reverse=True)
        self._filtered_candidates = filtered

        # Update scatter plots
        norm_pts = [
            {"pos": (c.propellant_mass_fraction, c.specific_impulse_s)}
            for c in filtered
            if not c.is_pareto
        ]
        par_pts = [
            {"pos": (c.propellant_mass_fraction, c.specific_impulse_s)}
            for c in filtered
            if c.is_pareto
        ]
        base_id = (
            self._pugh_matrix.recommended_candidate_id if self._pugh_matrix is not None else ""
        )
        base_pts = [
            {"pos": (c.propellant_mass_fraction, c.specific_impulse_s)}
            for c in filtered
            if c.candidate_id == base_id
        ]
        self._all_scatter.setData(norm_pts)
        self._pareto_scatter.setData(par_pts)
        self._baseline_scatter.setData(base_pts)

        # Populate Pugh / Trade-Space table
        self._table.setRowCount(len(filtered))
        for idx, c in enumerate(filtered, start=1):
            is_best = c.candidate_id == base_id
            cells = (
                f"#{idx}",
                c.propellant_label,
                c.casing_material,
                c.nozzle_topology,
                f"{c.chamber_pressure_Pa * 1e-5:.0f}",
                c.impulse_class,
                f"{c.propellant_mass_fraction:.3f}",
                f"{c.specific_impulse_s:.1f}",
                f"{c.dfm_score:.2f}",
                f"{c.pugh_score:.2f}",
                "VERIFIED" if c.verified_truth else "SURROGATE",
            )
            for col_i, txt in enumerate(cells):
                item = QTableWidgetItem(txt)
                if is_best and col_i in {0, 9}:
                    item.setForeground(QColor(ACCENT_CRIMSON))
                elif col_i == 10:
                    item.setForeground(QColor("#22C55E" if c.verified_truth else TEXT_SECONDARY))
                self._table.setItem(idx - 1, col_i, item)
        return filtered

    def start_default_campaign(self) -> None:
        """Start an autonomous trade-study worker thread using the default manifest."""
        if self._worker is not None and self._worker.isRunning():
            return
        self._launch_worker(self._active_manifest, resume_id=None)

    def pause_campaign(self) -> None:
        """Request pause cleanly at the next candidate checkpoint."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_pause()
        self._campaign_status = "PAUSED"
        self.status_badge.setText("Status: PAUSED (Checkpoint Saved)")

    def resume_campaign(self) -> None:
        """Resume the active paused campaign from its persisted SQLite checkpoint."""
        if self._worker is not None and self._worker.isRunning():
            return
        if self._active_campaign_id is not None:
            self._launch_worker(self._active_manifest, resume_id=self._active_campaign_id)

    def _launch_worker(self, manifest: CampaignManifest, *, resume_id: str | None) -> None:
        self._campaign_status = "RUNNING"
        self.status_badge.setText("Status: RUNNING...")
        worker = _CampaignBackgroundWorker(
            manifest=manifest,
            resume_campaign_id=resume_id,
            memory_db_path=self._memory_db_path,
            output_dir=self._output_dir,
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.completed.connect(self._on_worker_done)
        worker.failed.connect(self._on_worker_failed)
        self._worker = worker
        worker.start()

    def _on_worker_progress(self, cur: int, tot: int, cid: str) -> None:
        pct = round(100.0 * cur / max(1, tot))
        self.progress_bar.setValue(pct)
        self.status_badge.setText(f"Status: RUNNING ({cur}/{tot}) [{cid}]")

    def _on_worker_done(self, result: CampaignRunResult) -> None:
        self.load_campaign_result(result)
        self.campaignUpdated.emit(result)

    def _on_worker_failed(self, msg: str) -> None:
        self._campaign_status = "FAILED"
        self.status_badge.setText(f"Status: FAILED ({msg[:60]})")

    def export_active_report(
        self,
        output_dir: str | os.PathLike[str] | None = None,
    ) -> TradeStudyReportArtifacts | None:
        """Export self-contained PDF & HTML executive report for the loaded campaign."""
        if not self._all_candidates or self._active_campaign_id is None:
            return None
        pugh = self._pugh_matrix or compute_pugh_decision_matrix(
            self._all_candidates, weights=self._active_manifest.pugh_weights
        )
        artifacts = generate_trade_study_report(
            campaign_id=self._active_campaign_id,
            manifest=self._active_manifest,
            candidates=self._all_candidates,
            pugh_matrix=pugh,
            output_dir=Path(output_dir) if output_dir is not None else self._output_dir,
        )
        self.reportExported.emit(artifacts)
        return artifacts

    def closeEvent(self, event: object) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_pause()
            self._worker.wait(1500)
        super().closeEvent(event)  # type: ignore[arg-type]
