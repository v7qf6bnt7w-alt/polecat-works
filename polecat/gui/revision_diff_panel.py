"""Stage 34 GUI panel: Pure-black obsidian Revision Diff & Team Vault Inspector."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    PANEL_BORDER,
    PANEL_GRADIENT_TOP,
    PURE_BLACK,
    TEXT_PRIMARY,
)
from polecat.memory.design_store import list_design_runs, resolve_memory_db_path
from polecat.memory.revision_vault import (
    DesignReleaseRecord,
    ImmutableReleaseError,
    ReleaseState,
    RevisionDiffReport,
    create_design_release,
    list_design_releases,
    promote_design_release,
    verify_release_lockfile,
)

__all__ = [
    "PolecatRevisionDiffVaultPanel",
]


class PolecatRevisionDiffVaultPanel(QWidget):
    """Side-by-side causal delta audit, 3D SDF deviation summary & immutable release vault."""

    compareRequested = Signal(str, str)
    releaseUpdated = Signal(str)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        vault_dir: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._vault_dir = Path(vault_dir) if vault_dir is not None else None
        self._last_report: RevisionDiffReport | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)
        self.setStyleSheet(f"background-color: {PURE_BLACK}; color: {TEXT_PRIMARY};")

        # Revision comparison selector bar
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        ctrl_row.addWidget(QLabel("Rev A (Baseline):"))
        self.rev_a_combo = QComboBox()
        self.rev_a_combo.setMinimumWidth(180)
        ctrl_row.addWidget(self.rev_a_combo, stretch=1)

        ctrl_row.addWidget(QLabel("Rev B (Candidate):"))
        self.rev_b_combo = QComboBox()
        self.rev_b_combo.setMinimumWidth(180)
        ctrl_row.addWidget(self.rev_b_combo, stretch=1)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_all)
        ctrl_row.addWidget(self.refresh_button)

        self.compare_button = QPushButton("Compare Revisions (3D + Causal)")
        self.compare_button.setObjectName("primaryAction")
        self.compare_button.clicked.connect(self._on_compare_clicked)
        ctrl_row.addWidget(self.compare_button)
        root.addLayout(ctrl_row)

        # KPI Badge Bar
        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        self._added_badge = QLabel("Max Added: —")
        self._removed_badge = QLabel("Max Removed: —")
        self._rms_badge = QLabel("RMS Dev: —")
        self._vol_badge = QLabel("Vol Delta: —")
        self._mass_badge = QLabel("Dry Mass Delta: —")
        self._perf_badge = QLabel("Isp / Apogee: —")
        for lbl in (
            self._added_badge,
            self._removed_badge,
            self._rms_badge,
            self._vol_badge,
            self._mass_badge,
            self._perf_badge,
        ):
            lbl.setStyleSheet(
                f"background: {PANEL_GRADIENT_TOP}; border: 1px solid {PANEL_BORDER}; "
                f"border-radius: 4px; padding: 4px 8px; color: {TEXT_PRIMARY}; font-weight: 600;"
            )
            badge_row.addWidget(lbl)
        badge_row.addStretch(1)
        root.addLayout(badge_row)

        # Split-Diff Workspace (Causal Delta Table | Team Release Vault & Lockfiles)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        left_pane = QWidget(splitter)
        left_vbox = QVBoxLayout(left_pane)
        left_vbox.setContentsMargins(0, 0, 4, 0)
        left_vbox.setSpacing(6)

        self._delta_table = QTableWidget(0, 5)
        self._delta_table.setHorizontalHeaderLabels(
            ["Category", "Parameter", "Rev A", "Rev B", "Delta & Status"]
        )
        self._delta_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        left_vbox.addWidget(self._delta_table, stretch=3)

        self._narrative_box = QPlainTextEdit()
        self._narrative_box.setReadOnly(True)
        self._narrative_box.setMaximumHeight(92)
        self._narrative_box.setPlaceholderText(
            "Select Rev A and Rev B, then click 'Compare Revisions (3D + Causal)'."
        )
        left_vbox.addWidget(self._narrative_box, stretch=1)

        right_pane = QWidget(splitter)
        right_vbox = QVBoxLayout(right_pane)
        right_vbox.setContentsMargins(4, 0, 0, 0)
        right_vbox.setSpacing(6)

        vault_hdr = QHBoxLayout()
        self.tag_input = QLineEdit()
        self.tag_input.setPlaceholderText("Release Tag (e.g. v1.2-rc1)")
        vault_hdr.addWidget(self.tag_input, stretch=1)

        self.reviewer_input = QLineEdit()
        self.reviewer_input.setPlaceholderText("Engineer / Reviewer")
        self.reviewer_input.setText("Lead Propulsion Engineer")
        vault_hdr.addWidget(self.reviewer_input, stretch=1)
        right_vbox.addLayout(vault_hdr)

        self.notes_input = QLineEdit()
        self.notes_input.setPlaceholderText("Peer-review & qualification sign-off notes...")
        right_vbox.addWidget(self.notes_input)

        btn_row = QHBoxLayout()
        self.tag_draft_btn = QPushButton("Tag DRAFT")
        self.tag_draft_btn.clicked.connect(self._on_tag_draft_clicked)
        btn_row.addWidget(self.tag_draft_btn)

        self.promote_peer_btn = QPushButton("Promote PEER_REVIEWED")
        self.promote_peer_btn.clicked.connect(
            lambda: self._on_promote_clicked(ReleaseState.PEER_REVIEWED)
        )
        btn_row.addWidget(self.promote_peer_btn)

        self.promote_fq_btn = QPushButton("Lock FLIGHT_QUALIFIED")
        self.promote_fq_btn.clicked.connect(
            lambda: self._on_promote_clicked(ReleaseState.FLIGHT_QUALIFIED)
        )
        btn_row.addWidget(self.promote_fq_btn)

        self.verify_btn = QPushButton("Verify Lockfile")
        self.verify_btn.clicked.connect(self._on_verify_clicked)
        btn_row.addWidget(self.verify_btn)
        right_vbox.addLayout(btn_row)

        self._vault_status_label = QLabel("Team Release Vault: Ready")
        self._vault_status_label.setStyleSheet(
            f"color: {ACCENT_AMBER}; font-weight: 600; padding: 2px 4px;"
        )
        right_vbox.addWidget(self._vault_status_label)

        self._release_table = QTableWidget(0, 5)
        self._release_table.setHorizontalHeaderLabels(
            ["Release Tag", "State", "Run ID", "Reviewer", "Manifest SHA-256"]
        )
        self._release_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        right_vbox.addWidget(self._release_table, stretch=1)

        splitter.addWidget(left_pane)
        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, stretch=1)

        self.refresh_all()

    def set_memory_db_path(self, db_path: str | os.PathLike[str]) -> None:
        self._memory_db_path = resolve_memory_db_path(db_path)
        self.refresh_all()

    def selected_run_ids(self) -> tuple[str, str]:
        id_a = str(self.rev_a_combo.currentData() or "")
        id_b = str(self.rev_b_combo.currentData() or "")
        return id_a, id_b

    def refresh_all(self) -> None:
        """Reload design runs into Rev A/B selectors and update Team Vault ledger."""
        prev_a = self.rev_a_combo.currentData()
        prev_b = self.rev_b_combo.currentData()
        runs = list_design_runs(db_path=self._memory_db_path)[:120]

        self.rev_a_combo.blockSignals(True)
        self.rev_b_combo.blockSignals(True)
        self.rev_a_combo.clear()
        self.rev_b_combo.clear()
        for rec in runs:
            label = (
                f"{rec.run_id[:8]} | {rec.requirements.propellant_id.value} | "
                f"{rec.requirements.target_avg_thrust_N:.0f} N | {rec.status.value}"
            )
            self.rev_a_combo.addItem(label, rec.run_id)
            self.rev_b_combo.addItem(label, rec.run_id)

        if runs:
            idx_b = self.rev_b_combo.findData(prev_b) if prev_b else -1
            idx_a = self.rev_a_combo.findData(prev_a) if prev_a else -1
            self.rev_b_combo.setCurrentIndex(idx_b if idx_b >= 0 else 0)
            self.rev_a_combo.setCurrentIndex(idx_a if idx_a >= 0 else (1 if len(runs) > 1 else 0))
        self.rev_a_combo.blockSignals(False)
        self.rev_b_combo.blockSignals(False)
        self.refresh_releases()

    def refresh_releases(self) -> None:
        """Populate the Team Release Vault ledger table from SQLite."""
        releases: list[DesignReleaseRecord] = list_design_releases(db_path=self._memory_db_path)
        self._release_table.setRowCount(len(releases))
        for r_idx, rel in enumerate(releases):
            self._release_table.setItem(r_idx, 0, QTableWidgetItem(rel.revision_tag))
            state_item = QTableWidgetItem(
                f"{rel.release_state.value}{' [LOCKED]' if rel.is_locked else ''}"
            )
            if rel.release_state is ReleaseState.FLIGHT_QUALIFIED:
                state_item.setForeground(QColor("#22C55E"))
            elif rel.release_state is ReleaseState.PEER_REVIEWED:
                state_item.setForeground(QColor("#38BDF8"))
            else:
                state_item.setForeground(QColor(ACCENT_AMBER))
            self._release_table.setItem(r_idx, 1, state_item)
            self._release_table.setItem(r_idx, 2, QTableWidgetItem(rel.run_id[:12]))
            self._release_table.setItem(r_idx, 3, QTableWidgetItem(rel.reviewer_name))
            self._release_table.setItem(r_idx, 4, QTableWidgetItem(rel.manifest_sha256[:16]))

    def update_revision_diff(self, report: RevisionDiffReport) -> None:
        """Populate KPI badges, side-by-side causal delta table, and narrative summary."""
        self._last_report = report
        if report.spatial_diff is not None:
            sp = report.spatial_diff
            self._added_badge.setText(f"Max Added: +{sp.max_added_material_mm:.2f} mm")
            self._removed_badge.setText(f"Max Removed: -{sp.max_removed_material_mm:.2f} mm")
            self._rms_badge.setText(f"RMS Dev: {sp.rms_surface_deviation_mm:.3f} mm")
            self._vol_badge.setText(f"Vol Delta: {sp.volume_delta_cm3:+.2f} cm^3")
        else:
            self._added_badge.setText("Max Added: N/A")
            self._removed_badge.setText("Max Removed: N/A")
            self._rms_badge.setText("RMS Dev: N/A")
            self._vol_badge.setText("Vol Delta: N/A")

        self._mass_badge.setText(f"Dry Mass Delta: {report.delta_dry_mass_g:+.1f} g")
        self._perf_badge.setText(
            f"Isp / Apogee: {report.delta_Isp_s:+.2f} s / {report.delta_apogee_m:+.1f} m"
        )

        items = report.all_delta_items
        self._delta_table.setRowCount(len(items))
        for r_idx, item in enumerate(items):
            unit_suffix = f" {item.unit}" if item.unit != "-" else ""
            pct_str = f" ({item.pct_change:+.1f}%)" if item.pct_change is not None else ""
            delta_txt = f"{item.delta}{unit_suffix}{pct_str} [{item.assessment}]"
            self._delta_table.setItem(r_idx, 0, QTableWidgetItem(item.category))
            self._delta_table.setItem(r_idx, 1, QTableWidgetItem(item.name))
            self._delta_table.setItem(r_idx, 2, QTableWidgetItem(f"{item.value_a}{unit_suffix}"))
            self._delta_table.setItem(r_idx, 3, QTableWidgetItem(f"{item.value_b}{unit_suffix}"))
            status_cell = QTableWidgetItem(delta_txt)
            if item.assessment == "IMPROVED":
                status_cell.setForeground(QColor("#22C55E"))
            elif item.assessment == "DEGRADED":
                status_cell.setForeground(QColor(ACCENT_CRIMSON))
            elif item.assessment == "CHANGED":
                status_cell.setForeground(QColor(ACCENT_AMBER))
            self._delta_table.setItem(r_idx, 4, status_cell)

        law_block = "\n".join(report.empirical_law_changes)
        full_text = (
            f"{report.causal_narrative}\n{law_block}".strip()
            if law_block
            else report.causal_narrative
        )
        self._narrative_box.setPlainText(full_text)
        self.refresh_all()

    def _on_compare_clicked(self) -> None:
        run_a, run_b = self.selected_run_ids()
        if run_a and run_b:
            self.compareRequested.emit(run_a, run_b)

    def _active_lock_artifacts(self, report_tag: str) -> tuple[Path, ...]:
        """Collect persisted GLB or lockable workspace artifacts for vault tagging."""
        out: list[Path] = []
        if (
            self._last_report is not None
            and self._last_report.diff_glb_path is not None
            and self._last_report.diff_glb_path.is_file()
        ):
            out.append(self._last_report.diff_glb_path)
        if not out:
            base = self._vault_dir or (self._memory_db_path.parent / "releases" / report_tag)
            base.mkdir(parents=True, exist_ok=True)
            manifest_stub = base / f"{report_tag}_revision_manifest.step"
            if not manifest_stub.is_file():
                manifest_stub.write_text(
                    "ISO-10303-21;\nHEADER;\n"
                    "/* Polecat Works PLM Vault Stub */\n"
                    "ENDSEC;\nEND-ISO-10303-21;\n",
                    encoding="utf-8",
                )
            out.append(manifest_stub)
        return tuple(out)

    def _on_tag_draft_clicked(self) -> None:
        _, run_b = self.selected_run_ids()
        tag = self.tag_input.text().strip()
        reviewer = self.reviewer_input.text().strip() or "Lead Propulsion Engineer"
        notes = self.notes_input.text().strip()
        if not run_b or not tag:
            self._vault_status_label.setText("Enter a Revision Tag and select Rev B.")
            return
        try:
            arts = self._active_lock_artifacts(tag)
            rec = create_design_release(
                run_b,
                tag,
                reviewer_name=reviewer,
                review_notes=notes,
                artifact_paths=arts,
                lockfile_dir=(self._vault_dir / tag) if self._vault_dir is not None else None,
                db_path=self._memory_db_path,
            )
            self.refresh_releases()
            self._vault_status_label.setText(
                f"Tagged {rec.revision_tag} ({rec.release_state.value}) | "
                f"SHA={rec.manifest_sha256[:12]}"
            )
            self.releaseUpdated.emit(rec.release_id)
        except (ImmutableReleaseError, KeyError, ValueError) as exc:
            self._vault_status_label.setText(f"Vault Error: {exc}")

    def _on_promote_clicked(self, target: ReleaseState) -> None:
        tag = self.tag_input.text().strip()
        if not tag and self._release_table.currentRow() >= 0:
            item = self._release_table.item(self._release_table.currentRow(), 0)
            if item is not None:
                tag = item.text().strip()
        reviewer = self.reviewer_input.text().strip() or "Lead Propulsion Engineer"
        notes = self.notes_input.text().strip()
        if not tag:
            self._vault_status_label.setText("Select or type a release tag to promote.")
            return
        try:
            rec = promote_design_release(
                tag,
                target,
                reviewer_name=reviewer,
                review_notes=notes,
                db_path=self._memory_db_path,
            )
            self.refresh_releases()
            self._vault_status_label.setText(
                f"Locked {rec.revision_tag} -> {rec.release_state.value} "
                f"(SHA={rec.manifest_sha256[:12]})"
            )
            self.releaseUpdated.emit(rec.release_id)
        except (ImmutableReleaseError, KeyError, ValueError) as exc:
            self._vault_status_label.setText(f"Vault Policy Blocked: {exc}")

    def _on_verify_clicked(self) -> None:
        tag = self.tag_input.text().strip()
        if not tag and self._release_table.currentRow() >= 0:
            item = self._release_table.item(self._release_table.currentRow(), 0)
            if item is not None:
                tag = item.text().strip()
        if not tag:
            self._vault_status_label.setText("Enter or select a release tag to verify.")
            return
        try:
            chk = verify_release_lockfile(tag, db_path=self._memory_db_path)
            if chk.all_checksums_valid:
                self._vault_status_label.setText(
                    f"Lockfile VALID for {chk.revision_tag} ({len(chk.verified_files)} file(s))"
                )
            else:
                self._vault_status_label.setText(
                    f"LOCKFILE INTEGRITY FAIL for {chk.revision_tag}: "
                    f"mismatched={chk.mismatched_files}, missing={chk.missing_files}"
                )
        except KeyError as exc:
            self._vault_status_label.setText(f"Verify Error: {exc}")
