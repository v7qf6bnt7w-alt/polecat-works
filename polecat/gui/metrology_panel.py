"""Stage 36 GUI panel: Pure-black obsidian As-Built 3D Metrology & Pre-Fire Certificate."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.daq.as_built_verifier import PreFireCertificate
from polecat.gui.theme import (
    ACCENT_CRIMSON,
    PANEL_BORDER,
    PURE_BLACK,
    TEXT_PRIMARY,
)

__all__ = [
    "PolecatAsBuiltMetrologyPanel",
]


class PolecatAsBuiltMetrologyPanel(QWidget):
    """Inspection input bar, 3D scan deviation table & GO/NO-GO pre-fire certificate."""

    # (scan_file_path, cmm_throat_radius_mm, cmm_wall_thickness_mm, oring_dev_mm)
    verifyRequested = Signal(str, float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_certificate: PreFireCertificate | None = None
        self.setStyleSheet(f"background-color: {PURE_BLACK}; color: {TEXT_PRIMARY};")

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Top file picker row (.stl / .ply / .xyz scan or manual CMM)
        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        file_row.addWidget(QLabel("3D Scan File:"))
        self.scan_path_edit = QLineEdit()
        self.scan_path_edit.setPlaceholderText("Optional .stl / .ply / .xyz (blank = CMM input)")
        file_row.addWidget(self.scan_path_edit, stretch=1)

        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self._on_browse_scan)
        file_row.addWidget(self.browse_button)
        root.addLayout(file_row)

        # Manual micrometer / CMM inputs (in mm)
        form = QFormLayout()
        form.setSpacing(4)
        self.cmm_throat_radius_mm_spin = QDoubleSpinBox()
        self.cmm_throat_radius_mm_spin.setRange(0.0, 500.0)
        self.cmm_throat_radius_mm_spin.setValue(0.0)
        self.cmm_throat_radius_mm_spin.setDecimals(3)
        self.cmm_throat_radius_mm_spin.setSuffix(" mm (0 = auto)")
        form.addRow("CMM Throat Radius:", self.cmm_throat_radius_mm_spin)

        self.cmm_wall_mm_spin = QDoubleSpinBox()
        self.cmm_wall_mm_spin.setRange(0.0, 100.0)
        self.cmm_wall_mm_spin.setValue(0.0)
        self.cmm_wall_mm_spin.setDecimals(3)
        self.cmm_wall_mm_spin.setSuffix(" mm (0 = auto)")
        form.addRow("CMM Min Wall Thickness:", self.cmm_wall_mm_spin)

        self.oring_dev_mm_spin = QDoubleSpinBox()
        self.oring_dev_mm_spin.setRange(0.0, 5.0)
        self.oring_dev_mm_spin.setValue(0.015)
        self.oring_dev_mm_spin.setDecimals(3)
        self.oring_dev_mm_spin.setSuffix(" mm")
        form.addRow("O-Ring Gland Deviation:", self.oring_dev_mm_spin)
        root.addLayout(form)

        # Action button + GO/NO-GO certificate badge
        action_row = QHBoxLayout()
        self.verify_button = QPushButton("Run As-Built Metrology (ICP + Voxel FEM)")
        self.verify_button.clicked.connect(self._emit_verify)
        action_row.addWidget(self.verify_button, stretch=1)

        self.verdict_badge = QLabel("PENDING VERIFICATION")
        self.verdict_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_badge.setStyleSheet(
            f"background-color: #111827; color: #9CA3AF; border: 1px solid {PANEL_BORDER}; "
            "padding: 6px 12px; font-weight: 800; border-radius: 4px;"
        )
        action_row.addWidget(self.verdict_badge)
        root.addLayout(action_row)

        # Certificate summary table
        self.cert_table = QTableWidget(0, 3)
        self.cert_table.setHorizontalHeaderLabels(
            ["Metrology / Qualification Gate", "As-Built", "Nominal / Limit"]
        )
        self.cert_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.cert_table, stretch=1)

        # Diagnostic & rejection narrative box
        self.notes_box = QPlainTextEdit()
        self.notes_box.setReadOnly(True)
        self.notes_box.setMaximumHeight(110)
        self.notes_box.setPlaceholderText(
            "Pre-fire clearance certificate details & rejection diagnostics appear here."
        )
        root.addWidget(self.notes_box)

    def _on_browse_scan(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select 3D Hardware Scan (.stl, .ply, .xyz)",
            "",
            "3D Scans (*.stl *.ply *.xyz *.csv *.txt);;All Files (*)",
        )
        if chosen:
            self.scan_path_edit.setText(str(Path(chosen)))

    def _emit_verify(self) -> None:
        self.verifyRequested.emit(
            self.scan_path_edit.text().strip(),
            float(self.cmm_throat_radius_mm_spin.value()),
            float(self.cmm_wall_mm_spin.value()),
            float(self.oring_dev_mm_spin.value()),
        )

    def update_certificate(self, cert: PreFireCertificate) -> None:
        """Render the Stage 36 pre-fire certificate metrics & GO/NO-GO badge."""
        self._last_certificate = cert
        is_go = cert.verdict == "GO_FOR_HOT_FIRE"
        bg = "#064E3B" if is_go else "#4C0519"
        fg = "#34D399" if is_go else ACCENT_CRIMSON
        self.verdict_badge.setText(f"{cert.verdict} ({cert.certificate_id})")
        self.verdict_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
            "padding: 6px 12px; font-weight: 800; border-radius: 4px;"
        )

        rows: tuple[tuple[str, str, str, bool], ...] = (
            ("Verdict", cert.verdict, "GO_FOR_HOT_FIRE", is_go),
            (
                "As-Built Structural FoS",
                f"{cert.as_built_fos_structural:.2f}",
                f"Nom {cert.nominal_fos_structural:.2f}",
                cert.as_built_fos_structural >= 1.2,
            ),
            (
                "As-Built Thermal FoS",
                f"{cert.as_built_fos_thermal:.2f}",
                f"Nom {cert.nominal_fos_thermal:.2f}",
                cert.as_built_fos_thermal >= 1.10,
            ),
            (
                "Predicted Pc Actual",
                f"{cert.predicted_pc_actual_Pa * 1e-5:.2f} bar ({cert.pc_shift_pct:+.1f}%)",
                f"Nom {cert.nominal_pc_max_Pa * 1e-5:.2f} bar",
                abs(cert.pc_shift_pct) <= 15.0,
            ),
            (
                "Throat Area A_t",
                f"{cert.actual_throat_area_m2 * 1e6:.2f} mm^2 ({cert.throat_area_shift_pct:+.1f}%)",
                f"Nom {cert.nominal_throat_area_m2 * 1e6:.2f} mm^2",
                abs(cert.throat_area_shift_pct) <= 12.0,
            ),
            (
                "Min / Mean Wall Thickness",
                f"{cert.min_as_built_wall_mm:.2f} / {cert.mean_as_built_wall_mm:.2f} mm",
                "80% nominal floor",
                "Min as-built wall" not in " ".join(cert.rejection_reasons),
            ),
            (
                "RMS / Distortion",
                f"{cert.rms_scan_deviation_mm:.3f} / {cert.print_distortion_mm:.3f} mm",
                "<= 0.550 mm RMS",
                cert.rms_scan_deviation_mm <= 0.55,
            ),
            (
                "O-Ring Gland Compliance",
                f"{'COMPLIANT' if cert.oring_glands_compliant else 'NON-COMPLIANT'} "
                f"({cert.oring_max_deviation_mm:.3f} mm)",
                "+/- 0.050 mm",
                cert.oring_glands_compliant,
            ),
        )

        self.cert_table.setRowCount(len(rows))
        for r_idx, (metric, obs, lim, ok) in enumerate(rows):
            self.cert_table.setItem(r_idx, 0, QTableWidgetItem(metric))
            obs_item = QTableWidgetItem(obs)
            obs_item.setForeground(QColor("#34D399" if ok else ACCENT_CRIMSON))
            self.cert_table.setItem(r_idx, 1, obs_item)
            self.cert_table.setItem(r_idx, 2, QTableWidgetItem(lim))

        rep_info = cert.metrology.report
        notes_lines = [
            f"Certificate: {cert.certificate_id} | Run: {cert.run_id} | "
            f"Source: {cert.metrology.source_kind}",
            f"ICP Converged={rep_info.icp_converged} "
            f"({rep_info.icp_iterations} iters, N={rep_info.point_count})",
            f"Empirical Entry: {cert.empirical_entry_id or 'none'}",
        ]
        if cert.rejection_reasons:
            notes_lines.append("Rejections: " + " | ".join(cert.rejection_reasons))
        else:
            notes_lines.append("All pre-fire structural, thermal, ballistic & O-ring gates passed.")
        self.notes_box.setPlainText("\n".join(notes_lines))
