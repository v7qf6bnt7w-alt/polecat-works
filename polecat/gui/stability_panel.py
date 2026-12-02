"""Pure-black obsidian Campbell / Acoustic Stability Map telemetry panel."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    ACCENT_WHITE,
    PANEL_BORDER,
    PANEL_GRADIENT_TOP,
    PURE_BLACK,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from polecat.solvers.combustion_stability import (
    ACOUSTIC_MARGIN_THRESHOLD,
    CombustionStabilityReport,
)

__all__ = [
    "PolecatStabilityCampbellPanel",
]

_MODE_COLORS: dict[str, str] = {
    "1L": "#FFFFFF",
    "2L": "#9CA3AF",
    "1T": "#38BDF8",
    "2T": "#A855F7",
    "1R": "#22C55E",
}


class PolecatStabilityCampbellPanel(QWidget):
    """Pure-black ``#000000`` Campbell / Acoustic Stability Map & Chugging Audit panel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_report: CombustionStabilityReport | None = None

        pg.setConfigOption("background", PURE_BLACK)
        pg.setConfigOption("foreground", TEXT_PRIMARY)
        pg.setConfigOptions(antialias=True)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Header summary badges
        header = QHBoxLayout()
        header.setSpacing(8)
        self._chug_badge = QLabel("Chugging: —")
        self._margin_badge = QLabel("Acoustic Margin: —")
        self._remedy_badge = QLabel("Autonomous Damping: —")
        for lbl in (self._chug_badge, self._margin_badge, self._remedy_badge):
            lbl.setStyleSheet(
                f"background: {PANEL_GRADIENT_TOP}; border: 1px solid {PANEL_BORDER}; "
                f"border-radius: 4px; padding: 4px 8px; color: {TEXT_PRIMARY}; font-weight: 600;"
            )
            header.addWidget(lbl)
        header.addStretch(1)
        root.addLayout(header)

        # Campbell / Acoustic Stability Map plot
        self._campbell_plot = pg.PlotWidget(
            title="Campbell / Acoustic Stability Map (Burn Progression vs. Eigenfrequencies)"
        )
        self._campbell_plot.setBackground(PURE_BLACK)
        self._campbell_plot.setLabel("bottom", "Burn Progression [-]")
        self._campbell_plot.setLabel("left", "Frequency", units="Hz")
        self._campbell_plot.showGrid(x=True, y=True, alpha=0.22)
        self._campbell_plot.addLegend()

        # Excitation envelope shading (crimson zone) + peak / secondary shedding curves
        self._exc_low_item = self._campbell_plot.plot(
            pen=pg.mkPen(QColor(225, 29, 72, 95), width=1.0),
        )
        self._exc_high_item = self._campbell_plot.plot(
            pen=pg.mkPen(QColor(225, 29, 72, 95), width=1.0),
        )
        self._exc_fill = pg.FillBetweenItem(
            self._exc_low_item,
            self._exc_high_item,
            brush=pg.mkBrush(225, 29, 72, 48),
        )
        self._campbell_plot.addItem(self._exc_fill)

        self._exc_peak_curve = self._campbell_plot.plot(
            pen=pg.mkPen(ACCENT_CRIMSON, width=2.2, style=Qt.PenStyle.DashLine),
            name="Excitation / Response Peak",
        )
        self._shed_curve = self._campbell_plot.plot(
            pen=pg.mkPen(ACCENT_AMBER, width=1.6, style=Qt.PenStyle.DotLine),
            name="Chug / Vortex Reference",
        )

        self._mode_curves: dict[str, pg.PlotDataItem] = {}
        for mode_name, color in _MODE_COLORS.items():
            self._mode_curves[mode_name] = self._campbell_plot.plot(
                pen=pg.mkPen(color, width=2.0),
                name=f"Mode {mode_name}",
            )

        root.addWidget(self._campbell_plot, stretch=3)

        # Structured Chugging + Eigenmode + Remedy Audit Table
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(
            [
                "Mode / Stability Gate",
                "Frequency / Ratio",
                "Margin / Threshold",
                "Status",
                "Autonomous Damping Remedy",
            ]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._table, stretch=2)

    @property
    def last_report(self) -> CombustionStabilityReport | None:
        return self._last_report

    def update_stability_report(self, report: CombustionStabilityReport) -> None:
        """Render chugging margins, Campbell trajectories, eigenmodes, and remedies."""
        self._last_report = report
        chug = report.chugging
        ac = report.acoustics
        cb = ac.campbell

        chug_ok = chug.status == "STABLE"
        chug_color = "#22C55E" if chug_ok else ACCENT_CRIMSON
        self._chug_badge.setText(
            f"Chugging: {chug.status} (GM {chug.gain_margin_dB:.1f} dB, "
            f"PM {chug.phase_margin_deg:.1f} deg)"
        )
        self._chug_badge.setStyleSheet(
            f"background: {PURE_BLACK}; border: 1px solid {chug_color}; "
            f"border-radius: 4px; padding: 4px 8px; color: {chug_color}; font-weight: 700;"
        )

        margin_ok = report.post_damping_margin >= ACOUSTIC_MARGIN_THRESHOLD
        margin_color = "#22C55E" if margin_ok else ACCENT_AMBER
        self._margin_badge.setText(
            f"Min Margin ({ac.critical_mode}): {ac.min_stability_margin:.2f} -> "
            f"Post: {report.post_damping_margin:.2f}"
        )
        self._margin_badge.setStyleSheet(
            f"background: {PURE_BLACK}; border: 1px solid {margin_color}; "
            f"border-radius: 4px; padding: 4px 8px; color: {margin_color}; font-weight: 700;"
        )

        if report.liquid_damping is not None:
            d = report.liquid_damping
            remedy_text = f"{d.cavity_count}x QW Cavities (L={d.L_cavity_m * 1e3:.2f} mm)" + (
                f" + {d.baffle_count}x Radial Baffles" if d.baffle_count > 0 else ""
            )
            remedy_color = ACCENT_AMBER
        elif report.solid_remedy is not None:
            sr = report.solid_remedy
            remedy_text = (
                f"Ap/At {sr.original_ap_at:.2f}->{sr.adjusted_ap_at:.2f}, "
                f"{sr.adjusted_segment_count} segs"
            )
            remedy_color = ACCENT_AMBER
        else:
            remedy_text = "None Required (Margin >= 1.25)"
            remedy_color = TEXT_SECONDARY

        self._remedy_badge.setText(f"Autonomous Damping: {remedy_text}")
        self._remedy_badge.setStyleSheet(
            f"background: {PURE_BLACK}; border: 1px solid {PANEL_BORDER}; "
            f"border-radius: 4px; padding: 4px 8px; color: {remedy_color}; font-weight: 600;"
        )

        # Update Campbell trajectories
        bf_arr = np.asarray(cb.burn_fraction, dtype=np.float64)
        self._exc_low_item.setData(bf_arr, np.asarray(cb.excitation_low_Hz, dtype=np.float64))
        self._exc_high_item.setData(bf_arr, np.asarray(cb.excitation_high_Hz, dtype=np.float64))
        self._exc_peak_curve.setData(bf_arr, np.asarray(cb.excitation_peak_Hz, dtype=np.float64))
        self._shed_curve.setData(
            bf_arr,
            np.full_like(bf_arr, max(10.0, chug.f_chug_Hz)),
        )
        for mode_name, curve_item in self._mode_curves.items():
            series = cb.mode_frequencies_Hz.get(mode_name)
            if series:
                curve_item.setData(bf_arr, np.asarray(series, dtype=np.float64))

        # Populate structured table: chugging row + each acoustic mode
        rows: list[tuple[str, str, str, str, str, QColor]] = [
            (
                "Low-Freq Chugging Coupling",
                f"f_chug={chug.f_chug_Hz:.1f} Hz | dP/Pc={chug.injector_stiffness_ratio:.3f}",
                f"GM={chug.gain_margin_dB:.1f} dB / crit {chug.critical_stiffness_boundary:.3f}",
                chug.status,
                chug.notes[0] if chug.notes else "—",
                QColor("#22C55E") if chug_ok else QColor(ACCENT_CRIMSON),
            )
        ]

        for m in ac.modes:
            is_crit = m.mode_name == ac.critical_mode and report.damping_applied
            active_remedy = remedy_text if is_crit else "—"
            if m.status == "STABLE":
                st_color = QColor("#22C55E")
            elif m.status == "MARGINAL":
                st_color = QColor(ACCENT_AMBER)
            else:
                st_color = QColor(ACCENT_CRIMSON)
            rows.append(
                (
                    f"Acoustic {m.mode_name} (m={m.m},n={m.n},q={m.q})",
                    f"{m.frequency_Hz:.1f} Hz (exc {m.excitation_freq_Hz:.1f} Hz)",
                    f"{m.stability_margin:.2f} (limit >= {ACOUSTIC_MARGIN_THRESHOLD:.2f})",
                    m.status,
                    active_remedy,
                    st_color,
                )
            )

        self._table.setRowCount(len(rows))
        for r_idx, (c0, c1, c2, c3, c4, st_color) in enumerate(rows):
            self._table.setItem(r_idx, 0, QTableWidgetItem(c0))
            self._table.setItem(r_idx, 1, QTableWidgetItem(c1))
            self._table.setItem(r_idx, 2, QTableWidgetItem(c2))
            st_item = QTableWidgetItem(c3)
            st_item.setForeground(st_color)
            self._table.setItem(r_idx, 3, st_item)
            rem_item = QTableWidgetItem(c4)
            rem_item.setForeground(QColor(ACCENT_WHITE if c4 != "—" else TEXT_SECONDARY))
            self._table.setItem(r_idx, 4, rem_item)
