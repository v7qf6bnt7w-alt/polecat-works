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

from polecat.learning.retroactive_engine import get_pareto_champions
from polecat.memory.design_store import (
    DesignRunRecord,
    list_design_runs,
    resolve_memory_db_path,
)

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

        # Configure pyqtgraph dark theme
        pg.setConfigOption("background", "#0B0F19")
        pg.setConfigOption("foreground", "#E2E8F0")
        pg.setConfigOptions(antialias=True)

        # 1. Ballistics Plot Tab (Pc(t) [bar], Thrust(t) [N], Kn(t))
        self._ballistics_tab = QWidget()
        bal_layout = QVBoxLayout(self._ballistics_tab)
        bal_layout.setContentsMargins(6, 6, 6, 6)
        self._plot_widget = pg.PlotWidget(title="1D Internal Ballistics: Pc(t), F(t), & Kn(t)")
        self._plot_widget.setLabel("bottom", "Time t", units="s")
        self._plot_widget.setLabel("left", "Thrust F [N] / Kn [-]")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self._plot_widget.addLegend()

        # Right-hand ViewBox for chamber pressure Pc(t) [bar]
        self._pc_viewbox = pg.ViewBox()
        plot_item = self._plot_widget.getPlotItem()
        plot_item.showAxis("right")
        plot_item.getAxis("right").setLabel("Chamber Pressure Pc [bar]", color="#38BDF8")
        plot_item.scene().addItem(self._pc_viewbox)
        plot_item.getAxis("right").linkToView(self._pc_viewbox)
        self._pc_viewbox.setXLink(plot_item)
        plot_item.vb.sigResized.connect(self._sync_dual_axis_views)

        self._thrust_curve = self._plot_widget.plot(
            pen=pg.mkPen("#F97316", width=2.4),
            name="Thrust F(t) [N]",
        )
        self._kn_curve = self._plot_widget.plot(
            pen=pg.mkPen("#A855F7", width=1.8, style=Qt.PenStyle.DashLine),
            name="Kn(t) [-]",
        )
        self._pc_curve = pg.PlotCurveItem(
            pen=pg.mkPen("#38BDF8", width=2.4),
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

        self.refresh_memory_table()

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
