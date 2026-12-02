"""Stage 33 GUI panel: Pure-black obsidian TVC & GNC Stability sub-panel."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.gimbal_generator import GimbalCadResult
from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    PANEL_BORDER,
    PANEL_GRADIENT_TOP,
    PURE_BLACK,
    TEXT_PRIMARY,
)
from polecat.solvers.tvc_dynamics import (
    TvcDesignSpec,
    TvcGncAnalysisBundle,
    WindGustConfig,
)

__all__ = [
    "PolecatTvcGncPanel",
]


class PolecatTvcGncPanel(QWidget):
    """TVC actuator sizing, LQR gain scheduling & wind-gust disturbance rejection tab."""

    tvcRunRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_bundle: TvcGncAnalysisBundle | None = None
        self._last_cad: GimbalCadResult | None = None

        pg.setConfigOption("background", PURE_BLACK)
        pg.setConfigOption("foreground", TEXT_PRIMARY)
        pg.setConfigOptions(antialias=True)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Controls + trigger bar
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        ctrl_row.addWidget(QLabel("Max Gimbal:"))
        self.max_gimbal_spin = QDoubleSpinBox()
        self.max_gimbal_spin.setRange(2.0, 15.0)
        self.max_gimbal_spin.setValue(7.0)
        self.max_gimbal_spin.setDecimals(1)
        self.max_gimbal_spin.setSuffix(" deg")
        ctrl_row.addWidget(self.max_gimbal_spin)

        ctrl_row.addWidget(QLabel("Slew Rate:"))
        self.slew_rate_spin = QDoubleSpinBox()
        self.slew_rate_spin.setRange(10.0, 120.0)
        self.slew_rate_spin.setValue(25.0)
        self.slew_rate_spin.setDecimals(1)
        self.slew_rate_spin.setSuffix(" deg/s")
        ctrl_row.addWidget(self.slew_rate_spin)

        ctrl_row.addWidget(QLabel("Step Gust:"))
        self.gust_speed_spin = QDoubleSpinBox()
        self.gust_speed_spin.setRange(0.0, 35.0)
        self.gust_speed_spin.setValue(10.0)
        self.gust_speed_spin.setDecimals(1)
        self.gust_speed_spin.setSuffix(" m/s")
        ctrl_row.addWidget(self.gust_speed_spin)

        self.run_tvc_button = QPushButton("Run TVC & LQR Wind-Gust Study")
        self.run_tvc_button.setObjectName("primaryAction")
        self.run_tvc_button.clicked.connect(self.tvcRunRequested.emit)
        ctrl_row.addWidget(self.run_tvc_button)
        ctrl_row.addStretch(1)
        root.addLayout(ctrl_row)

        # Header KPI badges
        badge_row = QHBoxLayout()
        badge_row.setSpacing(8)
        self._lqr_badge = QLabel("LQR Poles: —")
        self._disp_badge = QLabel("Dispersion Reduction: —")
        self._torque_badge = QLabel("Peak Torque: —")
        self._power_badge = QLabel("Dual-Axis Power: —")
        self._duty_badge = QLabel("Actuator Duty: —")
        for lbl in (
            self._lqr_badge,
            self._disp_badge,
            self._torque_badge,
            self._power_badge,
            self._duty_badge,
        ):
            lbl.setStyleSheet(
                f"background: {PANEL_GRADIENT_TOP}; border: 1px solid {PANEL_BORDER}; "
                f"border-radius: 4px; padding: 4px 8px; color: {TEXT_PRIMARY}; font-weight: 600;"
            )
            badge_row.addWidget(lbl)
        badge_row.addStretch(1)
        root.addLayout(badge_row)

        # Dual pyqtgraph plots
        plots_row = QHBoxLayout()
        plots_row.setSpacing(6)

        self._attitude_plot = pg.PlotWidget(
            title="Closed-Loop LQR Attitude & Gimbal Tracking (Dryden + Step Gust)"
        )
        self._attitude_plot.setBackground(PURE_BLACK)
        self._attitude_plot.setLabel("bottom", "Time t", units="s")
        self._attitude_plot.setLabel("left", "Angle", units="deg")
        self._attitude_plot.showGrid(x=True, y=True, alpha=0.22)
        self._attitude_plot.addLegend()
        self._pitch_open_curve = self._attitude_plot.plot(
            pen=pg.mkPen(ACCENT_CRIMSON, width=1.8, style=Qt.PenStyle.DashLine),
            name="Pitch Open-Loop (Passive)",
        )
        self._pitch_closed_curve = self._attitude_plot.plot(
            pen=pg.mkPen("#22C55E", width=2.2),
            name="Pitch Closed-Loop (LQR TVC)",
        )
        self._gimbal_cmd_curve = self._attitude_plot.plot(
            pen=pg.mkPen(ACCENT_AMBER, width=1.8),
            name="Gimbal Deflection",
        )
        plots_row.addWidget(self._attitude_plot, stretch=1)

        self._drift_plot = pg.PlotWidget(title="Crosswind Lateral Dispersion Trajectory")
        self._drift_plot.setBackground(PURE_BLACK)
        self._drift_plot.setLabel("bottom", "Time t", units="s")
        self._drift_plot.setLabel("left", "Lateral Drift", units="m")
        self._drift_plot.showGrid(x=True, y=True, alpha=0.22)
        self._drift_plot.addLegend()
        self._drift_open_curve = self._drift_plot.plot(
            pen=pg.mkPen(ACCENT_CRIMSON, width=2.0, style=Qt.PenStyle.DashLine),
            name="Passive Dispersion",
        )
        self._drift_closed_curve = self._drift_plot.plot(
            pen=pg.mkPen("#38BDF8", width=2.2),
            name="LQR TVC Controlled",
        )
        plots_row.addWidget(self._drift_plot, stretch=1)

        root.addLayout(plots_row, stretch=3)

        # Telemetry & Sizing Audit Table
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(
            ["TVC / GNC Parameter", "Computed Value", "Limit / Target", "Status"]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self._table, stretch=2)

    def current_tvc_spec(self) -> TvcDesignSpec:
        return TvcDesignSpec(
            max_gimbal_angle_deg=float(self.max_gimbal_spin.value()),
            max_slew_rate_deg_s=float(self.slew_rate_spin.value()),
        )

    def current_gust_config(self) -> WindGustConfig:
        return WindGustConfig(step_gust_m_s=float(self.gust_speed_spin.value()))

    def update_tvc_analysis(
        self,
        bundle: TvcGncAnalysisBundle,
        *,
        gimbal_cad: GimbalCadResult | None = None,
    ) -> None:
        """Populate TVC KPI badges, attitude/dispersion plots, and sizing table."""
        self._last_bundle = bundle
        self._last_cad = gimbal_cad
        sim = bundle.simulation
        act = bundle.actuator
        inert = bundle.inertia
        sched = bundle.lqr_schedule

        stable_txt = "ALL STABLE" if sched.all_stations_stable else "UNSTABLE"
        self._lqr_badge.setText(f"LQR Poles: {stable_txt} (zeta>={sched.min_damping_ratio:.2f})")
        self._disp_badge.setText(f"Dispersion Reduction: {sim.dispersion_reduction_pct:.1f}%")
        self._torque_badge.setText(
            f"Peak Torque: {act.tau_req_Nm:.2f} N*m (Design {act.tau_design_Nm:.2f})"
        )
        self._power_badge.setText(
            f"Dual-Axis Power: {act.dual_axis_peak_elec_power_W:.1f} W "
            f"({act.peak_bus_current_A:.2f} A)"
        )
        self._duty_badge.setText(f"Actuator Duty: {sim.actuator_duty_cycle_pct:.1f}%")

        t_arr = np.asarray(sim.t_s, dtype=np.float64)
        self._pitch_open_curve.setData(t_arr, np.asarray(sim.pitch_open_deg, dtype=np.float64))
        self._pitch_closed_curve.setData(t_arr, np.asarray(sim.pitch_closed_deg, dtype=np.float64))
        self._gimbal_cmd_curve.setData(t_arr, np.asarray(sim.gimbal_pitch_deg, dtype=np.float64))
        self._drift_open_curve.setData(
            t_arr, np.asarray(sim.lateral_drift_open_m, dtype=np.float64)
        )
        self._drift_closed_curve.setData(
            t_arr, np.asarray(sim.lateral_drift_closed_m, dtype=np.float64)
        )

        rows: list[tuple[str, str, str, bool]] = [
            (
                f"Gimbaled Mass & Pivot CG Offset ({inert.gimbal_mode})",
                f"{inert.gimbaled_mass_kg:.3f} kg | d_cg={inert.cg_offset_m * 1e3:.1f} mm",
                "Finite Positive",
                inert.gimbaled_mass_kg > 0.0,
            ),
            (
                "Transverse Inertia (I_yy / I_zz)",
                f"{inert.I_yy_kg_m2:.5f} / {inert.I_zz_kg_m2:.5f} kg*m^2",
                "Axisymmetric",
                inert.I_yy_kg_m2 > 0.0,
            ),
            (
                "Torque Breakdown (Inertia / Friction / Plume)",
                f"{act.tau_inertia_Nm:.2f} / {act.tau_friction_Nm:.2f} / "
                f"{act.tau_aero_plume_Nm:.2f} N*m",
                f"Design {act.tau_design_Nm:.2f} N*m",
                act.tau_design_Nm > act.tau_req_Nm,
            ),
            (
                "EMA Stroke & Peak Force",
                f"{act.linear_stroke_m * 1e3:.2f} mm | {act.peak_actuator_force_N:.1f} N",
                f"Arm {act.actuator_moment_arm_m * 1e3:.1f} mm",
                act.linear_stroke_m > 0.0 and act.peak_actuator_force_N > 0.0,
            ),
            (
                "PID-Equivalent Reference Gains (Kp / Ki / Kd)",
                f"{sched.pid_equiv_kp:.3f} / {sched.pid_equiv_ki:.3f} / {sched.pid_equiv_kd:.3f}",
                "All Poles Re < 0",
                sched.all_stations_stable,
            ),
            (
                "Gust Dispersion (Open-Loop vs LQR TVC)",
                f"{sim.passive_dispersion_m:.2f} m -> {sim.tvc_dispersion_m:.2f} m",
                f"-{sim.dispersion_reduction_pct:.1f}%",
                sim.tvc_dispersion_m < sim.passive_dispersion_m,
            ),
            (
                "Peak Gimbal Angle / Slew Rate / Energy",
                f"{sim.peak_gimbal_angle_deg:.2f} deg | {sim.peak_slew_rate_deg_s:.1f} deg/s | "
                f"{sim.total_energy_Wh:.3f} Wh",
                f"<= {bundle.spec.max_gimbal_angle_deg:.1f} deg",
                sim.peak_gimbal_angle_deg <= bundle.spec.max_gimbal_angle_deg + 0.05,
            ),
        ]
        if gimbal_cad is not None:
            topo_txt = (
                f"BESO -{gimbal_cad.bracket_topology.mass_saved_pct:.1f}% mass"
                if gimbal_cad.bracket_topology is not None
                else "B-Rep Nominal"
            )
            rows.append(
                (
                    "Cardan Gimbal + Clevis CAD",
                    f"{gimbal_cad.total_gimbal_mass_kg:.3f} kg | "
                    f"clr={gimbal_cad.spec.clearance_at_max_angle_m * 1e3:.2f} mm | {topo_txt}",
                    "Valid AP214 STEP",
                    gimbal_cad.step_valid and gimbal_cad.clearance_ok,
                )
            )

        self._table.setRowCount(len(rows))
        for r_idx, (name, obs, lim, ok) in enumerate(rows):
            self._table.setItem(r_idx, 0, QTableWidgetItem(name))
            self._table.setItem(r_idx, 1, QTableWidgetItem(obs))
            self._table.setItem(r_idx, 2, QTableWidgetItem(lim))
            st_item = QTableWidgetItem("PASS" if ok else "CHECK")
            st_item.setForeground(QColor("#22C55E") if ok else QColor("#EF4444"))
            self._table.setItem(r_idx, 3, st_item)
