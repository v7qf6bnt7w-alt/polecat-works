"""Pure-black obsidian Experimental & Workshop Lab dialog & ingestion widget (Stage 24)."""

from __future__ import annotations

import html
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from polecat.config import MaterialId, PropellantId
from polecat.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CRIMSON,
    PANEL_BORDER,
    POLECAT_OBSIDIAN_QSS,
    PURE_BLACK,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from polecat.memory.design_store import list_design_runs, resolve_memory_db_path
from polecat.reasoning.empirical_law_learner import (
    EmpiricalLawBundle,
    ExperimentalEntry,
    discover_physical_laws,
    list_experimental_observations,
    load_active_empirical_laws,
    record_experimental_entry,
)

__all__ = [
    "ExperimentalWorkshopLabDialog",
    "ExperimentalWorkshopLabWidget",
]


class ExperimentalWorkshopLabWidget(QWidget):
    """Structured workshop ingestion + Buckingham-Pi symbolic law discovery panel."""

    observationLogged = Signal(object)
    lawsUpdated = Signal(object)
    pureAnalyticalModeToggled = Signal(bool)

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._memory_db_path: Path = resolve_memory_db_path(memory_db_path)
        self._active_bundle: EmpiricalLawBundle | None = None
        self.setStyleSheet(POLECAT_OBSIDIAN_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("EXPERIMENTAL & WORKSHOP LAB  |  BUCKINGHAM-PI SYMBOLIC LAW DISCOVERY")
        header.setStyleSheet("color: #FFFFFF; font-weight: 800; font-size: 13px;")
        root.addWidget(header)

        subtitle = QLabel(
            "Log physical grain/nozzle measurements, static-fire traces, and post-burn "
            "inspections into polecat_memory.db. Polecat extracts dimensionless Pi-groups and "
            "explicit SymPy formulas (zero neural weights)."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        root.addWidget(subtitle)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Left side: Scrollable workshop & static-fire ingestion form
        form_scroll = QScrollArea(self)
        form_scroll.setWidgetResizable(True)
        form_host = QWidget(self)
        form_vbox = QVBoxLayout(form_host)
        form_vbox.setContentsMargins(6, 6, 6, 6)
        form_vbox.setSpacing(6)

        form = QFormLayout()
        form.setSpacing(6)

        self.design_run_id_combo = QComboBox()
        self.design_run_id_combo.setEditable(True)
        self.design_run_id_combo.setEditText("manual-workshop-run-01")
        form.addRow("Parent Design Run ID:", self.design_run_id_combo)

        self.propellant_combo = QComboBox()
        for pid in PropellantId:
            self.propellant_combo.addItem(pid.value)
        form.addRow("Propellant:", self.propellant_combo)

        self.casing_material_combo = QComboBox()
        for mid in MaterialId:
            self.casing_material_combo.addItem(mid.value)
        form.addRow("Casing Material:", self.casing_material_combo)

        self.nozzle_material_combo = QComboBox()
        for mid in MaterialId:
            self.nozzle_material_combo.addItem(mid.value)
        idx_graph = self.nozzle_material_combo.findText(MaterialId.ISOMOLDED_GRAPHITE.value)
        if idx_graph >= 0:
            self.nozzle_material_combo.setCurrentIndex(idx_graph)
        form.addRow("Nozzle Material:", self.nozzle_material_combo)

        self.grain_mass_spin = QDoubleSpinBox()
        self.grain_mass_spin.setRange(0.01, 500.0)
        self.grain_mass_spin.setDecimals(4)
        self.grain_mass_spin.setValue(0.45)
        self.grain_mass_spin.setSuffix(" kg")
        form.addRow("Measured Grain Mass:", self.grain_mass_spin)

        self.grain_density_spin = QDoubleSpinBox()
        self.grain_density_spin.setRange(500.0, 2600.0)
        self.grain_density_spin.setDecimals(1)
        self.grain_density_spin.setValue(1840.0)
        self.grain_density_spin.setSuffix(" kg/m3")
        form.addRow("Measured Grain Density:", self.grain_density_spin)

        self.throat_diameter_mm_spin = QDoubleSpinBox()
        self.throat_diameter_mm_spin.setRange(1.0, 500.0)
        self.throat_diameter_mm_spin.setDecimals(3)
        self.throat_diameter_mm_spin.setValue(12.0)
        self.throat_diameter_mm_spin.setSuffix(" mm")
        form.addRow("Initial Throat Dia:", self.throat_diameter_mm_spin)

        self.throat_erosion_mm_spin = QDoubleSpinBox()
        self.throat_erosion_mm_spin.setRange(0.0, 25.0)
        self.throat_erosion_mm_spin.setDecimals(4)
        self.throat_erosion_mm_spin.setValue(0.22)
        self.throat_erosion_mm_spin.setSuffix(" mm")
        form.addRow("Post-Burn Throat Erosion (dr_t):", self.throat_erosion_mm_spin)

        self.peak_pressure_bar_spin = QDoubleSpinBox()
        self.peak_pressure_bar_spin.setRange(1.0, 300.0)
        self.peak_pressure_bar_spin.setDecimals(2)
        self.peak_pressure_bar_spin.setValue(45.0)
        self.peak_pressure_bar_spin.setSuffix(" bar")
        form.addRow("Static-Fire Peak Pc:", self.peak_pressure_bar_spin)

        self.burn_duration_spin = QDoubleSpinBox()
        self.burn_duration_spin.setRange(0.05, 180.0)
        self.burn_duration_spin.setDecimals(3)
        self.burn_duration_spin.setValue(2.5)
        self.burn_duration_spin.setSuffix(" s")
        form.addRow("Burn Duration:", self.burn_duration_spin)

        self.total_impulse_spin = QDoubleSpinBox()
        self.total_impulse_spin.setRange(1.0, 5.0e6)
        self.total_impulse_spin.setDecimals(1)
        self.total_impulse_spin.setValue(620.0)
        self.total_impulse_spin.setSuffix(" N*s")
        form.addRow("Measured Total Impulse:", self.total_impulse_spin)

        self.thermocouple_peak_k_spin = QDoubleSpinBox()
        self.thermocouple_peak_k_spin.setRange(250.0, 2500.0)
        self.thermocouple_peak_k_spin.setDecimals(1)
        self.thermocouple_peak_k_spin.setValue(368.0)
        self.thermocouple_peak_k_spin.setSuffix(" K")
        form.addRow("Ext. Thermocouple Peak:", self.thermocouple_peak_k_spin)

        self.l_star_m_spin = QDoubleSpinBox()
        self.l_star_m_spin.setRange(0.10, 10.0)
        self.l_star_m_spin.setDecimals(3)
        self.l_star_m_spin.setValue(0.90)
        self.l_star_m_spin.setSuffix(" m")
        form.addRow("Chamber L*:", self.l_star_m_spin)

        self.expansion_ratio_spin = QDoubleSpinBox()
        self.expansion_ratio_spin.setRange(1.2, 120.0)
        self.expansion_ratio_spin.setDecimals(2)
        self.expansion_ratio_spin.setValue(6.5)
        form.addRow("Expansion Ratio (Ae/At):", self.expansion_ratio_spin)

        self.kn_avg_spin = QDoubleSpinBox()
        self.kn_avg_spin.setRange(10.0, 1500.0)
        self.kn_avg_spin.setDecimals(1)
        self.kn_avg_spin.setValue(195.0)
        form.addRow("Average Kn:", self.kn_avg_spin)

        self.measured_eta_cstar_spin = QDoubleSpinBox()
        self.measured_eta_cstar_spin.setRange(0.50, 0.999)
        self.measured_eta_cstar_spin.setDecimals(4)
        self.measured_eta_cstar_spin.setValue(0.915)
        form.addRow("Measured eta_c*:", self.measured_eta_cstar_spin)

        self.groove_depth_mm_spin = QDoubleSpinBox()
        self.groove_depth_mm_spin.setRange(0.1, 15.0)
        self.groove_depth_mm_spin.setDecimals(3)
        self.groove_depth_mm_spin.setValue(1.50)
        self.groove_depth_mm_spin.setSuffix(" mm")
        form.addRow("Groove Depth (d_g):", self.groove_depth_mm_spin)

        self.groove_fillet_mm_spin = QDoubleSpinBox()
        self.groove_fillet_mm_spin.setRange(0.02, 5.0)
        self.groove_fillet_mm_spin.setDecimals(3)
        self.groove_fillet_mm_spin.setValue(0.40)
        self.groove_fillet_mm_spin.setSuffix(" mm")
        form.addRow("Groove Fillet (r_f):", self.groove_fillet_mm_spin)

        self.wall_thickness_mm_spin = QDoubleSpinBox()
        self.wall_thickness_mm_spin.setRange(0.4, 50.0)
        self.wall_thickness_mm_spin.setDecimals(3)
        self.wall_thickness_mm_spin.setValue(3.0)
        self.wall_thickness_mm_spin.setSuffix(" mm")
        form.addRow("Casing Wall (t_w):", self.wall_thickness_mm_spin)

        self.hoop_strain_spin = QDoubleSpinBox()
        self.hoop_strain_spin.setRange(0.0, 0.1)
        self.hoop_strain_spin.setDecimals(5)
        self.hoop_strain_spin.setValue(0.0012)
        form.addRow("Perm. Hoop Strain:", self.hoop_strain_spin)

        self.hydrostatic_proof_bar_spin = QDoubleSpinBox()
        self.hydrostatic_proof_bar_spin.setRange(1.0, 500.0)
        self.hydrostatic_proof_bar_spin.setDecimals(1)
        self.hydrostatic_proof_bar_spin.setValue(67.5)
        self.hydrostatic_proof_bar_spin.setSuffix(" bar")
        form.addRow("Hydro Proof Pressure:", self.hydrostatic_proof_bar_spin)

        self.measured_kt_spin = QDoubleSpinBox()
        self.measured_kt_spin.setRange(1.0, 6.0)
        self.measured_kt_spin.setDecimals(3)
        self.measured_kt_spin.setValue(1.85)
        form.addRow("Measured Stress Kt:", self.measured_kt_spin)

        self.tolerance_dev_mm_spin = QDoubleSpinBox()
        self.tolerance_dev_mm_spin.setRange(-2.0, 2.0)
        self.tolerance_dev_mm_spin.setDecimals(3)
        self.tolerance_dev_mm_spin.setValue(0.02)
        self.tolerance_dev_mm_spin.setSuffix(" mm")
        form.addRow("Machining Tol Dev:", self.tolerance_dev_mm_spin)

        form_vbox.addLayout(form)

        flags_row = QHBoxLayout()
        self.soot_slag_checkbox = QCheckBox("Soot / Slag Deposition")
        self.oring_scorching_checkbox = QCheckBox("O-Ring Scorching")
        flags_row.addWidget(self.soot_slag_checkbox)
        flags_row.addWidget(self.oring_scorching_checkbox)
        form_vbox.addLayout(flags_row)

        notes_lbl = QLabel("Post-Test Physical Inspection Notes:")
        notes_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        form_vbox.addWidget(notes_lbl)

        self.inspection_notes_edit = QPlainTextEdit()
        self.inspection_notes_edit.setMaximumHeight(68)
        self.inspection_notes_edit.setPlaceholderText(
            "e.g., Minor graphite throat glazing; primary Viton O-ring intact; zero permanent bow."
        )
        form_vbox.addWidget(self.inspection_notes_edit)

        self.pure_analytical_checkbox = QCheckBox(
            "100% Pure Analytical + Symbolic Mode (Bypass PolecatPhysicsSurrogate)"
        )
        self.pure_analytical_checkbox.toggled.connect(self.pureAnalyticalModeToggled.emit)
        form_vbox.addWidget(self.pure_analytical_checkbox)

        btn_row = QHBoxLayout()
        self.submit_button = QPushButton("Log Observation && Discover Symbolic Laws")
        self.submit_button.clicked.connect(self.submit_observation)
        self.rediscover_button = QPushButton("Re-Discover Laws from DB")
        self.rediscover_button.clicked.connect(self.rediscover_laws)
        btn_row.addWidget(self.submit_button, stretch=2)
        btn_row.addWidget(self.rediscover_button, stretch=1)
        form_vbox.addLayout(btn_row)

        form_scroll.setWidget(form_host)
        splitter.addWidget(form_scroll)

        # Right side: Discovered explicit equations + SQLite observation history
        right_panel = QWidget(self)
        right_vbox = QVBoxLayout(right_panel)
        right_vbox.setContentsMargins(6, 6, 6, 6)
        right_vbox.setSpacing(6)

        eq_title = QLabel("DISCOVERED SYMBOLIC LAWS (EXPLICIT SYMPY + BUCKINGHAM-PI)")
        eq_title.setStyleSheet(f"color: {ACCENT_AMBER}; font-weight: 700; font-size: 12px;")
        right_vbox.addWidget(eq_title)

        self.laws_browser = QTextBrowser(self)
        self.laws_browser.setOpenExternalLinks(False)
        self.laws_browser.setMinimumHeight(230)
        right_vbox.addWidget(self.laws_browser, stretch=3)

        obs_title = QLabel("LOGGED WORKSHOP & STATIC-FIRE OBSERVATIONS (polecat_memory.db)")
        obs_title.setStyleSheet(f"color: {TEXT_SECONDARY}; font-weight: 700; font-size: 11px;")
        right_vbox.addWidget(obs_title)

        self.observations_table = QTableWidget(0, 7, self)
        self.observations_table.setHorizontalHeaderLabels(
            [
                "Entry ID",
                "Parent Run",
                "Peak Pc [bar]",
                "Burn [s]",
                "Erosion [mm]",
                "eta_c*",
                "Kt / T_ext [K]",
            ]
        )
        self.observations_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        right_vbox.addWidget(self.observations_table, stretch=2)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 7)
        root.addWidget(splitter, stretch=1)

        self.refresh_run_ids()
        self.refresh_views()

    def set_pure_analytical_mode(self, enabled: bool) -> None:
        """Synchronize pure analytical + symbolic mode toggle programmatically."""
        self.pure_analytical_checkbox.blockSignals(True)
        self.pure_analytical_checkbox.setChecked(bool(enabled))
        self.pure_analytical_checkbox.blockSignals(False)

    def refresh_run_ids(self) -> None:
        """Populate parent design_run_id selector from polecat_memory.db."""
        current = self.design_run_id_combo.currentText().strip() or "manual-workshop-run-01"
        self.design_run_id_combo.clear()
        run_ids: list[str] = []
        if self._memory_db_path.exists():
            try:
                runs = list_design_runs(db_path=self._memory_db_path)[:50]
                run_ids = [r.run_id for r in runs]
            except Exception:
                run_ids = []
        if current not in run_ids:
            run_ids.insert(0, current)
        for rid in run_ids:
            self.design_run_id_combo.addItem(rid)
        self.design_run_id_combo.setEditText(current)

    def build_entry(self) -> ExperimentalEntry:
        """Construct an :class:`ExperimentalEntry` from current dialog inputs."""
        return ExperimentalEntry(
            design_run_id=self.design_run_id_combo.currentText().strip()
            or "manual-workshop-run-01",
            propellant_id=self.propellant_combo.currentText(),
            casing_material_id=self.casing_material_combo.currentText(),
            nozzle_material_id=self.nozzle_material_combo.currentText(),
            measured_grain_mass_kg=float(self.grain_mass_spin.value()),
            measured_grain_density_kg_m3=float(self.grain_density_spin.value()),
            throat_diameter_initial_m=float(self.throat_diameter_mm_spin.value()) * 1.0e-3,
            post_burn_throat_erosion_mm=float(self.throat_erosion_mm_spin.value()),
            peak_chamber_pressure_Pa=float(self.peak_pressure_bar_spin.value()) * 1.0e5,
            burn_duration_s=float(self.burn_duration_spin.value()),
            total_impulse_Ns=float(self.total_impulse_spin.value()),
            external_thermocouple_peak_K=float(self.thermocouple_peak_k_spin.value()),
            chamber_l_star_m=float(self.l_star_m_spin.value()),
            expansion_ratio=float(self.expansion_ratio_spin.value()),
            kn_avg=float(self.kn_avg_spin.value()),
            measured_eta_c_star=float(self.measured_eta_cstar_spin.value()),
            groove_depth_m=float(self.groove_depth_mm_spin.value()) * 1.0e-3,
            groove_fillet_m=float(self.groove_fillet_mm_spin.value()) * 1.0e-3,
            casing_wall_thickness_m=float(self.wall_thickness_mm_spin.value()) * 1.0e-3,
            measured_hoop_strain=float(self.hoop_strain_spin.value()),
            hydrostatic_proof_pressure_Pa=float(self.hydrostatic_proof_bar_spin.value()) * 1.0e5,
            measured_stress_concentration_kt=float(self.measured_kt_spin.value()),
            soot_slag_deposition=bool(self.soot_slag_checkbox.isChecked()),
            oring_scorching=bool(self.oring_scorching_checkbox.isChecked()),
            machining_tolerance_dev_mm=float(self.tolerance_dev_mm_spin.value()),
            inspection_notes=self.inspection_notes_edit.toPlainText().strip(),
        )

    def submit_observation(self) -> EmpiricalLawBundle:
        """Persist current entry into SQLite3, discover laws, and refresh displays."""
        entry = self.build_entry()
        saved_entry, bundle = record_experimental_entry(
            entry, db_path=self._memory_db_path, auto_discover=True
        )
        self._active_bundle = bundle
        self.refresh_views(bundle=bundle)
        self.observationLogged.emit(saved_entry)
        self.lawsUpdated.emit(bundle)
        return bundle

    def rediscover_laws(self) -> EmpiricalLawBundle:
        """Re-fit all Buckingham-Pi symbolic laws from stored observations."""
        bundle = discover_physical_laws(db_path=self._memory_db_path)
        self._active_bundle = bundle
        self.refresh_views(bundle=bundle)
        self.lawsUpdated.emit(bundle)
        return bundle

    def refresh_views(self, *, bundle: EmpiricalLawBundle | None = None) -> None:
        """Reload SQLite observations and render Unicode/LaTeX symbolic equations."""
        obs = list_experimental_observations(limit=200, db_path=self._memory_db_path)
        self.observations_table.setRowCount(len(obs))
        for r_idx, row in enumerate(obs):
            vals = (
                row.entry_id,
                row.design_run_id,
                f"{row.peak_chamber_pressure_Pa * 1e-5:.2f}",
                f"{row.burn_duration_s:.2f}",
                f"{row.post_burn_throat_erosion_mm:.3f}",
                f"{row.measured_eta_c_star:.4f}",
                (
                    f"{row.measured_stress_concentration_kt:.2f} / "
                    f"{row.external_thermocouple_peak_K:.0f}K"
                ),
            )
            for c_idx, txt in enumerate(vals):
                self.observations_table.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        active = bundle if bundle is not None else load_active_empirical_laws(self._memory_db_path)
        self._active_bundle = active
        if active is None or len(active.all_laws()) == 0:
            self.laws_browser.setHtml(
                f"<div style='background:{PURE_BLACK}; color:{TEXT_SECONDARY}; padding:10px;'>"
                f"<b style='color:{TEXT_PRIMARY};'>Observations Logged: {len(obs)}</b><br>"
                "Log at least <b>3</b> workshop / static-fire entries to fit explicit "
                "Buckingham-Pi symbolic laws (LassoCV + curve_fit + SymPy)."
                "</div>"
            )
            return

        cards: list[str] = [
            f"<div style='background:{PURE_BLACK}; color:{TEXT_PRIMARY}; padding:4px;'>"
            f"<div style='color:{ACCENT_AMBER}; font-weight:bold; margin-bottom:6px;'>"
            f"Active Symbolic Equations: {len(active.all_laws())} | "
            f"Samples N={active.observation_count} | Pure Analytical + Symbolic Engine</div>"
        ]
        for law in active.all_laws():
            r2_color = "#10B981" if law.r_squared >= 0.85 else ACCENT_CRIMSON
            cards.append(
                f"<div style='background:#0D0D0D; border:1px solid {PANEL_BORDER}; "
                "border-radius:4px; padding:8px; margin-bottom:8px;'>"
                f"<div style='font-weight:bold; color:#FFFFFF;'>{html.escape(law.law_name)}</div>"
                f"<div style='color:{ACCENT_AMBER}; font-size:13px; margin-top:4px;'>"
                f"{html.escape(law.unicode_equation)}</div>"
                f"<div style='color:{TEXT_SECONDARY}; font-size:11px; margin-top:3px;'>"
                f"LaTeX: <code>{html.escape(law.latex_equation)}</code></div>"
                f"<div style='color:{r2_color}; font-size:11px; margin-top:3px;'>"
                f"R^2 = {law.r_squared:.4f} | RMSE = {law.rmse:.4g} | N = {law.sample_count} | "
                f"Method: {html.escape(law.regression_method)} | "
                f"Pi: {html.escape(', '.join(law.pi_groups_used))}</div>"
                "</div>"
            )
        cards.append("</div>")
        self.laws_browser.setHtml("\n".join(cards))


class ExperimentalWorkshopLabDialog(QDialog):
    """Top-level dialog hosting :class:`ExperimentalWorkshopLabWidget`."""

    def __init__(
        self,
        *,
        memory_db_path: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Experimental & Workshop Lab — Polecat Works")
        self.resize(1180, 760)
        self.setStyleSheet(POLECAT_OBSIDIAN_QSS)

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(6)

        self.lab_widget = ExperimentalWorkshopLabWidget(memory_db_path=memory_db_path, parent=self)
        vbox.addWidget(self.lab_widget, stretch=1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.accept)
        footer.addWidget(self.close_button)
        vbox.addLayout(footer)
