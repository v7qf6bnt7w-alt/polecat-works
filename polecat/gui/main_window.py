"""Pure-black obsidian desktop workstation main window for Polecat Works."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Final

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from polecat import __version__
from polecat.cad.dfm_validator import validate_dfm
from polecat.cad.export_bundle import ExportedCADSpecBundle, export_cad_and_specs_bundle
from polecat.cad.generator import (
    CADAssemblyResult,
    MotorCADSpec,
    derive_motor_cad_spec,
    generate_motor_cad,
)
from polecat.cad.gimbal_generator import GimbalCadResult, generate_tvc_gimbal_cad
from polecat.cad.hybrid_compiler import (
    GeometryKernel,
    HybridCompilationResult,
    HybridManufacturingBundle,
    compile_hybrid_engine,
    export_hybrid_manufacturing_bundle,
)
from polecat.cad.interstage_generator import FullStackMeshBundle
from polecat.cad.mesh_exporter import export_cad_and_fea_glb
from polecat.cam.toolpath_compiler import (
    CamExportPack,
    CamOverlayBundle,
    GCodeDialect,
    build_cam_overlay_bundle,
    export_cam_slice_pack,
)
from polecat.config import (
    BRITTLE_MATERIALS,
    DesignRequirements,
    HybridMotorConfig,
    LiquidEngineConfig,
    ManufacturingProfile,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat.core_accel import (
    RUST_ACCEL_AVAILABLE,
    RUST_CORE_VERSION,
    AccelBenchmarkSummary,
    backend_name,
    benchmark_rust_vs_python,
)
from polecat.daq.as_built_verifier import (
    CmmStationMeasurement,
    ORingGlandSpec,
    PreFireCertificate,
    verify_as_built_hardware,
)
from polecat.database import list_materials, list_propellants
from polecat.fea.native_solver import FeaEngine, NativeVoxelFemResult, solve_native_voxel_fem
from polecat.geom_sdf import SdfNode, SparseField
from polecat.gui.experimental_lab import ExperimentalWorkshopLabDialog
from polecat.gui.telemetry_tabs import PolecatTelemetryTabs
from polecat.gui.theme import POLECAT_OBSIDIAN_QSS
from polecat.gui.viewport_3d import Polecat3DViewport
from polecat.gui.worker import GUIWorkerPayload, PipelineSolverWorker
from polecat.memory.design_store import get_design_run, resolve_memory_db_path
from polecat.memory.revision_vault import RevisionDiffReport, compare_design_revisions
from polecat.reasoning.causal_engine import analyze_causal_physics
from polecat.solvers.ballistics_1d import solve_ballistics_1d
from polecat.solvers.combustion_stability import analyze_combustion_stability
from polecat.solvers.tvc_dynamics import TvcGncAnalysisBundle, run_tvc_gnc_analysis

__all__ = [
    "DARK_WORKSTATION_QSS",
    "PolecatMainWindow",
]

DARK_WORKSTATION_QSS: Final[str] = POLECAT_OBSIDIAN_QSS


class PolecatMainWindow(QMainWindow):
    """Top-level QMainWindow for Polecat Works."""

    def __init__(
        self,
        *,
        output_dir: str | os.PathLike[str] = "outputs/gui_session",
        memory_db_path: str | os.PathLike[str] | None = None,
        propellant_db_path: str | os.PathLike[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._output_dir = Path(output_dir)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._propellant_db_path = propellant_db_path
        self._active_worker: PipelineSolverWorker | None = None
        self._last_payload: GUIWorkerPayload | None = None
        self._last_hybrid_result: HybridCompilationResult | None = None
        self._last_cam_bundle: CamOverlayBundle | None = None
        self._last_native_fea_result: NativeVoxelFemResult | None = None
        self._last_prefire_certificate: PreFireCertificate | None = None
        self._experimental_lab_dialog: ExperimentalWorkshopLabDialog | None = None

        # Explicit top-level flags & unlocked bounds so Ubuntu 26.04 maximize/restore works
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(960, 640)
        self.setMaximumSize(16_777_215, 16_777_215)
        self.setWindowTitle(f"Polecat Works v{__version__} | Solid Propulsion CEM Workstation")
        self.resize(1540, 940)
        self.setStyleSheet(DARK_WORKSTATION_QSS)

        self._fullscreen_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F11), self)
        self._fullscreen_shortcut.activated.connect(self.toggle_fullscreen)

        self._build_top_toolbar()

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
        self.telemetry_tabs.cold_flow_panel.redlinesExported.connect(
            lambda art: self.console_log.appendPlainText(
                f"[DAQ Redlines] Exported {art.cpp_header_path} & {art.micropython_path}"
            )
        )
        self.telemetry_tabs.cold_flow_panel.qualificationCompleted.connect(
            lambda res: self.console_log.appendPlainText(f"[Cold-Flow] {res.imbalance_message}")
        )
        self.telemetry_tabs.causal_inspector_panel.dossierExported.connect(
            lambda res: self.console_log.appendPlainText(
                f"[Dossier] Exported Engineering Dossier ZIP: {res.zip_path}"
            )
        )
        self.telemetry_tabs.tvc_gnc_panel.tvcRunRequested.connect(self.run_tvc_gnc_study)
        self.telemetry_tabs.revision_diff_panel.compareRequested.connect(self.compare_revisions)
        self.telemetry_tabs.revision_diff_panel.releaseUpdated.connect(
            lambda rel_id: self.console_log.appendPlainText(
                f"[Team Vault] Updated release record {rel_id}"
            )
        )
        self.telemetry_tabs.metrology_panel.verifyRequested.connect(
            lambda scan_p, rt_mm, wall_mm, oring_mm: self.run_as_built_metrology(
                scan_file_path=scan_p if scan_p else None,
                cmm_throat_radius_mm=rt_mm,
                cmm_wall_thickness_mm=wall_mm,
                oring_dev_mm=oring_mm,
            )
        )
        right_dock = QDockWidget("Propulsion Telemetry, DFM Audit & Lineage Memory", self)
        right_dock.setWidget(self.telemetry_tabs)
        right_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right_dock)

        # Bottom Live Solver Console Drawer
        self._build_bottom_console_dock()

    def _build_top_toolbar(self) -> None:
        toolbar = QToolBar("Workspace Tools", self)
        toolbar.setMovable(False)
        self.export_bundle_action = QAction("Export CAD && Specs Bundle", self)
        self.export_bundle_action.triggered.connect(self._on_export_bundle_clicked)
        toolbar.addAction(self.export_bundle_action)

        self.campaign_mode_action = QAction("Trade-Study Campaign", self)
        self.campaign_mode_action.triggered.connect(self.open_trade_study_campaign_mode)
        toolbar.addAction(self.campaign_mode_action)

        self.experimental_lab_action = QAction("Experimental && Workshop Lab", self)
        self.experimental_lab_action.triggered.connect(self.open_experimental_lab_dialog)
        toolbar.addAction(self.experimental_lab_action)

        self.export_cam_pack_action = QAction("Export G-Code / CLI Slice Pack", self)
        self.export_cam_pack_action.triggered.connect(self._on_export_cam_pack_clicked)
        toolbar.addAction(self.export_cam_pack_action)

        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

    def open_trade_study_campaign_mode(self) -> None:
        """Focus the Workstation Trade-Study Campaign Monitor tab and reload checkpoints."""
        self.telemetry_tabs.setCurrentWidget(self.telemetry_tabs.campaign_panel)
        self.telemetry_tabs.campaign_panel.load_campaign_from_db()

    def open_experimental_lab_dialog(self) -> ExperimentalWorkshopLabDialog:
        """Open (or focus) the Experimental & Workshop Lab dialog."""
        if self._experimental_lab_dialog is None:
            dlg = ExperimentalWorkshopLabDialog(
                memory_db_path=self._memory_db_path,
                parent=self,
            )
            dlg.lab_widget.set_pure_analytical_mode(self.pure_analytical_checkbox.isChecked())
            dlg.lab_widget.pureAnalyticalModeToggled.connect(self._sync_pure_mode_from_dialog)
            dlg.lab_widget.lawsUpdated.connect(
                lambda bundle: self.console_log.appendPlainText(
                    f"[Experimental Lab] Updated {len(bundle.all_laws())} symbolic law(s) "
                    f"from N={bundle.observation_count} observation(s)."
                )
            )
            self._experimental_lab_dialog = dlg
        self._experimental_lab_dialog.lab_widget.refresh_run_ids()
        self._experimental_lab_dialog.lab_widget.refresh_views()
        self._experimental_lab_dialog.show()
        self._experimental_lab_dialog.raise_()
        self._experimental_lab_dialog.activateWindow()
        return self._experimental_lab_dialog

    def _sync_pure_mode_from_dialog(self, enabled: bool) -> None:
        self.pure_analytical_checkbox.blockSignals(True)
        self.pure_analytical_checkbox.setChecked(bool(enabled))
        self.pure_analytical_checkbox.blockSignals(False)

    def _on_pure_mode_toggled(self, enabled: bool) -> None:
        if self._experimental_lab_dialog is not None:
            self._experimental_lab_dialog.lab_widget.set_pure_analytical_mode(bool(enabled))

    def _build_left_control_dock(self) -> None:
        panel = QWidget(self)
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        brand = QLabel(f"POLECAT WORKS v{__version__}")
        brand.setStyleSheet("color: #FFFFFF; font-weight: 800; font-size: 13px;")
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

        self.regime_combo = QComboBox()
        for regime in PropulsionRegime:
            self.regime_combo.addItem(regime.value, regime)
        self.regime_combo.currentIndexChanged.connect(self._on_propulsion_regime_changed)
        form.addRow("Propulsion Regime:", self.regime_combo)

        self.propellant_combo = QComboBox()
        form.addRow("Propellant:", self.propellant_combo)

        self.of_ratio_spin = QDoubleSpinBox()
        self.of_ratio_spin.setRange(0.8, 8.0)
        self.of_ratio_spin.setValue(2.40)
        self.of_ratio_spin.setDecimals(2)
        form.addRow("O/F Ratio:", self.of_ratio_spin)

        self.l_star_spin = QDoubleSpinBox()
        self.l_star_spin.setRange(0.30, 3.00)
        self.l_star_spin.setValue(1.10)
        self.l_star_spin.setDecimals(2)
        self.l_star_spin.setSuffix(" m")
        form.addRow("Characteristic L*:", self.l_star_spin)

        self.coolant_channels_spin = QSpinBox()
        self.coolant_channels_spin.setRange(12, 240)
        self.coolant_channels_spin.setValue(48)
        form.addRow("Coolant Channels:", self.coolant_channels_spin)

        self.ox_tank_pressure_bar_spin = QDoubleSpinBox()
        self.ox_tank_pressure_bar_spin.setRange(15.0, 120.0)
        self.ox_tank_pressure_bar_spin.setValue(52.0)
        self.ox_tank_pressure_bar_spin.setDecimals(1)
        self.ox_tank_pressure_bar_spin.setSuffix(" bar")
        form.addRow("Ox Tank Pressure:", self.ox_tank_pressure_bar_spin)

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

        self.nozzle_arch_combo = QComboBox()
        self.nozzle_arch_combo.addItem("DE_LAVAL_CONICAL", NozzleArchitecture.CONICAL)
        self.nozzle_arch_combo.addItem("RAO_BELL", NozzleArchitecture.RAO_BELL)
        self.nozzle_arch_combo.addItem("TOROIDAL_AEROSPIKE", NozzleArchitecture.TOROIDAL_AEROSPIKE)
        self.nozzle_arch_combo.currentIndexChanged.connect(lambda _idx: self._update_window_title())
        form.addRow("Nozzle Architecture:", self.nozzle_arch_combo)

        self.mfg_profile_combo = QComboBox()
        for prof in ManufacturingProfile:
            self.mfg_profile_combo.addItem(prof.value, prof)
        form.addRow("DFM Profile:", self.mfg_profile_combo)

        self.geometry_kernel_combo = QComboBox()
        for kernel in GeometryKernel:
            self.geometry_kernel_combo.addItem(kernel.value, kernel)
        form.addRow("Geometry Kernel:", self.geometry_kernel_combo)

        self.fea_engine_combo = QComboBox()
        for eng in FeaEngine:
            self.fea_engine_combo.addItem(eng.value, eng)
        form.addRow("FEA Engine:", self.fea_engine_combo)

        self._left_form_layout = form
        self._repopulate_propellants_for_regime(PropulsionRegime.SOLID)
        self._sync_regime_row_visibility(PropulsionRegime.SOLID)
        self._update_window_title()

        vbox.addLayout(form)

        self.self_learn_checkbox = QCheckBox("Self-Learn / Bayesian NSGA-II Optimize")
        self.self_learn_checkbox.setChecked(False)
        vbox.addWidget(self.self_learn_checkbox)

        self.pure_analytical_checkbox = QCheckBox("100% Pure Analytical + Symbolic Mode")
        self.pure_analytical_checkbox.setChecked(False)
        self.pure_analytical_checkbox.toggled.connect(self._on_pure_mode_toggled)
        vbox.addWidget(self.pure_analytical_checkbox)

        self.topology_opt_checkbox = QCheckBox("Generative Topology Optimization")
        self.topology_opt_checkbox.setChecked(False)
        vbox.addWidget(self.topology_opt_checkbox)

        topo_row = QHBoxLayout()
        topo_row.setSpacing(6)
        topo_lbl = QLabel("Mass Reduction:")
        topo_lbl.setObjectName("secondaryLabel")
        topo_row.addWidget(topo_lbl)
        self.topo_mass_reduction_slider = QSlider(Qt.Orientation.Horizontal)
        self.topo_mass_reduction_slider.setRange(20, 55)
        self.topo_mass_reduction_slider.setValue(45)
        self.topo_mass_reduction_label = QLabel("45%")
        self.topo_mass_reduction_slider.valueChanged.connect(
            lambda val: self.topo_mass_reduction_label.setText(f"{int(val)}%")
        )
        topo_row.addWidget(self.topo_mass_reduction_slider, stretch=1)
        topo_row.addWidget(self.topo_mass_reduction_label)
        vbox.addLayout(topo_row)

        self.run_button = QPushButton("Execute CEM + CAD + FEA Pipeline")
        self.run_button.clicked.connect(self.trigger_pipeline_run)
        vbox.addWidget(self.run_button)

        self.compile_hybrid_button = QPushButton("Compile Kernel && Inspect Overhang")
        self.compile_hybrid_button.clicked.connect(lambda: self.compile_active_geometry_kernel())
        vbox.addWidget(self.compile_hybrid_button)
        vbox.addStretch(1)

        left_scroll = QScrollArea(self)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setWidget(panel)
        left_dock = QDockWidget("Mission & Manufacturing Parameters", self)
        left_dock.setWidget(left_scroll)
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
        self.console_log.appendPlainText(
            f"[Polecat Works] Workstation ready (accel={backend_name()}, "
            f"polecat_core v{RUST_CORE_VERSION}, rust={RUST_ACCEL_AVAILABLE})."
        )
        vbox.addWidget(self.console_log)

        bottom_dock = QDockWidget("Live Solver & CalculiX Console", self)
        bottom_dock.setWidget(drawer)
        bottom_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom_dock)

    def log_rust_accel_benchmark(
        self,
        *,
        mc_samples: int = 10_000,
        daq_frames: int = 10_000,
    ) -> AccelBenchmarkSummary:
        """Benchmark Rust ``polecat_core`` vs Python fallback and log speedup in console."""
        summary = benchmark_rust_vs_python(mc_samples=mc_samples, daq_frames=daq_frames)
        self.console_log.appendPlainText(summary.summary_line)
        return summary

    def toggle_fullscreen(self) -> None:
        """Toggle fullscreen workstation layout via F11."""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _repopulate_propellants_for_regime(self, regime: PropulsionRegime) -> None:
        self.propellant_combo.blockSignals(True)
        self.propellant_combo.clear()
        if regime is PropulsionRegime.SOLID:
            for pid in list_propellants(self._propellant_db_path):
                self.propellant_combo.addItem(pid.value, pid)
        elif regime is PropulsionRegime.HYBRID:
            for pair in (PropellantPairId.N2O_HTPB, PropellantPairId.N2O_PARAFFIN):
                self.propellant_combo.addItem(pair.value, pair)
        else:
            for pair in (
                PropellantPairId.LOX_ETHANOL_E100,
                PropellantPairId.LOX_RP1,
                PropellantPairId.N2O_ETHANOL,
            ):
                self.propellant_combo.addItem(pair.value, pair)
        self.propellant_combo.blockSignals(False)

    def _sync_regime_row_visibility(self, regime: PropulsionRegime) -> None:
        is_liquid = regime is PropulsionRegime.LIQUID_REGEN
        is_hybrid = regime is PropulsionRegime.HYBRID
        self._left_form_layout.setRowVisible(self.of_ratio_spin, is_liquid)
        self._left_form_layout.setRowVisible(self.l_star_spin, is_liquid)
        self._left_form_layout.setRowVisible(self.coolant_channels_spin, is_liquid)
        self._left_form_layout.setRowVisible(self.ox_tank_pressure_bar_spin, is_hybrid)

    def _update_window_title(self) -> None:
        regime = self.current_propulsion_regime()
        arch = self.current_nozzle_architecture()
        regime_label = {
            PropulsionRegime.SOLID: "Solid",
            PropulsionRegime.HYBRID: "Hybrid",
            PropulsionRegime.LIQUID_REGEN: "Liquid Bipropellant",
        }[regime]
        arch_tag = " | Toroidal Aerospike" if arch is NozzleArchitecture.TOROIDAL_AEROSPIKE else ""
        self.setWindowTitle(
            f"Polecat Works v{__version__} | {regime_label}{arch_tag} Propulsion CEM Workstation"
        )

    def _on_propulsion_regime_changed(self, _index: int) -> None:
        regime = self.current_propulsion_regime()
        self._repopulate_propellants_for_regime(regime)
        self._sync_regime_row_visibility(regime)
        self._update_window_title()

    def current_propulsion_regime(self) -> PropulsionRegime:
        data = self.regime_combo.currentData()
        return (
            data
            if isinstance(data, PropulsionRegime)
            else PropulsionRegime(self.regime_combo.currentText())
        )

    def set_propulsion_regime(self, regime: PropulsionRegime) -> None:
        """Select propulsion regime (``SOLID`` | ``HYBRID`` | ``LIQUID_REGEN``)."""
        idx = self.regime_combo.findData(regime)
        if idx >= 0:
            self.regime_combo.setCurrentIndex(idx)

    def current_nozzle_architecture(self) -> NozzleArchitecture:
        data = self.nozzle_arch_combo.currentData()
        if isinstance(data, NozzleArchitecture):
            return data
        if isinstance(data, str):
            with contextlib.suppress(ValueError):
                return NozzleArchitecture(data)
        return NozzleArchitecture.CONICAL

    def set_nozzle_architecture(self, arch: NozzleArchitecture) -> None:
        """Select nozzle topology (``CONICAL`` | ``RAO_BELL`` | ``TOROIDAL_AEROSPIKE``)."""
        idx = self.nozzle_arch_combo.findData(arch)
        if idx < 0:
            idx = self.nozzle_arch_combo.findData(arch.value)
        if idx >= 0:
            self.nozzle_arch_combo.setCurrentIndex(idx)

    def current_design_requirements(self) -> DesignRequirements:
        """Build strict-SI :class:`DesignRequirements` from the left control panel widgets."""
        regime = self.current_propulsion_regime()
        nozzle_arch = self.current_nozzle_architecture()
        prop_data = self.propellant_combo.currentData()
        solid_pid = prop_data if isinstance(prop_data, PropellantId) else PropellantId.KNSO

        liquid_cfg: LiquidEngineConfig | None = None
        hybrid_cfg: HybridMotorConfig | None = None
        if regime is PropulsionRegime.LIQUID_REGEN:
            pair = (
                prop_data
                if isinstance(prop_data, PropellantPairId)
                else PropellantPairId.LOX_ETHANOL_E100
            )
            liquid_cfg = LiquidEngineConfig(
                propellant_pair_id=pair,
                of_ratio=float(self.of_ratio_spin.value()),
                l_star_m=float(self.l_star_spin.value()),
                coolant_channel_count=int(self.coolant_channels_spin.value()),
            )
        elif regime is PropulsionRegime.HYBRID:
            pair = (
                prop_data if isinstance(prop_data, PropellantPairId) else PropellantPairId.N2O_HTPB
            )
            hybrid_cfg = HybridMotorConfig(
                propellant_pair_id=pair,
                oxidizer_tank_pressure_Pa=float(self.ox_tank_pressure_bar_spin.value()) * 1.0e5,
            )

        return DesignRequirements(
            target_avg_thrust_N=float(self.thrust_spin.value()),
            burn_time_s=float(self.burn_time_spin.value()),
            max_outer_diameter_m=float(self.max_od_mm_spin.value()) * 1.0e-3,
            design_chamber_pressure_Pa=float(self.pressure_bar_spin.value()) * 1.0e5,
            safety_factor=float(self.safety_factor_spin.value()),
            propellant_id=solid_pid,
            casing_material_id=MaterialId(self.casing_mat_combo.currentText()),
            nozzle_material_id=MaterialId(self.nozzle_mat_combo.currentText()),
            propulsion_regime=regime,
            liquid_config=liquid_cfg,
            hybrid_config=hybrid_cfg,
            nozzle_architecture=nozzle_arch,
        )

    def current_manufacturing_profile(self) -> ManufacturingProfile:
        return ManufacturingProfile(self.mfg_profile_combo.currentText())

    def current_geometry_kernel(self) -> GeometryKernel:
        """Return the selected Stage 30 ``GeometryKernel`` mode."""
        return GeometryKernel(self.geometry_kernel_combo.currentText())

    def set_geometry_kernel(self, kernel: GeometryKernel) -> None:
        """Select a Stage 30 geometry compilation kernel in the left control dock."""
        idx = self.geometry_kernel_combo.findText(kernel.value)
        if idx >= 0:
            self.geometry_kernel_combo.setCurrentIndex(idx)

    def current_fea_engine(self) -> FeaEngine:
        """Return the selected Stage 32 ``FeaEngine`` mode."""
        return FeaEngine(self.fea_engine_combo.currentText())

    def set_fea_engine(self, engine: FeaEngine) -> None:
        """Select a Stage 32 FEA engine (``NATIVE_RUST_VOXEL_FEM`` | ``CALCULIX_TET10``)."""
        idx = self.fea_engine_combo.findText(engine.value)
        if idx >= 0:
            self.fea_engine_combo.setCurrentIndex(idx)

    def run_native_voxel_fea_preview(
        self,
        *,
        base_cell_size_mm: float = 4.0,
        octree_levels: int = 1,
    ) -> NativeVoxelFemResult:
        """Run native Rust cut-voxel thermo-structural FEA and render in the 3D viewport."""
        if SparseField is None or SdfNode is None:
            raise RuntimeError("SparseField unavailable; rebuild polecat_core.")
        req = self.current_design_requirements()
        r_out = 0.5 * req.max_outer_diameter_m
        r_in = max(0.012, r_out - 0.008)
        z_len = 0.090
        shell_sdf = SdfNode.cylinder(r_out, z_len).subtract(SdfNode.cylinder(r_in, z_len + 0.015))
        field = SparseField.from_sdf(shell_sdf, voxel_size_mm=0.90, padding_voxels=3.0)
        vtk_path = self._output_dir / "native_fea" / "voxel_fem.vtk"
        res = solve_native_voxel_fem(
            field,
            material_id=req.casing_material_id,
            chamber_pressure_Pa=req.design_chamber_pressure_Pa,
            hot_wall_temp_K=560.0,
            ambient_temp_K=293.15,
            base_cell_size_mm=base_cell_size_mm,
            octree_levels=octree_levels,
            fix_mode="clamped_z_min",
            output_vtk_path=vtk_path,
            db_path=self._propellant_db_path,
        )
        self._last_native_fea_result = res
        if res.vtk_path is not None:
            self.viewport_3d.load_native_fea_vtk(res.vtk_path, mode="stress")
        self.console_log.appendPlainText(
            f"[{FeaEngine.NATIVE_RUST_VOXEL_FEM.value}] Cells={res.cell_count} "
            f"(cut={res.cut_cell_count}), S_vm={res.S_vm_max_Pa * 1e-6:.2f} MPa, "
            f"T_max={res.max_temp_K:.1f} K, FoS_margin={res.margin_of_safety:.2f} "
            f"({res.elapsed_ms:.1f} ms)."
        )
        return res

    def compile_active_geometry_kernel(
        self,
        *,
        voxel_size_mm: float = 0.90,
        run_calculix_fea: bool = False,
    ) -> HybridCompilationResult:
        """Compile engine hardware with the active ``GeometryKernel`` and inspect in 3D."""
        kernel = self.current_geometry_kernel()
        fea_engine = self.current_fea_engine()
        req = self.current_design_requirements()
        state = self._last_payload.state if self._last_payload is not None else None
        out_dir = self._output_dir / f"kernel_{kernel.value.lower()}"
        res = compile_hybrid_engine(
            kernel=kernel,
            fea_engine=fea_engine,
            output_dir=out_dir,
            voxel_size_mm=voxel_size_mm,
            run_calculix_fea=run_calculix_fea,
            chamber_pressure_Pa=req.design_chamber_pressure_Pa,
            material_id=req.casing_material_id,
            state=state,
            db_path=self._propellant_db_path,
        )
        self._last_hybrid_result = res
        if res.primary_mesh is not None:
            self.viewport_3d.load_overhang_inspection(res.primary_mesh, res.primary_dfm)
            if res.primary_dfm is not None:
                self.console_log.appendPlainText(
                    f"[{kernel.value}] SDF DFM: overhang={res.primary_dfm.overhang_area_pct:.2f}%, "
                    f"min_wall={res.primary_dfm.min_wall_thickness_mm:.2f} mm, "
                    f"trapped_pockets={res.primary_dfm.trapped_pocket_count}"
                )
        elif res.classic_cad is not None:
            self.console_log.appendPlainText(
                f"[{kernel.value}] Built B-Rep CAD assembly ({len(res.step_paths)} STEP file(s))."
            )
        else:
            self.console_log.appendPlainText(
                f"[{kernel.value}] Built CNC STEP interfaces ({len(res.step_paths)} file(s))."
            )
        return res

    def export_hybrid_bundle(
        self,
        dest_dir: str | os.PathLike[str] | None = None,
    ) -> HybridManufacturingBundle | None:
        """Export the active Stage 30 Hybrid/SDF manufacturing ZIP bundle."""
        if self._last_hybrid_result is None:
            self.compile_active_geometry_kernel(run_calculix_fea=False)
        assert self._last_hybrid_result is not None
        zip_target = (
            Path(dest_dir) / f"polecat_{self._last_hybrid_result.kernel.value.lower()}_bundle.zip"
            if dest_dir is not None
            else None
        )
        bundle = export_hybrid_manufacturing_bundle(self._last_hybrid_result, zip_path=zip_target)
        self.console_log.appendPlainText(
            f"[Hybrid Export] Packaged {bundle.file_count} files -> {bundle.zip_path}"
        )
        return bundle

    def preview_cam_toolpaths(
        self,
        *,
        dialect: GCodeDialect = "linuxcnc",
        layer_height_mm: float = 0.08,
        max_lpbf_layers: int = 18,
        voxel_size_mm: float = 0.90,
    ) -> CamOverlayBundle:
        """Compile Stage 31 CNC lathe & LPBF SDF toolpaths and render them in 3D."""
        spec_or_cad: CADAssemblyResult | MotorCADSpec
        if self._last_payload is not None and self._last_payload.cad is not None:
            spec_or_cad = self._last_payload.cad
            state = self._last_payload.state
        elif self._last_payload is not None:
            state = self._last_payload.state
            spec_or_cad = derive_motor_cad_spec(state, db_path=self._propellant_db_path)
        else:
            sol = solve_ballistics_1d(
                self.current_design_requirements(),
                db_path=self._propellant_db_path,
            )
            state = sol.state
            spec_or_cad = derive_motor_cad_spec(state, db_path=self._propellant_db_path)

        out_dir = self._output_dir / f"cam_{dialect}"
        bundle = build_cam_overlay_bundle(
            spec_or_cad,
            output_dir=out_dir,
            state=state,
            dialect=dialect,
            layer_height_mm=layer_height_mm,
            max_lpbf_layers=max_lpbf_layers,
            voxel_size_mm=voxel_size_mm,
        )
        self._last_cam_bundle = bundle
        self.viewport_3d.load_cam_toolpath_overlay(bundle)
        self.console_log.appendPlainText(
            f"[CAM & Slicer] Dialect={dialect}, "
            f"CNC cycle={bundle.cnc_pack.total_cycle_time_s:.1f}s, "
            f"collisions={bundle.cnc_pack.total_collision_count}, "
            f"LPBF layers={bundle.lpbf_result.stack.layer_count} "
            f"({bundle.build_elapsed_ms:.1f} ms)."
        )
        return bundle

    def export_cam_toolpath_pack(
        self,
        dest_dir: str | os.PathLike[str] | None = None,
        *,
        dialect: GCodeDialect = "linuxcnc",
    ) -> CamExportPack:
        """Export compiled `.ngc` CNC lathe G-codes + `.cli`/`.svg` LPBF slices into a ZIP."""
        if self._last_cam_bundle is None or self._last_cam_bundle.cnc_pack.dialect != dialect:
            self.preview_cam_toolpaths(dialect=dialect)
        assert self._last_cam_bundle is not None
        target_dir = Path(dest_dir) if dest_dir is not None else (self._output_dir / "cam_pack")
        zip_target = target_dir / f"polecat_cam_{dialect}_pack.zip"
        pack = export_cam_slice_pack(
            self._last_cam_bundle,
            output_dir=target_dir,
            zip_path=zip_target,
        )
        self.console_log.appendPlainText(
            f"[CAM Export] Packaged {pack.file_count} files -> {pack.zip_path}"
        )
        return pack

    def _on_export_cam_pack_clicked(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Select Destination Folder for G-Code / CLI Slice Pack",
            str(self._output_dir),
        )
        if not chosen:
            return
        self.export_cam_toolpath_pack(chosen)

    def run_tvc_gnc_study(
        self,
        *,
        build_gimbal_cad: bool = True,
        run_bracket_topology_opt: bool = True,
    ) -> tuple[TvcGncAnalysisBundle, GimbalCadResult | None]:
        """Run Stage 33 TVC sizing, LQR wind-gust simulation, and Cardan gimbal CAD."""
        req = self.current_design_requirements()
        state = self._last_payload.state if self._last_payload is not None else None
        cad = self._last_payload.cad if self._last_payload is not None else None
        tvc_spec = self.telemetry_tabs.tvc_gnc_panel.current_tvc_spec()
        gust_cfg = self.telemetry_tabs.tvc_gnc_panel.current_gust_config()
        eff_state = (
            state
            if state is not None
            else solve_ballistics_1d(req, db_path=self._propellant_db_path).state
        )
        bundle = run_tvc_gnc_analysis(
            eff_state,
            cad_result=cad,
            spec=tvc_spec,
            gust_cfg=gust_cfg,
            output_dir=self._output_dir / "tvc_mission",
            db_path=self._propellant_db_path,
        )
        gimbal_cad: GimbalCadResult | None = None
        if build_gimbal_cad:
            spec_or_cad: CADAssemblyResult | MotorCADSpec = (
                cad
                if cad is not None
                else derive_motor_cad_spec(eff_state, db_path=self._propellant_db_path)
            )
            gimbal_cad = generate_tvc_gimbal_cad(
                spec_or_cad,
                bundle.actuator,
                output_dir=self._output_dir / "tvc_gimbal",
                material_id=req.casing_material_id,
                run_bracket_topology_opt=run_bracket_topology_opt,
                db_path=self._propellant_db_path,
            )
        self.telemetry_tabs.update_tvc_gnc(bundle, gimbal_cad=gimbal_cad)
        self.console_log.appendPlainText(
            f"[TVC & GNC] tau_req={bundle.actuator.tau_req_Nm:.2f} N*m, "
            f"power={bundle.actuator.dual_axis_peak_elec_power_W:.1f} W, "
            f"dispersion: {bundle.simulation.passive_dispersion_m:.2f} m -> "
            f"{bundle.simulation.tvc_dispersion_m:.2f} m "
            f"(-{bundle.simulation.dispersion_reduction_pct:.1f}%)."
        )
        return bundle, gimbal_cad

    def compare_revisions(
        self,
        run_id_a: str,
        run_id_b: str,
        *,
        voxel_size_mm: float = 0.85,
        export_glb: bool = True,
    ) -> RevisionDiffReport:
        """Compare two persisted revisions via Stage 34 Rust SDF diff + causal delta analyzer."""
        glb_path = (
            self._output_dir / "revision_diffs" / f"{run_id_a[:8]}_vs_{run_id_b[:8]}_diff.glb"
            if export_glb
            else None
        )
        report = compare_design_revisions(
            run_id_a,
            run_id_b,
            db_path=self._memory_db_path,
            compute_spatial_diff=True,
            voxel_size_mm=voxel_size_mm,
            export_diff_glb_path=glb_path,
            propellant_db_path=self._propellant_db_path,
        )
        if report.raw_sdf_diff is not None:
            self.viewport_3d.load_revision_diff(report.raw_sdf_diff)
        self.telemetry_tabs.update_revision_diff(report)
        self.console_log.appendPlainText(f"[Revision Diff] {report.causal_narrative}")
        return report

    def run_as_built_metrology(
        self,
        *,
        scan_file_path: str | os.PathLike[str] | None = None,
        cmm_throat_radius_mm: float = 0.0,
        cmm_wall_thickness_mm: float = 0.0,
        oring_dev_mm: float = 0.015,
        voxel_size_mm: float = 1.2,
    ) -> PreFireCertificate:
        """Execute Stage 36 3D scan/CMM ICP metrology, as-built voxel FEM & GO/NO-GO gate."""
        req = self.current_design_requirements()
        eff_state = (
            self._last_payload.state
            if self._last_payload is not None
            else solve_ballistics_1d(req, db_path=self._propellant_db_path).state
        )
        run_id = (
            self._last_payload.run_id if self._last_payload is not None else "metrology_preview"
        )
        r_c = (
            0.5 * eff_state.casing.inner_diameter_m
            if eff_state.casing is not None
            else 0.45 * req.max_outer_diameter_m
        )
        t_nom = (
            eff_state.casing.wall_thickness_m
            if eff_state.casing is not None
            else max(2.5e-3, 0.08 * req.max_outer_diameter_m)
        )
        l_cham = eff_state.casing.length_m if eff_state.casing is not None else 0.14
        r_t_nom = (
            0.5 * eff_state.nozzle.throat_diameter_m if eff_state.nozzle is not None else 0.35 * r_c
        )
        r_t_act_m = float(cmm_throat_radius_mm) * 1.0e-3 if cmm_throat_radius_mm > 0.0 else r_t_nom
        t_wall_act_m = (
            float(cmm_wall_thickness_mm) * 1.0e-3 if cmm_wall_thickness_mm > 0.0 else t_nom
        )
        glands = (ORingGlandSpec(name="forward_seal", z_center_m=0.012, tolerance_mm=0.05),)
        cmm_stations: tuple[CmmStationMeasurement, ...] = ()
        if scan_file_path is None:
            cmm_stations = (
                CmmStationMeasurement(
                    z_m=0.012,
                    r_inner_actual_m=r_c,
                    t_wall_actual_m=t_wall_act_m,
                    r_throat_actual_m=r_t_act_m,
                    oring_gland_depth_actual_m=(1.6 + float(oring_dev_mm)) * 1.0e-3,
                ),
                CmmStationMeasurement(
                    z_m=0.5 * l_cham,
                    r_inner_actual_m=r_c,
                    t_wall_actual_m=t_wall_act_m,
                    r_throat_actual_m=r_t_act_m,
                ),
                CmmStationMeasurement(
                    z_m=max(0.025, l_cham - 0.01),
                    r_inner_actual_m=r_c,
                    t_wall_actual_m=t_wall_act_m,
                    r_throat_actual_m=r_t_act_m,
                ),
            )

        cert = verify_as_built_hardware(
            eff_state,
            run_id=run_id,
            scan_file_path=scan_file_path,
            cmm_stations=cmm_stations if cmm_stations else None,
            r_throat_actual_m=r_t_act_m if cmm_throat_radius_mm > 0.0 else None,
            oring_glands=glands,
            voxel_size_mm=voxel_size_mm,
            output_dir=self._output_dir / "metrology",
            memory_db_path=self._memory_db_path,
            propellant_db_path=self._propellant_db_path,
        )
        self._last_prefire_certificate = cert
        self.viewport_3d.load_as_built_metrology(cert.metrology.report, certificate=cert)
        self.telemetry_tabs.update_as_built_metrology(cert)
        self.console_log.appendPlainText(
            f"[As-Built Metrology] {cert.verdict} ({cert.certificate_id}) | "
            f"FoS_struct={cert.as_built_fos_structural:.2f}, "
            f"Pc_actual={cert.predicted_pc_actual_Pa * 1e-5:.2f} bar"
        )
        return cert

    def trigger_pipeline_run(
        self,
        *,
        run_fea: bool = True,
        run_thermal: bool = True,
        run_topology: bool | None = None,
    ) -> PipelineSolverWorker:
        """Launch the non-blocking ``PipelineSolverWorker`` thread."""
        req = self.current_design_requirements()
        prof = self.current_manufacturing_profile()
        do_topology = (
            bool(self.topology_opt_checkbox.isChecked())
            if run_topology is None
            else bool(run_topology)
        )
        self.run_button.setEnabled(False)
        self.progress_bar.setValue(0)

        worker = PipelineSolverWorker(
            req,
            manufacturing_profile=prof,
            self_learn=bool(self.self_learn_checkbox.isChecked()),
            run_fea=run_fea,
            run_thermal=run_thermal,
            run_topology=do_topology,
            pure_analytical_symbolic_mode=bool(self.pure_analytical_checkbox.isChecked()),
            topo_mass_reduction_pct=float(self.topo_mass_reduction_slider.value()),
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
        self._last_payload = p

        self.viewport_3d.load_mesh_bundle(
            p.mesh_bundle,
            topology_stl_path=p.topology.stl_path if p.topology is not None else None,
        )
        trace = p.telemetry_trace
        if trace is not None:
            t_arr, pc_arr, f_arr, kn_arr = trace.t, trace.P_c, trace.F_thrust, trace.K_n
        elif p.ballistics is not None:
            t_arr, pc_arr, f_arr, kn_arr = (
                p.ballistics.t,
                p.ballistics.P_c,
                p.ballistics.F_thrust,
                p.ballistics.K_n,
            )
        else:
            t_b = max(0.2, float(p.state.requirements.burn_time_s))
            t_arr = np.asarray([0.0, t_b], dtype=np.float64)
            pc_arr = np.asarray(
                [p.state.requirements.design_chamber_pressure_Pa] * 2, dtype=np.float64
            )
            f_arr = np.asarray([p.state.requirements.target_avg_thrust_N] * 2, dtype=np.float64)
            kn_arr = np.asarray([100.0, 100.0], dtype=np.float64)

        self.telemetry_tabs.update_ballistics_plot(t_arr, pc_arr, f_arr, kn_arr)
        self.telemetry_tabs.cold_flow_panel.set_active_engine_state(
            p.state,
            run_id=p.run_id,
            t_s=t_arr.tolist(),
            pc_Pa=pc_arr.tolist(),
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
        dfm_sum = p.dfm_summary
        if dfm_sum is not None:
            dfm_checks_src = dfm_sum.checks
            mc_fos = dfm_sum.worst_case_fos
            dfm_prof_val = dfm_sum.profile_value
            dfm_passed_val = dfm_sum.passed
        elif p.dfm is not None:
            dfm_checks_src = p.dfm.checks
            mc_fos = p.dfm.monte_carlo.worst_case_safety_factor
            dfm_prof_val = p.dfm.profile.value
            dfm_passed_val = p.dfm.passed
        else:
            dfm_checks_src = ()
            mc_fos = p.state.requirements.safety_factor
            dfm_prof_val = ManufacturingProfile.CNC_LATHE_MILL.value
            dfm_passed_val = True

        dfm_rows = tuple(
            (
                c.check_name,
                f"{c.observed_value:.4g} {c.units}",
                f"{c.limit_value:.4g} {c.units}",
                c.passed,
            )
            for c in dfm_checks_src
        )
        topo_rows_list: list[tuple[str, str, str, bool]] = []
        if p.topology is not None:
            init_m = p.topology.initial_component_mass_kg
            opt_m = p.topology.optimized_component_mass_kg
            saved_pct = ((init_m - opt_m) / init_m * 100.0) if init_m > 0.0 else 0.0
            topo_rows_list.append(
                (
                    "Generative Topology Mass (Overall)",
                    f"{init_m * 1e3:.1f} g -> {opt_m * 1e3:.1f} g ({saved_pct:.1f}% saved)",
                    f"VF {p.topology.achieved_volume_fraction:.2f}",
                    True,
                )
            )
            for z in p.topology.zone_summaries:
                topo_rows_list.append(
                    (
                        f"BESO Zone: {z.zone_name}",
                        f"{z.initial_mass_kg * 1e3:.1f} g -> {z.optimized_mass_kg * 1e3:.1f} g "
                        f"({z.mass_saved_pct:.1f}% saved)",
                        f"{z.keep_out_elements} keep-out locked",
                        True,
                    )
                )

        self.telemetry_tabs.update_dfm_and_safety_audit(
            barlow_stress_pa=barlow_pa,
            fea_von_mises_pa=vm_pa,
            allowable_stress_pa=allow_pa,
            thermal_soak_margin=p.record.thermal_soak_margin,
            mc_worst_case_fos=mc_fos,
            required_fos=p.state.requirements.safety_factor,
            dfm_profile=dfm_prof_val,
            dfm_passed=dfm_passed_val,
            dfm_checks=dfm_rows,
            topology_rows=tuple(topo_rows_list),
        )
        with contextlib.suppress(Exception):
            stab_report = analyze_combustion_stability(
                p.state,
                run_id=p.run_id,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            self.telemetry_tabs.update_combustion_stability(stab_report)
        with contextlib.suppress(Exception):
            causal_bundle = analyze_causal_physics(
                p.state,
                run_id=p.run_id,
                cad_result=p.cad,
                thermal_result=p.thermal,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            self.telemetry_tabs.update_causal_inspector(
                causal_bundle,
                state=p.state,
                cad_result=p.cad,
                thermal_result=p.thermal,
                dfm_report=p.dfm,
                topology=p.topology,
                run_id=p.run_id,
            )
        self.telemetry_tabs.refresh_memory_table()

    def export_active_cad_bundle(
        self,
        dest_dir: str | os.PathLike[str] | None = None,
    ) -> ExportedCADSpecBundle | None:
        """Export the active run's multi-body AP214 STEP assembly, part STEPs, JSON & MD specs."""
        if self._last_payload is None:
            return None
        if self._last_payload.cad is None:
            self.console_log.appendPlainText(
                "[Export] Multi-regime CAD meshes available in "
                f"{self._last_payload.mesh_bundle.assembly_glb_path.parent}"
            )
            return None
        target_root = Path(dest_dir) if dest_dir is not None else (self._output_dir / "exports")
        bundle = export_cad_and_specs_bundle(
            self._last_payload.cad,
            run_id=self._last_payload.run_id,
            output_root=target_root,
            topology=self._last_payload.topology,
            db_path=self._propellant_db_path,
        )
        self.console_log.appendPlainText(
            f"[Export] Saved AP214 assembly + specs bundle: {bundle.zip_path}"
        )
        return bundle

    def _on_export_bundle_clicked(self) -> None:
        if self._last_payload is None:
            QMessageBox.information(
                self,
                "Polecat Works",
                "Run or load a motor design before exporting a CAD & Specs bundle.",
            )
            return
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Select Destination Folder for CAD & Specs Bundle",
            str(self._output_dir),
        )
        if not chosen:
            return
        self.export_active_cad_bundle(chosen)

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
        with contextlib.suppress(Exception):
            stab_report = analyze_combustion_stability(
                sol.state,
                run_id=run_id,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            self.telemetry_tabs.update_combustion_stability(stab_report)
        with contextlib.suppress(Exception):
            causal_bundle = analyze_causal_physics(
                sol.state,
                run_id=run_id,
                cad_result=cad,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            self.telemetry_tabs.update_causal_inspector(
                causal_bundle,
                state=sol.state,
                cad_result=cad,
                dfm_report=dfm,
                run_id=run_id,
            )
        self.console_log.appendPlainText(f"[Memory] Reloaded historical run {run_id}.")

    def load_multistage_stack(self, bundle: FullStackMeshBundle) -> None:
        """Render a Stage 21 full-stack 2-stage vehicle bundle in the 3D viewport."""
        self.viewport_3d.load_full_stack_bundle(bundle)
        self.console_log.appendPlainText(
            f"[Multi-Stage] Loaded 2-stage stack ({bundle.total_length_m:.3f} m)."
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._experimental_lab_dialog is not None:
            with contextlib.suppress(Exception):
                self._experimental_lab_dialog.close()
        with contextlib.suppress(Exception):
            self.viewport_3d.close_plotter()
        super().closeEvent(event)
        self.deleteLater()
