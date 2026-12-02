"""Interactive 3D VTK / PyVistaQt CAD & FEA inspection viewport for Polecat Works v1.0.1.

Supports four selectable engineering visualization modes on a pure-black ``#000000``
canvas with subtle ``#1F1F1F`` reference grid lines:
    1. ``assembly`` - Independent named PyVista actors for Casing (35% default
       X-Ray ghost opacity), Thermal Liner, Propellant Grain Segments, De Laval
       Nozzle, Forward Bulkhead, and Aft Retaining Ring with crisp feature edges.
    2. ``stress`` - 3D Von Mises stress heatmap (``S_vm`` scalar bar in MPa).
    3. ``thermal`` - Transient thermal-soak temperature field (``T`` scalar bar in K).
    4. ``topology`` - 3-Zone BESO topology-optimized structural hardware mesh.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.generator import derive_motor_cad_spec
from polecat.cad.interstage_generator import FullStackMeshBundle
from polecat.cad.mesh_exporter import ExportedMeshBundle
from polecat.cad.voxel_kernel import (
    RegenTpmsPreviewBundle,
    TpmsKind,
    build_regen_tpms_preview_preset,
)
from polecat.cam.toolpath_compiler import CamOverlayBundle, build_cam_overlay_bundle
from polecat.config import DesignRequirements, MaterialId, PropellantId
from polecat.geom_sdf import (
    ExtractedMeshProtocol,
    SdfDfmReportProtocol,
    SdfDiffReportProtocol,
    extracted_mesh_to_numpy,
)
from polecat.gui.theme import (
    ASSEMBLY_PART_COLORS,
    ASSEMBLY_PART_LABELS,
    PURE_BLACK,
    VIEWPORT_EDGE_COLOR,
    VIEWPORT_GRID_COLOR,
)
from polecat.solvers.ballistics_1d import solve_ballistics_1d

__all__ = [
    "ASSEMBLY_PART_ORDER",
    "VIEWPORT_MODES",
    "Polecat3DViewport",
    "ViewportMode",
]

type ViewportMode = Literal[
    "assembly",
    "stress",
    "thermal",
    "topology",
    "multistage",
    "voxel_regen",
    "overhang",
    "cam_toolpath",
    "revision_diff",
]
VIEWPORT_MODES: Final[tuple[ViewportMode, ...]] = (
    "assembly",
    "stress",
    "thermal",
    "topology",
    "multistage",
    "voxel_regen",
    "overhang",
    "cam_toolpath",
    "revision_diff",
)

ASSEMBLY_PART_ORDER: Final[tuple[str, ...]] = (
    "casing",
    "liner",
    "grain",
    "nozzle",
    "forward_bulkhead",
    "aft_ring",
)

_EXPLODE_AXIAL_FACTORS: Final[dict[str, float]] = {
    "forward_bulkhead": -0.36,
    "grain": -0.14,
    "liner": -0.05,
    "casing": 0.0,
    "nozzle": 0.24,
    "aft_ring": 0.44,
}


def _is_offscreen_qt() -> bool:
    qpa = os.environ.get("QT_QPA_PLATFORM", "").lower()
    return "offscreen" in qpa or "minimal" in qpa


class Polecat3DViewport(QWidget):
    """3D CAD/FEA VTK viewport embedding ``pyvistaqt.QtInteractor`` & assembly inspection."""

    modeChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_mode: ViewportMode = "assembly"
        self._mesh_bundle: ExportedMeshBundle | None = None
        self._full_stack_bundle: FullStackMeshBundle | None = None
        self._voxel_preview_bundle: RegenTpmsPreviewBundle | None = None
        self._overhang_mesh: ExtractedMeshProtocol | None = None
        self._overhang_dfm_report: SdfDfmReportProtocol | None = None
        self._overhang_severities: list[float] | None = None
        self._cam_overlay_bundle: CamOverlayBundle | None = None
        self._revision_diff_report: SdfDiffReportProtocol | None = None
        self._native_fea_vtk_path: Path | None = None
        self._topology_stl_path: Path | None = None
        self._offscreen = _is_offscreen_qt()
        self._plotter: Any
        self._rendered_actors: dict[str, dict[str, Any]] = {}

        self._casing_opacity_pct: int = 35
        self._section_slice_pct: int = 0
        self._explode_pct: int = 0
        self._stage1_opacity_pct: int = 45
        self._interstage_opacity_pct: int = 100
        self._stage2_opacity_pct: int = 45
        self._staging_separation_pct: int = 0
        self._part_visibility: dict[str, bool] = {k: True for k in ASSEMBLY_PART_ORDER}

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # Top mode switcher bar
        toolbar = QHBoxLayout()
        title_lbl = QLabel("3D CAD Assembly & CalculiX FEA Viewport")
        title_lbl.setStyleSheet("color: #FFFFFF; font-weight: 700; font-size: 13px;")
        toolbar.addWidget(title_lbl)
        toolbar.addStretch(1)

        self._btn_group = QButtonGroup(self)
        self._btn_group.setExclusive(True)
        self._mode_buttons: dict[ViewportMode, QPushButton] = {}
        mode_labels: tuple[tuple[ViewportMode, str], ...] = (
            ("assembly", "CAD Assembly"),
            ("stress", "Von Mises (MPa)"),
            ("thermal", "Thermal Soak (K)"),
            ("topology", "Topology Hardware"),
            ("multistage", "2-Stage Stack"),
            ("voxel_regen", "Regen + TPMS"),
            ("overhang", "DFM Overhang"),
            ("cam_toolpath", "CAM & Toolpath"),
            ("revision_diff", "3D Diff"),
        )
        for mode_key, label_txt in mode_labels:
            btn = QPushButton(label_txt)
            btn.setCheckable(True)
            btn.setChecked(mode_key == self._active_mode)
            if mode_key == "voxel_regen":
                btn.clicked.connect(lambda _checked=False: self._on_voxel_regen_button_clicked())
            elif mode_key == "overhang":
                btn.clicked.connect(lambda _checked=False: self._on_overhang_button_clicked())
            elif mode_key == "cam_toolpath":
                btn.clicked.connect(lambda _checked=False: self._on_cam_toolpath_button_clicked())
            else:
                btn.clicked.connect(lambda _checked=False, m=mode_key: self.set_view_mode(m))
            self._btn_group.addButton(btn)
            self._mode_buttons[mode_key] = btn
            toolbar.addWidget(btn)

        root_layout.addLayout(toolbar)

        # Floating 3D Assembly Inspection Toolbar (X-Ray, Slicer, Explode, Part Visibility)
        inspection_frame = QFrame(self)
        inspection_frame.setObjectName("inspectionToolbar")
        insp_vbox = QVBoxLayout(inspection_frame)
        insp_vbox.setContentsMargins(10, 6, 10, 6)
        insp_vbox.setSpacing(4)

        sliders_row = QHBoxLayout()
        sliders_row.setSpacing(12)

        # 1. Outer Casing X-Ray Opacity Slider (default 35%)
        sliders_row.addWidget(QLabel("Casing X-Ray:"))
        self.casing_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.casing_opacity_slider.setRange(0, 100)
        self.casing_opacity_slider.setValue(35)
        self.casing_opacity_label = QLabel("35%")
        self.casing_opacity_slider.valueChanged.connect(self.set_casing_opacity_pct)
        sliders_row.addWidget(self.casing_opacity_slider, stretch=1)
        sliders_row.addWidget(self.casing_opacity_label)

        # 2. Axial Cross-Section Slicer
        sliders_row.addWidget(QLabel("Section Slice:"))
        self.section_slider = QSlider(Qt.Orientation.Horizontal)
        self.section_slider.setRange(0, 100)
        self.section_slider.setValue(0)
        self.section_slice_label = QLabel("Off")
        self.section_slider.valueChanged.connect(self.set_section_slice_pct)
        sliders_row.addWidget(self.section_slider, stretch=1)
        sliders_row.addWidget(self.section_slice_label)

        # 3. Exploded View Slider
        sliders_row.addWidget(QLabel("Explode:"))
        self.explode_slider = QSlider(Qt.Orientation.Horizontal)
        self.explode_slider.setRange(0, 100)
        self.explode_slider.setValue(0)
        self.explode_label = QLabel("0%")
        self.explode_slider.valueChanged.connect(self.set_explode_pct)
        sliders_row.addWidget(self.explode_slider, stretch=1)
        sliders_row.addWidget(self.explode_label)

        insp_vbox.addLayout(sliders_row)

        parts_row = QHBoxLayout()
        parts_row.setSpacing(10)
        vis_title = QLabel("Parts:")
        vis_title.setObjectName("secondaryLabel")
        parts_row.addWidget(vis_title)
        self.part_checkboxes: dict[str, QCheckBox] = {}
        for part_key in ASSEMBLY_PART_ORDER:
            cb = QCheckBox(ASSEMBLY_PART_LABELS[part_key])
            cb.setChecked(True)
            cb.toggled.connect(
                lambda checked, pk=part_key: self.set_part_visible(pk, bool(checked))
            )
            self.part_checkboxes[part_key] = cb
            parts_row.addWidget(cb)
        parts_row.addStretch(1)
        insp_vbox.addLayout(parts_row)

        # Stage-by-stage X-Ray Opacity & Staging Separation Animation Row (Stage 21)
        stack_row = QHBoxLayout()
        stack_row.setSpacing(10)

        stack_row.addWidget(QLabel("S1 X-Ray:"))
        self.stage1_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.stage1_opacity_slider.setRange(0, 100)
        self.stage1_opacity_slider.setValue(45)
        self.stage1_opacity_label = QLabel("45%")
        self.stage1_opacity_slider.valueChanged.connect(self.set_stage1_opacity_pct)
        stack_row.addWidget(self.stage1_opacity_slider, stretch=1)
        stack_row.addWidget(self.stage1_opacity_label)

        stack_row.addWidget(QLabel("Interstage:"))
        self.interstage_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.interstage_opacity_slider.setRange(0, 100)
        self.interstage_opacity_slider.setValue(100)
        self.interstage_opacity_label = QLabel("100%")
        self.interstage_opacity_slider.valueChanged.connect(self.set_interstage_opacity_pct)
        stack_row.addWidget(self.interstage_opacity_slider, stretch=1)
        stack_row.addWidget(self.interstage_opacity_label)

        stack_row.addWidget(QLabel("S2 X-Ray:"))
        self.stage2_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.stage2_opacity_slider.setRange(0, 100)
        self.stage2_opacity_slider.setValue(45)
        self.stage2_opacity_label = QLabel("45%")
        self.stage2_opacity_slider.valueChanged.connect(self.set_stage2_opacity_pct)
        stack_row.addWidget(self.stage2_opacity_slider, stretch=1)
        stack_row.addWidget(self.stage2_opacity_label)

        stack_row.addWidget(QLabel("Staging Sep:"))
        self.staging_sep_slider = QSlider(Qt.Orientation.Horizontal)
        self.staging_sep_slider.setRange(0, 100)
        self.staging_sep_slider.setValue(0)
        self.staging_sep_label = QLabel("0%")
        self.staging_sep_slider.valueChanged.connect(self.set_staging_separation_pct)
        stack_row.addWidget(self.staging_sep_slider, stretch=1)
        stack_row.addWidget(self.staging_sep_label)

        insp_vbox.addLayout(stack_row)

        root_layout.addWidget(inspection_frame)

        # VTK Plotter (QtInteractor on live desktop, offscreen Plotter under headless pytest)
        if self._offscreen:
            pv.OFF_SCREEN = True
            self._plotter = pv.Plotter(off_screen=True)
            placeholder = QLabel("Offscreen VTK Render Context Active (#000000)")
            placeholder.setStyleSheet(
                "background-color: #000000; color: #9CA3AF; padding: 24px; "
                "border: 1px solid #242424;"
            )
            root_layout.addWidget(placeholder, stretch=1)
        else:
            from pyvistaqt import QtInteractor

            interactor = QtInteractor(self)
            self._plotter = interactor
            root_layout.addWidget(interactor.interactor, stretch=1)

        self._plotter.set_background(PURE_BLACK)

    @property
    def active_mode(self) -> ViewportMode:
        return self._active_mode

    @property
    def mesh_bundle(self) -> ExportedMeshBundle | None:
        return self._mesh_bundle

    @property
    def named_actor_names(self) -> tuple[str, ...]:
        return tuple(self._rendered_actors.keys())

    @property
    def actor_state(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._rendered_actors.items()}

    def set_casing_opacity_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._casing_opacity_pct = clamped
        if self.casing_opacity_slider.value() != clamped:
            self.casing_opacity_slider.blockSignals(True)
            self.casing_opacity_slider.setValue(clamped)
            self.casing_opacity_slider.blockSignals(False)
        self.casing_opacity_label.setText(f"{clamped}%")
        self._render_current_scene()

    def set_section_slice_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._section_slice_pct = clamped
        if self.section_slider.value() != clamped:
            self.section_slider.blockSignals(True)
            self.section_slider.setValue(clamped)
            self.section_slider.blockSignals(False)
        self.section_slice_label.setText("Off" if clamped == 0 else f"{clamped}%")
        self._render_current_scene()

    def set_explode_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._explode_pct = clamped
        if self.explode_slider.value() != clamped:
            self.explode_slider.blockSignals(True)
            self.explode_slider.setValue(clamped)
            self.explode_slider.blockSignals(False)
        self.explode_label.setText(f"{clamped}%")
        self._render_current_scene()

    def set_part_visible(self, part_key: str, visible: bool) -> None:
        if part_key not in self._part_visibility:
            raise ValueError(f"Unknown assembly part key: {part_key!r}")
        self._part_visibility[part_key] = bool(visible)
        cb = self.part_checkboxes[part_key]
        if cb.isChecked() != visible:
            cb.blockSignals(True)
            cb.setChecked(visible)
            cb.blockSignals(False)
        self._render_current_scene()

    def set_stage1_opacity_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._stage1_opacity_pct = clamped
        if self.stage1_opacity_slider.value() != clamped:
            self.stage1_opacity_slider.blockSignals(True)
            self.stage1_opacity_slider.setValue(clamped)
            self.stage1_opacity_slider.blockSignals(False)
        self.stage1_opacity_label.setText(f"{clamped}%")
        self._render_current_scene()

    def set_interstage_opacity_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._interstage_opacity_pct = clamped
        if self.interstage_opacity_slider.value() != clamped:
            self.interstage_opacity_slider.blockSignals(True)
            self.interstage_opacity_slider.setValue(clamped)
            self.interstage_opacity_slider.blockSignals(False)
        self.interstage_opacity_label.setText(f"{clamped}%")
        self._render_current_scene()

    def set_stage2_opacity_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._stage2_opacity_pct = clamped
        if self.stage2_opacity_slider.value() != clamped:
            self.stage2_opacity_slider.blockSignals(True)
            self.stage2_opacity_slider.setValue(clamped)
            self.stage2_opacity_slider.blockSignals(False)
        self.stage2_opacity_label.setText(f"{clamped}%")
        self._render_current_scene()

    def set_staging_separation_pct(self, pct: int) -> None:
        clamped = max(0, min(100, int(pct)))
        self._staging_separation_pct = clamped
        if self.staging_sep_slider.value() != clamped:
            self.staging_sep_slider.blockSignals(True)
            self.staging_sep_slider.setValue(clamped)
            self.staging_sep_slider.blockSignals(False)
        self.staging_sep_label.setText(f"{clamped}%")
        self._render_current_scene()

    def load_full_stack_bundle(self, bundle: FullStackMeshBundle) -> None:
        """Load a 2-stage Booster + Interstage + Sustainer + Nosecone stack and switch mode."""
        self._full_stack_bundle = bundle
        self.set_view_mode("multistage")

    def load_regen_tpms_preview_preset(
        self,
        bundle: RegenTpmsPreviewBundle | None = None,
        *,
        voxel_size_mm: float = 0.75,
        tpms_type: TpmsKind = "gyroid",
    ) -> RegenTpmsPreviewBundle:
        """Load or generate the sectioned regenerative chamber + TPMS injector preview preset."""
        if bundle is None:
            bundle = build_regen_tpms_preview_preset(
                voxel_size_mm=voxel_size_mm,
                tpms_type=tpms_type,
            )
        self._voxel_preview_bundle = bundle
        self.set_view_mode("voxel_regen")
        return bundle

    def _on_voxel_regen_button_clicked(self) -> None:
        if self._voxel_preview_bundle is None:
            self.load_regen_tpms_preview_preset()
        else:
            self.set_view_mode("voxel_regen")

    def load_overhang_inspection(
        self,
        mesh: ExtractedMeshProtocol,
        dfm_report: SdfDfmReportProtocol | None = None,
        *,
        build_dir: tuple[float, float, float] = (0.0, 0.0, 1.0),
        max_overhang_angle_deg: float = 45.0,
    ) -> None:
        """Render per-vertex SDF LPBF overhang severity on the 3D viewport."""
        self._overhang_mesh = mesh
        self._overhang_dfm_report = dfm_report
        self._overhang_severities = mesh.compute_overhang_severity(
            build_dir=build_dir,
            max_overhang_angle_deg=max_overhang_angle_deg,
            ignore_bottom_mm=0.5,
        )
        self.set_view_mode("overhang")

    def _on_overhang_button_clicked(self) -> None:
        if self._overhang_mesh is None:
            if self._voxel_preview_bundle is None:
                self._voxel_preview_bundle = build_regen_tpms_preview_preset(voxel_size_mm=0.90)
            self.load_overhang_inspection(self._voxel_preview_bundle.chamber_jacket_mesh)
        else:
            self.set_view_mode("overhang")

    def load_cam_toolpath_overlay(self, bundle: CamOverlayBundle) -> None:
        """Load CNC lathe + LPBF toolpaths into the 3D viewport and switch mode."""
        self._cam_overlay_bundle = bundle
        self.set_view_mode("cam_toolpath")

    def load_revision_diff(self, diff_report: SdfDiffReportProtocol) -> None:
        """Load a Stage 34 spatial SDF revision heatmap and switch to ``revision_diff``."""
        self._revision_diff_report = diff_report
        self.set_view_mode("revision_diff")

    def _on_cam_toolpath_button_clicked(self) -> None:
        if self._cam_overlay_bundle is None:
            sol = solve_ballistics_1d(
                DesignRequirements(
                    target_avg_thrust_N=250.0,
                    burn_time_s=2.0,
                    max_outer_diameter_m=0.075,
                    design_chamber_pressure_Pa=4.0e6,
                    safety_factor=1.5,
                    propellant_id=PropellantId.KNSO,
                    casing_material_id=MaterialId.AL_6061_T6,
                    nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
                )
            )
            spec = derive_motor_cad_spec(sol.state)
            bundle = build_cam_overlay_bundle(spec, output_dir=Path("outputs/cam_preview"))
            self.load_cam_toolpath_overlay(bundle)
        else:
            self.set_view_mode("cam_toolpath")

    def set_view_mode(self, mode: ViewportMode) -> None:
        """Switch the active 3D viewport mode and re-render the current mesh bundle."""
        if mode not in VIEWPORT_MODES:
            raise ValueError(f"Unsupported viewport mode: {mode!r}")
        self._active_mode = mode
        for m_key, btn in self._mode_buttons.items():
            btn.setChecked(m_key == mode)
        self._render_current_scene()
        self.modeChanged.emit(mode)

    def load_mesh_bundle(
        self,
        bundle: ExportedMeshBundle,
        *,
        topology_stl_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Load an :class:`ExportedMeshBundle` (and optional topology ``.stl``) into VTK."""
        self._mesh_bundle = bundle
        self._native_fea_vtk_path = None
        if topology_stl_path is not None and Path(topology_stl_path).is_file():
            self._topology_stl_path = Path(topology_stl_path)
        self._render_current_scene()

    def load_native_fea_vtk(
        self,
        vtk_path: str | os.PathLike[str],
        *,
        mode: Literal["stress", "thermal"] = "stress",
    ) -> None:
        """Load a Stage 32 native Rust cut-voxel FEA ``.vtk`` file and switch mode."""
        self._native_fea_vtk_path = Path(vtk_path)
        self.set_view_mode(mode)

    def _add_reference_grid(self, bounds: tuple[float, float, float, float, float, float]) -> None:
        xmin, xmax, ymin, _ymax, zmin, zmax = bounds
        span_x = max(0.08, xmax - xmin)
        span_z = max(0.25, zmax - zmin)
        span = max(span_x * 2.5, span_z * 1.4)
        z_center = 0.5 * (zmin + zmax)
        y_floor = ymin - max(0.015, 0.25 * span_x)
        grid = pv.Plane(
            center=(0.0, y_floor, z_center),
            direction=(0.0, 1.0, 0.0),
            i_size=span,
            j_size=span,
            i_resolution=16,
            j_resolution=16,
        )
        self._plotter.add_mesh(
            grid,
            style="wireframe",
            color=VIEWPORT_GRID_COLOR,
            line_width=1.0,
            lighting=False,
            name="reference_grid",
        )

    def _apply_clip_if_active(
        self,
        mesh: pv.DataSet,
        bounds: tuple[float, float, float, float, float, float],
    ) -> pv.DataSet | None:
        if self._section_slice_pct <= 0:
            return mesh
        y_span = max(1.0e-3, bounds[3] - bounds[2])
        # Map 1%..100% smoothly across [-0.48*y_span, +0.48*y_span]; 50% cuts y=0 centerline
        t = (self._section_slice_pct - 50) / 50.0
        y_cut = -0.48 * y_span * t
        clipped = mesh.clip(normal="y", origin=(0.0, y_cut, 0.0), invert=False)
        if clipped is None or clipped.n_points == 0 or clipped.n_cells == 0:
            return None
        return clipped

    def _render_multistage_scene(self) -> None:
        if self._full_stack_bundle is None:
            return

        bundle = self._full_stack_bundle
        loaded: list[tuple[str, str, Path, str]] = []
        stage_colors = {
            **ASSEMBLY_PART_COLORS,
            "interstage_collar": "#A1A1AA",
            "separation_mounts": "#F59E0B",
            "nosecone": "#E5E7EB",
        }
        for pname, path in bundle.stage1_stl_paths.items():
            if path.is_file():
                loaded.append(("stage1", pname, path, stage_colors.get(pname, "#8E959E")))
        for pname, path in bundle.interstage_stl_paths.items():
            if path.is_file():
                loaded.append(("interstage", pname, path, stage_colors.get(pname, "#A1A1AA")))
        for pname, path in bundle.stage2_stl_paths.items():
            if path.is_file():
                loaded.append(("stage2", pname, path, stage_colors.get(pname, "#CBD5E1")))

        if not loaded:
            return

        meshes: list[tuple[str, str, pv.DataSet, str]] = []
        bounds_list: list[tuple[float, float, float, float, float, float]] = []
        for group, pname, path, color_hex in loaded:
            pmesh = pv.read(str(path))
            meshes.append((group, pname, pmesh, color_hex))
            bounds_list.append(tuple(float(v) for v in pmesh.bounds))  # type: ignore[arg-type]

        global_bounds = (
            min(b[0] for b in bounds_list),
            max(b[1] for b in bounds_list),
            min(b[2] for b in bounds_list),
            max(b[3] for b in bounds_list),
            min(b[4] for b in bounds_list),
            max(b[5] for b in bounds_list),
        )
        self._add_reference_grid(global_bounds)

        sep_frac = self._staging_separation_pct / 100.0
        stack_len = max(0.25, bundle.total_length_m)
        dz_map = {
            "stage1": -0.30 * stack_len * sep_frac,
            "interstage": 0.0,
            "stage2": 0.42 * stack_len * sep_frac,
        }
        opacity_map = {
            "stage1": max(0.0, min(1.0, self._stage1_opacity_pct / 100.0)),
            "interstage": max(0.0, min(1.0, self._interstage_opacity_pct / 100.0)),
            "stage2": max(0.0, min(1.0, self._stage2_opacity_pct / 100.0)),
        }

        for group, pname, mesh, color_hex in meshes:
            dz = dz_map[group]
            moved = (
                mesh.translate((0.0, 0.0, dz), inplace=False) if abs(dz) > 1.0e-9 else mesh.copy()
            )
            clipped = self._apply_clip_if_active(moved, global_bounds)
            if clipped is None:
                continue
            opacity = (
                opacity_map[group]
                if pname in {"casing", "interstage_collar", "nosecone"} or group == "interstage"
                else 1.0
            )
            actor_name = pname if group == "interstage" else f"{group}_{pname}"
            self._plotter.add_mesh(
                clipped,
                color=color_hex,
                opacity=opacity,
                show_edges=True,
                edge_color=VIEWPORT_EDGE_COLOR,
                smooth_shading=True,
                specular=0.45,
                name=actor_name,
            )
            self._rendered_actors[actor_name] = {
                "stage_group": group,
                "part_key": pname,
                "color": color_hex,
                "opacity": opacity,
                "translation_z_m": dz,
                "clipped": self._section_slice_pct > 0,
                "n_points": int(clipped.n_points),
            }

    def _extracted_mesh_to_pyvista(self, mesh: ExtractedMeshProtocol) -> pv.PolyData:
        arrays = extracted_mesh_to_numpy(mesh)
        verts = np.asarray(arrays.vertices, dtype=np.float64)
        tris = np.asarray(arrays.triangles, dtype=np.int64)
        if len(tris) == 0 or len(verts) == 0:
            return pv.PolyData()
        faces = np.empty((len(tris), 4), dtype=np.int64)
        faces[:, 0] = 3
        faces[:, 1:] = tris
        pdata = pv.PolyData(verts, faces.ravel())
        if len(arrays.normals) == len(verts):
            pdata.point_data["Normals"] = np.asarray(arrays.normals, dtype=np.float64)
        return pdata

    def _render_voxel_regen_scene(self) -> None:
        if self._voxel_preview_bundle is None:
            return
        bundle = self._voxel_preview_bundle
        parts: tuple[tuple[str, ExtractedMeshProtocol, str, float], ...] = (
            ("regen_chamber_jacket", bundle.chamber_jacket_mesh, "#D97706", 1.0),
            ("tpms_injector_core", bundle.tpms_injector_mesh, "#38BDF8", 1.0),
            ("gimbal_lattice_cage", bundle.gimbal_lattice_mesh, "#A1A1AA", 0.92),
        )
        pdatas: list[tuple[str, pv.PolyData, str, float]] = []
        bounds_list: list[tuple[float, float, float, float, float, float]] = []
        for actor_name, emesh, color_hex, opacity in parts:
            pdata = self._extracted_mesh_to_pyvista(emesh)
            if pdata.n_points == 0:
                continue
            pdatas.append((actor_name, pdata, color_hex, opacity))
            bounds_list.append(tuple(float(v) for v in pdata.bounds))  # type: ignore[arg-type]

        if not bounds_list:
            return

        global_bounds = (
            min(b[0] for b in bounds_list),
            max(b[1] for b in bounds_list),
            min(b[2] for b in bounds_list),
            max(b[3] for b in bounds_list),
            min(b[4] for b in bounds_list),
            max(b[5] for b in bounds_list),
        )
        self._add_reference_grid(global_bounds)

        for actor_name, pdata, color_hex, opacity in pdatas:
            clipped = self._apply_clip_if_active(pdata, global_bounds)
            if clipped is None:
                continue
            self._plotter.add_mesh(
                clipped,
                color=color_hex,
                opacity=opacity,
                show_edges=True,
                edge_color=VIEWPORT_EDGE_COLOR,
                smooth_shading=True,
                specular=0.45,
                name=actor_name,
            )
            self._rendered_actors[actor_name] = {
                "color": color_hex,
                "opacity": opacity,
                "clipped": self._section_slice_pct > 0,
                "n_points": int(clipped.n_points),
                "n_channels": bundle.n_channels,
                "tpms_type": bundle.tpms_type,
            }

    def _render_overhang_scene(self) -> None:
        if self._overhang_mesh is None:
            return
        pdata = self._extracted_mesh_to_pyvista(self._overhang_mesh)
        if pdata.n_points == 0:
            return
        sev = (
            self._overhang_severities
            if self._overhang_severities is not None
            else self._overhang_mesh.compute_overhang_severity()
        )
        pdata.point_data["overhang_severity"] = np.asarray(sev, dtype=np.float64)
        bnds = tuple(float(v) for v in pdata.bounds)
        self._add_reference_grid(bnds)  # type: ignore[arg-type]
        clipped = self._apply_clip_if_active(pdata, bnds)  # type: ignore[arg-type]
        if clipped is None:
            return
        self._plotter.add_mesh(
            clipped,
            scalars="overhang_severity",
            clim=[0.0, 1.0],
            cmap="turbo",
            smooth_shading=True,
            show_edges=True,
            edge_color=VIEWPORT_EDGE_COLOR,
            scalar_bar_args={"title": "LPBF Overhang Severity [0..1]", "color": "#F5F5F5"},
            name="dfm_overhang_mesh",
        )
        self._rendered_actors["dfm_overhang_mesh"] = {
            "n_points": int(clipped.n_points),
            "clipped": self._section_slice_pct > 0,
            "overhang_area_pct": (
                float(self._overhang_dfm_report.overhang_area_pct)
                if self._overhang_dfm_report is not None
                else None
            ),
            "max_severity": float(max(sev)) if sev else 0.0,
        }

    @staticmethod
    def _segments_to_pyvista_lines(
        segments: Sequence[tuple[Sequence[float], Sequence[float]]],
    ) -> pv.PolyData | None:
        if not segments:
            return None
        n_segs = len(segments)
        pts = np.empty((2 * n_segs, 3), dtype=np.float64)
        cells = np.empty((n_segs, 3), dtype=np.int64)
        for idx, (p0, p1) in enumerate(segments):
            pts[2 * idx] = (float(p0[0]), float(p0[1]), float(p0[2]))
            pts[2 * idx + 1] = (float(p1[0]), float(p1[1]), float(p1[2]))
            cells[idx] = (2, 2 * idx, 2 * idx + 1)
        pdata = pv.PolyData(pts)
        pdata.lines = cells.ravel()
        return pdata

    def _render_cam_toolpath_scene(self) -> None:
        if self._cam_overlay_bundle is None:
            return
        bundle = self._cam_overlay_bundle

        rapid_segs: list[tuple[Sequence[float], Sequence[float]]] = []
        feed_segs: list[tuple[Sequence[float], Sequence[float]]] = []
        special_segs: list[tuple[Sequence[float], Sequence[float]]] = []
        for prog in bundle.cnc_pack.programs.values():
            for kind, p0, p1 in prog.segments:
                if kind == 0:
                    rapid_segs.append((p0, p1))
                elif kind in (1, 2):
                    feed_segs.append((p0, p1))
                elif kind in (3, 4):
                    special_segs.append((p0, p1))

        contour_pts_m, hatch_pts_m = bundle.lpbf_result.stack.to_3d_segments_m()
        lpbf_segs: list[tuple[Sequence[float], Sequence[float]]] = [
            *zip(contour_pts_m[0::2], contour_pts_m[1::2], strict=True),
            *zip(hatch_pts_m[0::2], hatch_pts_m[1::2], strict=True),
        ]

        line_groups: tuple[tuple[str, pv.PolyData | None, str, float], ...] = (
            ("cam_rapid_moves", self._segments_to_pyvista_lines(rapid_segs), "#38BDF8", 1.4),
            ("cam_feed_cuts", self._segments_to_pyvista_lines(feed_segs), "#10B981", 2.0),
            (
                "cam_special_cycles",
                self._segments_to_pyvista_lines(special_segs),
                "#F59E0B",
                2.4,
            ),
            (
                "cam_lpbf_scan_layers",
                self._segments_to_pyvista_lines(lpbf_segs),
                "#EF4444",
                1.3,
            ),
        )

        bounds_list: list[tuple[float, float, float, float, float, float]] = []
        for _, pdata, _, _ in line_groups:
            if pdata is not None and pdata.n_points > 0:
                bounds_list.append(tuple(float(v) for v in pdata.bounds))  # type: ignore[arg-type]

        ghost_meshes: list[pv.DataSet] = []
        if self._mesh_bundle is not None:
            for part_name in ASSEMBLY_PART_ORDER:
                stl_path = self._mesh_bundle.stl_paths.get(part_name)
                if stl_path is not None and stl_path.is_file():
                    ghost_meshes.append(pv.read(str(stl_path)))

        ghost_merged: pv.DataSet | None = None
        if ghost_meshes:
            ghost_merged = ghost_meshes[0] if len(ghost_meshes) == 1 else pv.merge(ghost_meshes)
        elif bounds_list:
            gx0 = min(b[0] for b in bounds_list)
            gx1 = max(b[1] for b in bounds_list)
            gy0 = min(b[2] for b in bounds_list)
            gy1 = max(b[3] for b in bounds_list)
            gz0 = min(b[4] for b in bounds_list)
            gz1 = max(b[5] for b in bounds_list)
            radius = max(0.015, 0.5 * max(gx1 - gx0, gy1 - gy0))
            height = max(0.05, gz1 - gz0)
            ghost_merged = pv.Cylinder(
                center=(0.0, 0.0, 0.5 * (gz0 + gz1)),
                direction=(0.0, 0.0, 1.0),
                radius=radius,
                height=height,
                capping=False,
            )

        if ghost_merged is not None and ghost_merged.n_points > 0:
            bounds_list.append(tuple(float(v) for v in ghost_merged.bounds))  # type: ignore[arg-type]

        if not bounds_list:
            return

        global_bounds = (
            min(b[0] for b in bounds_list),
            max(b[1] for b in bounds_list),
            min(b[2] for b in bounds_list),
            max(b[3] for b in bounds_list),
            min(b[4] for b in bounds_list),
            max(b[5] for b in bounds_list),
        )
        self._add_reference_grid(global_bounds)

        if ghost_merged is not None and ghost_merged.n_points > 0:
            clipped_ghost = self._apply_clip_if_active(ghost_merged, global_bounds)
            if clipped_ghost is not None:
                self._plotter.add_mesh(
                    clipped_ghost,
                    color="#64748B",
                    opacity=0.22,
                    show_edges=False,
                    smooth_shading=True,
                    name="cam_ghost_assembly",
                )
                self._rendered_actors["cam_ghost_assembly"] = {
                    "opacity": 0.22,
                    "color": "#64748B",
                    "n_points": int(clipped_ghost.n_points),
                }

        for actor_name, pdata, color_hex, line_width in line_groups:
            if pdata is None or pdata.n_points == 0:
                continue
            clipped = self._apply_clip_if_active(pdata, global_bounds)
            if clipped is None or clipped.n_points == 0:
                continue
            self._plotter.add_mesh(
                clipped,
                color=color_hex,
                line_width=line_width,
                render_lines_as_tubes=False,
                name=actor_name,
            )
            self._rendered_actors[actor_name] = {
                "color": color_hex,
                "line_width": line_width,
                "n_points": int(clipped.n_points),
                "dialect": bundle.cnc_pack.dialect,
            }

    def _render_revision_diff_scene(self) -> None:
        if self._revision_diff_report is None:
            return
        rep = self._revision_diff_report
        pdata = self._extracted_mesh_to_pyvista(rep.mesh)
        if pdata.n_points == 0:
            return
        deltas = np.asarray(rep.vertex_delta_phi_mm, dtype=np.float64)
        pdata.point_data["delta_phi_mm"] = deltas
        bnds = tuple(float(v) for v in pdata.bounds)
        self._add_reference_grid(bnds)  # type: ignore[arg-type]
        clipped = self._apply_clip_if_active(pdata, bnds)  # type: ignore[arg-type]
        if clipped is None:
            return
        lim = max(0.25, float(rep.color_scale_mm))
        # Diverging palette: blue (+ removed/lightweighted) <-> slate (0) <-> red (- added)
        self._plotter.add_mesh(
            clipped,
            scalars="delta_phi_mm",
            clim=[-lim, lim],
            cmap="coolwarm_r",
            smooth_shading=True,
            show_edges=True,
            edge_color=VIEWPORT_EDGE_COLOR,
            scalar_bar_args={
                "title": "SDF Delta Phi [mm] (-Added / +Removed)",
                "color": "#F5F5F5",
            },
            name="revision_diff_mesh",
        )
        self._rendered_actors["revision_diff_mesh"] = {
            "n_points": int(clipped.n_points),
            "clipped": self._section_slice_pct > 0,
            "max_added_material_mm": float(rep.max_added_material_mm),
            "max_removed_material_mm": float(rep.max_removed_material_mm),
            "rms_surface_deviation_mm": float(rep.rms_surface_deviation_mm),
            "volume_delta_cm3": float(rep.volume_delta_cm3),
        }

    def _render_current_scene(self) -> None:
        if self._plotter is None:
            return
        self._plotter.clear()
        self._plotter.set_background(PURE_BLACK)
        self._rendered_actors.clear()

        if self._active_mode == "multistage":
            self._render_multistage_scene()
            self._plotter.reset_camera()
            return

        if self._active_mode == "voxel_regen":
            self._render_voxel_regen_scene()
            self._plotter.reset_camera()
            return

        if self._active_mode == "overhang":
            self._render_overhang_scene()
            self._plotter.reset_camera()
            return

        if self._active_mode == "cam_toolpath":
            self._render_cam_toolpath_scene()
            self._plotter.reset_camera()
            return

        if self._active_mode == "revision_diff":
            self._render_revision_diff_scene()
            self._plotter.reset_camera()
            return

        if self._active_mode in ("stress", "thermal") and self._native_fea_vtk_path is not None:
            if self._native_fea_vtk_path.is_file():
                mesh = pv.read(str(self._native_fea_vtk_path))
                bnds = tuple(float(v) for v in mesh.bounds)
                self._add_reference_grid(bnds)  # type: ignore[arg-type]
                clipped = self._apply_clip_if_active(mesh, bnds)  # type: ignore[arg-type]
                if clipped is not None:
                    if self._active_mode == "stress":
                        scalars = (
                            "von_mises_mpa"
                            if "von_mises_mpa" in clipped.point_data
                            else "von_mises_pa"
                        )
                        self._plotter.add_mesh(
                            clipped,
                            scalars=scalars,
                            cmap="turbo",
                            smooth_shading=True,
                            scalar_bar_args={
                                "title": "Native Voxel Von Mises S_vm [MPa]",
                                "color": "#F5F5F5",
                            },
                            name="stress_field",
                        )
                        self._rendered_actors["stress_field"] = {
                            "n_points": int(clipped.n_points),
                            "clipped": self._section_slice_pct > 0,
                            "source": "native_voxel_fem",
                        }
                    else:
                        self._plotter.add_mesh(
                            clipped,
                            scalars="temp_k",
                            cmap="inferno",
                            smooth_shading=True,
                            scalar_bar_args={"title": "Temperature T [K]", "color": "#F5F5F5"},
                            name="thermal_field",
                        )
                        self._rendered_actors["thermal_field"] = {
                            "n_points": int(clipped.n_points),
                            "clipped": self._section_slice_pct > 0,
                            "source": "native_voxel_fem",
                        }
            self._plotter.reset_camera()
            return

        if self._mesh_bundle is None:
            return

        if self._active_mode == "assembly":
            loaded_meshes: dict[str, pv.DataSet] = {}
            all_bounds: list[tuple[float, float, float, float, float, float]] = []
            for part_name in ASSEMBLY_PART_ORDER:
                stl_path = self._mesh_bundle.stl_paths.get(part_name)
                if stl_path is None or not stl_path.is_file():
                    continue
                pmesh = pv.read(str(stl_path))
                loaded_meshes[part_name] = pmesh
                all_bounds.append(tuple(float(v) for v in pmesh.bounds))  # type: ignore[arg-type]

            if not all_bounds:
                return

            global_bounds = (
                min(b[0] for b in all_bounds),
                max(b[1] for b in all_bounds),
                min(b[2] for b in all_bounds),
                max(b[3] for b in all_bounds),
                min(b[4] for b in all_bounds),
                max(b[5] for b in all_bounds),
            )
            self._add_reference_grid(global_bounds)

            motor_span_z = max(0.05, global_bounds[5] - global_bounds[4])
            explode_frac = self._explode_pct / 100.0

            for part_name in ASSEMBLY_PART_ORDER:
                if not self._part_visibility.get(part_name, True):
                    continue
                part_mesh = loaded_meshes.get(part_name)
                if part_mesh is None:
                    continue

                dz = explode_frac * motor_span_z * _EXPLODE_AXIAL_FACTORS.get(part_name, 0.0)
                active_mesh: pv.DataSet = (
                    part_mesh.translate((0.0, 0.0, dz), inplace=False)
                    if abs(dz) > 1.0e-9
                    else part_mesh.copy()
                )
                clipped_mesh = self._apply_clip_if_active(active_mesh, global_bounds)
                if clipped_mesh is None:
                    continue

                opacity = (
                    max(0.0, min(1.0, self._casing_opacity_pct / 100.0))
                    if part_name == "casing"
                    else 1.0
                )
                color_hex = ASSEMBLY_PART_COLORS[part_name]
                actor_name = f"part_{part_name}"
                self._plotter.add_mesh(
                    clipped_mesh,
                    color=color_hex,
                    opacity=opacity,
                    show_edges=True,
                    edge_color=VIEWPORT_EDGE_COLOR,
                    smooth_shading=True,
                    specular=0.45,
                    label=ASSEMBLY_PART_LABELS[part_name],
                    name=actor_name,
                )
                self._rendered_actors[actor_name] = {
                    "part_key": part_name,
                    "color": color_hex,
                    "opacity": opacity,
                    "translation_z_m": dz,
                    "clipped": self._section_slice_pct > 0,
                    "n_points": int(clipped_mesh.n_points),
                }
        elif self._active_mode == "stress":
            if self._mesh_bundle.vtk_path.is_file():
                mesh = pv.read(str(self._mesh_bundle.vtk_path))
                bnds = tuple(float(v) for v in mesh.bounds)
                self._add_reference_grid(bnds)  # type: ignore[arg-type]
                clipped = self._apply_clip_if_active(mesh, bnds)  # type: ignore[arg-type]
                if clipped is not None:
                    scalars = (
                        "von_mises_mpa" if "von_mises_mpa" in clipped.point_data else "von_mises_pa"
                    )
                    self._plotter.add_mesh(
                        clipped,
                        scalars=scalars,
                        cmap="turbo",
                        smooth_shading=True,
                        scalar_bar_args={"title": "Von Mises S_vm [MPa]", "color": "#F5F5F5"},
                        name="stress_field",
                    )
                    self._rendered_actors["stress_field"] = {
                        "n_points": int(clipped.n_points),
                        "clipped": self._section_slice_pct > 0,
                    }
        elif self._active_mode == "thermal":
            if self._mesh_bundle.vtk_path.is_file():
                mesh = pv.read(str(self._mesh_bundle.vtk_path))
                bnds = tuple(float(v) for v in mesh.bounds)
                self._add_reference_grid(bnds)  # type: ignore[arg-type]
                clipped = self._apply_clip_if_active(mesh, bnds)  # type: ignore[arg-type]
                if clipped is not None:
                    self._plotter.add_mesh(
                        clipped,
                        scalars="temp_k",
                        cmap="inferno",
                        smooth_shading=True,
                        scalar_bar_args={"title": "Temperature T [K]", "color": "#F5F5F5"},
                        name="thermal_field",
                    )
                    self._rendered_actors["thermal_field"] = {
                        "n_points": int(clipped.n_points),
                        "clipped": self._section_slice_pct > 0,
                    }
        elif self._active_mode == "topology":
            topo_path = self._topology_stl_path
            if topo_path is None or not topo_path.is_file():
                topo_path = self._mesh_bundle.stl_paths.get("forward_bulkhead")
            if topo_path is not None and topo_path.is_file():
                mesh = pv.read(str(topo_path))
                bnds = tuple(float(v) for v in mesh.bounds)
                self._add_reference_grid(bnds)  # type: ignore[arg-type]
                clipped = self._apply_clip_if_active(mesh, bnds)  # type: ignore[arg-type]
                if clipped is not None:
                    clipped.point_data["z_mm"] = np.asarray(clipped.points[:, 2]) * 1.0e3
                    self._plotter.add_mesh(
                        clipped,
                        scalars="z_mm",
                        cmap="inferno",
                        smooth_shading=True,
                        show_edges=True,
                        edge_color=VIEWPORT_EDGE_COLOR,
                        scalar_bar_args={"title": "Topology Z [mm]", "color": "#F5F5F5"},
                        name="topology_mesh",
                    )
                    self._rendered_actors["topology_mesh"] = {
                        "n_points": int(clipped.n_points),
                        "clipped": self._section_slice_pct > 0,
                    }

        self._plotter.reset_camera()

    def close_plotter(self) -> None:
        """Release the VTK / PyVista plotter cleanly before Qt shutdown."""
        if self._plotter is not None:
            with contextlib.suppress(Exception):
                self._plotter.close()
            self._plotter = None

    def closeEvent(self, event: QCloseEvent) -> None:
        self.close_plotter()
        super().closeEvent(event)
        if self.parent() is None:
            self.deleteLater()
