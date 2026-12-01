"""Interactive 3D VTK / PyVistaQt CAD & FEA viewport widget for Polecat Works.

Supports four selectable engineering visualization modes:
    1. ``assembly`` - Multi-part CAD assembly view with distinct metallic/graphite
       colors for ``casing``, ``nozzle``, ``forward_bulkhead``, and ``aft_ring``.
    2. ``stress`` - 3D Von Mises stress heatmap (``S_vm`` scalar bar in MPa).
    3. ``thermal`` - Transient thermal-soak temperature field (``T`` scalar bar in K).
    4. ``topology`` - BESO topology-optimized forward thrust bulkhead mesh.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pyvista as pv
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from polecat.cad.mesh_exporter import PART_RGBA_PALETTE, ExportedMeshBundle

__all__ = [
    "VIEWPORT_MODES",
    "Polecat3DViewport",
    "ViewportMode",
]

type ViewportMode = Literal["assembly", "stress", "thermal", "topology"]
VIEWPORT_MODES: Final[tuple[ViewportMode, ...]] = (
    "assembly",
    "stress",
    "thermal",
    "topology",
)


def _is_offscreen_qt() -> bool:
    qpa = os.environ.get("QT_QPA_PLATFORM", "").lower()
    return "offscreen" in qpa or "minimal" in qpa


class Polecat3DViewport(QWidget):
    """3D CAD/FEA VTK viewport embedding ``pyvistaqt.QtInteractor`` (with headless fallback)."""

    modeChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_mode: ViewportMode = "assembly"
        self._mesh_bundle: ExportedMeshBundle | None = None
        self._topology_stl_path: Path | None = None
        self._offscreen = _is_offscreen_qt()
        self._plotter: Any

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(6)

        # Top mode switcher bar
        toolbar = QHBoxLayout()
        title_lbl = QLabel("3D CAD / CalculiX FEA Viewport")
        title_lbl.setStyleSheet("color: #38BDF8; font-weight: 700; font-size: 13px;")
        toolbar.addWidget(title_lbl)
        toolbar.addStretch(1)

        self._btn_group = QButtonGroup(self)
        self._btn_group.setExclusive(True)
        self._mode_buttons: dict[ViewportMode, QPushButton] = {}
        mode_labels: tuple[tuple[ViewportMode, str], ...] = (
            ("assembly", "CAD Assembly"),
            ("stress", "Von Mises (MPa)"),
            ("thermal", "Thermal Soak (K)"),
            ("topology", "Topology Bulkhead"),
        )
        for mode_key, label_txt in mode_labels:
            btn = QPushButton(label_txt)
            btn.setCheckable(True)
            btn.setChecked(mode_key == self._active_mode)
            btn.clicked.connect(lambda _checked=False, m=mode_key: self.set_view_mode(m))
            self._btn_group.addButton(btn)
            self._mode_buttons[mode_key] = btn
            toolbar.addWidget(btn)

        root_layout.addLayout(toolbar)

        # VTK Plotter (QtInteractor on live desktop, offscreen Plotter under headless pytest)
        if self._offscreen:
            pv.OFF_SCREEN = True
            self._plotter = pv.Plotter(off_screen=True)
            placeholder = QLabel("Offscreen VTK Render Context Active")
            placeholder.setStyleSheet("background-color: #0B0F19; color: #94A3B8; padding: 24px;")
            root_layout.addWidget(placeholder, stretch=1)
        else:
            from pyvistaqt import QtInteractor

            interactor = QtInteractor(self)
            self._plotter = interactor
            root_layout.addWidget(interactor.interactor, stretch=1)

        self._plotter.set_background("#0B0F19", top="#111827")

    @property
    def active_mode(self) -> ViewportMode:
        return self._active_mode

    @property
    def mesh_bundle(self) -> ExportedMeshBundle | None:
        return self._mesh_bundle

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
        if topology_stl_path is not None and Path(topology_stl_path).is_file():
            self._topology_stl_path = Path(topology_stl_path)
        self._render_current_scene()

    def _render_current_scene(self) -> None:
        self._plotter.clear()
        if self._mesh_bundle is None:
            return

        if self._active_mode == "assembly":
            for part_name, stl_path in self._mesh_bundle.stl_paths.items():
                if not stl_path.is_file():
                    continue
                mesh = pv.read(str(stl_path))
                rgba = PART_RGBA_PALETTE.get(part_name, (148, 163, 184, 255))
                rgb_norm = (rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0)
                self._plotter.add_mesh(
                    mesh,
                    color=rgb_norm,
                    smooth_shading=True,
                    specular=0.35,
                    label=part_name,
                )
        elif self._active_mode == "stress":
            if self._mesh_bundle.vtk_path.is_file():
                mesh = pv.read(str(self._mesh_bundle.vtk_path))
                scalars = "von_mises_mpa" if "von_mises_mpa" in mesh.point_data else "von_mises_pa"
                self._plotter.add_mesh(
                    mesh,
                    scalars=scalars,
                    cmap="turbo",
                    smooth_shading=True,
                    scalar_bar_args={"title": "Von Mises S_vm [MPa]", "color": "white"},
                )
        elif self._active_mode == "thermal":
            if self._mesh_bundle.vtk_path.is_file():
                mesh = pv.read(str(self._mesh_bundle.vtk_path))
                self._plotter.add_mesh(
                    mesh,
                    scalars="temp_k",
                    cmap="inferno",
                    smooth_shading=True,
                    scalar_bar_args={"title": "Temperature T [K]", "color": "white"},
                )
        elif self._active_mode == "topology":
            topo_path = self._topology_stl_path
            if topo_path is None or not topo_path.is_file():
                topo_path = self._mesh_bundle.stl_paths.get("forward_bulkhead")
            if topo_path is not None and topo_path.is_file():
                mesh = pv.read(str(topo_path))
                # Color by axial Z coordinate for crisp rib contour visibility
                mesh.point_data["z_mm"] = np.asarray(mesh.points[:, 2]) * 1.0e3
                self._plotter.add_mesh(
                    mesh,
                    scalars="z_mm",
                    cmap="viridis",
                    smooth_shading=True,
                    show_edges=True,
                    scalar_bar_args={"title": "Topology Flange Z [mm]", "color": "white"},
                )

        self._plotter.reset_camera()
