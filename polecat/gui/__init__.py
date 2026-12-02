"""Native Ubuntu 26.04 LTS PySide6 + PyVistaQt + pyqtgraph desktop GUI for Polecat Works."""

from polecat.gui.app import configure_qt_platform, main
from polecat.gui.causal_inspector_panel import PolecatCausalInspectorPanel
from polecat.gui.experimental_lab import (
    ExperimentalWorkshopLabDialog,
    ExperimentalWorkshopLabWidget,
)
from polecat.gui.main_window import DARK_WORKSTATION_QSS, PolecatMainWindow
from polecat.gui.telemetry_tabs import PolecatTelemetryTabs
from polecat.gui.viewport_3d import VIEWPORT_MODES, Polecat3DViewport, ViewportMode
from polecat.gui.worker import GUIWorkerPayload, PipelineSolverWorker

__all__ = [
    "DARK_WORKSTATION_QSS",
    "VIEWPORT_MODES",
    "ExperimentalWorkshopLabDialog",
    "ExperimentalWorkshopLabWidget",
    "GUIWorkerPayload",
    "PipelineSolverWorker",
    "Polecat3DViewport",
    "PolecatCausalInspectorPanel",
    "PolecatMainWindow",
    "PolecatTelemetryTabs",
    "ViewportMode",
    "configure_qt_platform",
    "main",
]
