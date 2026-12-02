"""Pure obsidian-black and carbon-gradient Qt stylesheet & color palette for Polecat Works."""

from __future__ import annotations

from typing import Final

__all__ = [
    "ACCENT_AMBER",
    "ACCENT_CRIMSON",
    "ACCENT_WHITE",
    "ASSEMBLY_PART_COLORS",
    "ASSEMBLY_PART_LABELS",
    "INPUT_BG",
    "INPUT_FOCUS",
    "INPUT_HOVER",
    "PANEL_BORDER",
    "PANEL_GRADIENT_BOTTOM",
    "PANEL_GRADIENT_TOP",
    "POLECAT_OBSIDIAN_QSS",
    "PURE_BLACK",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "VIEWPORT_EDGE_COLOR",
    "VIEWPORT_GRID_COLOR",
]

PURE_BLACK: Final[str] = "#000000"
PANEL_GRADIENT_TOP: Final[str] = "#090909"
PANEL_GRADIENT_BOTTOM: Final[str] = "#141414"
PANEL_BORDER: Final[str] = "#242424"
INPUT_BG: Final[str] = "#0D0D0D"
INPUT_HOVER: Final[str] = "#1A1A1A"
INPUT_FOCUS: Final[str] = "#383838"
TEXT_PRIMARY: Final[str] = "#F5F5F5"
TEXT_SECONDARY: Final[str] = "#9CA3AF"
ACCENT_WHITE: Final[str] = "#FFFFFF"
ACCENT_CRIMSON: Final[str] = "#E11D48"
ACCENT_AMBER: Final[str] = "#F59E0B"
VIEWPORT_GRID_COLOR: Final[str] = "#1F1F1F"
VIEWPORT_EDGE_COLOR: Final[str] = "#2A2A2A"

#: Contrasting metallic & composite color palette per assembly part (v1.0.1).
ASSEMBLY_PART_COLORS: Final[dict[str, str]] = {
    "casing": "#8E959E",
    "liner": "#D97706",
    "grain": "#DC2626",
    "nozzle": "#374151",
    "forward_bulkhead": "#CBD5E1",
    "aft_ring": "#CBD5E1",
}

ASSEMBLY_PART_LABELS: Final[dict[str, str]] = {
    "casing": "Casing",
    "liner": "Liner",
    "grain": "Grain",
    "nozzle": "Nozzle",
    "forward_bulkhead": "Bulkhead",
    "aft_ring": "Aft Ring",
}

POLECAT_OBSIDIAN_QSS: Final[str] = """
QMainWindow, QWidget {
    background-color: #000000;
    color: #F5F5F5;
    font-family: "JetBrains Mono", "Ubuntu Mono", monospace;
    font-size: 12px;
}
QToolBar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    border-bottom: 1px solid #242424;
    spacing: 8px;
    padding: 4px 8px;
}
QToolButton {
    background-color: #0D0D0D;
    color: #F5F5F5;
    border: 1px solid #242424;
    border-radius: 4px;
    padding: 5px 10px;
    font-weight: bold;
}
QToolButton:hover {
    background-color: #1A1A1A;
    border: 1px solid #E11D48;
}
QDockWidget {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    border: 1px solid #242424;
    titlebar-close-icon: none;
}
QDockWidget::title {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    color: #FFFFFF;
    padding: 6px 10px;
    font-weight: bold;
    border-bottom: 1px solid #242424;
}
QFrame#inspectionToolbar, QFrame#obsidianCard {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    border: 1px solid #242424;
    border-radius: 6px;
}
QLabel {
    background-color: transparent;
    color: #F5F5F5;
}
QLabel#secondaryLabel {
    color: #9CA3AF;
}
QDoubleSpinBox, QSpinBox, QComboBox, QPlainTextEdit, QTableWidget {
    background-color: #0D0D0D;
    color: #F5F5F5;
    border: 1px solid #242424;
    border-radius: 4px;
    padding: 4px 6px;
}
QDoubleSpinBox:hover, QSpinBox:hover, QComboBox:hover {
    background-color: #1A1A1A;
}
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    background-color: #0D0D0D;
    border: 1px solid #383838;
}
QHeaderView::section {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    color: #9CA3AF;
    border: 1px solid #242424;
    padding: 5px 6px;
    font-weight: bold;
}
QTabWidget::pane {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    border: 1px solid #242424;
}
QTabBar::tab {
    background-color: #0D0D0D;
    color: #9CA3AF;
    border: 1px solid #242424;
    padding: 6px 12px;
    margin-right: 2px;
}
QTabBar::tab:hover {
    background-color: #1A1A1A;
    color: #F5F5F5;
}
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #090909, stop:1 #141414);
    color: #FFFFFF;
    border-bottom: 2px solid #E11D48;
}
QPushButton {
    background-color: #0D0D0D;
    color: #F5F5F5;
    border: 1px solid #242424;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #1A1A1A;
    border: 1px solid #E11D48;
    color: #FFFFFF;
}
QPushButton:focus {
    border: 1px solid #383838;
}
QPushButton:checked {
    background-color: #E11D48;
    border: 1px solid #E11D48;
    color: #FFFFFF;
}
QCheckBox {
    background-color: transparent;
    color: #F5F5F5;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    background-color: #0D0D0D;
    border: 1px solid #242424;
    border-radius: 3px;
}
QCheckBox::indicator:hover {
    background-color: #1A1A1A;
    border: 1px solid #383838;
}
QCheckBox::indicator:checked {
    background-color: #E11D48;
    border: 1px solid #FFFFFF;
}
QSlider::groove:horizontal {
    background: #0D0D0D;
    border: 1px solid #242424;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F59E0B;
    border: 1px solid #FFFFFF;
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QProgressBar {
    background-color: #0D0D0D;
    border: 1px solid #242424;
    border-radius: 4px;
    text-align: center;
    color: #FFFFFF;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #F59E0B);
}
"""
