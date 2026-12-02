"""Ubuntu 26.04 LTS (Wayland/X11) desktop application entry point for Polecat Works."""

from __future__ import annotations

import contextlib
import os

os.environ["MPLBACKEND"] = "Agg"

import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# Pre-initialize C++ signal handlers on main thread before QApplication
with contextlib.suppress(ImportError):
    import FreeCAD  # type: ignore[import-not-found]  # noqa: F401

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from polecat.gui.main_window import PolecatMainWindow

__all__ = [
    "configure_qt_platform",
    "main",
]


def configure_qt_platform() -> str:
    """Configure ``QT_QPA_PLATFORM=wayland;xcb`` fallback on Ubuntu when unset."""
    if not os.environ.get("QT_QPA_PLATFORM"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
        else:
            os.environ["QT_QPA_PLATFORM"] = "wayland;xcb"
    return os.environ["QT_QPA_PLATFORM"]


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the Polecat Works native desktop workstation."""
    configure_qt_platform()
    qt_args = list(argv) if argv is not None else sys.argv
    existing_app = QApplication.instance()
    app = existing_app if isinstance(existing_app, QApplication) else QApplication(qt_args)
    app.setApplicationName("Polecat Works")
    app.setOrganizationName("Polecat Works")
    app.setDesktopFileName("polecat-works")
    icon_path = Path(__file__).resolve().parent.parent.parent / "assets" / "polecat_icon.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    win = PolecatMainWindow()
    win.show()
    if "--smoke-test" in qt_args:
        app.processEvents()
        win.close()
        app.processEvents()
        return 0
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
