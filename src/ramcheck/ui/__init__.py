"""PySide6 desktop interface for RAMCheck AI (with PyQt6 conflict guard)."""

from __future__ import annotations

import sys


def check_qt_conflict() -> None:
    """Prevent loading PySide6 inside an active PyQt6 process (e.g. YAAI)."""
    if any(mod == "PyQt6" or mod.startswith("PyQt6.") for mod in sys.modules):
        raise RuntimeError(
            "PyQt6 is already loaded in this Python process (e.g. YAAI). "
            "To prevent PySide6/PyQt6 Qt ABI conflicts, use `ramcheck.integrations.RAMCheckYAAIAPI` "
            "or launch `ramcheck-ui` / `ramcheck serve` as a separate process."
        )


check_qt_conflict()

from ramcheck.ui.app import main  # noqa: E402
from ramcheck.ui.main_window import RAMCheckMainWindow  # noqa: E402

__all__ = ["RAMCheckMainWindow", "check_qt_conflict", "main"]
