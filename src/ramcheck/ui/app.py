"""Desktop GUI entrypoint for RAMCheck AI."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from ramcheck import __app_name__
from ramcheck.ui.main_window import RAMCheckMainWindow


def main() -> None:
    """Launch the PySide6 desktop application."""
    app = QApplication.instance() or QApplication(sys.argv)
    if isinstance(app, QApplication):
        app.setApplicationName(__app_name__)
    win = RAMCheckMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
