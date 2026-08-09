"""QApplication bootstrap."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from feature_tracker.main_window import MainWindow


def run_app(
    project_path: Path | None = None,
    frames_dir: Path | None = None,
) -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Simple Feature Tracker")
    app.setOrganizationName("simple-feature-tracker")

    window = MainWindow(project_path=project_path, frames_dir=frames_dir)
    window.show()
    return app.exec()
