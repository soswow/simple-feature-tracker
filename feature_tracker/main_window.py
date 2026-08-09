"""Main application window: feature list, canvas, inspector, scrubber."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from feature_tracker.canvas_view import CanvasView
from feature_tracker.models import (
    Feature,
    MatchMethod,
    PointSource,
    Project,
    TemplateUpdateMode,
    TrackPoint,
    new_feature_id,
)
from feature_tracker.project import (
    export_csv,
    load_project,
    open_frames_folder,
    save_project,
)
from feature_tracker.tracker import (
    advance_feature_one_frame,
    clear_feature_at_frame,
    clear_feature_from_frame,
    load_frame,
    reset_all_tracks,
    reset_feature_track,
    resolve_track_seed_and_target,
    set_manual_point,
)


class MainWindow(QMainWindow):
    def __init__(
        self,
        project_path: Path | None = None,
        frames_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Simple Feature Tracker")
        self.resize(1400, 900)

        self.project: Project | None = None
        self.frame_index: int = 0
        self.selected_feature_id: str | None = None
        self._updating_ui = False
        self._frame_cache: dict[int, object] = {}
        # Cooperative track job state (yields to Qt between frames)
        self._track_job: dict | None = None
        self._track_timer = QTimer(self)
        self._track_timer.setSingleShot(True)
        self._track_timer.timeout.connect(self._track_job_tick)

        self._build_ui()
        self._build_menus()
        self._build_shortcuts()
        self._set_controls_enabled(False)

        if project_path is not None:
            self._load_project_path(project_path)
        elif frames_dir is not None:
            self._open_frames_path(frames_dir)

    # --- UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # Left: feature list
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Features"))
        self.feature_list = QListWidget()
        self.feature_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.feature_list.currentItemChanged.connect(self._on_feature_selection_changed)
        left_layout.addWidget(self.feature_list)

        feature_buttons = QHBoxLayout()
        self.delete_feature_button = QPushButton("Delete")
        self.delete_feature_button.clicked.connect(self._delete_selected_feature)
        self.reset_feature_button = QPushButton("Reset")
        self.reset_feature_button.clicked.connect(self._reset_selected_feature)
        self.deselect_feature_button = QPushButton("Deselect")
        self.deselect_feature_button.clicked.connect(self._deselect_feature)
        feature_buttons.addWidget(self.delete_feature_button)
        feature_buttons.addWidget(self.reset_feature_button)
        feature_buttons.addWidget(self.deselect_feature_button)
        left_layout.addLayout(feature_buttons)

        clear_row = QHBoxLayout()
        self.clear_frame_button = QPushButton("Clear this frame")
        self.clear_frame_button.setToolTip(
            "Remove the selected feature's point on the current frame only (Backspace)"
        )
        self.clear_frame_button.clicked.connect(self._clear_current_frame)
        self.clear_from_here_button = QPushButton("Clear from here")
        self.clear_from_here_button.setToolTip(
            "Remove current frame and all later points for the selected feature (Shift+Backspace)"
        )
        self.clear_from_here_button.clicked.connect(self._clear_from_here)
        clear_row.addWidget(self.clear_frame_button)
        clear_row.addWidget(self.clear_from_here_button)
        left_layout.addLayout(clear_row)

        left_layout.addWidget(
            QLabel(
                "Selected feature: click frame to place/edit.\n"
                "No selection (Esc): click to add new.\n"
                "Shift+click: always add new."
            )
        )
        splitter.addWidget(left)

        # Center: canvas + scrubber + track controls
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = CanvasView()
        self.canvas.clicked.connect(self._on_canvas_clicked)
        self.canvas.feature_moved.connect(self._on_feature_moved)
        center_layout.addWidget(self.canvas, stretch=1)

        scrubber_row = QHBoxLayout()
        self.prev_button = QPushButton("◀")
        self.prev_button.clicked.connect(self._prev_frame)
        self.next_button = QPushButton("▶")
        self.next_button.clicked.connect(self._next_frame)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.frame_label = QLabel("Frame — / —")
        scrubber_row.addWidget(self.prev_button)
        scrubber_row.addWidget(self.frame_slider, stretch=1)
        scrubber_row.addWidget(self.next_button)
        scrubber_row.addWidget(self.frame_label)
        center_layout.addLayout(scrubber_row)

        track_row = QHBoxLayout()
        self.track_one_button = QPushButton("Track one")
        self.track_one_button.clicked.connect(self._track_one)
        self.track_all_button = QPushButton("Track all")
        self.track_all_button.clicked.connect(self._track_all)
        self.track_all_features_button = QPushButton("Track all features")
        self.track_all_features_button.clicked.connect(self._track_all_features)
        self.reset_all_button = QPushButton("Reset all")
        self.reset_all_button.clicked.connect(self._reset_all_features)
        self.cancel_track_button = QPushButton("Cancel")
        self.cancel_track_button.setEnabled(False)
        self.cancel_track_button.clicked.connect(self._cancel_track_job)
        track_row.addWidget(self.track_one_button)
        track_row.addWidget(self.track_all_button)
        track_row.addWidget(self.track_all_features_button)
        track_row.addWidget(self.reset_all_button)
        track_row.addWidget(self.cancel_track_button)
        track_row.addStretch(1)
        center_layout.addLayout(track_row)

        splitter.addWidget(center)

        # Right: inspector
        right = QWidget()
        right.setMinimumWidth(260)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Feature"))
        feature_form = QFormLayout()
        self.feature_size_spin = QSpinBox()
        self.feature_size_spin.setRange(4, 512)
        self.feature_size_spin.valueChanged.connect(self._on_feature_size_changed)
        self.search_size_spin = QSpinBox()
        self.search_size_spin.setRange(8, 1024)
        self.search_size_spin.valueChanged.connect(self._on_search_size_changed)
        self.confidence_label = QLabel("—")
        feature_form.addRow("Feature size", self.feature_size_spin)
        feature_form.addRow("Search size", self.search_size_spin)
        feature_form.addRow("Confidence", self.confidence_label)
        right_layout.addLayout(feature_form)

        right_layout.addWidget(QLabel("Defaults (new features / tracker)"))
        defaults_form = QFormLayout()
        self.default_feature_size = QSpinBox()
        self.default_feature_size.setRange(4, 512)
        self.default_feature_size.setValue(32)
        self.default_feature_size.valueChanged.connect(self._on_defaults_changed)
        self.default_search_size = QSpinBox()
        self.default_search_size.setRange(8, 1024)
        self.default_search_size.setValue(96)
        self.default_search_size.valueChanged.connect(self._on_defaults_changed)

        self.min_confidence_spin = QDoubleSpinBox()
        self.min_confidence_spin.setRange(0.0, 1.0)
        self.min_confidence_spin.setSingleStep(0.05)
        self.min_confidence_spin.setDecimals(2)
        self.min_confidence_spin.setValue(0.70)
        self.min_confidence_spin.valueChanged.connect(self._on_defaults_changed)

        self.match_method_combo = QComboBox()
        for method in MatchMethod:
            self.match_method_combo.addItem(method.value, method)
        self.match_method_combo.currentIndexChanged.connect(self._on_defaults_changed)

        self.template_update_combo = QComboBox()
        for mode in TemplateUpdateMode:
            self.template_update_combo.addItem(mode.value, mode)
        self.template_update_combo.currentIndexChanged.connect(self._on_defaults_changed)

        self.grayscale_check = QCheckBox("Grayscale")
        self.grayscale_check.setChecked(True)
        self.grayscale_check.toggled.connect(self._on_defaults_changed)
        self.blur_check = QCheckBox("Gaussian blur")
        self.blur_check.toggled.connect(self._on_defaults_changed)
        self.clahe_check = QCheckBox("CLAHE")
        self.clahe_check.toggled.connect(self._on_defaults_changed)
        self.subpixel_check = QCheckBox("Subpixel peak")
        self.subpixel_check.setChecked(True)
        self.subpixel_check.toggled.connect(self._on_defaults_changed)
        self.stop_on_fail_check = QCheckBox("Stop on fail")
        self.stop_on_fail_check.setChecked(True)
        self.stop_on_fail_check.toggled.connect(self._on_defaults_changed)

        self.lookahead_spin = QSpinBox()
        self.lookahead_spin.setRange(1, 15)
        self.lookahead_spin.setValue(5)
        self.lookahead_spin.setToolTip(
            "If the next frame misses, try up to this many frames ahead "
            "(search window grows with distance)."
        )
        self.lookahead_spin.valueChanged.connect(self._on_defaults_changed)

        defaults_form.addRow("Default feature", self.default_feature_size)
        defaults_form.addRow("Default search", self.default_search_size)
        defaults_form.addRow("Min confidence", self.min_confidence_spin)
        defaults_form.addRow("Match method", self.match_method_combo)
        defaults_form.addRow("Template update", self.template_update_combo)
        defaults_form.addRow("Lookahead frames", self.lookahead_spin)
        right_layout.addLayout(defaults_form)
        right_layout.addWidget(self.grayscale_check)
        right_layout.addWidget(self.blur_check)
        right_layout.addWidget(self.clahe_check)
        right_layout.addWidget(self.subpixel_check)
        right_layout.addWidget(self.stop_on_fail_check)
        right_layout.addStretch(1)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([220, 900, 280])

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Open a frames folder to begin.")

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        open_frames = QAction("Open Frames Folder…", self)
        open_frames.setShortcut(QKeySequence.StandardKey.Open)
        open_frames.triggered.connect(self._open_frames_dialog)
        file_menu.addAction(open_frames)

        open_project = QAction("Open Project…", self)
        open_project.triggered.connect(self._open_project_dialog)
        file_menu.addAction(open_project)

        save_project_action = QAction("Save Project", self)
        save_project_action.setShortcut(QKeySequence.StandardKey.Save)
        save_project_action.triggered.connect(self._save_project)
        file_menu.addAction(save_project_action)

        save_as = QAction("Save Project As…", self)
        save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        save_as.triggered.connect(self._save_project_as)
        file_menu.addAction(save_as)

        file_menu.addSeparator()
        export_action = QAction("Export CSV…", self)
        export_action.triggered.connect(self._export_csv)
        file_menu.addAction(export_action)

        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("&View")
        fit_action = QAction("Fit Image", self)
        fit_action.setShortcut(QKeySequence("F"))
        fit_action.triggered.connect(self.canvas.fit_in_view)
        view_menu.addAction(fit_action)

    def _build_shortcuts(self) -> None:
        # Arrow keys for frame navigation
        left = QAction(self)
        left.setShortcut(QKeySequence(Qt.Key.Key_Left))
        left.triggered.connect(self._prev_frame)
        self.addAction(left)

        right = QAction(self)
        right.setShortcut(QKeySequence(Qt.Key.Key_Right))
        right.triggered.connect(self._next_frame)
        self.addAction(right)

        track_one = QAction(self)
        track_one.setShortcut(QKeySequence("T"))
        track_one.triggered.connect(self._track_one)
        self.addAction(track_one)

        track_all = QAction(self)
        track_all.setShortcut(QKeySequence("Shift+T"))
        track_all.triggered.connect(self._track_all)
        self.addAction(track_all)

        escape = QAction(self)
        escape.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        escape.triggered.connect(self._deselect_feature)
        self.addAction(escape)

        clear_frame = QAction(self)
        clear_frame.setShortcut(QKeySequence(Qt.Key.Key_Backspace))
        clear_frame.triggered.connect(self._clear_current_frame)
        self.addAction(clear_frame)

        clear_from = QAction(self)
        clear_from.setShortcut(QKeySequence("Shift+Backspace"))
        clear_from.triggered.connect(self._clear_from_here)
        self.addAction(clear_from)

    # --- Project IO ------------------------------------------------------

    def _open_frames_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open Frames Folder")
        if directory:
            self._open_frames_path(Path(directory))

    def _open_frames_path(self, path: Path) -> None:
        try:
            project = open_frames_folder(path)
        except (FileNotFoundError, NotADirectoryError) as error:
            QMessageBox.warning(self, "Open Frames", str(error))
            return
        self._set_project(project)
        self.statusBar().showMessage(
            f"Loaded {len(project.frame_names)} frames from {path}"
        )

    def _open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "Project JSON (*.json)"
        )
        if path:
            self._load_project_path(Path(path))

    def _load_project_path(self, path: Path) -> None:
        try:
            project = load_project(path)
        except Exception as error:  # noqa: BLE001 — show any load failure
            QMessageBox.warning(self, "Open Project", str(error))
            return
        if not project.frame_names:
            QMessageBox.warning(
                self,
                "Open Project",
                "Project has no frames. Check that framesDir still exists.",
            )
            return
        self._set_project(project)
        self.statusBar().showMessage(f"Opened project {path}")

    def _save_project(self) -> None:
        if self.project is None:
            return
        if self.project.path:
            save_project(self.project)
            self.statusBar().showMessage(f"Saved {self.project.path}")
            self._update_window_title()
        else:
            self._save_project_as()

    def _save_project_as(self) -> None:
        if self.project is None:
            return
        suggested = "project.json"
        if self.project.frames_dir:
            suggested = str(Path(self.project.frames_dir) / "project.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", suggested, "Project JSON (*.json)"
        )
        if path:
            save_project(self.project, path)
            self.statusBar().showMessage(f"Saved {path}")
            self._update_window_title()

    def _export_csv(self) -> None:
        if self.project is None:
            return
        suggested = "tracks.csv"
        if self.project.frames_dir:
            suggested = str(Path(self.project.frames_dir) / "tracks.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", suggested, "CSV (*.csv)"
        )
        if path:
            export_csv(self.project, path)
            self.statusBar().showMessage(f"Exported {path}")

    def _set_project(self, project: Project) -> None:
        self.project = project
        self.frame_index = 0
        self.selected_feature_id = None
        self._frame_cache.clear()
        self._set_controls_enabled(True)
        self._sync_defaults_to_ui()
        self._refresh_feature_list()
        self._refresh_frame_slider()
        self._show_current_frame(force=True)
        self._update_inspector()
        self._update_window_title()

    def _update_window_title(self) -> None:
        name = "Simple Feature Tracker"
        if self.project is None:
            self.setWindowTitle(name)
            return
        dirty = " *" if self.project.dirty else ""
        if self.project.path:
            self.setWindowTitle(f"{name} — {Path(self.project.path).name}{dirty}")
        else:
            self.setWindowTitle(f"{name} — untitled{dirty}")

    def _mark_dirty(self) -> None:
        if self.project is not None:
            self.project.dirty = True
            self._update_window_title()

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.feature_list,
            self.delete_feature_button,
            self.reset_feature_button,
            self.deselect_feature_button,
            self.clear_frame_button,
            self.clear_from_here_button,
            self.prev_button,
            self.next_button,
            self.frame_slider,
            self.track_one_button,
            self.track_all_button,
            self.track_all_features_button,
            self.reset_all_button,
            self.feature_size_spin,
            self.search_size_spin,
            self.default_feature_size,
            self.default_search_size,
            self.min_confidence_spin,
            self.match_method_combo,
            self.template_update_combo,
            self.grayscale_check,
            self.blur_check,
            self.clahe_check,
            self.subpixel_check,
            self.stop_on_fail_check,
            self.lookahead_spin,
        ):
            widget.setEnabled(enabled)

    # --- Frame display ---------------------------------------------------

    def _refresh_frame_slider(self) -> None:
        if self.project is None:
            return
        count = len(self.project.frame_names)
        self._updating_ui = True
        self.frame_slider.setMaximum(max(0, count - 1))
        self.frame_slider.setValue(self.frame_index)
        self._updating_ui = False
        self._update_frame_label()

    def _update_frame_label(self) -> None:
        if self.project is None:
            self.frame_label.setText("Frame — / —")
            return
        name = self.project.frame_names[self.frame_index]
        self.frame_label.setText(
            f"Frame {self.frame_index + 1} / {len(self.project.frame_names)}  ({name})"
        )

    def _show_current_frame(self, force: bool = False) -> None:
        if self.project is None:
            return
        if force or self.frame_index not in self._frame_cache:
            image = load_frame(
                self.project.frames_dir,
                self.project.frame_names[self.frame_index],
            )
            self._frame_cache[self.frame_index] = image
            # Keep only a few decoded frames in the UI cache
            if len(self._frame_cache) > 5:
                keep = {
                    self.frame_index + offset
                    for offset in range(-2, 3)
                }
                for key in list(self._frame_cache.keys()):
                    if key not in keep:
                        del self._frame_cache[key]
        else:
            image = self._frame_cache[self.frame_index]

        # Only reload pixmap when frame changes; overlays redraw via update
        if force or getattr(self, "_shown_frame_index", None) != self.frame_index:
            self.canvas.show_image(image)
            self._shown_frame_index = self.frame_index

        self.canvas.set_project_state(
            self.project, self.frame_index, self.selected_feature_id
        )
        self.canvas.viewport().update()
        self._update_frame_label()
        self._update_inspector()

    def _prev_frame(self) -> None:
        if self.project is None or self.frame_index <= 0:
            return
        self.frame_index -= 1
        self._updating_ui = True
        self.frame_slider.setValue(self.frame_index)
        self._updating_ui = False
        self._show_current_frame()

    def _next_frame(self) -> None:
        if self.project is None:
            return
        if self.frame_index >= len(self.project.frame_names) - 1:
            return
        self.frame_index += 1
        self._updating_ui = True
        self.frame_slider.setValue(self.frame_index)
        self._updating_ui = False
        self._show_current_frame()

    def _on_slider_changed(self, value: int) -> None:
        if self._updating_ui or self.project is None:
            return
        self.frame_index = value
        self._show_current_frame()

    # --- Features --------------------------------------------------------

    def _refresh_feature_list(self) -> None:
        self._updating_ui = True
        self.feature_list.clear()
        if self.project is None:
            self._updating_ui = False
            return
        selected_row = -1
        for row, feature in enumerate(self.project.features):
            item = QListWidgetItem(feature.name)
            item.setData(Qt.ItemDataRole.UserRole, feature.id)
            item.setForeground(QColor(feature.color))
            self.feature_list.addItem(item)
            if feature.id == self.selected_feature_id:
                selected_row = row
        if selected_row >= 0:
            self.feature_list.setCurrentRow(selected_row)
        self._updating_ui = False

    def _on_feature_selection_changed(self, current, _previous) -> None:
        if self._updating_ui:
            return
        if current is None:
            self.selected_feature_id = None
        else:
            self.selected_feature_id = current.data(Qt.ItemDataRole.UserRole)
        self._show_current_frame()
        self._update_inspector()

    def _on_canvas_clicked(self, x: float, y: float) -> None:
        if self.project is None:
            return

        modifiers = QApplication.keyboardModifiers()
        shift_held = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)

        # Selected feature + normal click → place/correct that feature on this frame
        feature = self._selected_feature()
        if feature is not None and not shift_held:
            set_manual_point(feature, self.frame_index, x, y)
            self._mark_dirty()
            self._show_current_frame()
            self.statusBar().showMessage(
                f"Manual point for {feature.name} at ({x:.1f}, {y:.1f}) "
                f"on frame {self.frame_index + 1}"
            )
            return

        # No selection, or Shift+click → create a new feature
        defaults = self.project.defaults
        feature = Feature(
            id=new_feature_id(),
            name=self.project.next_feature_name(),
            color=self.project.next_feature_color(),
            feature_size=defaults.feature_size,
            search_size=defaults.search_size,
            points={
                self.frame_index: TrackPoint(
                    x=x, y=y, source=PointSource.MANUAL, confidence=None
                )
            },
        )
        self.project.features.append(feature)
        self.selected_feature_id = feature.id
        self._mark_dirty()
        self._refresh_feature_list()
        self._show_current_frame()
        self.statusBar().showMessage(f"Added {feature.name} at ({x:.1f}, {y:.1f})")

    def _deselect_feature(self) -> None:
        self.selected_feature_id = None
        self._updating_ui = True
        self.feature_list.clearSelection()
        self._updating_ui = False
        if self.project is not None:
            self.canvas.set_project_state(
                self.project, self.frame_index, self.selected_feature_id
            )
            self.canvas.viewport().update()
        self._update_inspector()
        self.statusBar().showMessage("No feature selected — click to add a new one.")

    def _on_feature_moved(self, feature_id: str, x: float, y: float) -> None:
        if self.project is None:
            return
        feature = self.project.get_feature(feature_id)
        if feature is None:
            return
        set_manual_point(feature, self.frame_index, x, y)
        self._mark_dirty()
        self.canvas.set_project_state(
            self.project, self.frame_index, self.selected_feature_id
        )
        self.canvas.viewport().update()
        self._update_inspector()

    def _delete_selected_feature(self) -> None:
        if self.project is None or not self.selected_feature_id:
            return
        self.project.features = [
            feature
            for feature in self.project.features
            if feature.id != self.selected_feature_id
        ]
        self.selected_feature_id = None
        self._mark_dirty()
        self._refresh_feature_list()
        self._show_current_frame()

    def _reset_selected_feature(self) -> None:
        if self.project is None or not self.selected_feature_id:
            return
        feature = self.project.get_feature(self.selected_feature_id)
        if feature is None:
            return
        reset_feature_track(feature, keep_manual=False)
        self._mark_dirty()
        self._show_current_frame()
        self.statusBar().showMessage(f"Reset track for {feature.name}")

    def _clear_current_frame(self) -> None:
        feature = self._selected_feature()
        if feature is None:
            self.statusBar().showMessage("Select a feature to clear.")
            return
        cleared = clear_feature_at_frame(feature, self.frame_index)
        self._mark_dirty()
        self._show_current_frame()
        if cleared:
            self.statusBar().showMessage(
                f"Cleared {feature.name} on frame {self.frame_index + 1}"
            )
        else:
            self.statusBar().showMessage(
                f"No point for {feature.name} on frame {self.frame_index + 1}"
            )

    def _clear_from_here(self) -> None:
        feature = self._selected_feature()
        if feature is None:
            self.statusBar().showMessage("Select a feature to clear.")
            return
        removed = clear_feature_from_frame(feature, self.frame_index)
        self._mark_dirty()
        self._show_current_frame()
        self.statusBar().showMessage(
            f"Cleared {feature.name} from frame {self.frame_index + 1} onward "
            f"({removed} points removed)"
        )

    def _reset_all_features(self) -> None:
        if self.project is None:
            return
        reset_all_tracks(self.project, keep_manual=False)
        self._mark_dirty()
        self._show_current_frame()
        self.statusBar().showMessage("Reset all feature tracks")

    # --- Tracking --------------------------------------------------------

    def _selected_feature(self) -> Feature | None:
        if self.project is None or not self.selected_feature_id:
            return None
        return self.project.get_feature(self.selected_feature_id)

    def _track_controls_busy(self, busy: bool) -> None:
        for widget in (
            self.track_one_button,
            self.track_all_button,
            self.track_all_features_button,
            self.reset_all_button,
            self.reset_feature_button,
            self.clear_frame_button,
            self.clear_from_here_button,
        ):
            widget.setEnabled(not busy and self.project is not None)
        self.cancel_track_button.setEnabled(busy)

    def _track_one(self) -> None:
        feature = self._selected_feature()
        if feature is None:
            self.statusBar().showMessage("Select a feature to track.")
            return
        self._start_track_job(feature_ids=[feature.id], one_step=True)

    def _track_all(self) -> None:
        feature = self._selected_feature()
        if feature is None:
            self.statusBar().showMessage("Select a feature to track.")
            return
        self._start_track_job(feature_ids=[feature.id], one_step=False)

    def _track_all_features(self) -> None:
        if self.project is None or not self.project.features:
            return
        self._start_track_job(
            feature_ids=[feature.id for feature in self.project.features],
            one_step=False,
        )

    def _start_track_job(self, feature_ids: list[str], one_step: bool) -> None:
        if self.project is None:
            return
        if self._track_job is not None:
            self.statusBar().showMessage("Tracking already in progress.")
            return

        # Each queue item: (feature_id, seed_frame, first_target_frame)
        queue: list[tuple[str, int, int]] = []
        playhead = self.frame_index
        last_index = len(self.project.frame_names) - 1

        for feature_id in feature_ids:
            feature = self.project.get_feature(feature_id)
            if feature is None or not feature.points:
                continue
            seed, target = resolve_track_seed_and_target(feature, playhead)
            if target > last_index:
                continue
            queue.append((feature_id, seed, target))

        if not queue:
            self.statusBar().showMessage(
                "Nothing to track from this frame (no seed, or already at last frame)."
            )
            return

        feature_id, seed, target = queue[0]
        self._track_job = {
            "queue": queue,
            "queue_index": 0,
            "current_frame": seed,
            "target_frame": target,
            "one_step": one_step,
            "successes": 0,
            "last_message": "",
            "image_cache": {},
            "cancel": False,
        }
        self._track_controls_busy(True)
        feature = self.project.get_feature(feature_id)
        name = feature.name if feature else "feature"
        if playhead in (feature.points if feature else {}):
            self.statusBar().showMessage(
                f"Tracking {name} from frame {playhead + 1} → next…"
            )
        else:
            self.statusBar().showMessage(
                f"Tracking {name} into frame {playhead + 1}…"
            )
        self._track_timer.start(0)

    def _cancel_track_job(self) -> None:
        if self._track_job is not None:
            self._track_job["cancel"] = True
            self.statusBar().showMessage("Cancelling…")

    def _track_job_tick(self) -> None:
        job = self._track_job
        if self.project is None or job is None:
            return

        if job["cancel"]:
            self._finish_track_job("Tracking cancelled.")
            return

        queue: list[tuple[str, int, int]] = job["queue"]
        queue_index: int = job["queue_index"]
        if queue_index >= len(queue):
            self._finish_track_job(
                f"Tracked all features: {job['successes']} successful steps"
            )
            return

        feature_id, _seed, _initial_target = queue[queue_index]
        feature = self.project.get_feature(feature_id)
        if feature is None:
            job["queue_index"] += 1
            if job["queue_index"] < len(queue):
                _fid, seed, target = queue[job["queue_index"]]
                job["current_frame"] = seed
                job["target_frame"] = target
                job["image_cache"] = {}
            self._track_timer.start(0)
            return

        current = job["current_frame"]
        target = job["target_frame"]
        last_index = len(self.project.frame_names) - 1

        # Skip targets that already have points (resume past known detections)
        while target <= last_index and target in feature.points:
            current = target
            target += 1
            job["current_frame"] = current
            job["target_frame"] = target
            if job["one_step"]:
                self.frame_index = current
                self._updating_ui = True
                self.frame_slider.setValue(self.frame_index)
                self._updating_ui = False
                self._show_current_frame()
                self._finish_track_job(
                    f"Already tracked {feature.name} on frame {current + 1}"
                )
                return

        if target > last_index:
            job["queue_index"] += 1
            if job["queue_index"] < len(queue):
                _fid, seed, next_target = queue[job["queue_index"]]
                job["current_frame"] = seed
                job["target_frame"] = next_target
                job["image_cache"] = {}
                self._track_timer.start(0)
            else:
                self._finish_track_job(
                    f"Tracked {feature.name}: {job['successes']} frames"
                    + (f" ({job['last_message']})" if job["last_message"] else "")
                )
            return

        if current not in feature.points:
            self._finish_track_job(
                f"Track failed on {feature.name}: no seed point"
            )
            return

        result = advance_feature_one_frame(
            self.project,
            feature,
            from_frame=current,
            to_frame=target,
            image_cache=job["image_cache"],
        )

        landed = result.frame_index if result.success else target
        self._mark_dirty()
        self.frame_index = landed
        self._updating_ui = True
        self.frame_slider.setValue(self.frame_index)
        self._updating_ui = False
        if job["successes"] % 3 == 0 or not result.success or job["one_step"]:
            self._show_current_frame()
        else:
            self._update_frame_label()
            self.canvas.set_project_state(
                self.project, self.frame_index, self.selected_feature_id
            )
            self.canvas.viewport().update()

        if result.success:
            job["successes"] += 1
            job["current_frame"] = result.frame_index
            job["target_frame"] = result.frame_index + 1
            conf = result.point.confidence if result.point else None
            offset = result.frame_index - target
            msg = (
                f"Tracking {feature.name}: "
                f"frame {result.frame_index + 1}/{last_index + 1}"
            )
            if offset > 0:
                msg += f" (lookahead +{offset})"
            if conf is not None:
                msg += f" (conf {conf:.3f})"
            self.statusBar().showMessage(msg)

            if job["one_step"]:
                self._show_current_frame()
                self._finish_track_job(msg.replace("Tracking", "Tracked", 1))
                return

            self._track_timer.start(0)
            return

        job["last_message"] = result.message
        self._show_current_frame()
        job["queue_index"] += 1
        if job["one_step"] or job["queue_index"] >= len(queue):
            self._finish_track_job(
                f"Track failed on {feature.name}: {result.message}"
            )
            return
        _fid, seed, next_target = queue[job["queue_index"]]
        job["current_frame"] = seed
        job["target_frame"] = next_target
        job["image_cache"] = {}
        self._track_timer.start(0)

    def _finish_track_job(self, message: str) -> None:
        self._track_job = None
        self._track_timer.stop()
        self._track_controls_busy(False)
        self.statusBar().showMessage(message)
        self._show_current_frame()

    # --- Inspector / defaults --------------------------------------------

    def _update_inspector(self) -> None:
        self._updating_ui = True
        feature = self._selected_feature()
        if feature is None:
            self.feature_size_spin.setEnabled(False)
            self.search_size_spin.setEnabled(False)
            self.confidence_label.setText("—")
        else:
            self.feature_size_spin.setEnabled(True)
            self.search_size_spin.setEnabled(True)
            self.feature_size_spin.setValue(feature.feature_size)
            self.search_size_spin.setValue(feature.search_size)
            point = feature.points.get(self.frame_index)
            if point and point.confidence is not None:
                self.confidence_label.setText(f"{point.confidence:.4f} ({point.source.value})")
            elif point:
                self.confidence_label.setText(f"— ({point.source.value})")
            elif self.frame_index in feature.failed_frames:
                self.confidence_label.setText("failed")
            else:
                self.confidence_label.setText("—")
        self._updating_ui = False

    def _on_feature_size_changed(self, value: int) -> None:
        if self._updating_ui:
            return
        feature = self._selected_feature()
        if feature is None:
            return
        feature.feature_size = value
        if feature.search_size < value + 4:
            feature.search_size = value + 4
            self._updating_ui = True
            self.search_size_spin.setValue(feature.search_size)
            self._updating_ui = False
        self._mark_dirty()
        self.canvas.viewport().update()

    def _on_search_size_changed(self, value: int) -> None:
        if self._updating_ui:
            return
        feature = self._selected_feature()
        if feature is None:
            return
        feature.search_size = max(value, feature.feature_size + 4)
        self._mark_dirty()
        self.canvas.viewport().update()

    def _sync_defaults_to_ui(self) -> None:
        if self.project is None:
            return
        defaults = self.project.defaults
        self._updating_ui = True
        self.default_feature_size.setValue(defaults.feature_size)
        self.default_search_size.setValue(defaults.search_size)
        self.min_confidence_spin.setValue(defaults.min_confidence)
        index = self.match_method_combo.findData(defaults.match_method)
        if index >= 0:
            self.match_method_combo.setCurrentIndex(index)
        index = self.template_update_combo.findData(defaults.template_update)
        if index >= 0:
            self.template_update_combo.setCurrentIndex(index)
        self.grayscale_check.setChecked(defaults.use_grayscale)
        self.blur_check.setChecked(defaults.use_blur)
        self.clahe_check.setChecked(defaults.use_clahe)
        self.subpixel_check.setChecked(defaults.subpixel)
        self.stop_on_fail_check.setChecked(defaults.stop_on_fail)
        self.lookahead_spin.setValue(defaults.lookahead_frames)
        self._updating_ui = False

    def _on_defaults_changed(self, *_args) -> None:
        if self._updating_ui or self.project is None:
            return
        defaults = self.project.defaults
        defaults.feature_size = self.default_feature_size.value()
        defaults.search_size = self.default_search_size.value()
        defaults.min_confidence = self.min_confidence_spin.value()
        match_data = self.match_method_combo.currentData()
        if isinstance(match_data, MatchMethod):
            defaults.match_method = match_data
        else:
            defaults.match_method = MatchMethod(
                match_data or self.match_method_combo.currentText()
            )
        update_data = self.template_update_combo.currentData()
        if isinstance(update_data, TemplateUpdateMode):
            defaults.template_update = update_data
        else:
            defaults.template_update = TemplateUpdateMode(
                update_data or self.template_update_combo.currentText()
            )
        defaults.use_grayscale = self.grayscale_check.isChecked()
        defaults.use_blur = self.blur_check.isChecked()
        defaults.use_clahe = self.clahe_check.isChecked()
        defaults.subpixel = self.subpixel_check.isChecked()
        defaults.stop_on_fail = self.stop_on_fail_check.isChecked()
        defaults.lookahead_frames = self.lookahead_spin.value()
        self._mark_dirty()
        # Preprocess settings change → drop cached processed frames (raw cache ok)
        # Raw BGR cache is fine; tracker builds its own preprocess cache per run.

    def closeEvent(self, event) -> None:
        if self._track_job is not None:
            self._cancel_track_job()
            self._track_timer.stop()
            self._track_job = None
        if self.project is not None and self.project.dirty:
            answer = QMessageBox.question(
                self,
                "Unsaved changes",
                "Save project before quitting?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Save:
                self._save_project()
                if self.project.dirty:
                    event.ignore()
                    return
            elif answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
        event.accept()
