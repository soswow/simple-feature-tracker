"""QGraphicsView canvas: frame image, feature rects, and trajectory overlays."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QBrush,
    QPixmap,
    QWheelEvent,
    QMouseEvent,
)
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from feature_tracker.models import Feature, PointSource, Project


class CanvasView(QGraphicsView):
    """Pan/zoom image canvas with click-to-place and overlay drawing."""

    # Emitted with image-space coordinates on left click (no drag)
    clicked = Signal(float, float)
    # Emitted when user finishes dragging a selected feature center
    feature_moved = Signal(str, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QColor("#1E1E1E"))

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._project: Project | None = None
        self._frame_index: int = 0
        self._selected_feature_id: str | None = None
        self._image_size = (0, 0)

        self._panning = False
        self._pan_start = QPointF()
        self._click_pos = QPointF()
        self._dragging_feature = False
        self._space_pan = False
        # Zoom limits relative to the identity transform
        self._min_zoom = 0.05
        self._max_zoom = 40.0

    def set_project_state(
        self,
        project: Project | None,
        frame_index: int,
        selected_feature_id: str | None,
    ) -> None:
        self._project = project
        self._frame_index = frame_index
        self._selected_feature_id = selected_feature_id
        self.viewport().update()

    def show_image(self, image_bgr_or_path, *, preserve_view: bool = True) -> None:
        """Load a BGR numpy array or file path into the scene."""
        import cv2

        if isinstance(image_bgr_or_path, (str, bytes)):
            bgr = cv2.imread(str(image_bgr_or_path), cv2.IMREAD_COLOR)
        else:
            bgr = image_bgr_or_path

        if bgr is None:
            return

        # Remember view so scrubbing frames does not reset pan/zoom
        previous_size = self._image_size
        previous_transform = self.transform()
        previous_center = self.mapToScene(self.viewport().rect().center())

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        qimage = QImage(
            rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(qimage)

        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self._image_size = (width, height)

        same_size = previous_size == (width, height) and previous_size != (0, 0)
        if preserve_view and same_size:
            self.setTransform(previous_transform)
            self.centerOn(previous_center)
        else:
            self.fit_in_view()

    def fit_in_view(self) -> None:
        if self._pixmap_item is not None:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """
        Smooth zoom for Mac trackpads (pixel deltas) and gentler mouse-wheel steps.
        Two-finger scroll zooms; each event scales continuously instead of ±15% jumps.
        """
        pixel = event.pixelDelta()
        angle = event.angleDelta()

        if not pixel.isNull():
            # Trackpad: many small pixel events — use a soft exponential curve
            # ~0.0015 per pixel ≈ gentle; pinch/scroll feels continuous
            factor = 1.0015 ** float(pixel.y())
        elif angle.y() != 0:
            # Mouse wheel notches: milder than the old 1.15 step
            steps = angle.y() / 120.0
            factor = 1.06 ** steps
        else:
            return

        current = self.transform().m11()
        proposed = current * factor
        if proposed < self._min_zoom:
            factor = self._min_zoom / current if current > 0 else 1.0
        elif proposed > self._max_zoom:
            factor = self._max_zoom / current if current > 0 else 1.0

        if abs(factor - 1.0) < 1e-6:
            event.accept()
            return

        self.scale(factor, factor)
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_pan = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_pan = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_pan
        ):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self._click_pos = event.position()
            scene_pos = self.mapToScene(event.position().toPoint())
            feature = self._hit_selected_feature(scene_pos)
            if feature is not None:
                self._dragging_feature = True
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            event.accept()
            return

        if self._dragging_feature and self._selected_feature_id:
            scene_pos = self.mapToScene(event.position().toPoint())
            x, y = self._clamp_to_image(scene_pos.x(), scene_pos.y())
            self.feature_moved.emit(self._selected_feature_id, x, y)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._panning = False
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self._space_pan
                else Qt.CursorShape.ArrowCursor
            )
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self._dragging_feature:
                self._dragging_feature = False
                event.accept()
                return

            # Treat as click if the pointer barely moved
            delta = event.position() - self._click_pos
            if delta.manhattanLength() < 4:
                scene_pos = self.mapToScene(event.position().toPoint())
                if self._scene.sceneRect().contains(scene_pos):
                    x, y = self._clamp_to_image(scene_pos.x(), scene_pos.y())
                    self.clicked.emit(x, y)
                event.accept()
                return

        super().mouseReleaseEvent(event)

    def _clamp_to_image(self, x: float, y: float) -> tuple[float, float]:
        width, height = self._image_size
        if width <= 0 or height <= 0:
            return x, y
        return max(0.0, min(float(width - 1), x)), max(0.0, min(float(height - 1), y))

    def _hit_selected_feature(self, scene_pos: QPointF) -> Feature | None:
        if self._project is None or not self._selected_feature_id:
            return None
        feature = self._project.get_feature(self._selected_feature_id)
        if feature is None:
            return None
        point = feature.points.get(self._frame_index)
        if point is None and self._frame_index not in feature.failed_frames:
            return None
        # Hit-test against feature rect (or a small area around failed marker)
        if point is not None:
            half = feature.feature_size / 2.0
            rect = QRectF(point.x - half, point.y - half, feature.feature_size, feature.feature_size)
            if rect.contains(scene_pos):
                return feature
        elif self._frame_index in feature.failed_frames:
            # Allow placing near center of search from previous frame
            prev = self._previous_point(feature)
            if prev is not None:
                half = feature.search_size / 2.0
                rect = QRectF(prev.x - half, prev.y - half, feature.search_size, feature.search_size)
                if rect.contains(scene_pos):
                    return feature
        return None

    def _previous_point(self, feature: Feature):
        candidates = [i for i in feature.points if i < self._frame_index]
        if not candidates:
            return None
        return feature.points[max(candidates)]

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if self._project is None or self._pixmap_item is None:
            return

        for feature in self._project.features:
            self._draw_feature_overlays(painter, feature)

    def _draw_feature_overlays(self, painter: QPainter, feature: Feature) -> None:
        color = QColor(feature.color)
        selected = feature.id == self._selected_feature_id
        frame_index = self._frame_index

        # Trajectory through all previous (+ current) detections
        trail_indices = sorted(i for i in feature.points if i <= frame_index)
        if len(trail_indices) >= 1:
            pen = QPen(color, 1.5 if selected else 1.0)
            pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
            for i in range(1, len(trail_indices)):
                a = feature.points[trail_indices[i - 1]]
                b = feature.points[trail_indices[i]]
                painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))

            # Dots for previous locations
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            for index in trail_indices:
                if index == frame_index:
                    continue
                point = feature.points[index]
                radius = 3.5 if selected else 2.5
                painter.drawEllipse(QPointF(point.x, point.y), radius, radius)

        point = feature.points.get(frame_index)
        failed = frame_index in feature.failed_frames

        if point is not None:
            half_f = feature.feature_size / 2.0
            half_s = feature.search_size / 2.0
            feature_rect = QRectF(
                point.x - half_f, point.y - half_f,
                feature.feature_size, feature.feature_size,
            )
            search_rect = QRectF(
                point.x - half_s, point.y - half_s,
                feature.search_size, feature.search_size,
            )

            # Search window (dashed) — only for selected feature to reduce clutter
            if selected:
                search_pen = QPen(color, 1.2)
                search_pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(search_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(search_rect)

            feature_pen = QPen(color, 2.0 if selected else 1.2)
            feature_pen.setStyle(Qt.PenStyle.SolidLine)
            painter.setPen(feature_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(feature_rect)

            # Center crosshair
            painter.drawLine(
                QPointF(point.x - 4, point.y), QPointF(point.x + 4, point.y)
            )
            painter.drawLine(
                QPointF(point.x, point.y - 4), QPointF(point.x, point.y + 4)
            )

            # Manual points get a filled corner mark
            if point.source == PointSource.MANUAL:
                painter.setBrush(QBrush(color))
                painter.drawRect(QRectF(feature_rect.right() - 6, feature_rect.top(), 6, 6))

        elif failed and selected:
            # Show last known search area as a hint for manual placement
            prev = self._previous_point(feature)
            if prev is not None:
                half_s = feature.search_size / 2.0
                search_rect = QRectF(
                    prev.x - half_s, prev.y - half_s,
                    feature.search_size, feature.search_size,
                )
                fail_pen = QPen(QColor("#FF5555"), 1.5)
                fail_pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(fail_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(search_rect)
                painter.drawText(
                    search_rect.adjusted(4, 4, 0, 0),
                    "track failed — click to place",
                )

        # Small marker for non-selected features without a point on this frame
        if point is None and not selected and trail_indices:
            last = feature.points[trail_indices[-1]]
            painter.setPen(Qt.PenStyle.NoPen)
            ghost = QColor(color)
            ghost.setAlpha(120)
            painter.setBrush(QBrush(ghost))
            painter.drawEllipse(QPointF(last.x, last.y), 2.0, 2.0)
