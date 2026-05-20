"""Live camera frame preview widget."""

from __future__ import annotations

import time

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget


class PreviewWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._label = QLabel("No feed")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setMinimumSize(640, 480)
        self._label.setStyleSheet("background: #111; color: #aaa;")

        self._fps_label = QLabel("FPS: --   Tags: --")
        self._fps_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout(self)
        layout.addWidget(self._label)
        layout.addWidget(self._fps_label)

        self._last_ts: float = 0.0
        self._tag_count: int = 0

    def update_frame(self, frame: np.ndarray, tag_count: int = 0) -> None:
        self._tag_count = tag_count
        now = time.perf_counter()
        fps = 1.0 / (now - self._last_ts) if self._last_ts else 0.0
        self._last_ts = now
        self._fps_label.setText(f"FPS: {fps:.1f}   Tags: {tag_count}")

        rgb = frame[:, :, ::-1].copy()  # BGR -> RGB
        h, w, ch = rgb.shape
        qi = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qi).scaled(
            self._label.width(),
            self._label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._label.setPixmap(pixmap)

    def clear(self) -> None:
        self._label.clear()
        self._label.setText("No feed")
        self._fps_label.setText("FPS: --   Tags: --")
