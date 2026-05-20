"""PyQt6 main application window."""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

import numpy as np
import yaml
from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .camera_client import PhotonVisionClient, WebcamClient
from .optimizer import CalibrationOptimizer
from .tag_detector import TagDetector
from .utils.export import export_calibration
from .utils.logging_setup import setup_logging
from .widgets.param_sliders import ParamSlidersWidget
from .widgets.preview_widget import PreviewWidget
from .widgets.score_chart import ScoreChartWidget

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Worker thread
# ---------------------------------------------------------------------------

class CalibrationWorker(QObject):
    step_done = pyqtSignal(int, float, object)   # iter, score, frame (ndarray or None)
    finished = pyqtSignal(float, float, float, float)  # exp, bright, gain, score
    error = pyqtSignal(str)

    def __init__(self, camera, detector, optimizer):
        super().__init__()
        self._camera = camera
        self._detector = detector
        self._optimizer = optimizer

    def run(self) -> None:
        def cb(i, params, score, frame):
            self.step_done.emit(i, score, frame)

        try:
            self._optimizer.run(self._camera, self._detector, callback=cb)
            exp, bright, gain, score = self._optimizer.best_params()
            self.finished.emit(exp, bright, gain, score)
        except Exception as exc:
            logger.exception("Optimizer error")
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, config: dict):
        super().__init__()
        self._config = config
        self._camera = None
        self._detector: Optional[TagDetector] = None
        self._optimizer: Optional[CalibrationOptimizer] = None
        self._worker_thread: Optional[QThread] = None
        self._worker: Optional[CalibrationWorker] = None
        self._best: tuple[float, float, float, float] | None = None

        self.setWindowTitle("FRC Camera Calibration Tool v1.0")
        self.setMinimumSize(1200, 750)

        self._build_ui()
        self._log_handler = _QtLogHandler(self._log_panel)
        logging.getLogger().addHandler(self._log_handler)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # Left column
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self._build_connection_panel())
        left_layout.addWidget(self._build_param_panel())
        left_layout.addWidget(self._build_optim_panel())
        left_layout.addWidget(self._build_results_panel())
        left_layout.addStretch()
        splitter.addWidget(left)

        # Right column
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self._preview = PreviewWidget()
        self._chart = ScoreChartWidget()
        right_layout.addWidget(self._preview, stretch=2)
        right_layout.addWidget(self._chart, stretch=1)
        splitter.addWidget(right)

        splitter.setSizes([380, 820])

        # Log panel at the bottom
        self._log_panel = QPlainTextEdit()
        self._log_panel.setReadOnly(True)
        self._log_panel.setMaximumHeight(130)
        self._log_panel.setPlaceholderText("Log output…")
        main_layout.addWidget(self._log_panel)

        outer = QVBoxLayout()
        outer.addLayout(main_layout)
        outer.addWidget(self._log_panel)
        central.setLayout(outer)

        self.setStatusBar(QStatusBar())

    def _build_connection_panel(self) -> QGroupBox:
        grp = QGroupBox("Connection")
        layout = QVBoxLayout(grp)

        mode_row = QHBoxLayout()
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["PhotonVision", "Test Mode (Webcam)"])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_change)
        mode_row.addWidget(QLabel("Mode:"))
        mode_row.addWidget(self._mode_combo)
        layout.addLayout(mode_row)

        ip_row = QHBoxLayout()
        self._ip_field = QLineEdit("10.0.0.11")
        self._port_field = QLineEdit("5800")
        self._port_field.setFixedWidth(60)
        ip_row.addWidget(QLabel("IP:"))
        ip_row.addWidget(self._ip_field)
        ip_row.addWidget(QLabel("Port:"))
        ip_row.addWidget(self._port_field)
        layout.addLayout(ip_row)

        cam_row = QHBoxLayout()
        self._cam_combo = QComboBox()
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.clicked.connect(self._refresh_cameras)
        cam_row.addWidget(QLabel("Camera:"))
        cam_row.addWidget(self._cam_combo)
        cam_row.addWidget(self._refresh_btn)
        layout.addLayout(cam_row)

        self._connect_btn = QPushButton("Connect")
        self._connect_btn.clicked.connect(self._on_connect)
        layout.addWidget(self._connect_btn)
        return grp

    def _build_param_panel(self) -> ParamSlidersWidget:
        self._sliders = ParamSlidersWidget()
        self._sliders.params_changed.connect(self._on_manual_params)
        return self._sliders

    def _build_optim_panel(self) -> QGroupBox:
        grp = QGroupBox("Optimization")
        layout = QVBoxLayout(grp)

        btn_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Calibration")
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._on_start)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self._start_btn)
        btn_row.addWidget(self._stop_btn)
        layout.addLayout(btn_row)

        self._progress = QProgressBar()
        self._progress.setRange(0, self._config.get("optimization", {}).get("max_iterations", 60))
        self._progress.setValue(0)
        layout.addWidget(self._progress)
        return grp

    def _build_results_panel(self) -> QGroupBox:
        grp = QGroupBox("Results")
        layout = QVBoxLayout(grp)

        self._result_label = QLabel("No results yet")
        self._result_label.setWordWrap(True)
        layout.addWidget(self._result_label)

        btn_row = QHBoxLayout()
        self._export_btn = QPushButton("Export JSON")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export)
        self._copy_btn = QPushButton("Copy to Clipboard")
        self._copy_btn.setEnabled(False)
        self._copy_btn.clicked.connect(self._on_copy)
        btn_row.addWidget(self._export_btn)
        btn_row.addWidget(self._copy_btn)
        layout.addLayout(btn_row)
        return grp

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_mode_change(self, idx: int) -> None:
        is_pv = idx == 0
        self._ip_field.setEnabled(is_pv)
        self._port_field.setEnabled(is_pv)
        self._cam_combo.setEnabled(is_pv)
        self._refresh_btn.setEnabled(is_pv)

    def _on_connect(self) -> None:
        if self._camera:
            self._camera.close()
            self._camera = None

        mode = self._mode_combo.currentIndex()
        settle = self._config.get("optimization", {}).get("settle_delay_ms", 150)

        if mode == 0:
            client = PhotonVisionClient(settle_ms=settle)
            ok = client.connect(
                ip=self._ip_field.text().strip(),
                port=int(self._port_field.text().strip()),
                camera_index=self._cam_combo.currentIndex(),
            )
        else:
            client = WebcamClient(settle_ms=settle)
            ok = client.connect(index=0)
            if ok and hasattr(client, "unsupported_controls"):
                bad = client.unsupported_controls()
                if bad:
                    self._sliders.disable_unsupported(bad)
                    self._log(f"Warning: unsupported controls on this OS: {bad}", logging.WARNING)

        if not ok:
            QMessageBox.critical(self, "Connection Failed", "Could not connect to camera.")
            return

        self._camera = client
        self._detector = TagDetector(
            tag_family=self._config.get("detection", {}).get("tag_family", "tag36h11"),
            min_decision_margin=self._config.get("detection", {}).get("min_decision_margin", 30),
            max_hamming=self._config.get("detection", {}).get("max_hamming", 0),
            weights=self._config.get("score_weights"),
        )
        self._start_btn.setEnabled(True)
        self._log("Camera connected successfully.")
        self.statusBar().showMessage("Connected")

    def _refresh_cameras(self) -> None:
        if not hasattr(self._camera, "list_cameras"):
            return
        cameras = self._camera.list_cameras()
        self._cam_combo.clear()
        for name in cameras:
            self._cam_combo.addItem(name)

    def _on_manual_params(self, exp: int, bright: int, gain: int) -> None:
        if self._camera:
            self._camera.set_params(exp, bright, gain)

    def _on_start(self) -> None:
        if self._camera is None or self._detector is None:
            return
        self._chart.clear()
        self._progress.setValue(0)
        self._optimizer = CalibrationOptimizer(self._config)

        self._worker = CalibrationWorker(self._camera, self._detector, self._optimizer)
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.step_done.connect(self._on_step)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker_thread.start()

        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self.statusBar().showMessage("Calibrating…")

    def _on_stop(self) -> None:
        if self._optimizer:
            self._optimizer.stop()
        self._stop_btn.setEnabled(False)

    def _on_step(self, iteration: int, score: float, frame) -> None:
        self._progress.setValue(iteration + 1)
        self._chart.append_score(score)
        if frame is not None and self._detector is not None:
            dets = self._detector.detect(frame)
            overlay = self._detector.draw_overlay(frame, dets)
            self._preview.update_frame(overlay, tag_count=len(dets))

    def _on_finished(self, exp: float, bright: float, gain: float, score: float) -> None:
        self._best = (exp, bright, gain, score)
        self._sliders.set_values(exp, bright, gain)
        self._result_label.setText(
            f"Exposure: {exp:.0f} ms\nBrightness: {bright:.0f}\nGain: {gain:.0f}\nScore: {score:.2f}"
        )
        self._export_btn.setEnabled(True)
        self._copy_btn.setEnabled(True)
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self.statusBar().showMessage("Calibration complete")
        self._log(f"Done. exp={exp:.0f} bright={bright:.0f} gain={gain:.0f} score={score:.2f}")

    def _on_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Error", msg)
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self.statusBar().showMessage("Error")

    def _on_export(self) -> None:
        if self._best is None or self._optimizer is None:
            return
        exp, bright, gain, score = self._best
        out_dir = QFileDialog.getExistingDirectory(self, "Select output directory")
        if not out_dir:
            return
        mode = "photonvision" if self._mode_combo.currentIndex() == 0 else "test"
        path = export_calibration(
            best_params=(exp, bright, gain),
            score=score,
            score_history=self._optimizer.score_history(),
            num_iterations=len(self._optimizer.score_history()),
            mode=mode,
            camera_ip=self._ip_field.text().strip(),
            camera_index=self._cam_combo.currentIndex(),
            output_dir=out_dir,
        )
        QMessageBox.information(self, "Exported", f"Saved to:\n{path}")

    def _on_copy(self) -> None:
        if self._best is None:
            return
        exp, bright, gain, score = self._best
        text = f"exposure_ms={int(exp)}, brightness={int(bright)}, gain={int(gain)}, score={score:.2f}"
        QApplication.clipboard().setText(text)

    def _log(self, msg: str, level: int = logging.INFO) -> None:
        logger.log(level, msg)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._optimizer:
            self._optimizer.stop()
        if self._camera:
            self._camera.close()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Qt log handler that writes to the log panel
# ---------------------------------------------------------------------------

class _QtLogHandler(logging.Handler):
    def __init__(self, widget: QPlainTextEdit):
        super().__init__()
        self._widget = widget
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._widget.appendPlainText(msg)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_app(config: dict) -> None:
    setup_logging()
    app = QApplication.instance() or QApplication([])
    window = MainWindow(config)
    window.show()
    app.exec()
