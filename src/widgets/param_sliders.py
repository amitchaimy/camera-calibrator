"""Exposure / Brightness / Gain parameter sliders."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt


class _ParamRow(QWidget):
    value_changed = pyqtSignal(str, int)

    def __init__(self, name: str, lo: int, hi: int, default: int, parent=None):
        super().__init__(parent)
        self._name = name

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(lo, hi)
        self._slider.setValue(default)

        self._val_label = QLabel(str(default))
        self._val_label.setFixedWidth(40)

        self._lock = QCheckBox("Lock")

        self._slider.valueChanged.connect(self._on_change)

        row = QHBoxLayout(self)
        row.addWidget(QLabel(f"{name}:"))
        row.addWidget(self._slider)
        row.addWidget(self._val_label)
        row.addWidget(self._lock)

    def _on_change(self, v: int) -> None:
        self._val_label.setText(str(v))
        if not self._lock.isChecked():
            self.value_changed.emit(self._name, v)

    def set_value(self, v: int) -> None:
        if not self._lock.isChecked():
            self._slider.setValue(int(v))

    def value(self) -> int:
        return self._slider.value()

    def set_enabled(self, enabled: bool) -> None:
        self._slider.setEnabled(enabled)
        if not enabled:
            self._lock.setChecked(True)


class ParamSlidersWidget(QGroupBox):
    params_changed = pyqtSignal(int, int, int)  # exposure, brightness, gain

    def __init__(self, parent=None):
        super().__init__("Camera Parameters", parent)
        layout = QVBoxLayout(self)

        self._exp = _ParamRow("Exposure (ms)", 1, 33, 7)
        self._bright = _ParamRow("Brightness", 0, 100, 40)
        self._gain = _ParamRow("Gain", 0, 100, 50)

        for row in (self._exp, self._bright, self._gain):
            row.value_changed.connect(self._emit)
            layout.addWidget(row)

    def _emit(self, *_) -> None:
        self.params_changed.emit(
            self._exp.value(),
            self._bright.value(),
            self._gain.value(),
        )

    def set_values(self, exposure: float, brightness: float, gain: float) -> None:
        self._exp.set_value(int(round(exposure)))
        self._bright.set_value(int(round(brightness)))
        self._gain.set_value(int(round(gain)))

    def values(self) -> tuple[int, int, int]:
        return self._exp.value(), self._bright.value(), self._gain.value()

    def disable_unsupported(self, names: list[str]) -> None:
        mapping = {"exposure": self._exp, "brightness": self._bright, "gain": self._gain}
        for name in names:
            if name in mapping:
                mapping[name].set_enabled(False)
