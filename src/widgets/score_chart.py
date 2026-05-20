"""Real-time score history line chart using pyqtgraph."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget


class ScoreChartWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)

        self._plot_widget = pg.PlotWidget(title="Detection Score History")
        self._plot_widget.setLabel("left", "Score")
        self._plot_widget.setLabel("bottom", "Iteration")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_widget.setBackground("#1e1e1e")

        self._curve = self._plot_widget.plot(pen=pg.mkPen("#00ff88", width=2))
        self._best_line = self._plot_widget.addLine(
            y=0, pen=pg.mkPen("#ff4444", width=1, style=pg.QtCore.Qt.PenStyle.DashLine)
        )

        self._scores: list[float] = []

        layout = QVBoxLayout(self)
        layout.addWidget(self._plot_widget)

    def append_score(self, score: float) -> None:
        self._scores.append(score)
        self._curve.setData(self._scores)
        if self._scores:
            self._best_line.setValue(max(self._scores))

    def clear(self) -> None:
        self._scores.clear()
        self._curve.setData([])
        self._best_line.setValue(0)
