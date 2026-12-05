"""Small pieces every panel reuses: cards, stat tiles, hints, the loss chart.

Keeping them here is what stops each panel from inventing its own spacing and
drifting apart visually.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)

from . import theme


# ---------------------------------------------------------------- text
def title(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("PanelTitle")
    return lab


def lead(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("PanelLead")
    lab.setWordWrap(True)
    return lab


def section(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setObjectName("SectionHead")
    return lab


def hint(text: str, strong: bool = False) -> QLabel:
    """The teaching line under a control — what this number actually does."""
    lab = QLabel(text)
    lab.setObjectName("HintStrong" if strong else "Hint")
    lab.setWordWrap(True)
    return lab


def separator() -> QFrame:
    line = QFrame()
    line.setObjectName("Sep")
    line.setFrameShape(QFrame.Shape.HLine)
    return line


# ---------------------------------------------------------------- containers
class Card(QFrame):
    """A panel section. Pass a title to get the small caps heading for free."""

    def __init__(self, heading: str | None = None, flat: bool = False):
        super().__init__()
        self.setObjectName("CardFlat" if flat else "Card")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(16, 14, 16, 16)
        self.box.setSpacing(10)
        if heading:
            self.box.addWidget(section(heading))

    def add(self, widget: QWidget) -> QWidget:
        self.box.addWidget(widget)
        return widget

    def add_row(self, *widgets: QWidget, spacing: int = 10) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(spacing)
        for w in widgets:
            row.addWidget(w)
        self.box.addLayout(row)
        return row


class Stat(QFrame):
    """One number with its label. `live=True` paints it in the accent colour."""

    def __init__(self, label: str, value: str = "—", live: bool = False):
        super().__init__()
        self.setObjectName("Card")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(2)
        self.value = QLabel(value)
        self.value.setObjectName("StatValueLive" if live else "StatValue")
        self.label = QLabel(label.upper())
        self.label.setObjectName("StatLabel")
        box.addWidget(self.value)
        box.addWidget(self.label)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, value: str) -> None:
        self.value.setText(value)


# ---------------------------------------------------------------- loss chart
class LossChart(QWidget):
    """The training loss, drawn as it arrives.

    Deliberately not a charting library: one painter, two polylines, a log-ish
    y axis fitted to the data. It has to redraw many times a second without
    getting in the way of the training loop.
    """

    def __init__(self) -> None:
        super().__init__()
        self.train: list[tuple[int, float]] = []
        self.val: list[tuple[int, float]] = []
        self.total_steps = 1
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def reset(self, total_steps: int) -> None:
        self.train.clear()
        self.val.clear()
        self.total_steps = max(1, total_steps)
        self.update()

    def add_train(self, step: int, loss: float) -> None:
        self.train.append((step, loss))
        self.update()

    def add_val(self, step: int, loss: float) -> None:
        self.val.append((step, loss))
        self.update()

    def _bounds(self) -> tuple[float, float]:
        values = [v for _, v in self.train] + [v for _, v in self.val]
        if not values:
            return 0.0, 1.0
        lo, hi = min(values), max(values)
        if hi - lo < 1e-6:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.12
        return max(0.0, lo - pad), hi + pad

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()
            left, right, top, bottom = 52, 12, 14, 28
            plot = QRectF(left, top, max(1, w - left - right), max(1, h - top - bottom))

            p.fillRect(self.rect(), QColor(theme.SURFACE))
            lo, hi = self._bounds()

            # horizontal guides with their value, so the curve can be read
            grid = QPen(QColor(theme.LINE)); grid.setWidth(1)
            small = QFont(theme.mono()); small.setPointSizeF(7.5)
            p.setFont(small)
            for i in range(5):
                y = plot.top() + plot.height() * i / 4
                p.setPen(grid)
                p.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
                p.setPen(QColor(theme.TEXT_FAINT))
                p.drawText(QRectF(0, y - 8, left - 8, 16),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                           f"{hi - (hi - lo) * i / 4:.2f}")

            if not self.train:
                p.setPen(QColor(theme.TEXT_FAINT))
                f = QFont(theme.ui()); f.setPointSizeF(9.5); p.setFont(f)
                p.drawText(plot, Qt.AlignmentFlag.AlignCenter,
                           "Eğitim başlayınca loss eğrisi burada çizilir")
                return

            def to_point(step: int, value: float) -> tuple[float, float]:
                x = plot.left() + plot.width() * min(1.0, step / self.total_steps)
                y = plot.bottom() - plot.height() * ((value - lo) / (hi - lo))
                return x, y

            def draw(points, colour: str, width: float, fill: bool) -> None:
                if len(points) < 2:
                    return
                path = QPainterPath()
                first = True
                for step, value in points:
                    x, y = to_point(step, value)
                    if first:
                        path.moveTo(x, y); first = False
                    else:
                        path.lineTo(x, y)
                if fill:
                    under = QPainterPath(path)
                    last_x, _ = to_point(*points[-1])
                    first_x, _ = to_point(*points[0])
                    under.lineTo(last_x, plot.bottom())
                    under.lineTo(first_x, plot.bottom())
                    under.closeSubpath()
                    p.fillPath(under, QColor(theme.qcolor(colour, 28)))
                pen = QPen(QColor(colour)); pen.setWidthF(width)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen); p.drawPath(path)

            draw(self.train, theme.BLUE, 1.6, True)
            draw(self.val, theme.VIOLET, 1.8, False)

            # the latest value, where the eye already is
            step, value = self.train[-1]
            x, y = to_point(step, value)
            p.setBrush(QColor(theme.ACCENT)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(x - 3, y - 3, 6, 6))

            p.setPen(QColor(theme.TEXT_FAINT)); p.setFont(small)
            p.drawText(QRectF(plot.left(), plot.bottom() + 6, plot.width(), 18),
                       Qt.AlignmentFlag.AlignLeft, "0")
            p.drawText(QRectF(plot.left(), plot.bottom() + 6, plot.width(), 18),
                       Qt.AlignmentFlag.AlignRight, str(self.total_steps))
            legend = f"eğitim {value:.4f}"
            if self.val:
                legend += f"    doğrulama {self.val[-1][1]:.4f}"
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(plot.left(), plot.bottom() + 6, plot.width(), 18),
                       Qt.AlignmentFlag.AlignHCenter, legend)
        finally:
            p.end()
