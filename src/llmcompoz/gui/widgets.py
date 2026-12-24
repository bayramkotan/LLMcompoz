"""Pieces the pages are made of."""
from __future__ import annotations

import threading
import traceback
from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QLayout, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from ..core.paths import L
from . import theme


# ------------------------------------------------------------------ work away from the window
class Job(QObject):
    """Runs a function on a thread; what it reports comes back here, on the window's own thread.

    work(report, stopped) is given report(*anything) and stopped() -> bool. Afterwards exactly one of on_done(result),
    on_error(exception) or on_stop() is called.
    """

    _event = Signal(object)
    alive: set["Job"] = set()

    def __init__(self, work: Callable, on_report: Callable | None = None, on_done: Callable | None = None,
                 on_error: Callable | None = None, on_stop: Callable | None = None):
        super().__init__()
        self.work, self.on_report, self.on_done, self.on_error, self.on_stop = work, on_report, on_done, on_error, on_stop
        self.stopping = threading.Event()
        self.muted = False
        self._event.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        Job.alive.add(self)
        self.thread_ = threading.Thread(target=self._run, daemon=True)
        self.thread_.start()

    def _run(self) -> None:
        try:
            result = self.work(lambda *a: self._event.emit(("report", a)), self.stopping.is_set)
            self._event.emit(("stop", None) if self.stopping.is_set() and result is None else ("done", result))
        except InterruptedError:
            self._event.emit(("stop", None))
        except Exception as error:                        # whatever it was, the person is told
            from ..core.hub import Cancelled

            if not isinstance(error, (Cancelled, OSError, ValueError, RuntimeError)):
                traceback.print_exc()
            self._event.emit(("stop", None) if isinstance(error, Cancelled) else ("error", error))

    def _deliver(self, event) -> None:
        kind, value = event
        if kind != "report":
            Job.alive.discard(self)
        if self.muted:
            return
        if kind == "report" and self.on_report:
            self.on_report(*value)
        elif kind == "done" and self.on_done:
            self.on_done(value)
        elif kind == "stop" and self.on_stop:
            self.on_stop()
        elif kind == "error" and self.on_error:
            self.on_error(value)

    def stop(self) -> None:
        self.stopping.set()

    def mute(self) -> None:
        """The widget that asked is gone; let the work end quietly."""
        self.muted = True
        self.stop()


# ------------------------------------------------------------------ words
def text(words: str, kind: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(words)
    lab.setObjectName(kind)
    lab.setWordWrap(wrap)
    if wrap:
        lab.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    if kind == "bad" and not words:                       # a place for trouble takes no room while there is none
        lab.hide()
    return lab


def prose(words: str, size: float = 10) -> QLabel:
    """Running text, with room between the lines."""
    import html

    lab = text(f'<p style="line-height: 132%; margin: 0">{html.escape(words)}</p>')
    lab.setTextFormat(Qt.TextFormat.RichText)
    lab.setFont(theme.font(size))
    return lab


def say(label: QLabel, words: str) -> None:
    """Say it, or take no room when there is nothing to say."""
    label.setText(words)
    label.setVisible(bool(words))


def button(words: str, on_click: Callable | None = None, kind: str = "", tip: str = "") -> QPushButton:
    b = QPushButton(words)
    b.setObjectName(kind)
    if kind in ("primary", "link"):
        b.setCursor(Qt.CursorShape.PointingHandCursor)
    if on_click:
        b.clicked.connect(lambda _=False: on_click())
    if tip:
        b.setToolTip(tip)
    return b


def rule() -> QFrame:
    f = QFrame()
    f.setObjectName("line")
    return f


def row(*items, spacing: int = 8, stretch_last: bool = False) -> QHBoxLayout:
    """Widgets side by side; None is a gap that takes what is left."""
    box = QHBoxLayout()
    box.setSpacing(spacing)
    box.setContentsMargins(0, 0, 0, 0)
    for item in items:
        if item is None:
            box.addStretch(1)
        elif isinstance(item, QLayout):
            box.addLayout(item)
        else:
            box.addWidget(item)
    if stretch_last:
        box.setStretch(box.count() - 1, 1)
    return box


def column(*items, spacing: int = 8, margins=(0, 0, 0, 0)) -> QVBoxLayout:
    box = QVBoxLayout()
    box.setSpacing(spacing)
    box.setContentsMargins(*margins)
    for item in items:
        if item is None:
            box.addStretch(1)
        elif isinstance(item, QLayout):
            box.addLayout(item)
        else:
            box.addWidget(item)
    return box


def hold(layout: QLayout, name: str = "") -> QWidget:
    w = QFrame() if name else QWidget()
    w.setObjectName(name)
    w.setLayout(layout)
    return w


def card(*items, spacing: int = 10, pad: int = 16) -> QWidget:
    """Things that belong together, on a sheet of their own."""
    return hold(column(*items, spacing=spacing, margins=(pad, pad - 2, pad, pad - 2)), "sheet")


def clear(layout: QLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            clear(item.layout())
            item.layout().deleteLater()


def scroll(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


def copy(words: str, sender: QPushButton | None = None) -> None:
    QApplication.clipboard().setText(words)
    if sender:
        before = sender.text()
        sender.setText(L("Kopyalandı", "Copied"))
        QTimer.singleShot(1200, sender, lambda: sender.setText(before))


class Figure(QWidget):
    """A number with what it is."""

    def __init__(self, label: str, value: str = "–", tip: str = ""):
        super().__init__()
        self.value, self.label = text(value, "figure", False), text(label, "small", False)
        self.setLayout(column(self.value, self.label, spacing=0))
        self.setToolTip(tip)

    def set(self, value: str) -> None:
        self.value.setText(value)


class Choice(QWidget):
    """A few options in a row, one of them chosen."""

    changed = Signal(object)

    def __init__(self, options: list[tuple[object, str]], value=None, kind: str = "choice"):
        super().__init__()
        self.group = QButtonGroup(self)
        self.values = [v for v, _ in options]
        box = row(spacing=0 if kind == "tab" else 2)
        for i, (_, words) in enumerate(options):
            b = button(words, kind=kind)
            b.setCheckable(True)
            # bold when chosen, so leave it the room
            b.setMinimumWidth(int(QFontMetricsF(theme.font(10, True)).horizontalAdvance(words)) + (20 if kind == "tab" else 24))
            self.group.addButton(b, i)
            box.addWidget(b)
        if kind == "tab":
            box.addStretch(1)
            self.setLayout(box)
        else:
            box.setContentsMargins(3, 3, 3, 3)
            self.setLayout(row(hold(box, "segments")))
        self.set(value if value is not None else self.values[0])
        self.group.idClicked.connect(lambda i: self.changed.emit(self.values[i]))

    def set(self, value) -> None:
        if value in self.values:
            self.group.button(self.values.index(value)).setChecked(True)

    @property
    def value(self):
        return self.values[self.group.checkedId()]

    def button_for(self, value) -> QPushButton:
        return self.group.button(self.values.index(value))


class Dial(QWidget):
    """A slider that says its value and what it means. steps: the values it can take."""

    changed = Signal(object)

    def __init__(self, name: str, steps: list, value, note: str = "", show: Callable = str):
        super().__init__()
        self.steps, self.show_ = list(steps), show
        self.name, self.number = text(name, wrap=False), text("", "mono", False)
        self.number.setFont(theme.mono(10, True))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName(name)
        self.slider.setRange(0, len(self.steps) - 1)
        self.slider.setPageStep(max(1, len(self.steps) // 8))
        self.set(value)
        self.slider.valueChanged.connect(self._moved)
        items = [row(self.name, None, self.number), self.slider]
        if note:
            items.append(text(note, "small"))
        self.setLayout(column(*items, spacing=1))

    def _moved(self, i: int) -> None:
        self.number.setText(self.show_(self.steps[i]))
        self.changed.emit(self.steps[i])

    @property
    def value(self):
        return self.steps[self.slider.value()]

    def set(self, value) -> None:
        near = min(range(len(self.steps)), key=lambda i: abs(self.steps[i] - value))
        self.slider.blockSignals(True)
        self.slider.setValue(near)
        self.slider.blockSignals(False)
        self.number.setText(self.show_(self.steps[near]))


class Notice(QFrame):
    """Something the person should do first, with the button that does it."""

    def __init__(self, words: str = "", action: str = "", on_click: Callable | None = None):
        super().__init__()
        self.setObjectName("notice")
        self.words = text(words)
        self.box = row(self.words, spacing=14)
        self.box.setStretch(0, 1)
        self.box.setContentsMargins(14, 10, 12, 10)
        self.setLayout(self.box)
        self.action = None
        if action:
            self.offer(words, action, on_click)

    def offer(self, words: str, action: str = "", on_click: Callable | None = None) -> None:
        self.words.setText(words)
        if self.action:
            self.action.deleteLater()
            self.action = None
        if action:
            self.action = button(action, on_click)
            self.box.addWidget(self.action)
        self.show()


class Progress(QWidget):
    """A bar with words under it and a way to stop."""

    def __init__(self, on_stop: Callable | None = None):
        super().__init__()
        self.bar, self.words = QProgressBar(), text("", "small")
        self.bar.setTextVisible(False)
        self.stop = button(L("Durdur", "Stop"), on_stop)
        self.stop.setVisible(on_stop is not None)
        box = row(column(self.bar, self.words, spacing=4), self.stop, spacing=12)
        box.setStretch(0, 1)
        self.setLayout(box)
        self.hide()

    def show_at(self, share: float | None, words: str = "") -> None:
        self.bar.setRange(0, 0 if share is None else 1000)
        if share is not None:
            self.bar.setValue(int(share * 1000))
        self.words.setText(words)
        self.show()


class Code(QWidget):
    """Text to copy: a command, or a few lines of Python."""

    def __init__(self, words: str = ""):
        super().__init__()
        self.edit = QPlainTextEdit(words)
        self.edit.setObjectName("code")
        self.edit.setReadOnly(True)
        self.edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.edit.setFont(theme.mono(9))
        self.copier = button(L("Kopyala", "Copy"), lambda: copy(self.edit.toPlainText(), self.copier), "link")
        self.setLayout(column(self.edit, row(self.copier, None), spacing=2))
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.edit.setFixedHeight(theme.px(40))
        self.edit.installEventFilter(self)

    def set(self, words: str) -> None:
        if words != self.edit.toPlainText():
            self.edit.setPlainText(words)
            QTimer.singleShot(0, self, self._fit)

    def eventFilter(self, _obj, event) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            QTimer.singleShot(0, self, self._fit)
        return False

    def _fit(self) -> None:
        lines = int(self.edit.document().size().height())
        self.edit.setFixedHeight(int((lines + 0.6) * QFontMetricsF(self.edit.font()).lineSpacing()) + 24)


# ------------------------------------------------------------------ drawing
class Canvas(QWidget):
    """A widget that draws itself: subclasses fill in draw(painter, width, height)."""

    def __init__(self, height: int = 0):
        super().__init__()
        if height:
            self.setMinimumHeight(theme.px(height))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.draw(painter, self.width(), self.height())
        painter.end()

    def draw(self, g: QPainter, w: int, h: int) -> None:
        raise NotImplementedError

    @staticmethod
    def write(g: QPainter, rect, words: str, color: str | QColor | None = None, font=None,
              align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) -> None:
        g.setPen(QColor(color or theme.p.ink))
        g.setFont(font or theme.font(9))
        g.drawText(rect, int(align), words)


CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class Sorts(Canvas):
    """A text as pieces of type, one for each token: the picture this program is built around.

    Neighbours take different colours. A list of shares colours them by something measured instead.
    """

    clicked = Signal(int)

    def __init__(self, ids: bool = True, selectable: bool = False):
        super().__init__()
        self.ids_shown, self.selectable = ids, selectable
        self.pieces: list[tuple[str, int]] = []
        self.shades: list[float] | None = None
        self.shade_color = ""
        self.selected = -1
        self.boxes: list[QRect] = []
        self.message = ""
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMouseTracking(selectable)
        if selectable:
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set(self, pieces: list[tuple[str, int]], shades: list[float] | None = None, shade_color: str = "") -> None:
        self.pieces, self.shades, self.shade_color = pieces, shades, shade_color or theme.p.cyan
        if self.selected >= len(pieces):
            self.selected = -1
        self.setMinimumHeight(self.heightForWidth(self.width() or 600))
        self.updateGeometry()
        self.update()

    def _lay_out(self, width: int) -> int:
        fm = QFontMetricsF(theme.mono(11))
        tall = int(fm.height()) + 12
        line = tall + (theme.px(17) if self.ids_shown else 5)
        x = y = 0
        self.boxes = []
        for label, _ in self.pieces:
            w = max(theme.px(18), int(fm.horizontalAdvance(label)) + 13)
            if x + w > width and x:
                x, y = 0, y + line
            self.boxes.append(QRect(x, y, w, tall))
            x += w + 3
        return y + line

    def heightForWidth(self, width: int) -> int:
        return max(self._lay_out(width), theme.px(30))

    def hasHeightForWidth(self) -> bool:
        return True

    def sizeHint(self) -> QSize:
        return QSize(400, self.heightForWidth(max(self.width(), 200)))

    def resizeEvent(self, _event) -> None:
        self.setMinimumHeight(self.heightForWidth(self.width()))

    def draw(self, g: QPainter, w: int, h: int) -> None:
        if not self.pieces:
            self.write(g, self.rect(), self.message, theme.p.soft, theme.font(10), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
            return
        self._lay_out(w)
        for i, ((label, number), box) in enumerate(zip(self.pieces, self.boxes)):
            if self.shades is not None:
                face = theme.mix(theme.p.field, self.shade_color or theme.p.cyan, 0.06 + self.shades[i] * 0.8)
            else:
                face = theme.tint(i)
            g.setPen(QPen(theme.color(theme.p.ink) if i == self.selected else theme.mix(face.name(), theme.p.ink, 0.14), 2 if i == self.selected else 1))
            g.setBrush(face)
            g.drawRoundedRect(QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
            g.setPen(QPen(theme.mix(face.name(), theme.p.ink, 0.45), 1))         # the nick, which shows which way is up
            g.drawLine(box.center().x() - 4, box.bottom() - 3, box.center().x() + 4, box.bottom() - 3)
            self.write(g, box.adjusted(0, -2, 0, -2), label, theme.on(face), theme.mono(11), CENTER)
            if self.ids_shown:
                self.write(g, QRect(box.x() - 8, box.bottom() + 1, box.width() + 16, theme.px(13)), str(number), theme.p.soft,
                           theme.mono(7), CENTER)

    def _at(self, pos) -> int:
        return next((i for i, b in enumerate(self.boxes) if b.adjusted(0, 0, 2, 4).contains(pos.toPoint())), -1)

    def mouseMoveEvent(self, event) -> None:
        self.setCursor(Qt.CursorShape.PointingHandCursor if self._at(event.position()) >= 0 else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        if self.selectable:
            self.choose(self._at(event.position()))

    def keyPressEvent(self, event) -> None:
        move = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
        if self.selectable and move and self.pieces:
            self.choose(max(0, min(len(self.pieces) - 1, self.selected + move)))
        else:
            super().keyPressEvent(event)

    def choose(self, i: int) -> None:
        if 0 <= i < len(self.pieces):
            self.selected = i
            self.update()
            self.clicked.emit(i)


class Bars(Canvas):
    """Shares as horizontal bars with their names."""

    def __init__(self, rows: int = 10, color: str = ""):
        super().__init__()
        self.rows, self.color, self.items, self.marked = rows, color, [], ""
        self.setFixedHeight(theme.px(21) * rows + 2)

    def set(self, items: list[tuple[str, float]], marked: str = "") -> None:
        self.items, self.marked = items[:self.rows], marked
        self.update()

    def draw(self, g: QPainter, w: int, h: int) -> None:
        if not self.items:
            return
        step, left, right = theme.px(21), theme.px(92), theme.px(50)
        most = max(v for _, v in self.items) or 1
        for i, (name, value) in enumerate(self.items):
            y = i * step
            strong = name == self.marked
            self.write(g, QRect(0, y, left - 8, step), QFontMetricsF(theme.mono(9)).elidedText(name, Qt.TextElideMode.ElideMiddle, left - 8),
                       None, theme.mono(9, strong), RIGHT)
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(QColor(theme.p.magenta if strong else self.color or theme.p.cyan))
            g.drawRoundedRect(QRectF(left, y + 3, max(3.0, (w - left - right) * value / most), step - 7), 4, 4)
            self.write(g, QRect(w - right + 6, y, right - 6, step), f"{value:.1%}" if value >= 0.0005 else "<0.1%", theme.p.soft, theme.mono(8.5))


class LossChart(Canvas):
    """The story of a training run. Cyan: text it was taught. Magenta: text it was never shown."""

    def __init__(self):
        super().__init__(220)
        self.losses, self.evals, self.start_value, self.last = [], [], None, 1

    def set(self, losses: list, evals: list, vocab: int, last: int) -> None:
        import math

        self.losses, self.evals, self.last = losses, evals, max(last, 1)
        self.start_value = math.log(vocab) if vocab > 1 else None
        self.update()

    def draw(self, g: QPainter, w: int, h: int) -> None:
        left, top, bottom, right = theme.px(38), 10, theme.px(24), theme.px(96)
        plot = QRectF(left, top, max(10, w - left - right), max(10, h - top - bottom))
        values = [v for _, v in self.losses] + [v for e in self.evals for v in e[1:] if v is not None]
        high = max(values + [self.start_value or 1]) * 1.04
        low = max(0.0, min(values) * 0.8) if values else 0.0
        at = lambda s, v: QPointF(plot.x() + plot.width() * min(1.0, s / self.last),
                                  plot.y() + plot.height() * (high - v) / (high - low))
        g.setPen(QPen(QColor(theme.p.rule), 1))
        for i in range(5):
            v = low + (high - low) * i / 4
            y = at(0, v).y()
            g.setPen(QPen(QColor(theme.p.rule), 1))
            g.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            self.write(g, QRectF(0, y - 8, left - 6, 16), f"{v:.1f}", theme.p.soft, theme.mono(8), RIGHT)
        self.write(g, QRectF(plot.x(), plot.bottom() + 4, 60, 16), "0", theme.p.soft, theme.mono(8))
        self.write(g, QRectF(plot.right() - 80, plot.bottom() + 4, 80, 16), f"{self.last}", theme.p.soft, theme.mono(8), RIGHT)
        if self.start_value:
            y = at(0, self.start_value).y()
            g.setPen(QPen(QColor(theme.p.soft), 1, Qt.PenStyle.DashLine))
            g.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            self.write(g, QRectF(plot.right() + 6, y - 8, right, 16), L("hiç bilmeyen", "knows nothing"), theme.p.soft, theme.font(8.5))
        if not self.losses and not self.evals:
            words = QRectF(plot.x() + 4, plot.center().y() - 24, plot.width() + right - 8, 48)
            g.fillRect(words, QColor(theme.p.sheet))
            self.write(g, words, L("Eğitim başlayınca kayıp burada çizilir.", "The loss is drawn here once training starts."),
                       theme.p.soft, theme.font(10), CENTER | Qt.TextFlag.TextWordWrap)
            return
        if len(self.losses) > 1:
            shown = self.losses[::max(1, len(self.losses) // 800)]
            g.setPen(QPen(theme.color(theme.p.cyan, 0.28), 1))
            g.drawPolyline(QPolygonF([at(s, v) for s, v in shown]))
            reach = max(1, len(shown) // 60)                  # each point is the mean of its neighbours on both sides
            smooth = []
            for i, (s, _) in enumerate(shown):
                near = shown[max(0, i - min(i, reach)):i + min(i, reach) + 1]
                smooth.append(at(s, sum(v for _, v in near) / len(near)))
            under = QPolygonF([QPointF(smooth[0].x(), plot.bottom()), *smooth, QPointF(smooth[-1].x(), plot.bottom())])
            wash = QLinearGradient(0, plot.top(), 0, plot.bottom())
            wash.setColorAt(0, theme.color(theme.p.cyan, 0.35))
            wash.setColorAt(1, theme.color(theme.p.cyan, 0.02))
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(wash)
            g.drawPolygon(under)
            g.setBrush(Qt.BrushStyle.NoBrush)
            g.setPen(QPen(QColor(theme.p.cyan), 2.6))
            g.drawPolyline(QPolygonF(smooth))
        hidden = [(e[0], e[2]) for e in self.evals if e[2] is not None]
        if hidden:
            g.setPen(QPen(QColor(theme.p.magenta), 2.2))
            points = [at(*x) for x in hidden]
            g.drawPolyline(QPolygonF(points))
            g.setBrush(QColor(theme.p.magenta))
            for q in points:
                g.drawEllipse(q, 2.4, 2.4)
        ends = []
        if self.evals:
            ends.append((self.evals[-1][1], theme.p.cyan, L("öğretilen", "taught")))
            if self.evals[-1][2] is not None:
                ends.append((self.evals[-1][2], theme.p.magenta, L("gösterilmeyen", "not shown")))
        elif self.losses:
            ends.append((self.losses[-1][1], theme.p.cyan, L("öğretilen", "taught")))
        last_y = None
        for v, c, name in sorted(ends, reverse=True):
            y = at(0, v).y()
            if last_y is not None and y - last_y < theme.px(28):
                y = last_y + theme.px(28)
            last_y = y
            y = min(y, h - theme.px(16) - (theme.px(28) if len(ends) > 1 and v == max(e[0] for e in ends) else 0))
            self.write(g, QRectF(plot.right() + 6, y - 15, right, 16), f"{v:.3f}", c, theme.mono(9.5, True))
            self.write(g, QRectF(plot.right() + 6, y - 1, right, 15), name, theme.p.soft, theme.font(8.5))


def arrow(g: QPainter, a: QPointF, b: QPointF, color: str | None = None, width: float = 1.4) -> None:
    from math import atan2, cos, sin

    g.setPen(QPen(QColor(color or theme.p.soft), width))
    g.drawLine(a, b)
    t = atan2(b.y() - a.y(), b.x() - a.x())
    path = QPainterPath(b)
    for turn in (2.7, -2.7):
        path.lineTo(b.x() + 7 * cos(t + turn), b.y() + 7 * sin(t + turn))
    g.fillPath(path, QColor(color or theme.p.soft))
