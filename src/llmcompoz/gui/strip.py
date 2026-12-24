"""The stage strip: the model being made, as five small live pictures from text to written line."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF

from ..core.paths import L, human_bytes, human_count
from . import theme
from .widgets import Canvas

STAGES = ("text", "tokens", "network", "training", "write")


def stage_names() -> dict[str, str]:
    return {"text": L("Metin", "Text"), "tokens": L("Token", "Tokens"), "network": L("Ağ", "Network"),
            "training": L("Eğitim", "Training"), "write": L("Yazdır", "Write")}


class Strip(Canvas):
    go = Signal(str)

    def __init__(self, state):
        super().__init__()
        self.state, self.current, self.over = state, "text", ""
        self.setFixedHeight(theme.px(74))
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(L("Aşamalar", "Stages"))
        self.pieces: list[str] = []
        self._for = None
        state.project_changed.connect(self.update)
        state.training.news.connect(self.update)

    def _cells(self) -> dict[str, QRectF]:
        w = self.width() / len(STAGES)
        return {s: QRectF(i * w, 0, w, self.height()) for i, s in enumerate(STAGES)}

    def _caption(self, stage: str) -> str:
        p = self.state.project
        if stage == "text":
            return human_bytes(len(p.text.encode())) if p.text else L("yok", "none")
        if stage == "tokens":
            return L(f"{p.tokenizer.vocab_size} parça", f"{p.tokenizer.vocab_size} pieces") if p.tokenizer else L("bekliyor", "waiting")
        if stage == "network":
            return L(f"{human_count(p.config.n_params())} parametre", f"{human_count(p.config.n_params())} parameters")
        if stage == "training":
            return L(f"{p.losses[-1][0]} adım", f"{p.losses[-1][0]} steps") if p.losses else L("bekliyor", "waiting")
        return L("hazır", "ready") if p.trained else L("bekliyor", "waiting")

    def draw(self, g: QPainter, w: int, h: int) -> None:
        names, p = stage_names(), self.state.project
        g.fillRect(QRectF(0, h - 1, w, 1), QColor(theme.p.rule))
        for i, (stage, cell) in enumerate(self._cells().items()):
            here = stage == self.current
            if here or stage == self.over:
                g.fillRect(cell.adjusted(0, 0, 0, -1), QColor(theme.p.sheet) if here else theme.color(theme.p.sheet, 0.55))
            if here:
                g.fillRect(QRectF(cell.x(), 0, cell.width(), 3), QColor(theme.p.cyan))
            if i:
                g.fillRect(QRectF(cell.x(), 0, 1, h), QColor(theme.p.rule))
            inner = cell.adjusted(theme.px(14), 0, -theme.px(10), 0)
            words = max(QFontMetricsF(theme.font(10, True)).horizontalAdvance(names[stage]),
                        QFontMetricsF(theme.font(8.5)).horizontalAdvance(self._caption(stage))) + 6
            self.write(g, QRectF(inner.x(), h / 2 - theme.px(20), words, theme.px(20)), names[stage], None, theme.font(10, here))
            self.write(g, QRectF(inner.x(), h / 2, words, theme.px(17)), self._caption(stage), theme.p.soft, theme.font(8.5))
            left = inner.x() + words + theme.px(12)
            art = QRectF(left, theme.px(16), min(inner.right() - left, theme.px(120)), h - theme.px(32))
            if art.width() > 26:
                g.save()
                g.setClipRect(art)
                getattr(self, "_" + stage)(g, art, p)
                g.restore()

    def _text(self, g, r, p) -> None:
        g.setPen(QPen(QColor(theme.p.soft), 1.6))
        y = r.y() + 4
        for line in p.text[:400].split("\n"):
            x = r.x()
            for word in line.split():
                step = len(word) * 2.6
                if x + step > r.right():
                    x, y = r.x(), y + 6
                if y > r.bottom() - 2:
                    return
                g.drawLine(QPointF(x, y), QPointF(x + step, y))
                x += step + 3.2
            y += 6

    def _tokens(self, g, r, p) -> None:
        if p.tokenizer is None:
            g.setPen(QPen(QColor(theme.p.rule), 1, Qt.PenStyle.DashLine))
            for i in range(5):
                g.drawRect(QRectF(r.x() + i * 21 + 0.5, r.center().y() - 9.5, 17, 19))
            return
        if self._for is not p.tokenizer:
            self._for = p.tokenizer
            self.pieces = [p.tokenizer.label(t) for t in p.tokenizer.encode(p.text[:80])[:12]]
        fm, x = QFontMetricsF(theme.mono(8)), r.x()
        for piece in self.pieces:
            wide = fm.horizontalAdvance(piece) + 7
            if x + wide > r.right():
                break
            face = theme.tint(self.pieces.index(piece))
            box = QRectF(x + 0.5, r.center().y() - 9.5, wide, 19)
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(face)
            g.drawRoundedRect(box, 4, 4)
            self.write(g, box, piece, theme.on(face), theme.mono(8), Qt.AlignmentFlag.AlignCenter)
            x += wide + 2

    def _network(self, g, r, p) -> None:
        n = min(p.config.n_layer, 16)
        wide = max(3.0, min(10.0, (r.width() - 6) / n - 3))
        tall = r.height() * min(1.0, 0.35 + p.config.n_embd / 600)
        g.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            x, y = r.x() + i * (wide + 3), r.center().y() - tall / 2
            parts = p.config.parts()
            share = parts["attention"] / max(1, parts["attention"] + parts["mlp"])
            g.fillRect(QRectF(x, y, wide, tall * share), QColor(theme.p.cyan))
            g.fillRect(QRectF(x, y + tall * share + 1, wide, tall * (1 - share) - 1), QColor(theme.p.violet))

    def _training(self, g, r, p) -> None:
        if len(p.losses) < 2:
            g.setPen(QPen(QColor(theme.p.rule), 1, Qt.PenStyle.DashLine))
            g.drawLine(r.bottomLeft(), r.bottomRight())
            return
        points = p.losses[::max(1, len(p.losses) // 80)]
        high, low = max(v for _, v in points), min(v for _, v in points)
        last = max(self.state.training.target if self.state.training.running else 0, points[-1][0])
        g.setPen(QPen(QColor(theme.p.cyan), 1.8))
        g.drawPolyline(QPolygonF([QPointF(r.x() + r.width() * s / last, r.y() + 2 + (r.height() - 4) * (high - v) / ((high - low) or 1))
                                  for s, v in points]))

    def _write(self, g, r, p) -> None:
        words = next((t for _, t in reversed(p.samples) if t.strip()), "")
        if words:
            flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap
            self.write(g, r, words[:36].replace("\n", " "), theme.p.ink, theme.font(8), flags)

    def mouseMoveEvent(self, event) -> None:
        over = next((s for s, c in self._cells().items() if c.contains(event.position())), "")
        if over != self.over:
            self.over = over
            self.update()

    def leaveEvent(self, _event) -> None:
        self.over = ""
        self.update()

    def mousePressEvent(self, _event) -> None:
        if self.over:
            self.go.emit(self.over)


class Pipeline(Canvas):
    """The same road, large, for the first page: a sentence becomes tokens, numbers, attention and the next word."""

    def __init__(self):
        super().__init__(262)
        self.setMaximumHeight(theme.px(262))

    def draw(self, g: QPainter, w: int, h: int) -> None:
        from PySide6.QtGui import QLinearGradient, QPainterPath

        n = theme.THEMES["night"]                         # this picture is always on a deep ground
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(0, 0, w, h), 14, 14)
        ground = QLinearGradient(0, 0, w, h)
        ground.setColorAt(0, QColor(theme.p.side))
        ground.setColorAt(1, theme.mix(theme.p.side, theme.p.accent, 0.62))
        g.fillPath(frame, ground)
        pad = theme.px(26)
        pieces = L("Bir|␣gün|␣Elif|␣bahçe|de|␣bir", "One|␣day|,|␣Lily|␣found|␣a").split("|")
        ends = L([("␣top", .46), ("␣kedi", .27), ("␣anahtar", .14), ("␣kuş", .08)],
                 [("␣ball", .46), ("␣cat", .27), ("␣key", .14), ("␣bird", .08)])
        hues = [n.cyan, n.magenta, n.yellow, n.green, n.violet]
        f = theme.mono(16, True)
        fm = QFontMetricsF(f)
        right = theme.px(225)
        natural = sum(fm.horizontalAdvance(x) + theme.px(22) for x in pieces) + theme.px(6) * (len(pieces) - 1)
        squeeze = min(1.0, max(0.55, (w - 2 * pad - right - theme.px(40)) / natural))
        y, tall, x = h - pad - theme.px(46), theme.px(46), float(pad)
        centres = []
        for i, piece in enumerate(pieces):
            wide = (fm.horizontalAdvance(piece) + theme.px(22)) * squeeze
            box = QRectF(x, y, wide, tall)
            g.setPen(Qt.PenStyle.NoPen)
            face = QColor(hues[i % 5])
            g.setBrush(face)
            g.drawRoundedRect(box, 7, 7)
            self.write(g, box, piece, "#0B1022", f, Qt.AlignmentFlag.AlignCenter)
            centres.append(box.center().x())
            x += wide + theme.px(6)
        # who the last token looks at: the thicker the line, the more
        looks = [.08, .06, .5, .3, .1, .22]
        g.setBrush(Qt.BrushStyle.NoBrush)
        end = centres[-1]
        for i, (cx, share) in enumerate(zip(centres, looks)):
            if cx == end:
                continue
            rise = theme.px(40) + (end - cx) / max(1.0, end - centres[0]) * (y - theme.px(56)) * 1.2
            path = QPainterPath(QPointF(end, y - 4))
            path.cubicTo(QPointF(end, y - rise), QPointF(cx, y - rise), QPointF(cx, y - 4))
            line = QLinearGradient(cx, 0, end, 0)
            line.setColorAt(0, theme.color(hues[i % 5], 0.45 + share))
            line.setColorAt(1, theme.color(n.cyan, 0.45 + share))
            g.setPen(QPen(line, 1.5 + share * 13, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            g.drawPath(path)
        # and what may come next
        bx, step = w - pad - right + theme.px(10), theme.px(40)
        top = y + tall - step * len(ends) + 6
        for i, (word, share) in enumerate(ends):
            yy = top + i * step
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(QColor(255, 255, 255, 34))
            g.drawRoundedRect(QRectF(bx, yy + step - 13, right - theme.px(10), 6), 3, 3)
            g.setBrush(QColor(hues[(i + 1) % 5]))
            g.drawRoundedRect(QRectF(bx, yy + step - 13, (right - theme.px(10)) * share / 0.5, 6), 3, 3)
            self.write(g, QRectF(bx, yy, theme.px(140), step - 14), word, "#FFFFFF", theme.mono(12, not i))
            self.write(g, QRectF(bx, yy, right - theme.px(10), step - 14), f"{share:.0%}", "#C9D2F2", theme.mono(9.5),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
