"""Small moving pictures for the lessons. None of them needs a model or PyTorch: the arithmetic is right here."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QLineEdit, QWidget

from ..core.paths import L, human_bytes
from . import theme
from .widgets import CENTER, LEFT, RIGHT, Bars, Canvas, Choice, Dial, Sorts, button, column, row, text


class Next(QWidget):
    """Write a sentence by throwing the dice yourself. The odds are counts of what follows what in a tiny text."""

    TEXT = ("kedi süt içti . kedi uyudu . küçük kedi süt içti . küçük köpek koştu . köpek su içti . küçük kedi topu buldu . "
            "köpek topu buldu . kedi topu sevdi . köpek uyudu .",
            "the cat drank milk . the cat slept . a small cat drank milk . a small dog ran . the dog drank water . the small cat found a ball . "
            "the dog found the ball . the cat loved the ball . the dog slept .")

    def __init__(self):
        super().__init__()
        words = L(*self.TEXT).split()
        self.follow: dict[str, dict[str, int]] = {}
        for a, b in zip(["."] + words, words):
            self.follow.setdefault(a, {})[b] = self.follow.setdefault(a, {}).get(b, 0) + 1
        self.line, self.bars = Sorts(ids=False), Bars(6)
        self.said = text("", "small")
        self.setLayout(column(text(L("Bu minik model 9 cümle okudu ve hangi kelimenin hangisinden sonra geldiğini saydı.",
                                     "This tiny model read 9 sentences and counted which word follows which."), "soft"),
                              self.line, self.bars, row(button(L("Zarı at", "Throw the die"), self.throw), button(L("Baştan", "Start over"), self.reset), self.said, None), spacing=10))
        self.reset()

    def reset(self) -> None:
        self.words = []
        self._show()

    def _odds(self) -> list[tuple[str, float]]:
        now = self.follow[self.words[-1] if self.words else "."]
        total = sum(now.values())
        return sorted(((w, n / total) for w, n in now.items()), key=lambda x: -x[1])

    def throw(self) -> None:
        import random

        if len(self.words) > 24:
            self.words = []
        names, shares = zip(*self._odds())
        self.words.append(random.choices(names, shares)[0])
        self._show()

    def _show(self) -> None:
        self.line.set([(w, 0) for w in self.words] or [("…", 0)])
        self.bars.set(self._odds())
        self.said.setText(L("Yalnızca bir önceki kelimeye bakıyor. Transformer hepsine bakar.", "It looks at one word back only. A transformer looks at them all."))


class Pieces(QWidget):
    def __init__(self):
        super().__init__()
        from ..core.tokenizer import BPETokenizer

        self.tok = BPETokenizer()
        words = L("gel geldi geldim geliyor geliyorum git gitti gittim gidiyor gidiyorum kedi kediler köpek köpekler ev evler evde ",
                  "walk walked walking walks talk talked talking talks low lower lowest new newer newest cat cats dog dogs ") * 6
        self.tok.train(words, 257 + 45)
        self.line = QLineEdit(L("gelecek kediler evde gidiyor", "the newest dogs talked low"))
        self.line.setFont(theme.mono(11))
        self.sorts = Sorts()
        n = len(self.tok.merges)
        self.dial = Dial(L("Öğrenilen birleştirme", "Merges learned"), list(range(n + 1)), 0)
        self.said = text("", "soft")
        self.line.textChanged.connect(lambda _t: self._show())
        self.dial.changed.connect(lambda _v: self._show())
        self.setLayout(column(self.line, self.sorts, self.dial, self.said, spacing=10))
        self._show()

    def _show(self) -> None:
        ids = self.tok.encode_at(self.line.text(), self.dial.value)
        self.sorts.set([(self.tok.label(i), i) for i in ids])
        k = self.dial.value
        self.said.setText(L("Sürgüyü ilerlet: her adımda en sık ikili tek parça olur.", "Move the slider: at each step the most frequent pair becomes one piece.") if not k else
                          L(f"{k}. adımda “{self.tok.label(256 + k)}” öğrenildi. Şimdi {len(ids)} token.", f"Merge {k} made “{self.tok.label(256 + k)}”. Now {len(ids)} tokens."))


class RopePicture(Canvas):
    def __init__(self):
        super().__init__(170)
        self.a, self.b = 3, 7

    def draw(self, g, w, h) -> None:
        n, size = 4, min(w / 4 - 16, h - 40)
        for i in range(n):
            speed = 1.0 / (6 ** i)
            c = QPointF(w * (i + .5) / n, size / 2 + 6)
            g.setBrush(QColor(theme.p.sheet))
            g.setPen(QPen(QColor(theme.p.rule), 1))
            g.drawEllipse(c, size / 2, size / 2)
            low, high = sorted((self.a, self.b))
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(theme.color(theme.p.yellow, 0.45))
            turn = (high - low) * speed
            g.drawPie(QRectF(c.x() - size / 2, c.y() - size / 2, size, size), int((90 - math.degrees(high * speed)) * 16), int(min(360, math.degrees(turn)) * 16))
            for pos, ink in ((self.a, theme.p.cyan), (self.b, theme.p.magenta)):
                t = pos * speed - math.pi / 2
                g.setPen(QPen(QColor(ink), 3))
                g.drawLine(c, QPointF(c.x() + math.cos(t) * size / 2 * .92, c.y() + math.sin(t) * size / 2 * .92))
            self.write(g, QRectF(c.x() - 80, size + 12, 160, 18), [L("çok hızlı", "very fast"), L("hızlı", "fast"), L("yavaş", "slow"), L("çok yavaş", "very slow")][i],
                       theme.p.soft, theme.font(9), CENTER)


class Rope(QWidget):
    def __init__(self):
        super().__init__()
        self.picture = RopePicture()
        a, b = Dial(L("Mavi token'ın yeri", "Place of the blue token"), list(range(41)), 3), Dial(L("Pembe token'ın yeri", "Place of the pink token"), list(range(41)), 7)
        a.changed.connect(lambda v: self._move("a", v))
        b.changed.connect(lambda v: self._move("b", v))
        both = button("", lambda: (a.slider.setValue(min(40, a.slider.value() + 1)), b.slider.setValue(min(40, b.slider.value() + 1))))
        both.setText(L("İkisini birden bir ileri al", "Move both one step on"))
        self.setLayout(column(self.picture, row(a, b, spacing=24), row(both, None),
                              text(L("Her daire vektörün bir sayı ikilisidir. İkisini birlikte ilerlet: aradaki sarı açı değişmez. Dikkat yalnızca bu açıyı görür.",
                                     "Each circle is a pair of the vector's numbers. Move both together: the yellow angle between them stays. That angle is all attention sees."), "soft"), spacing=10))

    def _move(self, which: str, v: int) -> None:
        setattr(self.picture, which, v)
        self.picture.update()


class AttentionStep(QWidget):
    """Attention worked out with numbers small enough to follow."""

    WORDS = (["Elif", "topu", "buldu", "ve", "onu", "attı"], ["Lily", "found", "a", "ball", "and", "it"])
    # what each word offers (K) and looks for (Q): [is a person, is a thing, is an action]
    KEYS = ([[2, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, 0], [.3, .8, 0], [0, 0, 2]], [[2, 0, 0], [0, 0, 2], [0, .2, 0], [0, 2, 0], [0, 0, 0], [.2, .8, 0]])
    ASKS = ([[.5, 0, 0], [.6, .6, 0], [1.4, 1.2, 0], [0, 0, 1], [0, 2, 0], [1.5, 1.5, 0]], [[.5, 0, 0], [1.6, 0, 0], [0, 0, 1], [0, .4, 1], [0, 0, 1], [0, 2, 0]])

    def __init__(self):
        super().__init__()
        i = 0 if L("t", "e") == "t" else 1
        self.words, self.keys, self.asks = self.WORDS[i], self.KEYS[i], self.ASKS[i]
        self.sorts, self.bars = Sorts(ids=False, selectable=True), Bars(6)
        self.sorts.set([(w, 0) for w in self.words], [0] * len(self.words))
        self.sorts.clicked.connect(self._show)
        self.scaled = Choice([(True, L("√d ile böl", "Divide by √d")), (False, L("bölme", "do not"))])
        self.scaled.changed.connect(lambda _v: self._show(self.sorts.selected))
        self.said = text("", "soft")
        self.setLayout(column(text(L("Bir kelimeye tıkla: sorgusu, kendinden öncekilerin anahtarlarıyla karşılaştırılır.",
                                     "Click a word: its query is compared with the keys of those before it."), "soft"), self.sorts, self.said, self.bars, row(self.scaled, None), spacing=10))
        self.sorts.choose(4 if i == 0 else 5)

    def _show(self, i: int) -> None:
        q = self.asks[i]
        k = math.sqrt(3) if self.scaled.value else 0.5
        scores = [sum(a * b for a, b in zip(q, self.keys[j])) for j in range(i + 1)]
        e = [math.exp(s / k) for s in scores]
        shares = [x / sum(e) for x in e]
        self.said.setText(L(f"“{self.words[i]}” sorgusu {q}. Puanlar: ", f"The query of “{self.words[i]}” is {q}. Scores: ") + ", ".join(f"{s:.1f}" for s in scores))
        self.bars.set(list(zip(self.words[:i + 1], shares)))
        self.sorts.shades = [*shares, *[0] * (len(self.words) - i - 1)]
        self.sorts.shade_color = theme.p.cyan
        self.sorts.update()


class KV(QWidget):
    MODELS = [("Qwen3 0.6B", 28, 16, 8, 128), ("Llama 3.2 3B", 28, 24, 8, 128), ("Qwen3 8B", 36, 32, 8, 128), ("Llama 3.1 70B", 80, 64, 8, 128)]

    def __init__(self):
        super().__init__()
        self.model = Choice([(m, m[0]) for m in self.MODELS])
        self.length = Dial(L("Konuşma uzunluğu", "Length of the conversation"), [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072], 8192, "", lambda v: f"{v} " + L("token", "tokens"))
        self.shared, self.classic = text("", "figure", False), text("", "figure", False)
        self.model.changed.connect(lambda _v: self._show())
        self.length.changed.connect(lambda _v: self._show())
        self.setLayout(column(row(self.model, None), self.length,
                              row(column(self.shared, text(L("bu modelin önbelleği", "this model's cache"), "small"), spacing=0),
                                  column(self.classic, text(L("her sorgunun kendi anahtarı olsaydı", "if every query had its own key"), "small"), spacing=0), None, spacing=40), spacing=12))
        self._show()

    def _show(self) -> None:
        _n, layers, heads, kv, size = self.model.value
        t = self.length.value
        self.shared.setText(human_bytes(2 * layers * t * kv * size * 2))
        self.classic.setText(human_bytes(2 * layers * t * heads * size * 2))


class Curve(Canvas):
    """A few functions on one pair of axes."""

    def __init__(self, functions, x=(-5, 5), y=(-1.5, 5), height=200):
        super().__init__(height)
        self.functions, self.xs, self.ys, self.mark = functions, x, y, None

    def at(self, x: float, y: float) -> QPointF:
        (a, b), (c, d) = self.xs, self.ys
        return QPointF(8 + (self.width() - 16) * (x - a) / (b - a), 6 + (self.height() - 12) * (d - y) / (d - c))

    def draw(self, g, w, h) -> None:
        g.setPen(QPen(QColor(theme.p.rule), 1))
        g.drawLine(self.at(self.xs[0], 0), self.at(self.xs[1], 0))
        g.drawLine(self.at(0, self.ys[0]), self.at(0, self.ys[1]))
        for i, (name, f, ink) in enumerate(self.functions):
            path, n = QPainterPath(), 160
            for k in range(n + 1):
                x = self.xs[0] + (self.xs[1] - self.xs[0]) * k / n
                y = max(self.ys[0] - 1, min(self.ys[1] + 1, f(x)))
                path.lineTo(self.at(x, y)) if k else path.moveTo(self.at(x, y))
            g.setPen(QPen(QColor(ink), 2.4))
            g.setBrush(Qt.BrushStyle.NoBrush)
            g.drawPath(path)
            self.write(g, QRectF(14, 8 + i * 19, 200, 18), name, ink, theme.font(10, True))
        if self.mark:
            x, y, words = self.mark
            q = self.at(x, y)
            g.setBrush(QColor(theme.p.magenta))
            g.setPen(Qt.PenStyle.NoPen)
            g.drawEllipse(q, 5, 5)
            right = q.x() > w * 0.6
            self.write(g, QRectF(q.x() - 210 if right else q.x() + 10, q.y() - 24, 200, 18), words, None, theme.mono(9.5, True), RIGHT if right else LEFT)


class Gates(QWidget):
    def __init__(self):
        super().__init__()
        gelu = lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2)))
        silu = lambda x: x / (1 + math.exp(-x))
        self.setLayout(column(Curve([("ReLU", lambda x: max(0.0, x), theme.p.soft), ("GELU", gelu, theme.p.cyan), ("SiLU", silu, theme.p.magenta)]),
                              text(L("Üçü de aynı fikir: küçükleri söndür, büyükleri geçir. Yuvarlak dönüş, öğrenmenin sıfır civarında durmasını önler.",
                                     "All three are one idea: put out the small, let the large pass. The round turn keeps learning from stopping around zero."), "soft"), spacing=10))


class LossDemo(QWidget):
    def __init__(self):
        super().__init__()
        self.curve = Curve([("−log P", lambda p: -math.log(max(p, 1e-6)), theme.p.cyan)], (0, 1), (0, 7), 190)
        self.dial = Dial(L("Doğru token'a verdiği olasılık", "The chance it gave the right token"), [round(i / 1000, 3) for i in (1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 950, 990)],
                         0.2, "", lambda v: f"{v:.1%}")
        self.dial.changed.connect(lambda _v: self._show())
        self.said = text("", "soft")
        self.setLayout(column(self.curve, self.dial, self.said, spacing=10))
        self._show()

    def _show(self) -> None:
        p = self.dial.value
        loss = -math.log(p)
        self.curve.mark = (p, loss, f"{loss:.2f}")
        self.curve.update()
        self.said.setText(L(f"Kayıp {loss:.2f}. Model sanki eşit olasılıklı {1 / p:.0f} seçenek arasında kalmış gibi.", f"The loss is {loss:.2f}: as if the model wavered between {1 / p:.0f} equal options."))


class Descent(QWidget):
    """A ball rolling down one dimension of a loss."""

    @staticmethod
    def f(x):
        return 0.12 * x * x + 0.55 * math.sin(1.7 * x) + 0.8

    def __init__(self):
        super().__init__()
        self.curve = Curve([(L("kayıp", "loss"), self.f, theme.p.cyan)], (-5, 5), (0, 4.4), 200)
        self.rate = Dial(L("Öğrenme hızı", "Learning rate"), [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.0, 6.0], 0.2, "", lambda v: f"{v:g}")
        self.said = text("", "soft")
        self.go = button(L("Bırak", "Let go"), self.start)
        self.timer = QTimer(self, interval=110)
        self.timer.timeout.connect(self._step)
        self.setLayout(column(self.curve, self.rate, row(self.go, self.said, None, spacing=14), spacing=10))
        self.x, self.n = 4.4, 0
        self._show()

    def start(self) -> None:
        self.x, self.n = 4.4, 0
        self.timer.start()

    def _step(self) -> None:
        slope = (self.f(self.x + 1e-4) - self.f(self.x - 1e-4)) / 2e-4
        move = self.rate.value * slope
        self.x -= move
        self.n += 1
        if abs(self.x) > 30 or self.n >= 60 or abs(move) < 2e-3:
            self.timer.stop()
        self._show()

    def _show(self) -> None:
        shown = max(-4.9, min(4.9, self.x))
        self.curve.mark = (shown, min(4.3, self.f(shown)), "")
        self.curve.update()
        best = self.f(-0.84)
        now = self.f(self.x)
        if self.n == 0:
            words = L("Küçük bir hızla bırak, sonra çok büyük bir hızla dene.", "Let go with a small rate, then try a very large one.")
        elif self.timer.isActive():
            words = L(f"{self.n}. adım, kayıp {now:.2f}", f"Step {self.n}, loss {now:.2f}")
        elif abs(self.x) > 5 or self.n >= 60 and now > best + 0.3:
            words = L("Adımlar fazla büyük; çukurların üstünden atlıyor.", "The steps are too large; it jumps over the valleys.") if self.rate.value > 0.5 else \
                L("Çok yavaş: 60 adımda dibe varamadı.", "Too slow: 60 steps were not enough.")
        elif now > best + 0.1:
            words = L("Yandaki sığ çukurda takıldı. Biraz daha hızlı dene.", "Stuck in the shallow valley next door. Try a little faster.")
        else:
            words = L(f"En derin çukuru {self.n} adımda buldu.", f"It found the deepest valley in {self.n} steps.")
        self.said.setText(words)


class SamplingDemo(QWidget):
    def __init__(self):
        super().__init__()
        self.words = L("mavi|bulutlu|güzel|gri|açık|yüksek|soğuk|peynir", "blue|cloudy|lovely|grey|clear|high|cold|cheese").split("|")
        self.scores = [3.2, 2.7, 2.2, 1.9, 1.6, 0.7, 0.3, -1.2]
        self.bars = Bars(8)
        self.t = Dial(L("Sıcaklık", "Temperature"), [round(i * .1, 1) for i in range(31)], 1.0, "", lambda v: f"{v:.1f}")
        self.p = Dial("Top-p", [round(i * .05, 2) for i in range(2, 21)], 1.0, "", lambda v: f"{v:.2f}")
        for d in (self.t, self.p):
            d.changed.connect(lambda _v: self._show())
        self.setLayout(column(text(L("“Gökyüzü bugün çok …”", "“The sky today is …”"), "head"), self.bars, row(self.t, self.p, spacing=24), spacing=10))
        self._show()

    def _show(self) -> None:
        t = self.t.value
        if t == 0:
            shares = [1.0] + [0.0] * 7
        else:
            top = max(self.scores)
            e = [math.exp((s - top) / t) for s in self.scores]
            shares = [x / sum(e) for x in e]
        total, kept = 0.0, []
        for s in shares:
            kept.append(s if total < self.p.value - 1e-9 else 0.0)
            total += s
        self.bars.set([(w, s / sum(kept)) for w, s in zip(self.words, kept)])


class QuantPicture(Canvas):
    def __init__(self):
        super().__init__(170)
        self.bits = 4
        self.wave = [0.9 * math.sin(i * 0.9) * math.cos(i * 0.31 + 1) + 0.25 * math.sin(i * 2.7) for i in range(32)]

    def rounded(self) -> list[float]:
        low, high = min(self.wave), max(self.wave)
        step = (high - low) / (2 ** self.bits - 1)
        return [low + round((v - low) / step) * step for v in self.wave]

    def draw(self, g, w, h) -> None:
        near, n = self.rounded(), len(self.wave)
        y = lambda v: h / 2 - v * h * 0.42
        if self.bits <= 5:
            low, high = min(self.wave), max(self.wave)
            g.setPen(QPen(theme.color(theme.p.rule, 0.8), 1))
            for i in range(2 ** self.bits):
                yy = y(low + (high - low) * i / (2 ** self.bits - 1))
                g.drawLine(QPointF(0, yy), QPointF(w, yy))
        step = w / n
        for i, (a, b) in enumerate(zip(self.wave, near)):
            x = step * (i + .5)
            g.setPen(QPen(QColor(theme.p.magenta), 3))
            g.drawLine(QPointF(x, y(a)), QPointF(x, y(b)))
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(QColor(theme.p.soft))
            g.drawEllipse(QPointF(x, y(a)), 3, 3)
            g.setBrush(QColor(theme.p.cyan))
            g.drawRect(QRectF(x - 4, y(b) - 4, 8, 8))


class Quant(QWidget):
    def __init__(self):
        super().__init__()
        self.picture = QuantPicture()
        self.dial = Dial(L("Sayı başına bit", "Bits per number"), [1, 2, 3, 4, 5, 6, 8], 4)
        self.dial.changed.connect(self._show)
        self.said = text("", "soft")
        self.setLayout(column(self.picture, self.dial, self.said, spacing=10))
        self._show(4)

    def _show(self, bits: int) -> None:
        self.picture.bits = bits
        self.picture.update()
        size = 4e9 * (bits + 0.5) / 8
        error = math.sqrt(sum((a - b) ** 2 for a, b in zip(self.picture.wave, self.picture.rounded())) / 32) / math.sqrt(sum(a * a for a in self.picture.wave) / 32)
        self.said.setText(L(f"Gri noktalar gerçek ağırlıklar, kareler saklananlar. Ortalama hata %{error * 100:.1f}. 4 milyar parametreli bir model {human_bytes(size)} tutar.",
                            f"Grey dots are the real weights, squares what is stored. Average error {error * 100:.1f}%. A model of 4 billion parameters takes {human_bytes(size)}."))


class LoraPicture(Canvas):
    def __init__(self):
        super().__init__(190)
        self.rank = 4

    def draw(self, g, w, h) -> None:
        side, thin = h - 40, max(3.0, (h - 40) * self.rank / 64)
        x = 4.0
        g.setPen(Qt.PenStyle.NoPen)

        def sheet(x, y, wide, tall, color, name):
            g.setBrush(theme.color(color, 0.9))
            g.setPen(Qt.PenStyle.NoPen)
            g.drawRoundedRect(QRectF(x, y, wide, tall), 5, 5)
            self.write(g, QRectF(x - 40, h - 30, wide + 80, 20), name, None, theme.font(9.5), CENTER)

        def sign(x, s):
            self.write(g, QRectF(x, 0, 34, side), s, theme.p.soft, theme.font(15, True), CENTER)

        sheet(x, 4, side, side, theme.p.rule, L("W, donmuş", "W, frozen"))
        x += side
        sign(x, "+")
        x += 34
        sheet(x, 4, thin, side, theme.p.magenta, "B")
        x += thin
        sign(x, "·")
        x += 34
        sheet(x, 4, side, thin, theme.p.cyan, "A")


class Lora(QWidget):
    def __init__(self):
        super().__init__()
        self.picture = LoraPicture()
        self.rank = Dial(L("Derece (r)", "Rank (r)"), [1, 2, 4, 8, 16, 32, 64], 4)
        self.rank.changed.connect(self._show)
        self.said = text("", "soft")
        self.setLayout(column(self.picture, self.rank, self.said, spacing=10))
        self._show(4)

    def _show(self, r: int) -> None:
        self.picture.rank = r
        self.picture.update()
        d = 1024
        share = 2 * r / d
        self.said.setText(L(f"1024 × 1024'lük bir tabloda 1 048 576 sayı var. Derece {r} ile yalnızca {2 * r * d:,} sayı öğrenir: %{share * 100:.1f}.",
                            f"A table of 1024 × 1024 holds 1,048,576 numbers. With rank {r} only {2 * r * d:,} learn: {share * 100:.1f}%."))


DEMOS = {"lora": Lora, "next": Next, "tokens": Pieces, "rope": Rope, "attention": AttentionStep, "kv": KV, "gates": Gates, "loss": LossDemo, "descent": Descent,
         "sampling": SamplingDemo, "quant": Quant}
