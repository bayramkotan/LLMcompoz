"""Text, tokens, network: the design of a model, before any training."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QTableWidget, QTableWidgetItem)

from ...core.config import ModelConfig
from ...core.corpora import CORPORA, corpus
from ...core.paths import L, human_bytes, human_count
from ...core.tokenizer import train_tokenizer
from .. import theme
from ..dialogs import tell
from ..widgets import CENTER, LEFT, Canvas, Choice, Dial, Figure, Sorts, arrow, button, card, column, hold, row, say, text
from .base import Page

MAX_TEXT = 50 << 20


class Letters(Canvas):
    """How often each character is used: the first pattern a network discovers."""

    def __init__(self):
        super().__init__(96)
        self.setFixedHeight(theme.px(96))
        self.counts: list[tuple[str, int]] = []

    def set(self, words: str) -> None:
        self.counts = Counter(words[:2_000_000]).most_common(40)
        self.update()

    def draw(self, g, w, h) -> None:
        if not self.counts:
            return
        n = min(len(self.counts), max(1, w // theme.px(17)))
        step, most, base = w / n, self.counts[0][1], h - theme.px(17)
        for i, (ch, count) in enumerate(self.counts[:n]):
            tall = max(1.5, (base - 4) * count / most)
            g.fillRect(QRectF(i * step + 2, base - tall, step - 4, tall), QColor(theme.hue(i)))
            label = {" ": "␣", "\n": "⏎", "\t": "⇥"}.get(ch, ch)
            self.write(g, QRectF(i * step, base + 1, step, h - base), label, None, theme.mono(8.5), CENTER)


class TextPage(Page):
    key, lessons, on_strip = "text", ["model", "overfit"], True

    def __init__(self, state):
        super().__init__(state)
        self.sources = QListWidget()
        self.sources.setWordWrap(True)
        self.sources.setFixedWidth(theme.px(238))
        for c in CORPORA:
            item = QListWidgetItem(L(*c.name))
            item.setData(Qt.ItemDataRole.UserRole, c.id)
            item.setToolTip(L(*c.about))
            self.sources.addItem(item)
        self.sources.itemClicked.connect(lambda i: self._choose(i.data(Qt.ItemDataRole.UserRole)))
        self.sources.itemActivated.connect(lambda i: self._choose(i.data(Qt.ItemDataRole.UserRole)))
        self.about = text("", "soft")
        self.edit = QPlainTextEdit()
        self.edit.setFont(theme.mono(10))
        self.edit.setPlaceholderText(L("Kendi metnini buraya yapıştır ya da bir dosya aç.", "Paste your own text here, or open a file."))
        self.edit.textChanged.connect(lambda: self.pause.start())
        self.pause = QTimer(self, singleShot=True, interval=600)
        self.pause.timeout.connect(self._edited)
        self.figures = [Figure(x) for x in (L("karakter", "characters"), L("kelime", "words"), L("farklı kelime", "different words"),
                                            L("farklı karakter", "different characters"))]
        self.letters, self.verdict = Letters(), text("", "soft")
        left = column(self.sources, self.about, button(L("Metin dosyası aç…", "Open a text file…"), self.open_file),
                      spacing=10)
        left.setStretch(0, 1)
        left.setContentsMargins(12, 12, 12, 14)
        side = hold(left, "sheet")
        side.setFixedWidth(theme.px(262))
        low = card(row(*self.figures, None, spacing=34), self.letters, self.verdict)
        right = column(self.edit, low, spacing=14)
        right.setStretch(0, 1)
        body = row(side, hold(right), spacing=14)
        body.setStretch(1, 1)
        self.frame(L("Metin", "Text"),
                   L("Model yalnızca okuduğu şeyi bilir. Hazır bir metinle başla ya da kendi yazılarını ver.",
                     "A model knows only what it has read. Start with a ready text, or give it your own writing."),
                   body, row(None, button(L("Token'lara geç", "On to tokens"), lambda: self.go.emit("tokens"), "primary")))
        self.layout().setStretch(1, 1)
        state.project_changed.connect(self.show_project)
        self.shown = None
        self.show_project()

    def show_project(self) -> None:
        p = self.state.project
        if self.shown is not p.text:
            self.shown = p.text
            self.edit.blockSignals(True)
            self.edit.setPlainText(p.text if len(p.text) <= 400_000 else p.text[:100_000].replace("<|endoftext|>", "\n<|endoftext|>\n"))
            self.edit.blockSignals(False)
            self.edit.setReadOnly(len(p.text) > 400_000)
            words = p.text.split()
            for f, n in zip(self.figures, (len(p.text), len(words), len(set(words)), len(set(p.text)))):
                f.set(f"{n:,}".replace(",", " "))
            self.letters.set(p.text)
            self.verdict.setText(self._judge(p.text))
        ids = [c.id for c in CORPORA]
        if p.text_name in ids:
            self.sources.setCurrentRow(ids.index(p.text_name))
            self.about.setText(L(*corpus(p.text_name).about))
        else:
            self.sources.setCurrentRow(-1)
            self.about.setText(L(f"Kendi metnin: {self.state.text_label()}", f"Your own: {self.state.text_label()}"))
        self.notes_changed.emit()

    def _judge(self, words: str) -> str:
        n = len(words)
        if n < 2000:
            return L("Bu çok kısa. Ağ bunu ezberler ama dil öğrenemez; en az birkaç sayfa ver.",
                     "This is very short. The network would memorise it, not learn a language; give it at least a few pages.")
        if n < 100_000:
            return L("Küçük bir ağ için olur. Ezberlemesini izlemek de öğreticidir: Eğitim sayfasında iki çizgi ayrılır.",
                     "Fine for a small network. Watching it memorise is a lesson too: the two lines part on the Training page.")
        shown = L(" Düzenleyicide yalnızca başı gösteriliyor.", " The editor shows only the beginning.") if n > 400_000 else ""
        return L("Küçük bir ağın bir şeyler öğrenmesi için yeterli.", "Enough for a small network to learn from.") + shown

    def _busy(self) -> bool:
        if self.state.training.running:
            tell(self.window(), L("Eğitim sürüyor. Metni değiştirmek için önce durdur.", "Training is under way. Stop it before changing the text."))
        return self.state.training.running

    def _choose(self, corpus_id: str) -> None:
        if corpus_id != self.state.project.text_name and not self._busy():
            self.state.use_corpus(corpus_id)
        else:
            self.show_project()

    def _edited(self) -> None:
        if self.state.training.running:
            return
        words = self.edit.toPlainText()
        if words != self.state.project.text:
            self.shown = words
            self.state.use_text(words, L("Kendi metnin", "Your text"))
            self.shown = None
            at = self.edit.textCursor().position()
            self.show_project()
            cursor = self.edit.textCursor()
            cursor.setPosition(min(at, len(self.edit.toPlainText())))
            self.edit.setTextCursor(cursor)

    def open_file(self) -> None:
        if self._busy():
            return
        path, _ = QFileDialog.getOpenFileName(self.window(), L("Metin dosyası", "Text file"), str(Path.home()),
                                              L("Metin (*.txt *.md *.csv *.json *.py *.html);;Hepsi (*)", "Text (*.txt *.md *.csv *.json *.py *.html);;All (*)"))
        if not path:
            return
        try:
            raw = Path(path).read_bytes()
        except OSError as error:
            return tell(self.window(), str(error))
        if len(raw) > MAX_TEXT:
            return tell(self.window(), L("Bu dosya 50 MB'tan büyük; bu programın kurduğu ağlar için fazla.", "This file is over 50 MB, too much for the networks made here."))
        for encoding in ("utf-8-sig", "cp1254"):
            try:
                words = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            return tell(self.window(), L("Bu bir metin dosyası gibi görünmüyor.", "This does not look like a text file."))
        self.state.use_text(words.replace("\r\n", "\n"), path)

    def code(self):
        return [(L("Hazır metinleri listele", "List the ready texts"), "llmcompoz corpora"),
                (L("Python'da", "In Python"), "from llmcompoz.core.corpora import corpus\n\n"
                                              f"text = corpus(\"{self.state.project.text_name}\").make()" if self.state.project.text_name in [c.id for c in CORPORA] else
                 "from pathlib import Path\n\ntext = Path(\"metin.txt\").read_text(encoding=\"utf-8\")")]


# ------------------------------------------------------------------ tokens
class TokensPage(Page):
    key, lessons, on_strip = "tokens", ["tokens", "embedding"], True
    SIZES = [257, 280, 300, 350, 400, 512, 700, 1000, 1500, 2000, 3000, 4000, 6000, 8000]

    def __init__(self, state):
        super().__init__(state)
        self.kind = Choice([("bpe", L("Parça parça (BPE)", "By pieces (BPE)")), ("char", L("Harf harf", "Letter by letter"))])
        self.kind.changed.connect(lambda _v: self._later())
        self.size = Dial(L("Sözlük boyu", "Vocabulary size"), self.SIZES, 512)
        self.size.changed.connect(lambda _v: self._later())
        self.pause = QTimer(self, singleShot=True, interval=350)
        self.pause.timeout.connect(self.train)
        self.sample = QLineEdit()
        self.sample.setFont(theme.mono(11))
        self.sample.setMaxLength(300)
        self.sample.setPlaceholderText(L("Bir cümle yaz", "Type a sentence"))
        self.sample.textChanged.connect(lambda _t: self._draw())
        self.sorts = Sorts()
        self.replay = Dial(L("Kaç birleştirme öğrenildi", "Merges learned so far"), [0, 1], 1)
        self.replay.changed.connect(lambda _v: self._draw())
        self.said = text("", "soft")
        self.figures = [Figure(L("sözlük", "vocabulary")), Figure(L("metindeki token", "tokens in the text")),
                        Figure(L("token başına harf", "letters per token"))]
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([L("Sıra", "No."), L("Sol", "Left"), L("Sağ", "Right"), L("Yeni parça", "New piece")])
        self.table.horizontalHeader().setDefaultAlignment(LEFT)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellClicked.connect(lambda r, _c: self._jump(r + 1))
        self.table.setFont(theme.mono(9.5))
        self.word = text(L("Öğrenme sırasıyla birleştirmeler. Birine tıkla, cümlenin o andaki hâlini gör.",
                           "The merges in the order they were learned. Click one to see the sentence as it was cut then."), "small")
        self.busy = text("", "small")
        self.size.setFixedWidth(theme.px(260))
        control = hold(row(column(self.kind, self.busy, spacing=4), self.size, None, *self.figures, spacing=26), "sheet")
        control.layout().setContentsMargins(16, 12, 20, 12)
        self.lower = card(self.word, self.table, spacing=6)
        self.lower.layout().setStretch(1, 1)
        self.frame(L("Token", "Tokens"),
                   L("Metin, sözlükteki parçalara ayrılır; ağ bu parçaların numaralarını görür.",
                     "The text is cut into pieces from a vocabulary, and the network sees their numbers."),
                   control, card(self.sample, self.sorts, self.replay, self.said, spacing=12), self.lower,
                   row(None, button(L("Ağa geç", "On to the network"), lambda: self.go.emit("network"), "primary")))
        self.layout().setStretch(3, 1)
        self.job = None
        self.shown = self.counted = None
        state.project_changed.connect(self.show_project)

    def enter(self) -> None:
        p = self.state.project
        if p.tokenizer is None and p.text:
            try:
                c = corpus(p.text_name)
                self.kind.set(c.tokenizer)
                self.size.set(c.vocab)
            except StopIteration:
                pass
            self.train()
        else:
            self.show_project()

    def _later(self) -> None:
        self.size.setVisible(self.kind.value == "bpe")
        self.pause.start()

    def train(self) -> None:
        p = self.state.project
        if self.state.training.running or not p.text:
            return self.show_project()
        if self.job:
            self.job.mute()
        self.busy.setText(L("Tokenizer eğitiliyor", "Training the tokenizer"))
        kind, size, words = self.kind.value, self.size.value, p.text
        self.job = self.work(lambda report, stopped: train_tokenizer(kind, words, size), None,
                             lambda tok: self._made(tok, words), lambda e: self.busy.setText(str(e)))

    def _made(self, tok, words) -> None:
        self.busy.setText("")
        self.job = None
        if words is self.state.project.text:
            self.state.set_tokenizer(tok)

    def show_project(self) -> None:
        p = self.state.project
        tok = p.tokenizer
        self.size.setVisible((tok.kind if tok else self.kind.value) == "bpe")
        if tok is None:
            self.shown = None
            if self.isVisible() and p.text and self.job is None:
                self.enter()
            return
        if tok is self.shown:
            return
        self.shown = tok
        bpe = tok.kind == "bpe"
        if self.job is None and not self.pause.isActive():
            self.kind.set(tok.kind)
            if bpe:
                self.size.set(tok.vocab_size)
        if not self.sample.text():
            first = p.text[:2000].split("<|endoftext|>")[0].strip().replace("\n", " ")
            ends = [i + 1 for i, ch in enumerate(first[:110]) if ch in ".!?"]
            self.sample.setText(first[:ends[-1]] if ends else first[:60])
            self.sample.setCursorPosition(0)
        self.lower.setVisible(bpe)
        self.replay.setVisible(bpe)
        if bpe:
            n = len(tok.merges)
            self.replay.steps = list(range(n + 1))
            self.replay.slider.setRange(0, n)
            self.replay.set(n)
            rows = min(n, 600)
            self.table.setRowCount(rows)
            for i, (a, b) in enumerate(tok.merges[:rows]):
                for c, words in enumerate((str(i + 1), tok.label(a), tok.label(b), tok.label(257 + i))):
                    self.table.setItem(i, c, QTableWidgetItem(words))
        self._draw()
        self.figures[0].set(str(tok.vocab_size))
        words = p.text
        self.figures[1].set("…")
        self.work(lambda r, s: len(tok.encode(words)), None, lambda n: self._count(tok, n, len(words)))
        self.notes_changed.emit()

    def _count(self, tok, n: int, letters: int) -> None:
        if tok is self.state.project.tokenizer:
            self.figures[1].set(human_count(n))
            self.figures[2].set(f"{letters / max(1, n):.2f}")

    def _jump(self, merges: int) -> None:
        self.replay.slider.setValue(merges)

    def _draw(self) -> None:
        tok, words = self.state.project.tokenizer, self.sample.text()
        if tok is None:
            return
        if tok.kind == "bpe":
            at = self.replay.value
            ids = tok.encode_at(words, at)
            start = len(words.encode())
            joined = L(f" Son öğrenilen parça: “{tok.label(256 + at)}”.", f" The last piece learned: “{tok.label(256 + at)}”.") if at else ""
            self.said.setText(L(f"{len(words)} harf, {start} bayt, {len(ids)} token.", f"{len(words)} letters, {start} bytes, {len(ids)} tokens.") + joined)
        else:
            ids = tok.encode(words)
            self.said.setText(L(f"{len(words)} harf, {len(ids)} token: her harf bir parça.", f"{len(words)} letters, {len(ids)} tokens: every letter is a piece."))
        self.sorts.set([(tok.label(i), i) for i in ids])

    def code(self):
        p = self.state.project
        name = p.text_name if p.text_name in [c.id for c in CORPORA] else "metin.txt"
        size = p.tokenizer.vocab_size if p.tokenizer else 512
        flag = "--char" if self.kind.value == "char" else f"--vocab {size}"
        return [(L("Terminalde", "In the terminal"), f'llmcompoz tokenize {name} {flag} --sample "{self.sample.text()[:40]}"'),
                (L("Python'da", "In Python"), "from llmcompoz.core.tokenizer import train_tokenizer\n\n"
                 f"tok = train_tokenizer(\"{self.kind.value}\", text, {size})\n"
                 "ids = tok.encode(\"" + self.sample.text()[:24] + "\")\nprint([tok.label(i) for i in ids])")]


# ------------------------------------------------------------------ the network
class Diagram(Canvas):
    """The network as a road from bottom to top. Every part can be clicked; the notes beside the page follow."""

    chosen = Signal(str)

    def __init__(self):
        super().__init__(430)
        self.cfg, self.part, self.boxes = ModelConfig.modern(), "attention", {}
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(theme.px(310))

    ORDER = ["embedding", "position", "norm1", "attention", "norm2", "mlp", "norm", "loss"]

    def set(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.update()

    def draw(self, g: QPainter, w: int, h: int) -> None:
        c, self.boxes = self.cfg, {}
        wide = min(w * 0.6, theme.px(270))
        x = max(theme.px(38), (w - wide) / 2 - theme.px(14))
        norm = "RMSNorm" if c.norm == "rmsnorm" else "LayerNorm"
        heads = L(f"{c.n_head} kafa", f"{c.n_head} heads") + ("" if c.kv_heads == c.n_head else L(f", {c.kv_heads} K/V", f", {c.kv_heads} K/V"))
        rope = c.position == "rope"
        rows = [("loss", L("Sıradaki token'ın puanları", "Scores for the next token"), str(c.vocab_size), .8),
                ("norm", norm, "", .5), None,
                ("mlp", "SwiGLU" if c.mlp == "swiglu" else "MLP, GELU", f"{c.n_embd} × {c.d_ff}", 1),
                ("norm2", norm, "", .5),
                ("attention", L("Dikkat", "Attention"), heads, 1.25), ("norm1", norm, "", .5), None]
        if not rope:
            rows.append(("position", L("Konum tablosu", "Position table"), f"{c.block_size} × {c.n_embd}", .8))
        rows.append(("embedding", L("Token tablosu", "Token table"), f"{c.vocab_size} × {c.n_embd}", .8))
        gap = theme.px(15)
        weight = sum(r[3] for r in rows if r)
        unit = min(theme.px(50), (h - 12 - gap * (len(rows) + 1)) / weight)
        y, spine = (h - (unit * weight + gap * (len(rows) - 1))) / 2, x + wide / 2
        top, bottom, edges = y, 0, []
        for r in rows:
            if r is None:
                edges.append(y - gap / 2)
                y += gap
                continue
            box = QRectF(x, y, wide, unit * r[3])
            self.boxes[r[0]] = box
            bottom = box.bottom()
            y = bottom + gap
        # the repeated part
        frame = QRectF(x - theme.px(30), edges[0] + 1, wide + theme.px(60), edges[1] - edges[0] + gap - 3)
        g.setPen(QPen(QColor(theme.p.soft), 1, Qt.PenStyle.DashLine))
        g.setBrush(theme.color(theme.p.accent, 0.09))
        g.drawRoundedRect(frame, 12, 12)
        self.write(g, QRectF(frame.right() + 7, frame.center().y() - 26, w - frame.right() - 8, 30), f"× {c.n_layer}", None,
                   theme.font(17, True, "Compoz Display"))
        self.write(g, QRectF(frame.right() + 8, frame.center().y() + 4, w - frame.right() - 8, 18), L("katman", "layers"), theme.p.soft, theme.font(9))
        arrow(g, QPointF(spine, bottom + theme.px(3)), QPointF(spine, top - 6), theme.p.green, 2.4)
        # the main road goes round each part, which only adds to it
        g.setBrush(Qt.BrushStyle.NoBrush)
        for part, before in (("attention", "norm1"), ("mlp", "norm2")):
            a, b = self.boxes[before], self.boxes[part]
            side = x - theme.px(17)
            g.setPen(QPen(QColor(theme.p.green), 2))
            low, high = a.bottom() + gap * 0.45, b.top() - gap * 0.45
            g.drawPolyline([QPointF(spine, low), QPointF(side, low), QPointF(side, high), QPointF(spine - 5, high)])
            g.setBrush(QColor(theme.p.sheet))
            g.drawEllipse(QPointF(spine, high), 5, 5)
            g.drawLine(QPointF(spine - 3, high), QPointF(spine + 3, high))
            g.drawLine(QPointF(spine, high - 3), QPointF(spine, high + 3))
            g.setBrush(Qt.BrushStyle.NoBrush)
        inks = {"attention": theme.p.cyan, "mlp": theme.p.violet}
        for r in rows:
            if r is None:
                continue
            part, name, note, _ = r
            box = self.boxes[part]
            here = part == self.part
            face = QColor(inks[part]) if part in inks else theme.color(theme.p.field)
            g.setBrush(face)
            g.setPen(QPen(theme.color(theme.p.magenta) if here else theme.mix(face.name(), theme.p.soft, 0.5), 3 if here else 1))
            g.drawRoundedRect(box, 8, 8)
            ink = theme.on(face) if part in inks else QColor(theme.p.ink)
            if part == "attention":
                third = box.width() / 3
                self.write(g, QRectF(box.x() + 10, box.y(), box.width() - 20, box.height() * 0.5), name, ink, theme.font(10, True), LEFT)
                self.write(g, QRectF(box.x() + 10, box.y(), box.width() - 20, box.height() * 0.5), note, ink, theme.font(9),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                for i, (letter, ink_) in enumerate((("Q", "#FFFFFF"), ("K", theme.p.magenta), ("V", theme.p.yellow))):
                    cell = QRectF(box.x() + i * third + 6, box.y() + box.height() * 0.52, third - 12, box.height() * 0.36)
                    g.setPen(Qt.PenStyle.NoPen)
                    g.setBrush(QColor(ink_))
                    g.drawRoundedRect(cell, 5, 5)
                    self.write(g, cell, letter, theme.on(QColor(ink_)), theme.mono(9.5, True), CENTER)
            else:
                self.write(g, box.adjusted(10, 0, -10, 0), name, ink, theme.font(10, part == "mlp"), LEFT if note else CENTER)
                self.write(g, box.adjusted(10, 0, -10, 0), note, ink if part in inks else theme.p.soft, theme.mono(8.5),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if rope:
            box = self.boxes["attention"]
            spot = QRectF(box.right() - 4, box.bottom() - 9, 15, 15)
            self.boxes["position"] = spot.adjusted(-3, -3, 3, 3)
            g.setBrush(QColor(theme.p.sheet))
            g.setPen(QPen(QColor(theme.p.magenta if self.part == "position" else theme.p.soft), 1.5))
            g.drawEllipse(spot)
            self.write(g, spot, "↻", None, theme.font(9), CENTER)
        if self.hasFocus():
            g.setBrush(Qt.BrushStyle.NoBrush)

    def pick(self, part: str) -> None:
        self.part = part
        self.update()
        self.chosen.emit(part)

    def mousePressEvent(self, event) -> None:
        hits = [k for k, b in self.boxes.items() if b.contains(event.position())]
        if hits:
            self.pick("position" if "position" in hits else hits[0])

    def keyPressEvent(self, event) -> None:
        move = {Qt.Key.Key_Up: 1, Qt.Key.Key_Down: -1}.get(event.key())
        if move:
            self.pick(self.ORDER[max(0, min(len(self.ORDER) - 1, self.ORDER.index(self.part) + move))])
        else:
            super().keyPressEvent(event)


KNOWN = [("GPT-2 small", 124.4e6), ("SmolLM2 135M", 134.5e6), ("Qwen3 0.6B", 596e6), ("Llama 3.2 3B", 3.2e9), ("GPT-3", 175e9)]


class Ledger(Canvas):
    """Where the parameters are."""

    def __init__(self):
        super().__init__(150)
        self.setFixedHeight(theme.px(120))
        self.cfg = ModelConfig.modern()

    def set(self, cfg) -> None:
        self.cfg = cfg
        self.setFixedHeight(theme.px(34) + theme.px(20) * sum(1 for v in cfg.parts().values() if v))
        self.update()

    def draw(self, g, w, h) -> None:
        names = {"tokens": L("Token tablosu", "Token table"), "positions": L("Konum tablosu", "Position table"), "attention": L("Dikkat", "Attention"),
                 "mlp": L("Düşünme katmanı", "Thinking layer"), "norms": L("Normalleştirme", "Normalising"), "output": L("Çıkış tablosu", "Output table")}
        inks = {"tokens": theme.p.soft, "positions": theme.p.yellow, "attention": theme.p.cyan, "mlp": theme.p.violet, "norms": theme.p.magenta,
                "output": theme.p.green}
        parts = {k: v for k, v in self.cfg.parts().items() if v}
        total, x = sum(parts.values()), 0.0
        for k, v in parts.items():
            wide = w * v / total
            g.fillRect(QRectF(x, 0, max(2, wide - 2), theme.px(20)), QColor(inks[k]))
            x += wide
        for i, (k, v) in enumerate(parts.items()):
            y = theme.px(30) + i * theme.px(20)
            g.fillRect(QRectF(0, y + 5, 10, 10), QColor(inks[k]))
            self.write(g, QRectF(18, y, w * 0.5, 20), names[k], None, theme.font(9.5))
            self.write(g, QRectF(w * 0.4, y, w * 0.6, 20), f"{human_count(v)}   {v / total:>4.0%}", theme.p.soft, theme.mono(9),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)


class NetworkPage(Page):
    key, lessons, on_strip = "network", ["attention"], True
    PARTS = {"embedding": ["embedding", "tokens"], "position": ["position"], "attention": ["attention", "gqa"], "mlp": ["mlp"],
             "norm1": ["residual"], "norm2": ["residual"], "norm": ["residual"], "loss": ["loss", "sampling"]}
    SIZES = {"tiny": (2, 4, 64, 64), "small": (4, 4, 128, 128), "medium": (6, 6, 192, 256), "large": (8, 8, 384, 256)}

    def __init__(self, state):
        super().__init__(state)
        self.size = Choice([("tiny", L("Minik", "Tiny")), ("small", L("Küçük", "Small")), ("medium", L("Orta", "Medium")), ("large", L("Büyük", "Large"))], "small")
        self.size.changed.connect(self._size)
        self.recipe = Choice([("modern", L("Bugünkü (Llama)", "Today's (Llama)")), ("classic", L("Klasik (GPT-2)", "Classic (GPT-2)"))])
        self.recipe.changed.connect(self._recipe)
        self.layers = Dial(L("Katman", "Layers"), list(range(1, 17)), 4)
        self.heads = Dial(L("Dikkat kafası", "Attention heads"), [1, 2, 3, 4, 6, 8, 12, 16], 4)
        self.width_ = Dial(L("Genişlik", "Width"), [32, 48, 64, 96, 128, 192, 256, 320, 384, 512, 640, 768], 128,
                           L("Her token kaç sayıyla anlatılır", "How many numbers describe a token"))
        self.context = Dial(L("Bağlam", "Context"), [16, 32, 64, 96, 128, 192, 256, 384, 512, 1024], 128,
                            L("Kaç token geriye bakabilir", "How many tokens back it can look"))
        for d in (self.layers, self.heads, self.width_, self.context):
            d.changed.connect(lambda _v: self._apply())
        self.pos = self._combo([("rope", L("Dönel (RoPE)", "Rotary (RoPE)")), ("learned", L("Öğrenilen tablo", "Learned table"))], "position")
        self.norm = self._combo([("rmsnorm", "RMSNorm"), ("layernorm", "LayerNorm")], "norm1")
        self.mlp = self._combo([("swiglu", "SwiGLU"), ("gelu", "GELU")], "mlp")
        self.kv = self._combo([(1, L("Eşit", "Equal")), (2, L("Yarısı", "Half")), (4, L("Dörtte biri", "A quarter")), (0, L("Tek", "One"))], "attention")
        self.tie = self._combo([(True, L("Aynı tablo", "Same table")), (False, L("Ayrı tablo", "Its own table"))], "loss")
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        for i, (name, w) in enumerate(((L("Konum", "Position"), self.pos), (L("Normalleştirme", "Normalising"), self.norm),
                                       (L("Düşünme katmanı", "Thinking layer"), self.mlp), (L("K/V kafası", "K/V heads"), self.kv),
                                       (L("Çıkış", "Output"), self.tie))):
            grid.addWidget(text(name, wrap=False), i, 0)
            grid.addWidget(w, i, 1)
        self.diagram, self.ledger = Diagram(), Ledger()
        self.diagram.chosen.connect(self._part)
        self.total = Figure(L("parametre", "parameters"))
        self.compare, self.problem = text("", "soft"), text("", "bad")
        left = hold(column(text(L("Boy", "Size"), "head"), self.size, self.layers, self.heads, self.width_, self.context,
                           text(L("Tarif", "Recipe"), "head"), self.recipe, grid, None, spacing=10, margins=(14, 12, 14, 12)), "sheet")
        left.setFixedWidth(theme.px(272))
        right = hold(column(card(self.total, self.ledger, self.compare, self.problem), None))
        right.setFixedWidth(theme.px(256))
        middle = hold(column(self.diagram, margins=(6, 8, 6, 8)), "sheet")
        body = row(left, middle, right, spacing=12)
        body.setStretch(1, 1)
        self.frame(L("Ağ", "Network"),
                   L("Token'lar aşağıdan girer, katmanlardan geçer, yukarıdan bir sonraki token'ın olasılıkları çıkar. Bir parçaya tıkla, ne yaptığını oku.",
                     "Tokens enter at the bottom, pass through the layers, and the odds of the next token come out at the top. Click a part to read what it does."),
                   body, row(None, button(L("Eğitime geç", "On to training"), lambda: self.go.emit("training"), "primary")))
        self.layout().setStretch(1, 1)
        state.project_changed.connect(self.show_project)
        self.show_project()

    def _combo(self, options, part) -> QComboBox:
        box = QComboBox()
        for value, name in options:
            box.addItem(name, value)
        box.activated.connect(lambda _i: (self.diagram.pick(part), self._apply()))
        return box

    def _part(self, part: str) -> None:
        self.lessons = self.PARTS[part]
        self.notes_changed.emit()

    def show_project(self) -> None:
        c = self.state.project.config
        self.layers.set(c.n_layer), self.heads.set(c.n_head), self.width_.set(c.n_embd), self.context.set(c.block_size)
        for box, value in ((self.pos, c.position), (self.norm, c.norm), (self.mlp, c.mlp), (self.tie, c.tie),
                           (self.kv, 0 if c.kv_heads == 1 and c.n_head > 1 else c.n_head // c.kv_heads)):
            box.setCurrentIndex(max(0, box.findData(value)))
        shape = (c.n_layer, c.n_head, c.n_embd, c.block_size)
        for k, v in self.SIZES.items():
            self.size.group.setExclusive(False)
            self.size.button_for(k).setChecked(v == shape)
            self.size.group.setExclusive(True)
        family = {"gpt2": "classic", "llama": "modern"}.get(c.family)
        for k in ("modern", "classic"):
            self.recipe.group.setExclusive(False)
            self.recipe.button_for(k).setChecked(k == family)
            self.recipe.group.setExclusive(True)
        self.diagram.set(c)
        self.ledger.set(c)
        n = c.n_params()
        self.total.set(f"{n:,}".replace(",", " "))
        name, size = next(((a, b) for a, b in KNOWN if b > n), KNOWN[-1])
        bytes_ = n * 4 * 4                                # weights, gradients and AdamW's two averages
        self.compare.setText(L(f"{name} bunun {size / n:,.0f} katı büyüklükte. Eğitirken ağırlıklar, gradyanlar ve AdamW'nin notları {human_bytes(bytes_)} yer tutar.",
                               f"{name} is {size / n:,.0f} times this size. While training, the weights, gradients and AdamW's notes take {human_bytes(bytes_)}."))
        wrong = c.problem()
        say(self.problem, L(*wrong) if wrong else "")
        busy = self.state.training.running
        for w in (self.size, self.recipe, self.layers, self.heads, self.width_, self.context, self.pos, self.norm, self.mlp, self.kv, self.tie):
            w.setEnabled(not busy)
        self.notes_changed.emit()

    def _size(self, key: str) -> None:
        c = self.state.project.config
        ratio = max(1, c.n_head // c.kv_heads)
        layers, heads, width, context = self.SIZES[key]
        self._change(n_layer=layers, n_head=heads, n_embd=width, block_size=context, n_kv_head=max(1, heads // ratio))

    def _recipe(self, key: str) -> None:
        c = self.state.project.config
        if key == "classic":
            self._change(position="learned", norm="layernorm", mlp="gelu", bias=True, n_kv_head=c.n_head)
        else:
            self._change(position="rope", norm="rmsnorm", mlp="swiglu", bias=False, n_kv_head=c.n_head // 2 if c.n_head % 2 == 0 else c.n_head)

    def _apply(self) -> None:
        heads, ratio = self.heads.value, self.kv.currentData()
        kv = 1 if not ratio else heads // ratio if heads % ratio == 0 else heads
        self._change(n_layer=self.layers.value, n_head=heads, n_embd=self.width_.value, block_size=self.context.value, n_kv_head=kv,
                     position=self.pos.currentData(), norm=self.norm.currentData(), mlp=self.mlp.currentData(), tie=self.tie.currentData(),
                     bias=self.norm.currentData() == "layernorm" and self.mlp.currentData() == "gelu")

    def _change(self, **kw) -> None:
        if self.state.training.running:
            return
        self.state.fresh()
        for k, v in {**kw, "n_ff": 0, "head_dim": 0, "qk_norm": False, "qkv_bias": False, "rope_halves": False}.items():
            setattr(self.state.project.config, k, v)
        self.state.project_changed.emit()

    def code(self):
        c = self.state.project.config
        classic = " --classic" if c.family == "gpt2" else ""
        base = ModelConfig.classic() if classic else ModelConfig.modern()
        shown = {k: getattr(c, k) for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_kv_head", "n_embd", "position", "norm", "mlp", "tie", "bias")
                 if getattr(c, k) != getattr(base, k) or k in ("vocab_size", "n_layer", "n_head", "n_embd")}
        lines = "".join(f"    {k}={v!r},\n" for k, v in shown.items())
        return [(L("Terminalde, eğitimle birlikte", "In the terminal, with the training"),
                 f"llmcompoz train {train_name(self.state.project)} --layers {c.n_layer} --heads {c.n_head} --kv-heads {c.kv_heads} "
                 f"--width {c.n_embd} --context {c.block_size}{classic}"),
                (L("Python'da", "In Python"), "from llmcompoz.core.config import ModelConfig\nfrom llmcompoz.core.model import GPT\n\n"
                 f"model = GPT(ModelConfig.{'classic' if classic else 'modern'}(\n{lines}))\nprint(model.count())")]


def train_name(p) -> str:
    return p.text_name if p.text_name in [c.id for c in CORPORA] else "metin.txt"


__all__ = ["TextPage", "TokensPage", "NetworkPage", "train_name"]
