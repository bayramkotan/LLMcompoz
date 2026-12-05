"""Stage 2 — turning text into numbers.

The whole point of this screen is the live split: you type a sentence and watch
it break into coloured chips with their ids underneath. Char tokenizer: one
chip per letter, tiny vocabulary, long sequences. BPE: frequent pieces merge
into single chips, so the same sentence costs far fewer tokens.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLineEdit, QProgressBar, QPushButton,
    QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from ...core.tokenizer import BPETokenizer, CharTokenizer
from .. import theme
from ..widgets import Card, Stat, hint, lead, title


class TokenStrip(QWidget):
    """The sentence as chips. One chip = one token the model actually sees."""

    def __init__(self) -> None:
        super().__init__()
        self.pieces: list[tuple[str, int]] = []
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pieces(self, pieces: list[tuple[str, int]]) -> None:
        self.pieces = pieces
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), QColor(theme.SURFACE_2))
            if not self.pieces:
                p.setPen(QColor(theme.TEXT_FAINT))
                f = QFont(theme.ui()); f.setPointSizeF(9.5); p.setFont(f)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           "Yukarıya bir cümle yaz — token'lara nasıl bölündüğünü göster")
                return

            chip_font = QFont(theme.mono()); chip_font.setPointSizeF(10.5)
            id_font = QFont(theme.mono()); id_font.setPointSizeF(7.0)
            x, y, pad, gap = 12, 12, 7, 5
            line_h = 44

            for index, (piece, token_id) in enumerate(self.pieces):
                shown = piece.replace("\n", "⏎").replace(" ", "␣").replace("\t", "⇥")
                p.setFont(chip_font)
                w = p.fontMetrics().horizontalAdvance(shown) + pad * 2
                if x + w > self.width() - 12:
                    x = 12
                    y += line_h
                    if y + line_h > self.height():
                        p.setPen(QColor(theme.TEXT_FAINT)); p.setFont(id_font)
                        p.drawText(x, y + 14, "…")
                        break
                colour = theme.TOKEN_COLORS[index % len(theme.TOKEN_COLORS)]
                p.setBrush(QColor(colour)); p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(x, y, w, 26, 6, 6)
                p.setPen(QColor(theme.TEXT)); p.setFont(chip_font)
                p.drawText(x + pad, y + 18, shown)
                p.setPen(QColor(theme.TEXT_FAINT)); p.setFont(id_font)
                p.drawText(x + pad, y + 36, str(token_id))
                x += w + gap
        finally:
            p.end()


class TokenizerPanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.ws.text_changed.connect(self._text_changed)

        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Tokenizer"))
        box.addWidget(lead(
            "Model harf görmez, sayı görür. Tokenizer metni parçalara böler ve her "
            "parçaya bir numara verir. Bu bölme biçimi modelin ne kadar uzağı "
            "görebildiğini ve ne kadar hızlı öğrendiğini doğrudan belirler."))

        stats = QHBoxLayout(); stats.setSpacing(12)
        self.s_vocab = Stat("sözlük boyutu")
        self.s_tokens = Stat("metindeki token")
        self.s_ratio = Stat("karakter / token")
        for s in (self.s_vocab, self.s_tokens, self.s_ratio):
            stats.addWidget(s)
        box.addLayout(stats)

        setup = Card("TOKENIZER SEÇ VE EĞİT")
        row = QHBoxLayout(); row.setSpacing(10)
        self.kind = QComboBox()
        self.kind.addItem("Karakter — her harf bir token", "char")
        self.kind.addItem("BPE — sık geçen parçalar birleşir", "bpe")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.vocab_target = QSpinBox()
        self.vocab_target.setRange(257, 8192)
        self.vocab_target.setValue(512)
        self.vocab_target.setPrefix("hedef sözlük  ")
        self.train_btn = QPushButton("Tokenizer'ı eğit")
        self.train_btn.setObjectName("Primary")
        self.train_btn.clicked.connect(self.train_tokenizer)
        row.addWidget(self.kind, 1)
        row.addWidget(self.vocab_target)
        row.addWidget(self.train_btn)
        setup.box.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        setup.add(self.progress)
        self.explain = hint("")
        setup.add(self.explain)
        self.blocker = hint("", strong=True)
        setup.add(self.blocker)
        box.addWidget(setup)

        live = Card("CANLI BÖLME")
        self.probe = QLineEdit("To be, or not to be")
        self.probe.setPlaceholderText("Bir cümle yaz…")
        self.probe.textChanged.connect(self._update_strip)
        live.add(self.probe)
        self.strip = TokenStrip()
        live.add(self.strip)
        live.add(hint(
            "␣ boşluk, ⏎ satır sonu demek. Altındaki küçük sayı o parçanın sözlükteki "
            "numarası — modele giden şey tam olarak bu sayı dizisi."))
        box.addWidget(live, 1)

        self._kind_changed()
        self._text_changed()

    # ------------------------------------------------------------ state
    def _text_changed(self) -> None:
        blocked = self.ws.blocker("tokenizer")
        self.train_btn.setEnabled(blocked is None)
        self.blocker.setText(blocked or "")
        self.blocker.setVisible(bool(blocked))
        self._refresh_stats()
        self._update_strip()

    def _kind_changed(self) -> None:
        is_bpe = self.kind.currentData() == "bpe"
        self.vocab_target.setVisible(is_bpe)
        self.explain.setText(
            "BPE en sık geçen harf çiftini tek bir token'a birleştirir, sonra tekrar eder. "
            "Böylece \"the\" tek token olur: aynı cümle daha az token eder, model daha "
            "uzağı görebilir. GPT-2 de bunu kullanır."
            if is_bpe else
            "Her farklı karakter bir token. Sözlük küçücük olur (onlarca), kod basittir; "
            "karşılığında her cümle çok uzun bir sayı dizisine döner.")

    # ------------------------------------------------------------ actions
    def train_tokenizer(self) -> None:
        if self.ws.blocker("tokenizer"):
            return
        kind = self.kind.currentData()
        if kind == "char":
            tok = CharTokenizer()
            tok.train(self.ws.text)
        else:
            tok = BPETokenizer(target_vocab=self.vocab_target.value())
            self.progress.setVisible(True)
            self.progress.setRange(0, self.vocab_target.value() - 256)

            def on_merge(done, total, _pair, _new_id):
                self.progress.setValue(done)
                if done % 16 == 0:
                    QWidget.repaint(self.progress)

            tok.train(self.ws.text, on_merge=on_merge)
            self.progress.setVisible(False)
        self.ws.set_tokenizer(tok, kind)
        self._refresh_stats()
        self._update_strip()

    # ------------------------------------------------------------ display
    def _refresh_stats(self) -> None:
        tok = self.ws.tokenizer
        if tok is None:
            self.s_vocab.set("—"); self.s_tokens.set("—"); self.s_ratio.set("—")
            return
        self.s_vocab.set(f"{tok.vocab_size:,}".replace(",", " "))
        count = len(tok.encode(self.ws.text)) if self.ws.text else 0
        self.s_tokens.set(f"{count:,}".replace(",", " "))
        self.s_ratio.set(f"{len(self.ws.text)/count:.2f}" if count else "—")

    def _update_strip(self) -> None:
        tok = self.ws.tokenizer
        text = self.probe.text()
        if tok is None or not text:
            self.strip.set_pieces([])
            return
        try:
            ids = tok.encode(text)
        except KeyError:
            # a character the tokenizer never saw in the training text
            self.strip.set_pieces([])
            return
        self.strip.set_pieces([(tok.decode([i]), i) for i in ids])
