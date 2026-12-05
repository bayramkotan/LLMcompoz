"""Stage 1 — the text the model will learn from.

The teaching point of this screen is scale: a reader who sees "1.1 KB, 39
distinct characters" understands immediately why the model they train in a
minute writes nonsense, and why real models are trained on terabytes.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from ..widgets import Card, Stat, hint, lead, title

SAMPLE = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them.
"""


class DataPanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)

        box.addWidget(title("Veri"))
        box.addWidget(lead(
            "Bir dil modeli yalnızca gördüğü metni taklit eder. Buraya ne koyarsan "
            "modelin dili o olur — Shakespeare koyarsan Shakespeare gibi, kendi "
            "notlarını koyarsan senin gibi yazmaya çalışır."))

        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.s_chars = Stat("karakter")
        self.s_vocab = Stat("farklı karakter")
        self.s_words = Stat("kelime")
        self.s_size = Stat("boyut")
        for s in (self.s_chars, self.s_vocab, self.s_words, self.s_size):
            stats.addWidget(s)
        box.addLayout(stats)

        card = Card("METİN")
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(
            "Metni buraya yapıştır, ya da aşağıdan bir dosya aç…")
        self.editor.textChanged.connect(self._text_edited)
        card.add(self.editor)

        row = QHBoxLayout()
        row.setSpacing(10)
        open_btn = QPushButton("Dosya aç…")
        open_btn.clicked.connect(self.open_file)
        sample_btn = QPushButton("Örnek metni yükle")
        sample_btn.clicked.connect(self.load_sample)
        self.use_btn = QPushButton("Bu metni kullan")
        self.use_btn.setObjectName("Primary")
        self.use_btn.clicked.connect(self.commit)
        row.addWidget(open_btn)
        row.addWidget(sample_btn)
        row.addStretch(1)
        row.addWidget(self.use_btn)
        card.box.addLayout(row)
        card.add(hint(
            "Küçük bir metin saniyeler içinde eğitilir ama ezberler; büyük metin "
            "genelleme öğrenir, karşılığında zaman ister. Başlarken 1–100 KB iyi bir aralık."))
        box.addWidget(card, 1)

        self.load_sample()

    # ------------------------------------------------------------ actions
    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Metin dosyası aç", "", "Metin (*.txt *.md *.csv *.json);;Tüm dosyalar (*)")
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            self.editor.setPlaceholderText(f"Okunamadı: {error}")
            return
        self.editor.setPlainText(text)
        self._path = Path(path)
        self.commit()

    def load_sample(self) -> None:
        self.editor.setPlainText(SAMPLE)
        self._path = None

    def _text_edited(self) -> None:
        self._refresh(self.editor.toPlainText())

    def commit(self) -> None:
        self.ws.set_text(self.editor.toPlainText(), getattr(self, "_path", None))

    # ------------------------------------------------------------ display
    def _refresh(self, text: str) -> None:
        self.s_chars.set(f"{len(text):,}".replace(",", " "))
        self.s_vocab.set(str(len(set(text))))
        self.s_words.set(f"{len(text.split()):,}".replace(",", " "))
        size = len(text.encode("utf-8"))
        self.s_size.set(f"{size/1024:.1f} KB" if size >= 1024 else f"{size} B")
