"""LLMcompoz — the window.

A left rail rather than a tab bar, because the stages are a sequence, not a set
of equal choices: you read it top to bottom and the numbers say so. The rail
also has room for the one line of state that matters — which step you can
actually run next.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QStackedWidget, QStatusBar, QVBoxLayout, QWidget,
)

from .. import __version__
from . import theme
from .panels.data_panel import DataPanel
from .panels.generate_panel import GeneratePanel
from .panels.learn_panel import LearnPanel
from .panels.model_panel import ModelPanel
from .panels.models_panel import ModelsPanel
from .panels.tokenizer_panel import TokenizerPanel
from .panels.train_panel import TrainPanel
from .state import Workspace

STAGES = [
    ("01", "Veri", DataPanel),
    ("02", "Tokenizer", TokenizerPanel),
    ("03", "Model", ModelPanel),
    ("04", "Eğitim", TrainPanel),
    ("05", "Üretim", GeneratePanel),
    ("—", "Hazır modeller", ModelsPanel),
    ("—", "Öğren", LearnPanel),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"LLMcompoz {__version__}")
        self.resize(1180, 760)
        self.ws = Workspace()

        root = QWidget()
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        row.addWidget(self._rail())
        self.stack = QStackedWidget()
        for _num, _name, panel_class in STAGES:
            self.stack.addWidget(panel_class(self.ws))
        row.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        bar = QStatusBar()
        bar.setObjectName("StatusBar")
        self.status = QLabel()
        bar.addWidget(self.status)
        self.setStatusBar(bar)

        for signal in (self.ws.text_changed, self.ws.tokenizer_changed,
                       self.ws.model_changed, self.ws.config_changed):
            signal.connect(self._update_status)
        self._update_status()

        for i in range(len(STAGES)):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self,
                      activated=lambda index=i: self._go(index))
        self.buttons.button(0).setChecked(True)

    # ------------------------------------------------------------ rail
    def _rail(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("Rail")
        rail.setFixedWidth(224)
        col = QVBoxLayout(rail)
        col.setContentsMargins(0, 0, 0, 12)
        col.setSpacing(0)

        name = QLabel("LLMcompoz")
        name.setObjectName("RailTitle")
        sub = QLabel("sıfırdan bir dil modeli")
        sub.setObjectName("RailSub")
        col.addWidget(name)
        col.addWidget(sub)

        self.buttons = QButtonGroup(self)
        self.buttons.setExclusive(True)
        for index, (num, label, _cls) in enumerate(STAGES):
            if num == "—" and index and STAGES[index - 1][0] != "—":
                spacer = QLabel("")
                spacer.setFixedHeight(14)
                col.addWidget(spacer)
            button = QPushButton(f"  {num}   {label}" if num != "—" else f"       {label}")
            button.setObjectName("RailStep")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.buttons.addButton(button, index)
            col.addWidget(button)
        self.buttons.idClicked.connect(self._go)

        col.addStretch(1)
        self.rail_note = QLabel("")
        self.rail_note.setObjectName("RailSub")
        self.rail_note.setWordWrap(True)
        col.addWidget(self.rail_note)
        return rail

    def _go(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        button = self.buttons.button(index)
        if button is not None:
            button.setChecked(True)

    # ------------------------------------------------------------ status
    def _update_status(self) -> None:
        ws = self.ws
        bits = []
        bits.append(f"metin {len(ws.text):,} karakter".replace(",", " ")
                    if ws.text else "metin yok")
        bits.append(f"tokenizer {ws.tokenizer_kind} · {ws.tokenizer.vocab_size} token"
                    if ws.tokenizer is not None else "tokenizer yok")
        params = ws.model_config.n_params()
        bits.append(f"model {params/1e6:.2f}M parametre"
                    + (" · eğitildi" if ws.model is not None else " · henüz eğitilmedi"))
        self.status.setText("     ".join(bits))

        nxt = (ws.blocker("tokenizer") or ws.blocker("model")
               or ws.blocker("train") or ws.blocker("generate"))
        self.rail_note.setText(nxt or "Sıradaki: üret ✨")


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("LLMcompoz")
    app.setFont(theme.base_font())
    app.setStyleSheet(theme.stylesheet())
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
