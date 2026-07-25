"""LLMcompoz main window — six tabs, one per stage of a model's life.

This scaffold wires up the tab shell and a placeholder per panel. Each panel
gets fleshed out in its own file under gui/panels/ so the window stays small.
The tab order tells the story left to right: data -> tokenizer -> model ->
train -> generate -> learn.
"""
from __future__ import annotations

import sys

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QLabel, QVBoxLayout, QWidget
)
from PySide6.QtCore import Qt

from .. import __version__

TABS = [
    ("📄 Veri", "Metni yükle, karakter/token sayısını ve sözlük boyutunu gör."),
    ("🔤 Tokenizer", "Char vs BPE seç; bir cümlenin token'lara nasıl bölündüğünü canlı izle."),
    ("🧠 Model", "Katman/head/embedding ayarla; parametre sayısını anında hesapla."),
    ("🏋️ Eğitim", "Canlı loss eğrisi, adım adım log, checkpoint kaydet."),
    ("✨ Üretim", "Prompt gir; temperature/top-k oynat; token token üretimi izle."),
    ("📚 Öğren", "Her aşamanın altında ne olduğunu anlatan kavram notları."),
]


def _placeholder(title: str, desc: str) -> QWidget:
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setAlignment(Qt.AlignCenter)
    h = QLabel(title)
    h.setStyleSheet("font-size: 20px; font-weight: 600;")
    h.setAlignment(Qt.AlignCenter)
    d = QLabel(desc)
    d.setWordWrap(True)
    d.setAlignment(Qt.AlignCenter)
    d.setStyleSheet("color: #888; margin-top: 8px;")
    layout.addWidget(h)
    layout.addWidget(d)
    return w


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"LLMcompoz {__version__} — sıfırdan bir dil modeli")
        self.resize(960, 640)
        tabs = QTabWidget()
        for title, desc in TABS:
            tabs.addTab(_placeholder(title, desc), title)
        self.setCentralWidget(tabs)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
