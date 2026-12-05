"""Hazır modeller — the local library, and what is actually inside a model file.

This is the half of LLMcompoz that overlaps LM Studio: point it at a .gguf or a
transformers folder and run it. The part that does not overlap is the right-hand
column — layer count, head count, grouped-query attention, quantization scheme
and the KV-cache cost, all read straight out of the file header without loading
a single weight, so you can see what a model *is* before you spend 8 GB of RAM
finding out.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QSplitter, QVBoxLayout, QWidget,
)

from ...core.runtime import ModelRegistry, runtime_for
from .. import theme
from ..widgets import Card, Stat, hint, lead, separator, title


class ModelsPanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.registry = ModelRegistry()
        self.current = None

        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Hazır modeller"))
        box.addWidget(lead(
            "Kendi modelini eğitmek öğretir; hazır bir modeli çalıştırmak işe yarar. "
            "Bu sekme ikincisi için: GGUF dosyalarını ve transformers klasörlerini tanır. "
            "Sağdaki döküm dosyanın başlığından okunur — model belleğe yüklenmeden."))

        stats = QHBoxLayout(); stats.setSpacing(12)
        self.s_count = Stat("model")
        self.s_size = Stat("toplam boyut")
        self.s_engine = Stat("motor")
        for s in (self.s_count, self.s_size, self.s_engine):
            stats.addWidget(s)
        box.addLayout(stats)

        split = QSplitter(Qt.Orientation.Horizontal)

        left = Card("KÜTÜPHANE")
        self.folder_label = QLabel(str(self.registry.root))
        self.folder_label.setStyleSheet(
            f"font-family:'{theme.mono()}'; color:{theme.TEXT_FAINT}; font-size:8pt;")
        self.folder_label.setWordWrap(True)
        left.add(self.folder_label)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._selected)
        left.add(self.list)
        row = QHBoxLayout(); row.setSpacing(8)
        rescan = QPushButton("Yeniden tara")
        rescan.clicked.connect(self.rescan)
        open_btn = QPushButton("Dosya aç…")
        open_btn.clicked.connect(self.open_file)
        row.addWidget(rescan); row.addWidget(open_btn); row.addStretch(1)
        left.box.addLayout(row)
        left.add(hint(
            "Modelleri bu klasöre koy, ya da \"Dosya aç\" ile tek bir .gguf seç. "
            "Klasörü LLMCOMPOZ_MODELS değişkeniyle değiştirebilirsin."))
        split.addWidget(left)

        right = Card("MİMARİ")
        self.detail = QLabel("Soldan bir model seç.")
        self.detail.setStyleSheet(
            f"font-family:'{theme.mono()}'; color:{theme.TEXT_DIM}; font-size:9.5pt;")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        right.add(self.detail)
        right.add(separator())
        self.teach = hint("")
        right.add(self.teach)
        right.box.addStretch(1)
        split.addWidget(right)
        split.setSizes([380, 620])
        box.addWidget(split, 1)

        self.rescan()

    # ------------------------------------------------------------ library
    def rescan(self) -> None:
        self.list.clear()
        try:
            models = self.registry.scan()
        except OSError as error:
            self.detail.setText(f"Klasör okunamadı: {error}")
            return
        for info in models:
            item = QListWidgetItem(f"{info.name}")
            item.setData(Qt.ItemDataRole.UserRole, info)
            quant = f"  {info.quantization}" if info.quantization else ""
            item.setToolTip(f"{info.engine}{quant}  {info.human_size()}")
            self.list.addItem(item)
        self.s_count.set(str(len(models)))
        total = self.registry.total_size()
        self.s_size.set(f"{total/1024**3:.2f} GB" if total else "0")
        if not models:
            self.detail.setText(
                "Kütüphane boş.\n\n"
                "Bir .gguf dosyasını yukarıdaki klasöre kopyala, ya da\n"
                "\"Dosya aç…\" ile doğrudan bir dosya seç.")

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Model dosyası", "", "GGUF (*.gguf);;Tüm dosyalar (*)")
        if path:
            self._show(Path(path))

    def _selected(self, item: QListWidgetItem | None, _previous=None) -> None:
        if item is None:
            return
        info = item.data(Qt.ItemDataRole.UserRole)
        self._render(info)

    def _show(self, path: Path) -> None:
        try:
            self._render(runtime_for(path).info())
        except Exception as error:
            self.detail.setText(f"Okunamadı:\n{error}")

    # ------------------------------------------------------------ detail
    def _render(self, info) -> None:
        self.current = info
        self.s_engine.set(info.engine)
        lines = [f"{info.name}", ""]
        lines += info.summary_lines()
        if info.vocab_size:
            lines.append(f"Sözlük      : {info.vocab_size:,}".replace(",", " "))
        if info.extra.get("error"):
            lines += ["", f"⚠ {info.extra['error']}"]
        self.detail.setText("\n".join(lines))

        notes = []
        if info.n_head_kv and info.n_head and info.n_head_kv < info.n_head:
            notes.append(
                f"Bu model grouped-query attention kullanıyor: {info.n_head} sorgu head'i "
                f"ama yalnızca {info.n_head_kv} anahtar/değer head'i. KV cache {info.n_head // info.n_head_kv}× "
                f"küçülür — uzun bağlamı mümkün kılan şey tam olarak budur.")
        if info.quantization and info.quantization.startswith("Q"):
            notes.append(
                f"{info.quantization}: ağırlıklar 16 bit yerine daha az bitle saklanıyor. "
                f"Dosya küçülür ve CPU'da çalışabilir hale gelir; karşılığında çıktı biraz bozulur.")
        kv = info.kv_cache_bytes()
        if kv:
            notes.append(
                f"Tam bağlamda KV cache ~{kv/1024**3:.2f} GB yer tutar — bu, model "
                f"ağırlıklarının ÜSTÜNE gelen bellektir.")
        self.teach.setText("\n\n".join(notes))
