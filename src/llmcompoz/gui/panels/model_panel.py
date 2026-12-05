"""Stage 3 — the shape of the network.

Four sliders, and the parameter count moves as you drag them. That live number
is the lesson: doubling the embedding width costs four times the parameters in
every attention block, while adding a layer costs the same amount each time.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget,
)

from .. import theme
from ..widgets import Card, Stat, hint, lead, separator, title


class Dial(QWidget):
    """A slider with its name, its current value and one line of why it matters."""

    def __init__(self, name: str, note: str, low: int, high: int, value: int,
                 step: int = 1, on_change=None):
        super().__init__()
        self.on_change = on_change
        self.step = step
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        head = QHBoxLayout()
        self.name = QLabel(name)
        self.value_label = QLabel(str(value))
        self.value_label.setStyleSheet(
            f"font-family:'{theme.mono()}'; color:{theme.ACCENT}; font-weight:700;")
        head.addWidget(self.name)
        head.addStretch(1)
        head.addWidget(self.value_label)
        box.addLayout(head)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(low // step, high // step)
        self.slider.setValue(value // step)
        self.slider.valueChanged.connect(self._changed)
        box.addWidget(self.slider)
        box.addWidget(hint(note))

    def _changed(self, raw: int) -> None:
        self.value_label.setText(str(raw * self.step))
        if self.on_change:
            self.on_change(raw * self.step)

    def value(self) -> int:
        return self.slider.value() * self.step

    def set_value(self, value: int) -> None:
        self.slider.setValue(value // self.step)


class ModelPanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.ws.tokenizer_changed.connect(self.refresh)

        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Model"))
        box.addWidget(lead(
            "Bir GPT üç şeyden ibarettir: kelimeleri vektöre çeviren bir tablo, üst üste "
            "dizilmiş transformer blokları, ve en sonda hangi token'ın geleceğini söyleyen "
            "bir katman. Aşağıdaki dört sayı bu yapının tamamını belirler."))

        stats = QHBoxLayout(); stats.setSpacing(12)
        self.s_params = Stat("parametre", live=True)
        self.s_vocab = Stat("sözlük")
        self.s_ctx = Stat("bağlam")
        self.s_head_dim = Stat("head boyutu")
        for s in (self.s_params, self.s_vocab, self.s_ctx, self.s_head_dim):
            stats.addWidget(s)
        box.addLayout(stats)

        cfg = self.ws.model_config
        dials = Card("MİMARİ")
        grid = QGridLayout(); grid.setHorizontalSpacing(28); grid.setVerticalSpacing(14)
        self.d_layer = Dial(
            "Katman (n_layer)", "Her katman bir öncekinin çıkarımı üzerine kurar. "
            "Derinlik uzun bağlantıları yakalar; maliyeti katman başına sabittir.",
            1, 12, cfg.n_layer, 1, self._changed)
        self.d_head = Dial(
            "Head (n_head)", "Dikkat kaç paralel bakış açısına bölünür. Biri sözdizimini, "
            "biri konuyu izleyebilir. n_embd'ye tam bölünmeli.",
            1, 16, cfg.n_head, 1, self._changed)
        self.d_embd = Dial(
            "Embedding (n_embd)", "Her token'ın vektör genişliği — modelin \"düşünme payı\". "
            "İki katına çıkarmak dikkat ağırlıklarını dört katına çıkarır.",
            32, 512, cfg.n_embd, 32, self._changed)
        self.d_block = Dial(
            "Bağlam (block_size)", "Model aynı anda kaç token geriye bakabilir. Bunun "
            "ötesindeki her şey yok sayılır; maliyeti karesiyle artar.",
            16, 512, cfg.block_size, 16, self._changed)
        grid.addWidget(self.d_layer, 0, 0)
        grid.addWidget(self.d_head, 0, 1)
        grid.addWidget(self.d_embd, 1, 0)
        grid.addWidget(self.d_block, 1, 1)
        dials.box.addLayout(grid)
        dials.add(separator())
        self.warning = hint("", strong=True)
        dials.add(self.warning)
        box.addWidget(dials)

        anatomy = Card("BU AYARLARLA AĞ")
        self.anatomy = QLabel()
        self.anatomy.setStyleSheet(
            f"font-family:'{theme.mono()}'; color:{theme.TEXT_DIM}; font-size:9pt;")
        self.anatomy.setTextFormat(Qt.TextFormat.PlainText)
        anatomy.add(self.anatomy)
        box.addWidget(anatomy, 1)

        self.refresh()

    # ------------------------------------------------------------ changes
    def _changed(self, _value: int) -> None:
        cfg = self.ws.model_config
        cfg.n_layer = self.d_layer.value()
        cfg.n_head = self.d_head.value()
        cfg.n_embd = self.d_embd.value()
        cfg.block_size = self.d_block.value()
        self.ws.model = None        # the shape moved: any trained weights no longer fit
        self.ws.touch_config()
        self.refresh()

    def refresh(self) -> None:
        cfg = self.ws.model_config
        if self.ws.tokenizer is not None:
            cfg.vocab_size = self.ws.tokenizer.vocab_size

        params = cfg.n_params()
        self.s_params.set(f"{params/1e6:.2f}M" if params >= 1e6 else f"{params/1e3:.1f}K")
        self.s_vocab.set(str(cfg.vocab_size))
        self.s_ctx.set(str(cfg.block_size))
        divides = cfg.n_embd % cfg.n_head == 0
        self.s_head_dim.set(str(cfg.n_embd // cfg.n_head) if divides else "✗")

        if not divides:
            self.warning.setText(
                f"⚠  n_embd ({cfg.n_embd}) n_head'e ({cfg.n_head}) tam bölünmüyor. "
                f"Dikkat kafalara eşit paylaştırılamaz — eğitim bu haliyle başlamaz.")
            self.warning.setStyleSheet(f"color:{theme.ERR};")
        else:
            self.warning.setText(
                f"✓  Her head {cfg.n_embd // cfg.n_head} boyutlu bir alt uzaya bakıyor.")
            self.warning.setStyleSheet(f"color:{theme.OK};")

        e, v, L = cfg.n_embd, cfg.vocab_size, cfg.n_layer
        per_block = 4 * e * e + 2 * (e * 4 * e)
        self.anatomy.setText(
            f"token embedding      {v:>6} × {e:<4}   = {v*e:>12,}\n"
            f"pozisyon embedding   {cfg.block_size:>6} × {e:<4}   = {cfg.block_size*e:>12,}\n"
            f"\n"
            f"{L} × transformer blok:\n"
            f"    dikkat (q,k,v,çıkış)  4 × {e}×{e}  = {4*e*e:>12,}\n"
            f"    MLP (4× genişlet)     2 × {e}×{4*e} = {2*e*4*e:>12,}\n"
            f"    blok başına                        = {per_block:>12,}\n"
            f"    {L} blok toplam                     = {L*per_block:>12,}\n"
            f"\n"
            f"çıkış katmanı        {e:>6} × {v:<4}   = {e*v:>12,}\n"
            f"{'─'*54}\n"
            f"toplam                                 = {cfg.n_params():>12,}"
            .replace(",", " "))
