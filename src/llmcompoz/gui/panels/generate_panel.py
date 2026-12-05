"""Stage 5 — making the model write, one token at a time.

Generation streams: each token appears as it is sampled, because watching the
text assemble is what makes "it predicts the next token" concrete. The two
sliders are the whole of sampling — temperature flattens or sharpens the
distribution, top-k cuts off its tail.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSlider, QSpinBox,
    QVBoxLayout, QWidget,
)

from ...core.sampler import generate_text
from .. import theme
from ..widgets import Card, hint, lead, title


class _Worker(QObject):
    token = Signal(str)
    finished = Signal()

    def __init__(self, workspace, prompt, max_tokens, temperature, top_k):
        super().__init__()
        self.ws = workspace
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_k = top_k
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            def on_token(piece: str) -> None:
                if not self._stop:
                    self.token.emit(piece)
            generate_text(
                self.ws.model, self.ws.tokenizer, self.prompt,
                max_new_tokens=self.max_tokens, temperature=self.temperature,
                top_k=self.top_k, device="cpu", on_token=on_token)
        except Exception as error:
            self.token.emit(f"\n\n[üretim durdu: {error}]")
        self.finished.emit()


class GeneratePanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.ws.model_changed.connect(self._refresh_ready)
        self.thread: QThread | None = None
        self.worker: _Worker | None = None

        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Üretim"))
        box.addWidget(lead(
            "Model tek bir şey yapar: eldeki metne bakıp sıradaki token için bir olasılık "
            "dağılımı üretir. Üretim, o dağılımdan bir token çekip metne eklemek ve bunu "
            "tekrar tekrar yapmaktır — aşağıda tam olarak bunu izliyorsun."))

        prompt_card = Card("BAŞLANGIÇ METNİ")
        self.prompt = QPlainTextEdit("To be")
        self.prompt.setMaximumHeight(90)
        prompt_card.add(self.prompt)

        row = QHBoxLayout(); row.setSpacing(18)
        self.temp = self._slider("Temperature", 10, 200, 80, row)
        self.topk = self._slider("Top-k", 0, 100, 0, row)
        self.count = QSpinBox(); self.count.setRange(16, 4000)
        self.count.setValue(300); self.count.setPrefix("token  ")
        row.addWidget(self.count)
        self.go_btn = QPushButton("Üret")
        self.go_btn.setObjectName("Primary")
        self.go_btn.clicked.connect(self.generate)
        self.stop_btn = QPushButton("Durdur")
        self.stop_btn.setObjectName("Danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.stop_btn)
        row.addWidget(self.go_btn)
        prompt_card.box.addLayout(row)
        self.explain = hint("")
        prompt_card.add(self.explain)
        self.blocker = hint("", strong=True)
        prompt_card.add(self.blocker)
        box.addWidget(prompt_card)

        out = Card("ÜRETİLEN METİN")
        self.output = QPlainTextEdit(); self.output.setReadOnly(True)
        out.add(self.output)
        box.addWidget(out, 1)

        self._explain()
        self._refresh_ready()

    def _slider(self, name: str, low: int, high: int, value: int, row: QHBoxLayout) -> QSlider:
        holder = QWidget()
        col = QVBoxLayout(holder); col.setContentsMargins(0, 0, 0, 0); col.setSpacing(2)
        head = QHBoxLayout()
        label = QLabel(name)
        value_label = QLabel()
        value_label.setStyleSheet(
            f"font-family:'{theme.mono()}'; color:{theme.ACCENT}; font-weight:700;")
        head.addWidget(label); head.addStretch(1); head.addWidget(value_label)
        col.addLayout(head)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high); slider.setValue(value)
        slider.setMinimumWidth(150)
        col.addWidget(slider)
        slider.value_label = value_label
        slider.valueChanged.connect(lambda _v: self._explain())
        row.addWidget(holder, 1)
        return slider

    # ------------------------------------------------------------ state
    def _explain(self) -> None:
        t = self.temp.value() / 100
        k = self.topk.value()
        self.temp.value_label.setText(f"{t:.2f}")
        self.topk.value_label.setText("kapalı" if k == 0 else str(k))
        if t < 0.5:
            mood = "Düşük temperature: model hep en olası token'ı seçer — tutarlı ama tekrarlayan metin."
        elif t > 1.2:
            mood = "Yüksek temperature: dağılım düzleşir, düşük olasılıklı token'lar da gelir — yaratıcı ama dağınık."
        else:
            mood = "Orta temperature: tutarlılık ile çeşitlilik arasında denge."
        tail = ("" if k == 0 else
                f" Top-k {k}: her adımda yalnızca en olası {k} token arasından seçilir, "
                f"kuyruk tamamen kesilir.")
        self.explain.setText(mood + tail)

    def _refresh_ready(self) -> None:
        blocked = self.ws.blocker("generate")
        running = self.thread is not None
        self.go_btn.setEnabled(blocked is None and not running)
        self.blocker.setText(blocked or "")
        self.blocker.setVisible(bool(blocked))

    # ------------------------------------------------------------ run
    def generate(self) -> None:
        if self.ws.blocker("generate") or self.thread is not None:
            return
        self.output.clear()
        self.output.setPlainText(self.prompt.toPlainText())
        self.thread = QThread()
        self.worker = _Worker(
            self.ws, self.prompt.toPlainText(), self.count.value(),
            self.temp.value() / 100, self.topk.value() or None)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.token.connect(self._append)
        self.worker.finished.connect(self._done)
        self.thread.start()
        self.go_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.stop_btn.setEnabled(False)

    def _append(self, piece: str) -> None:
        cursor = self.output.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(piece)
        self.output.setTextCursor(cursor)

    def _done(self) -> None:
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None
        self.stop_btn.setEnabled(False)
        self._refresh_ready()
