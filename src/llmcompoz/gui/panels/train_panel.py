"""Stage 4 — training, watched live.

The loop runs on a worker thread and reports back by signal, so the loss curve
moves while the window stays usable and Stop actually stops. Everything that
makes training legible is on this screen: the curve, the step rate, and a log
that says what just happened rather than scrolling numbers.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox, QHBoxLayout, QPlainTextEdit, QPushButton,
    QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from ...core.model import GPT
from ...core.trainer import Trainer, resolve_device
from ..widgets import Card, LossChart, Stat, hint, lead, title


class _Worker(QObject):
    """Owns the training loop on its own thread."""
    step = Signal(int, float)
    evaluated = Signal(int, dict)
    finished = Signal(str)          # the checkpoint path, or "" when stopped early

    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.trainer: Trainer | None = None
        self._stop = False

    def stop(self) -> None:
        self._stop = True
        if self.trainer is not None:
            self.trainer.stop()

    def run(self) -> None:
        ws = self.ws
        try:
            ids = ws.tokenizer.encode(ws.text)
            data = torch.tensor(ids, dtype=torch.long)
            split = int(0.9 * len(data))
            train_data = data[:split]
            val_data = data[split:] if len(data) - split > 8 else None

            cfg = ws.model_config
            cfg.block_size = min(cfg.block_size, max(8, len(train_data) // 4))
            model = ws.model if ws.model is not None else GPT(cfg)
            self.trainer = Trainer(model, cfg, ws.train_config)
            self.trainer.train(
                train_data, val_data,
                on_step=lambda s, loss: self.step.emit(s, loss),
                on_eval=lambda s, d: self.evaluated.emit(s, d),
            )
            ws.set_model(model)
            path = self.trainer.save_checkpoint()
            self.finished.emit("" if self._stop else str(path))
        except Exception as error:                    # a worker must never die silently
            self.evaluated.emit(-1, {"error": str(error)})
            self.finished.emit("")


class TrainPanel(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.ws = workspace
        self.ws.tokenizer_changed.connect(self._refresh_ready)
        self.thread: QThread | None = None
        self.worker: _Worker | None = None
        self._started_at = 0.0

        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Eğitim"))
        box.addWidget(lead(
            "Model her adımda metinden rastgele bir pencere alır, bir sonraki token'ı tahmin "
            "eder, ne kadar yanıldığını ölçer (loss) ve ağırlıklarını o yanılgıyı azaltacak "
            "yönde azıcık oynatır. Öğrenmenin tamamı budur."))

        stats = QHBoxLayout(); stats.setSpacing(12)
        self.s_step = Stat("adım", live=True)
        self.s_loss = Stat("loss", live=True)
        self.s_val = Stat("doğrulama")
        self.s_rate = Stat("adım/sn")
        self.s_device = Stat("cihaz")
        for s in (self.s_step, self.s_loss, self.s_val, self.s_rate, self.s_device):
            stats.addWidget(s)
        box.addLayout(stats)
        self.s_device.set(resolve_device("auto"))

        controls = Card("AYARLAR")
        row = QHBoxLayout(); row.setSpacing(10)
        self.steps = QSpinBox(); self.steps.setRange(10, 100000)
        self.steps.setValue(self.ws.train_config.max_steps); self.steps.setPrefix("adım  ")
        self.batch = QSpinBox(); self.batch.setRange(1, 256)
        self.batch.setValue(self.ws.train_config.batch_size); self.batch.setPrefix("batch  ")
        self.lr = QDoubleSpinBox(); self.lr.setRange(1e-5, 1e-2)
        self.lr.setDecimals(5); self.lr.setSingleStep(1e-4)
        self.lr.setValue(self.ws.train_config.lr); self.lr.setPrefix("öğrenme hızı  ")
        self.start_btn = QPushButton("Eğitimi başlat")
        self.start_btn.setObjectName("Primary")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Durdur")
        self.stop_btn.setObjectName("Danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        for w in (self.steps, self.batch, self.lr):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.stop_btn)
        row.addWidget(self.start_btn)
        controls.box.addLayout(row)
        controls.add(hint(
            "Öğrenme hızı fazla büyükse loss zıplar ve patlar; fazla küçükse yerinde sayar. "
            "3e-4 küçük modeller için güvenli bir başlangıçtır. Batch, her adımda kaç "
            "pencerenin ortalamasının alındığıdır — büyüğü daha az gürültülü ama daha yavaş."))
        self.blocker = hint("", strong=True)
        controls.add(self.blocker)
        box.addWidget(controls)

        split = QSplitter(Qt.Orientation.Horizontal)
        chart_card = Card("LOSS EĞRİSİ")
        self.chart = LossChart()
        chart_card.add(self.chart)
        chart_card.add(hint(
            "Mavi: eğitim verisindeki loss. Mor: modelin hiç görmediği metindeki loss. "
            "Mor düşmeyi bırakıp yükselmeye başlarsa model ezberlemeye geçmiştir."))
        log_card = Card("GÜNLÜK")
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        log_card.add(self.log)
        split.addWidget(chart_card)
        split.addWidget(log_card)
        split.setSizes([620, 380])
        box.addWidget(split, 1)

        self._refresh_ready()

    # ------------------------------------------------------------ readiness
    def _refresh_ready(self) -> None:
        blocked = self.ws.blocker("train")
        running = self.thread is not None
        self.start_btn.setEnabled(blocked is None and not running)
        self.blocker.setText(blocked or "")
        self.blocker.setVisible(bool(blocked))

    # ------------------------------------------------------------ run
    def start(self) -> None:
        if self.ws.blocker("train") or self.thread is not None:
            return
        cfg = self.ws.model_config
        if cfg.n_embd % cfg.n_head:
            self._say(f"✗ n_embd ({cfg.n_embd}) n_head'e ({cfg.n_head}) bölünmüyor — "
                      f"🧠 Model sekmesinden düzelt.")
            return

        tcfg = self.ws.train_config
        tcfg.max_steps = self.steps.value()
        tcfg.batch_size = self.batch.value()
        tcfg.lr = self.lr.value()

        self.log.clear()
        self.chart.reset(tcfg.max_steps)
        self._say(f"▶ {cfg.n_params():,} parametreli model, {tcfg.max_steps} adım, "
                  f"cihaz {resolve_device(tcfg.device)}".replace(",", " "))
        self._started_at = time.time()

        self.thread = QThread()
        self.worker = _Worker(self.ws)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.step.connect(self._on_step)
        self.worker.evaluated.connect(self._on_eval)
        self.worker.finished.connect(self._on_finished)
        self.thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self._say("■ durduruluyor…")
            self.stop_btn.setEnabled(False)

    # ------------------------------------------------------------ signals
    def _on_step(self, step: int, loss: float) -> None:
        self.s_step.set(str(step))
        self.s_loss.set(f"{loss:.4f}")
        if step % 2 == 0:
            self.chart.add_train(step, loss)
        elapsed = time.time() - self._started_at
        if elapsed > 0:
            self.s_rate.set(f"{(step + 1) / elapsed:.1f}")
        if step % 100 == 0:
            self._say(f"adım {step:>6}   loss {loss:.4f}")

    def _on_eval(self, step: int, values: dict) -> None:
        if "error" in values:
            self._say(f"✗ {values['error']}")
            return
        if "val" in values:
            self.s_val.set(f"{values['val']:.4f}")
            self.chart.add_val(step, values["val"])
        parts = "   ".join(f"{k} {v:.4f}" for k, v in values.items())
        self._say(f"  değerlendirme {step:>6}   {parts}")

    def _on_finished(self, checkpoint: str) -> None:
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None
        self.stop_btn.setEnabled(False)
        self._refresh_ready()
        if checkpoint:
            self.ws.last_checkpoint = Path(checkpoint)
            self._say(f"✓ bitti — checkpoint: {checkpoint}")
            self._say("  artık ✨ Üretim sekmesinde modele yazdırabilirsin.")
        else:
            self._say("■ durduruldu. Model bellekte kaldı — Üretim sekmesi çalışır.")

    def _say(self, line: str) -> None:
        self.log.appendPlainText(line)
