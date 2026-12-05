"""What the panels share.

Each panel owns its controls; the thing they all talk about — the text, the
tokenizer trained on it, the model built from it — lives here, and the signals
let a panel react without knowing which other panel caused the change.

This is also what makes the window teach: the Train panel can refuse to start
and say *why* ("önce bir tokenizer eğit"), because it can see the whole chain.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..core.config import ModelConfig, TrainConfig


class Workspace(QObject):
    text_changed = Signal()
    tokenizer_changed = Signal()
    model_changed = Signal()
    config_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.text: str = ""
        self.text_path: Path | None = None
        self.tokenizer = None
        self.tokenizer_kind: str = "char"
        self.model = None
        self.model_config = ModelConfig()
        self.train_config = TrainConfig()
        self.last_checkpoint: Path | None = None

    # ------------------------------------------------------------ text
    def set_text(self, text: str, path: Path | None = None) -> None:
        self.text = text
        self.text_path = path
        # the old tokenizer was trained on other text: its vocabulary no
        # longer matches, so it goes with it rather than failing later
        self.tokenizer = None
        self.model = None
        self.text_changed.emit()
        self.tokenizer_changed.emit()
        self.model_changed.emit()

    # ------------------------------------------------------------ tokenizer
    def set_tokenizer(self, tokenizer, kind: str) -> None:
        self.tokenizer = tokenizer
        self.tokenizer_kind = kind
        self.model_config.vocab_size = tokenizer.vocab_size
        self.model = None          # a model's embedding table is vocab-sized
        self.tokenizer_changed.emit()
        self.config_changed.emit()
        self.model_changed.emit()

    # ------------------------------------------------------------ model
    def set_model(self, model) -> None:
        self.model = model
        self.model_changed.emit()

    def touch_config(self) -> None:
        self.config_changed.emit()

    # ------------------------------------------------------------ readiness
    def blocker(self, stage: str) -> str | None:
        """What is missing before `stage` can run — the text of the hint shown
        in place of the button, instead of a disabled control with no reason."""
        if stage in ("tokenizer", "model", "train", "generate") and not self.text:
            return "Önce 📄 Veri sekmesinden bir metin yükle."
        if stage in ("model", "train", "generate") and self.tokenizer is None:
            return "Önce 🔤 Tokenizer sekmesinde bir tokenizer eğit."
        if stage == "generate" and self.model is None:
            return "Önce 🏋️ Eğitim sekmesinde modeli eğit (veya bir checkpoint yükle)."
        return None
