"""Configuration dataclasses for LLMcompoz.

Two small, explicit config objects — no hidden defaults buried in framework
code. Everything a model needs to be reproduced lives here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Everything that defines the network's shape."""
    vocab_size: int = 65          # set by the tokenizer after training
    block_size: int = 128         # context length (max tokens the model sees)
    n_layer: int = 4              # number of transformer blocks
    n_head: int = 4               # attention heads per block
    n_embd: int = 128             # embedding / hidden dimension
    dropout: float = 0.1

    def n_params(self) -> int:
        """Rough parameter count — shown live in the Model panel.

        Token + position embeddings, then per-block: attention (4 linear
        projections of n_embd x n_embd) + MLP (2 linear of n_embd x 4*n_embd),
        then the final language-model head.
        """
        e = self.n_embd
        emb = self.vocab_size * e + self.block_size * e
        per_block = 4 * e * e + 2 * (e * 4 * e)
        head = e * self.vocab_size
        return emb + self.n_layer * per_block + head


@dataclass
class TrainConfig:
    """Everything that defines *how* the network learns."""
    lr: float = 3e-4
    batch_size: int = 32
    max_steps: int = 2000
    eval_interval: int = 200
    eval_iters: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"          # "auto" -> cuda if available else cpu
    out_dir: str = "checkpoints"


def save_config(cfg, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def load_model_config(path: str | Path) -> ModelConfig:
    return ModelConfig(**json.loads(Path(path).read_text(encoding="utf-8")))
