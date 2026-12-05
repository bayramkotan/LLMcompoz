"""One interface, two engines.

The whole point of this module: the GUI should not care whether a model is a
quantized GGUF running through llama.cpp or a full-precision checkpoint running
through transformers. Both answer the same three questions:

    info()      -> what is this model, architecturally?
    load()      -> get it into memory
    generate()  -> stream tokens back

`ModelInfo` deliberately carries more than a chat UI needs (layer count, head
count, quantization scheme, KV-cache cost). That surplus is the teaching
material the Academy panel reads — it's why this app is not a black box.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class ModelInfo:
    """Architecture facts about a model, engine-independent.

    Fields are optional because different sources expose different amounts:
    a GGUF header is rich, a bare PyTorch checkpoint tells you almost nothing.
    """
    name: str
    path: str | None = None
    engine: str = "unknown"          # "gguf" | "hf" | "compoz" (our own)
    architecture: str | None = None  # llama, qwen2, gpt2, compoz...
    n_params: int | None = None
    n_layer: int | None = None
    n_head: int | None = None
    n_head_kv: int | None = None     # < n_head means grouped-query attention
    n_embd: int | None = None
    context_length: int | None = None
    vocab_size: int | None = None
    quantization: str | None = None  # Q4_K_M, F16, none...
    file_size: int | None = None     # bytes on disk
    extra: dict = field(default_factory=dict)

    def kv_cache_bytes(self, tokens: int | None = None) -> int | None:
        """Rough KV-cache cost — the number that decides if a model fits.

        Two tensors (K and V) per layer, per token, sized by the KV head
        dimension, at 16-bit. Grouped-query attention shrinks this a lot,
        which is exactly the kind of thing worth showing a learner.
        """
        if not (self.n_layer and self.n_embd and self.n_head):
            return None
        tokens = tokens or self.context_length or 4096
        head_dim = self.n_embd // self.n_head
        kv_heads = self.n_head_kv or self.n_head
        return 2 * self.n_layer * tokens * kv_heads * head_dim * 2

    def human_size(self) -> str:
        if not self.file_size:
            return "—"
        size = float(self.file_size)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} PB"

    def summary_lines(self) -> list[str]:
        """Human-readable facts for the Models/Academy panels."""
        out = [f"Mimari      : {self.architecture or '—'}",
               f"Motor       : {self.engine}"]
        if self.n_params:
            out.append(f"Parametre   : {self.n_params/1e9:.2f}B" if self.n_params > 1e9
                       else f"Parametre   : {self.n_params:,}")
        if self.n_layer:
            out.append(f"Katman      : {self.n_layer}")
        if self.n_head:
            gqa = ""
            if self.n_head_kv and self.n_head_kv < self.n_head:
                gqa = f"  (GQA: {self.n_head_kv} KV head)"
            out.append(f"Head        : {self.n_head}{gqa}")
        if self.n_embd:
            out.append(f"Embedding   : {self.n_embd}")
        if self.context_length:
            out.append(f"Bağlam      : {self.context_length:,} token")
        if self.quantization:
            out.append(f"Kuantizasyon: {self.quantization}")
        if self.file_size:
            out.append(f"Dosya       : {self.human_size()}")
        kv = self.kv_cache_bytes()
        if kv:
            out.append(f"KV cache    : ~{kv/1024**3:.2f} GB (tam bağlamda)")
        return out


class Runtime(ABC):
    """Base class for anything that can run a model."""

    engine: str = "unknown"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def info(self) -> ModelInfo:
        """Read architecture facts. Must work WITHOUT loading the model."""

    @abstractmethod
    def load(self, **kwargs) -> None:
        """Bring the model into memory."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.8, top_p: float = 0.95,
                 stop: list[str] | None = None) -> Iterator[str]:
        """Yield generated text incrementally."""

    def unload(self) -> None:
        self._loaded = False
