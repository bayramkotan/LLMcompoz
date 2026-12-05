"""Transformers engine — full-precision PyTorch, for inspection and learning.

GGUF is what you use to actually run a model on a laptop. This backend exists
for the other half of the app: with a transformers model you hold real
`torch.nn.Module` objects, so the Academy panel can walk the layer tree, pull
out attention weights, and compare them side by side with the transformer you
wrote yourself in core/model.py.

    pip install llmcompoz[hf]
"""
from __future__ import annotations

import json
from typing import Iterator

from .base import ModelInfo, Runtime


class HFRuntime(Runtime):
    engine = "hf"

    def __init__(self, path):
        super().__init__(path)
        self._model = None
        self._tokenizer = None

    def info(self) -> ModelInfo:
        """Read config.json — again, without loading weights."""
        cfg_path = self.path / "config.json" if self.path.is_dir() else None
        cfg = {}
        if cfg_path and cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        size = None
        if self.path.is_dir():
            size = sum(f.stat().st_size for f in self.path.rglob("*")
                       if f.is_file())

        arch_list = cfg.get("architectures") or []
        return ModelInfo(
            name=self.path.name,
            path=str(self.path),
            engine="hf",
            architecture=cfg.get("model_type") or (arch_list[0] if arch_list else None),
            n_layer=cfg.get("num_hidden_layers"),
            n_head=cfg.get("num_attention_heads"),
            n_head_kv=cfg.get("num_key_value_heads"),
            n_embd=cfg.get("hidden_size"),
            context_length=cfg.get("max_position_embeddings"),
            vocab_size=cfg.get("vocab_size"),
            quantization=cfg.get("torch_dtype"),
            file_size=size,
            extra={"config": cfg},
        )

    def load(self, device: str = "auto", dtype: str = "auto", **kw) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Transformers motoru kurulu değil. Kurmak için: pip install llmcompoz[hf]"
            ) from e
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = None if dtype == "auto" else getattr(torch, dtype)

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self._model = AutoModelForCausalLM.from_pretrained(
            str(self.path), dtype=torch_dtype, **kw
        ).to(device)
        self._model.eval()
        self._device = device
        self._loaded = True

    def generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.8, top_p: float = 0.95,
                 stop: list[str] | None = None) -> Iterator[str]:
        if not self._loaded:
            raise RuntimeError("model yüklenmedi — önce load() çağır")
        import torch

        ids = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        past, cur = None, ids.input_ids
        text_so_far = ""
        with torch.no_grad():
            for _ in range(max_tokens):
                out = self._model(cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :] / max(temperature, 1e-6)
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1)
                cur = nxt
                piece = self._tokenizer.decode(nxt[0])
                text_so_far += piece
                yield piece
                if stop and any(s in text_so_far for s in stop):
                    break

    def layer_tree(self) -> list[str]:
        """Educational: list the module tree of a loaded model."""
        if not self._loaded:
            raise RuntimeError("model yüklenmedi")
        return [f"{name}: {mod.__class__.__name__}"
                for name, mod in self._model.named_modules() if name]

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        super().unload()
