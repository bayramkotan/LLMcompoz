"""GGUF engine — llama.cpp under the hood, same as LM Studio.

The import of llama_cpp is deliberately lazy: it's a compiled dependency and
we don't want `import llmcompoz` to fail (or take a second) on machines that
only care about the from-scratch side. Install it with:

    pip install llmcompoz[gguf]

Note that `info()` works with no engine installed at all — it reads the file
header directly. Browsing and inspecting models never requires the runtime.
"""
from __future__ import annotations

from typing import Iterator

from .base import ModelInfo, Runtime


class GGUFRuntime(Runtime):
    engine = "gguf"

    def __init__(self, path):
        super().__init__(path)
        self._llm = None

    def info(self) -> ModelInfo:
        # Pure-Python header read — no llama_cpp needed.
        from ..gguf_meta import to_model_info
        return to_model_info(self.path)

    def load(self, n_ctx: int = 4096, n_gpu_layers: int = 0,
             n_threads: int | None = None, verbose: bool = False, **kw) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise ImportError(
                "GGUF motoru kurulu değil. Kurmak için: pip install llmcompoz[gguf]"
            ) from e

        self._llm = Llama(
            model_path=str(self.path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=verbose,
            **kw,
        )
        self._loaded = True

    def generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.8, top_p: float = 0.95,
                 stop: list[str] | None = None) -> Iterator[str]:
        if not self._loaded:
            raise RuntimeError("model yüklenmedi — önce load() çağır")
        stream = self._llm(
            prompt, max_tokens=max_tokens, temperature=temperature,
            top_p=top_p, stop=stop or [], stream=True,
        )
        for chunk in stream:
            piece = chunk["choices"][0]["text"]
            if piece:
                yield piece

    def unload(self) -> None:
        self._llm = None
        super().unload()
