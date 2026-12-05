"""The local model library — what's on this machine, and how to open it.

Scans a models directory and figures out, per entry, which engine can run it:
a *.gguf file goes to the GGUF runtime, a folder with config.json goes to
transformers, and our own checkpoints (model_*.pt + .json) go to the Compose
side. The GUI's Models panel is a view over this.
"""
from __future__ import annotations

import os
from pathlib import Path

from .base import ModelInfo, Runtime
from .gguf import GGUFRuntime
from .hf import HFRuntime


def default_models_dir() -> Path:
    """Where downloaded models live. Overridable via LLMCOMPOZ_MODELS."""
    env = os.environ.get("LLMCOMPOZ_MODELS")
    if env:
        return Path(env)
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    return base / "llmcompoz" / "models"


def runtime_for(path: str | Path) -> Runtime:
    """Pick the engine that can open this path."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        return GGUFRuntime(path)
    if path.is_dir() and (path / "config.json").exists():
        return HFRuntime(path)
    raise ValueError(f"tanınmayan model biçimi: {path}")


class ModelRegistry:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else default_models_dir()

    def ensure_root(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def scan(self) -> list[ModelInfo]:
        """List every model we can identify, reading headers only."""
        if not self.root.exists():
            return []
        found: list[ModelInfo] = []

        for gguf in sorted(self.root.rglob("*.gguf")):
            try:
                found.append(GGUFRuntime(gguf).info())
            except Exception as e:                       # unreadable/partial file
                found.append(ModelInfo(name=gguf.name, path=str(gguf),
                                       engine="gguf",
                                       extra={"error": str(e)}))

        for cfg in sorted(self.root.rglob("config.json")):
            folder = cfg.parent
            try:
                found.append(HFRuntime(folder).info())
            except Exception as e:
                found.append(ModelInfo(name=folder.name, path=str(folder),
                                       engine="hf", extra={"error": str(e)}))
        return found

    def total_size(self) -> int:
        if not self.root.exists():
            return 0
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
