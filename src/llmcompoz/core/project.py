"""A model you made, as a folder: text, tokenizer, weights and the story of its training, together.

    project.json     name, sizes, settings, the loss history and the samples
    tokenizer.json   kept with the weights, because without it their numbers mean nothing
    model.pt         the weights and the optimizer's memory, so training can go on later
    corpus.txt       what it was trained on
"""
from __future__ import annotations

import json
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .config import ModelConfig, TrainConfig
from .paths import projects_dir, write_atomic
from .tokenizer import Tokenizer


def slug(name: str) -> str:
    name = name.replace("ı", "i")
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-") or "model"


@dataclass
class Project:
    name: str = ""
    folder: Path | None = None
    text: str = ""
    text_name: str = ""
    tokenizer: Tokenizer | None = None
    config: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    model: object | None = None                 # a core.model.GPT, once there is one
    optimizer: dict | None = None
    step: int = 0
    losses: list = field(default_factory=list)  # [step, loss]
    evals: list = field(default_factory=list)   # [step, train, val]
    samples: list = field(default_factory=list) # [step, text]
    seconds: float = 0.0
    created: float = 0.0
    chat: dict | None = None                    # the words around a question, once it was taught to answer (tune.py)

    @property
    def trained(self) -> bool:
        return self.model is not None and self.step > 0

    def forget_model(self) -> None:
        """The shape, the tokens or the text changed: the old weights no longer belong to it."""
        self.model = self.optimizer = None
        self.step, self.seconds = 0, 0.0
        self.losses, self.evals, self.samples = [], [], []
        self.folder = self.chat = None

    def save(self) -> Path:
        import torch

        if self.model is None or self.tokenizer is None:
            raise ValueError("there is nothing trained to save yet")
        if self.folder is None:
            self.name = self.name or time.strftime("model %Y-%m-%d %H.%M")
            base = folder = projects_dir() / slug(self.name)
            n = 2
            while folder.exists():
                folder = base.with_name(f"{base.name}-{n}")
                n += 1
            self.folder = folder
            self.created = time.time()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(self.folder / "tokenizer.json")
        write_atomic(self.folder / "corpus.txt", self.text)
        tmp = self.folder / "model.pt.tmp"
        torch.save({"model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                              if not (self.config.tie and k == "head.weight")},
                    "optimizer": self.optimizer}, tmp)
        tmp.replace(self.folder / "model.pt")
        write_atomic(self.folder / "project.json", json.dumps({
            "format": 1, "name": self.name, "created": self.created, "text_name": self.text_name,
            "step": self.step, "seconds": round(self.seconds, 1), "config": self.config.to_dict(),
            "train": self.train.to_dict(), "losses": _thin(self.losses), "evals": self.evals,
            "samples": self.samples, "chat": self.chat}, ensure_ascii=False, indent=1))
        return self.folder

    @classmethod
    def load(cls, folder: Path) -> "Project":
        import torch

        from .model import GPT

        folder = Path(folder)
        raw = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        p = cls(name=raw["name"], folder=folder, text_name=raw.get("text_name", ""), step=raw["step"],
                seconds=raw.get("seconds", 0), created=raw.get("created", 0),
                config=ModelConfig.from_dict(raw["config"]), train=TrainConfig.from_dict(raw["train"]),
                losses=raw.get("losses", []), evals=raw.get("evals", []), samples=raw.get("samples", []), chat=raw.get("chat"))
        corpus = folder / "corpus.txt"
        p.text = corpus.read_text(encoding="utf-8") if corpus.exists() else ""
        p.tokenizer = Tokenizer.load(folder / "tokenizer.json")
        stored = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        p.model = GPT(p.config)
        missing, unexpected = p.model.load_state_dict(stored["model"], strict=False)
        if unexpected or [m for m in missing if not (p.config.tie and m == "head.weight")]:
            raise ValueError(f"{folder.name}: the weights do not fit the network ({missing}, {unexpected})")
        p.model.eval()
        p.optimizer = stored.get("optimizer")
        return p

    def rename(self, name: str) -> None:
        self.name = name
        if self.folder:
            path = self.folder / "project.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["name"] = name
            write_atomic(path, json.dumps(raw, ensure_ascii=False, indent=1))


def _thin(points: list, limit: int = 4000) -> list:
    if len(points) <= limit:
        return points
    stride = len(points) // limit + 1
    return points[::stride] + ([points[-1]] if (len(points) - 1) % stride else [])


def list_projects() -> list[dict]:
    """What is saved, newest first, read without loading any weights."""
    out = []
    root = projects_dir()
    for path in root.glob("*/project.json") if root.exists() else []:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            cfg = ModelConfig.from_dict(raw["config"])
            out.append({"name": raw["name"], "folder": path.parent, "step": raw["step"], "params": cfg.n_params(),
                        "config": cfg, "created": raw.get("created", 0), "text_name": raw.get("text_name", ""), "chat": raw.get("chat"),
                        "loss": (raw.get("evals") or [[0, None, None]])[-1][1:]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda p: -p["created"])


def delete_project(folder: Path) -> None:
    folder = Path(folder).resolve()
    if folder.parent != projects_dir().resolve() or not (folder / "project.json").exists():
        raise ValueError(f"not a project folder: {folder}")
    shutil.rmtree(folder)
