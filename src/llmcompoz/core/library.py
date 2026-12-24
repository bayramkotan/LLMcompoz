"""Every model on this computer: the ones you trained, and the files you downloaded with this or another program."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import gguf
from .paths import models_dir, settings
from .project import list_projects, slug


@dataclass
class Item:
    id: str                           # what the server and the command line call it
    name: str
    kind: str                         # "own" or "gguf"
    path: Path
    size: int = 0
    info: gguf.ModelFile | None = None
    project: dict | None = None
    error: str = ""
    origin: str = ""                  # another program's folder, when it is there

    @property
    def vision(self) -> Path | None:
        """The file beside it that lets it see pictures (mmproj)."""
        if self.kind != "gguf":
            return None
        beside = sorted(p for p in self.path.parent.glob("*.gguf") if p.name.lower().startswith("mmproj"))
        return beside[0] if beside else None

    @property
    def params(self) -> int | None:
        return self.project["params"] if self.project else self.info.n_params if self.info else None


def other_places() -> list[tuple[str, Path]]:
    """Folders where LM Studio, Jan and the Hugging Face tools leave models."""
    home = Path.home()
    support = home / "Library/Application Support" if sys.platform == "darwin" else \
        Path(os.environ.get("APPDATA", home / "AppData/Roaming")) if os.name == "nt" else home / ".config"
    places = [("LM Studio", home / ".lmstudio/models"), ("LM Studio", home / ".cache/lm-studio/models"),
              ("Jan", support / "Jan/data/llamacpp/models"),
              ("Hugging Face", Path(os.environ.get("HF_HOME", home / ".cache/huggingface")) / "hub")]
    return [(n, p) for n, p in places if p.is_dir()]


_known: dict[tuple, gguf.ModelFile | str] = {}


def _describe(path: Path):
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _known:
        try:
            _known[key] = gguf.read(path)
        except (gguf.GGUFError, OSError) as error:
            _known[key] = str(error)
    return _known[key]


def _weight(folder: Path) -> int:
    try:
        return (folder / "model.pt").stat().st_size
    except OSError:
        return 0


def scan() -> list[Item]:
    out = [Item(f"compoz/{Path(p['folder']).name}", p["name"], "own", p["folder"], _weight(p["folder"]), project=p)
           for p in list_projects()]
    seen: set[Path] = set()
    used = {i.id for i in out}
    folders = [("", models_dir())] + [("", Path(d).expanduser()) for d in settings()["extra_model_dirs"]] + other_places()
    for origin, root in folders:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.gguf")):
            name = path.name.lower()
            real = path.resolve()
            if real in seen or name.startswith(("mmproj", "ggml-vocab")) or "-of-" in name and "-00001-of-" not in name:
                continue
            seen.add(real)
            try:
                info = _describe(path)
            except OSError:
                continue
            base = slug(path.stem)
            ident, n = base, 2
            while ident in used:
                ident, n = f"{base}-{n}", n + 1
            used.add(ident)
            if isinstance(info, str):
                out.append(Item(ident, path.stem, "gguf", path, path.stat().st_size, error=info, origin=origin))
            else:
                out.append(Item(ident, path.stem, "gguf", path, info.size, info,
                                origin=origin))
    return out


def find(ident: str, items: list[Item] | None = None) -> Item | None:
    """By id, by name, by path, or by a beginning that only one model has."""
    items = scan() if items is None else items
    path = Path(ident).expanduser()
    if ident.lower().endswith(".gguf") and path.is_file():
        for i in items:
            if i.path.resolve() == path.resolve():
                return i
        info = gguf.read(path)
        return Item(slug(path.stem), info.name, "gguf", path, info.size, info)
    want = ident.lower()
    for test in (lambda i: i.id == want or i.name.lower() == want, lambda i: i.id.startswith(want), lambda i: want in i.id):
        hits = [i for i in items if test(i)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None if len({h.id for h in hits}) > 1 and test(hits[0]) and hits[0].id != want else hits[0]
    return None


def delete(item: Item) -> None:
    """Remove a downloaded file from our own models folder, with its other parts and the folders it leaves empty."""
    root = models_dir().resolve()
    path = item.path.resolve()
    if item.kind != "gguf" or root not in path.parents:
        raise ValueError("only models in the program's own folder are deleted from here")
    parts = path.parent.glob(path.name.replace("-00001-of-", "-*-of-")) if "-00001-of-" in path.name else [path]
    for p in list(parts):
        p.unlink()
    left = [p for p in path.parent.glob("*.gguf") if not p.name.lower().startswith("mmproj")]
    if not left:                                          # nothing is left here that could use it
        for p in path.parent.glob("mmproj*.gguf"):
            p.unlink()
    for folder in path.parents:
        if folder == root or any(folder.iterdir()):
            break
        folder.rmdir()
