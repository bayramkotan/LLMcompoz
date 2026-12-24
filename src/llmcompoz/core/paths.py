"""Where things are kept, on each system, and the settings file."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULTS = {
    "language": "",            # "" follows the system
    "theme": "night",
    "font_scale": 1.0,
    "models_dir": "",
    "extra_model_dirs": [],
    "engine_path": "",
    "engine_variant": "",
    "gpu_layers": -1,          # -1: let llama.cpp decide what fits
    "context": 0,              # 0: chosen from the model and the memory
    "threads": 0,
    "server_port": 1234,
    "server_lan": False,
    "server_key": "",
    "server_cors": False,
    "explain_open": True,
    "level": "simple",
    "check_updates": True,
    "seen_welcome": False,
}


def data_dir() -> Path:
    override = os.environ.get("LLMCOMPOZ_HOME")
    if override:
        return Path(override).expanduser()
    if getattr(sys, "frozen", False):                     # carried on a stick: a folder of this name beside the application
        app = Path(os.environ.get("APPIMAGE") or sys.executable)
        app = next((p for p in app.parents if p.suffix == ".app"), app)
        if (app.parent / "llmcompoz-data").is_dir():
            return app.parent / "llmcompoz-data"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base).expanduser() / "llmcompoz"


def write_atomic(path: Path, text: str) -> None:
    """Write beside the file and rename: a crash leaves the old file, never half of a new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Settings:
    def __init__(self) -> None:
        self.path = data_dir() / "settings.json"
        self.values = dict(DEFAULTS)
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            stored = {}
        except (OSError, ValueError):
            # keep the unreadable file beside the new one instead of writing over it
            try:
                self.path.replace(self.path.with_suffix(".broken.json"))
            except OSError:
                pass
            stored = {}
        if isinstance(stored, dict):
            for key, value in stored.items():
                default = DEFAULTS.get(key)
                if key in DEFAULTS and (isinstance(value, type(default))
                                        or isinstance(default, float) and isinstance(value, int)):
                    self.values[key] = value

    def __getitem__(self, key: str):
        return self.values[key]

    def __setitem__(self, key: str, value) -> None:
        if self.values.get(key) == value:
            return
        self.values[key] = value
        write_atomic(self.path, json.dumps(self.values, ensure_ascii=False, indent=2))


_settings: Settings | None = None


def settings() -> Settings:
    global _settings
    if _settings is None or _settings.path != data_dir() / "settings.json":
        _settings = Settings()
    return _settings


def models_dir() -> Path:
    return Path(os.environ.get("LLMCOMPOZ_MODELS") or settings()["models_dir"] or data_dir() / "models").expanduser()


def projects_dir() -> Path:
    return data_dir() / "projects"


def language() -> str:
    chosen = settings()["language"]
    if chosen in ("tr", "en"):
        return chosen
    import locale

    names = [os.environ.get(k) for k in ("LC_ALL", "LC_MESSAGES", "LANG")]
    try:
        names.append(locale.getlocale()[0])
    except ValueError:
        pass
    name = next((n for n in names if n), "")
    return "tr" if name.lower().startswith(("tr", "turk")) else "en"


def L(tr: str, en: str) -> str:
    """The text in the chosen language. Both versions stand side by side in the code, so neither is forgotten."""
    return tr if language() == "tr" else en


def human_bytes(n: float | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def human_count(n: float | None) -> str:
    if n is None:
        return "?"
    for limit, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= limit:
            return f"{n / limit:.3g}{unit}"
    return f"{n:.0f}"
