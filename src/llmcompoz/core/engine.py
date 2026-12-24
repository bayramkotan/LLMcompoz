"""llama.cpp, the engine that runs downloaded models: finding it, fetching it, starting and stopping it.

It is a separate program (llama-server) that this one talks to over the computer's own network address. The official
ready-made builds are used, so nothing has to be compiled.
"""
from __future__ import annotations

import atexit
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

from .hub import Cancelled, HubError, _open, fetch
from .machine import NO_WINDOW, cores, gpus
from .deps import clean_env
from .paths import L, data_dir, settings

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
PROGRAM = "llama-server.exe" if os.name == "nt" else "llama-server"


class EngineError(RuntimeError):
    pass


def engine_dir() -> Path:
    return data_dir() / "engine"


def locate() -> Path | None:
    """The llama-server to use: the one named in the settings, the one we fetched, or one on the PATH."""
    chosen = settings()["engine_path"]
    if chosen and Path(chosen).is_file():
        return Path(chosen)
    ours = engine_dir()
    if ours.is_dir():
        for path in sorted(ours.rglob(PROGRAM)):
            return path
    found = shutil.which(PROGRAM)
    return Path(found) if found else None


def version(path: Path) -> str:
    try:
        out = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=20, env=_env(path),
                             errors="replace", **NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EngineError(L(f"{path} başlamıyor: {error}", f"{path} does not start: {error}")) from None
    m = re.search(r"version:\s*(.+)", out.stdout + out.stderr)
    if not m and out.returncode:
        raise EngineError(L(f"{path} başlamıyor: ", f"{path} does not start: ") + (out.stderr or out.stdout).strip()[-300:])
    return m[1].strip() if m else "?"


def _env(path: Path) -> dict:
    env = clean_env()
    if os.name != "nt":                                   # its libraries lie beside it
        key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        env[key] = str(path.resolve().parent) + (os.pathsep + env[key] if env.get(key) else "")
    return env


def variants() -> list[tuple[str, str]]:
    """The builds that make sense on this computer, the advised one first: (id, file name pattern)."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    arch = "arm64" if arm else "x64"
    if sys.platform == "darwin":
        return [("metal" if arm else "cpu", rf"-bin-macos-{arch}\.(tar\.gz|zip)$")]
    if os.name == "nt":
        rows = [("cpu", rf"-bin-win-(cpu-)?{arch}\.zip$")]
        if not arm:
            rows.insert(0 if gpus() else 1, ("vulkan", r"-bin-win-vulkan-x64\.zip$"))
        return rows
    rows = [("cpu", rf"-bin-ubuntu-{arch}\.(tar\.gz|zip)$")]
    if not arm:
        rows.insert(0 if gpus() else 1, ("vulkan", r"-bin-ubuntu-vulkan-x64\.(tar\.gz|zip)$"))
    return rows


def find_build(variant: str) -> dict:
    """The newest official build of a kind: name, url, size, sha256 and tag."""
    pattern = dict(variants()).get(variant)
    if not pattern:
        raise EngineError(f"there is no {variant} build for this computer")
    try:
        token = os.environ.get("GITHUB_TOKEN")
        with _open(os.environ.get("LLMCOMPOZ_ENGINE_FEED", RELEASES), {"Authorization": f"Bearer {token}" if token else ""}) as r:
            releases = json.load(r)
    except HubError as error:
        raise EngineError(str(error).replace("Hugging Face'e", "GitHub'a").replace("Hugging Face", "GitHub")) from None
    for release in releases:
        for asset in release.get("assets", []):
            if re.search(pattern, asset["name"]) and asset["name"].startswith("llama-"):
                digest = asset.get("digest") or ""
                return {"name": asset["name"], "url": asset["browser_download_url"], "size": asset["size"],
                        "sha256": digest.removeprefix("sha256:") if digest.startswith("sha256:") else "",
                        "tag": release["tag_name"]}
    raise EngineError(L("Son sürümler arasında bu bilgisayara uygun hazır llama.cpp bulunamadı.",
                        "No ready-made llama.cpp for this computer was found among the latest releases."))


def install(variant: str = "", on_progress=None, should_stop=None) -> Path:
    variant = variant or variants()[0][0]
    build = find_build(variant)
    work = data_dir() / "downloads"
    try:
        archive = fetch(build["url"], work / build["name"], build["size"], build["sha256"], on_progress, should_stop,
                        {"Authorization": ""})
    except HubError as error:
        raise EngineError(str(error).replace("Hugging Face'e", "GitHub'a").replace("Hugging Face", "GitHub")) from None
    fresh = engine_dir().with_name("engine.new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    try:
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(fresh)
        else:
            with tarfile.open(archive) as t:
                t.extractall(fresh, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(fresh)
        program = next(iter(sorted(fresh.rglob(PROGRAM))), None)
        if program is None:
            raise EngineError(f"{PROGRAM} is not in {archive.name}")
        if os.name != "nt":
            program.chmod(0o755)
        version(program)                                  # it must start before it replaces the old one
        shutil.rmtree(engine_dir(), ignore_errors=True)
        fresh.replace(engine_dir())
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
        archive.unlink(missing_ok=True)
    settings()["engine_variant"] = variant
    (engine_dir() / "build.json").write_text(json.dumps({"tag": build["tag"], "variant": variant}), encoding="utf-8")
    return locate()


def installed_build() -> dict:
    try:
        return json.loads((engine_dir() / "build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Engine:
    """One running llama-server with one model in it."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self.key = ""
        self.log: deque[str] = deque(maxlen=400)
        self.context = 0
        atexit.register(self.stop)

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, model: Path, context: int, embeddings: bool = False, should_stop=None, name: str = "",
              vision: Path | None = None) -> None:
        self.stop()
        program = locate()
        if program is None:
            raise EngineError(L("llama.cpp henüz kurulu değil.", "llama.cpp is not installed yet."))
        s = settings()
        self.port, self.key, self.context = _free_port(), secrets.token_hex(16), context
        args = [str(program), "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-c", str(context),
                "-t", str(s["threads"] or cores())]
        if s["gpu_layers"] >= 0:
            args += ["-ngl", str(s["gpu_layers"])]
        if embeddings:
            args.append("--embedding")
        if name:                                          # otherwise answers carry the file's whole path
            args += ["--alias", name]
        if vision:                                        # the part that turns pictures into tokens
            args += ["--mmproj", str(vision)]
        self.log.clear()
        # the key goes through the environment: a command line can be read by every user of the computer
        env = dict(_env(program), LLAMA_API_KEY=self.key)
        import threading

        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", errors="replace", env=env, **NO_WINDOW)
        proc = self.proc
        threading.Thread(target=lambda: [self.log.append(line.rstrip()) for line in proc.stdout], daemon=True).start()
        while True:
            if should_stop and should_stop():
                self.stop()
                raise Cancelled
            if proc.poll() is not None:
                time.sleep(0.1)
                self.proc = None
                raise EngineError(self._why())
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):      # 503 while the model is being read
                pass
            time.sleep(0.15)

    def _why(self) -> str:
        """The lines of its log that say what went wrong."""
        telling = [x for x in self.log if re.search(r"error|failed|unable|unknown|out of memory", x, re.I)]
        return "\n".join((telling or list(self.log))[-4:]) or "llama.cpp stopped without a word"

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def request(self, path: str, body: dict | bytes | None = None, timeout: float = 600):
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        return urllib.request.urlopen(urllib.request.Request(
            self.base + path, data, {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}),
            timeout=timeout)
