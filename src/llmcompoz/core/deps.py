"""PyTorch, only for those who train.

Running a downloaded model needs no PyTorch, and on Linux the ordinary `pip install torch` brings some three
gigabytes of NVIDIA libraries with it. So it is not a dependency of the package: the app installs it on request,
the CPU build by default, into a folder of its own. That works on systems whose Python refuses pip (PEP 668) and
leaves the system's packages alone.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .paths import data_dir

CPU_INDEX = "https://download.pytorch.org/whl/cpu"


FROZEN = bool(getattr(sys, "frozen", False))             # the application without Python: PyInstaller's


def clean_env() -> dict:
    """The environment for other programs. The application puts its own libraries first in line; they must not get them."""
    env = dict(os.environ)
    if FROZEN:
        for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            before = env.pop(key + "_ORIG", None)
            if before:
                env[key] = before
            else:
                env.pop(key, None)
    return env


def put_in_place(fresh: Path, target: Path) -> None:
    """Rename a finished folder. On Windows a virus scanner may still be reading its files: wait for it a little."""
    shutil.rmtree(target, ignore_errors=True)
    for wait in (0.5, 1, 2, 4, 8, 0):
        try:
            fresh.replace(target)
            return
        except PermissionError:
            if os.name != "nt" or not wait:
                raise
            time.sleep(wait)


def private_dir() -> Path:
    v = sys.version_info
    return data_dir() / "pylibs" / f"{sys.implementation.name}{v.major}{v.minor}-{platform.machine().lower()}"


def activate() -> None:
    folder = private_dir()
    if (folder / "torch").is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))          # last: a PyTorch the person installed themselves is preferred
        importlib.invalidate_caches()


def has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def torch_command(variant: str = "cpu", target: Path | None = None) -> list[str]:
    """The pip command that brings PyTorch in. variant: "cpu", or "gpu" for PyPI's own build."""
    target = target or private_dir()
    args = ["--upgrade", "--target", str(target), "torch"]
    if variant == "cpu" and sys.platform == "linux":
        args += ["--index-url", CPU_INDEX]
    if FROZEN:                                            # the application carries pip and runs it on itself
        return [sys.executable, "--run-pip", "install", "--no-input", "--progress-bar", "raw", "--only-binary", ":all:", *args]
    if importlib.util.find_spec("pip"):
        return [sys.executable, "-m", "pip", "install", "--no-input", "--progress-bar", "raw", *args]
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, *args]
    raise RuntimeError("pip is not available in this Python: python -m ensurepip --user")


def _follow(proc, log: Path):
    """The lines of a file as another program writes them, until it ends."""
    rest = ""
    with open(log, encoding="utf-8", errors="replace") as f:
        while True:
            over = proc.poll() is not None
            rest += f.read()
            *lines, rest = re.split(r"[\r\n]", rest)
            yield from lines
            if over:
                yield rest
                return
            if not lines:
                yield ""                                  # a chance to be stopped
                time.sleep(0.2)


def install_torch(variant: str = "cpu", on_line=None, should_stop=None) -> None:
    """Install PyTorch into the app's folder. on_line(text, fraction or None) is called as pip reports."""
    target = private_dir()
    staging = target.with_name(target.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    command = torch_command(variant, staging)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    log = staging.with_suffix(".log") if FROZEN else None    # an application without a console can only write to a file
    if log:
        log.write_bytes(b"")
        env["LLMCOMPOZ_LOG"] = str(log)
    flags = {"creationflags": 0x08000000} if os.name == "nt" else {}
    out = subprocess.DEVNULL if log else subprocess.PIPE
    proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace", env=env, **flags)
    tail: list[str] = []
    try:
        for line in _follow(proc, log) if log else proc.stdout:
            line = line.strip()
            if should_stop and should_stop():
                proc.terminate()
                raise InterruptedError
            if not line:
                continue
            m = re.match(r"Progress (\d+) of (\d+)", line)
            if m:
                if on_line and int(m[2]):
                    on_line("", int(m[1]) / int(m[2]))
            else:
                tail = (tail + [line])[-12:]
                if on_line:
                    on_line(line, None)
        if proc.wait() != 0:
            raise RuntimeError("\n".join(tail))
        if not (staging / "torch").is_dir():
            raise RuntimeError("pip finished but there is no torch folder:\n" + "\n".join(tail))
        put_in_place(staging, target)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        shutil.rmtree(staging, ignore_errors=True)
        if log:
            log.unlink(missing_ok=True)
    activate()
