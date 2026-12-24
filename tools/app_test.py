"""Try the finished application the way a person would: open it, let it install llama.cpp and PyTorch, train a little.

    python tools/app_test.py window     every page opens
    python tools/app_test.py install    fetches both for real, then trains
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = {"win32": ROOT / "build/app/LLMcompoz.exe", "darwin": ROOT / "build/app/LLMcompoz.app/Contents/MacOS/LLMcompoz"}.get(
    sys.platform, ROOT / "build/app/llmcompoz/llmcompoz")


def app(home: str, *args: str, minutes: int = 25) -> str:
    log = Path(home) / "said.txt"
    log.write_text("", encoding="utf-8")
    print("$ llmcompoz", *args, flush=True)
    done = subprocess.run([str(APP), *args], env=dict(os.environ, LLMCOMPOZ_HOME=home, LLMCOMPOZ_LOG=str(log)), timeout=minutes * 60)
    said = log.read_text(encoding="utf-8", errors="replace")
    print("\n".join(said.splitlines()[-25:]), flush=True)
    if done.returncode:
        sys.exit(f"llmcompoz {' '.join(args)} ended with {done.returncode}")
    return said


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    if sys.argv[1:] == ["window"]:
        assert "pages open" in app(folder, "--self-test", minutes=5)
    else:
        app(folder, "setup", "engine")
        app(folder, "setup", "torch")
        app(folder, "train", "names", "--name", "try", "--steps", "20")
        app(folder, "generate", "compoz/try", "A", "--tokens", "10")
        app(folder, "info")
print("ok")
