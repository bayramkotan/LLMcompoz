"""Build the application that needs no Python, for the system this runs on.

    python packaging/build_app.py 0.1.3

Makes one file in dist-app/: a portable .exe, an AppImage, or a zip with LLMcompoz.app in it. Needs llmcompoz itself,
PyInstaller and pip in the Python that runs it. PyTorch is not packed: the application fetches it when it is wanted.
"""
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, ICONS, OUT, WORK = ROOT / "src", ROOT / "src/llmcompoz/assets/icons", ROOT / "dist-app", ROOT / "build"
APPIMAGETOOL = "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-{}.AppImage"
SYSTEM = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
# PyTorch is imported from outside later on and may ask for any part of Python; what is only for people is left out
UNWANTED = {"tkinter", "turtle", "turtledemo", "idlelib", "test", "antigravity", "this", "lib2to3", "ensurepip"}


def run(*args, **kw) -> None:
    print("$", *args, flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def pyinstaller() -> Path:
    icon = ICONS / {"windows": "llmcompoz.ico", "macos": "llmcompoz.icns", "linux": "llmcompoz.png"}[SYSTEM]
    args = ["--noconfirm", "--clean", "--name", "LLMcompoz" if SYSTEM != "linux" else "llmcompoz", "--windowed", "--icon", icon,
            "--add-data", f"{SRC / 'llmcompoz'}{os.pathsep}llmcompoz",     # with its source: the academy shows it
            "--paths", SRC, "--paths", ROOT / "tools", "--hidden-import", "smoke", "--collect-submodules", "llmcompoz",
            "--collect-all", "pip", "--exclude-module", "torch", "--exclude-module", "tkinter",
            "--distpath", WORK / "app", "--workpath", WORK / "pyinstaller", "--specpath", WORK]
    for name in sorted(sys.stdlib_module_names - UNWANTED):
        if not name.startswith("_"):
            args += ["--hidden-import", name]
    for package in ("unittest", "multiprocessing", "concurrent", "ctypes", "xml", "logging", "email", "http", "importlib", "json", "wsgiref", "distutils"):
        args += ["--collect-submodules", package]
    if SYSTEM == "windows":
        args.append("--onefile")
    if SYSTEM == "macos":
        args += ["--osx-bundle-identifier", "com.bayramkotan.llmcompoz"]
    run(sys.executable, "-m", "PyInstaller", *args, ROOT / "packaging" / "llmcompoz_app.py")
    return WORK / "app" / {"windows": "LLMcompoz.exe", "macos": "LLMcompoz.app", "linux": "llmcompoz"}[SYSTEM]


def appimage(folder: Path, target: Path) -> None:
    root = WORK / "llmcompoz.AppDir"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(folder, root / "usr/lib/llmcompoz", symlinks=True)
    shutil.copy(ROOT / "packaging/llmcompoz.desktop", root)
    shutil.copy(ICONS / "llmcompoz.png", root)
    start = root / "AppRun"
    start.write_text('#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/lib/llmcompoz/llmcompoz" "$@"\n')
    start.chmod(0o755)
    machine = platform.machine()
    tool = WORK / "appimagetool"
    if not tool.exists():
        urllib.request.urlretrieve(APPIMAGETOOL.format(machine), tool)
        tool.chmod(0o755)
    run(tool, "--no-appstream", root, target, env=dict(os.environ, ARCH=machine, APPIMAGE_EXTRACT_AND_RUN="1"))


def main() -> None:
    version = sys.argv[1].removeprefix("v")
    OUT.mkdir(exist_ok=True)
    made = pyinstaller()
    if SYSTEM == "windows":
        target = OUT / f"LLMcompoz-{version}-windows-portable.exe"
        shutil.copy2(made, target)
    elif SYSTEM == "macos":
        arch = "apple-silicon" if platform.machine() == "arm64" else "intel"
        target = OUT / f"LLMcompoz-{version}-macos-{arch}.zip"
        run("ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", made, target)
    else:
        target = OUT / f"LLMcompoz-{version}-linux-{platform.machine()}.AppImage"
        appimage(made, target)
    print(f"{target.name}: {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
