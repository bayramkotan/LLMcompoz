"""What this computer has, and whether a model fits in it."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


class _Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]


def memory() -> tuple[int, int]:
    """(all, free) bytes of main memory; (0, 0) when the system does not say."""
    try:
        if os.name == "nt":
            s = _Status()
            s.length = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.total, s.free
        if sys.platform == "darwin":
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
            return total, int(total * 0.6)               # macOS has no plain figure for what it would give back
        rows = dict(line.split(":", 1) for line in open("/proc/meminfo", encoding="ascii"))
        return tuple(int(rows[k].split()[0]) * 1024 for k in ("MemTotal", "MemAvailable"))
    except (OSError, ValueError, KeyError):
        return 0, 0


_gpu: tuple[float, list] = (0.0, [])


def gpus() -> list[dict]:
    """NVIDIA cards with their memory, as nvidia-smi reports them."""
    global _gpu
    if _gpu[0] and time.monotonic() - _gpu[0] < 20:
        return _gpu[1]
    found = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=8, **NO_WINDOW)
            for line in out.stdout.splitlines():
                name, total, free = (x.strip() for x in line.rsplit(",", 2))
                found.append({"name": name, "total": int(total) << 20, "free": int(free) << 20})
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    _gpu = (time.monotonic(), found)
    return found


@lru_cache(maxsize=1)
def cores() -> int:
    """Physical cores: for this arithmetic the second thread of a core adds nothing."""
    try:
        if sys.platform == "linux":
            pairs, phys = set(), "0"
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    pairs.add((phys, line.split(":")[1].strip()))
            if pairs:
                return len(pairs)
        if sys.platform == "darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True,
                                      text=True).stdout or 0) or os.cpu_count() or 1
    except (OSError, ValueError):
        pass
    return max(1, (os.cpu_count() or 2) // 2)


OVERHEAD = 400 << 20                  # the engine's own working space


def verdict(need: int) -> str:
    """"yes", "tight" or "no": would a model that needs this much run here? "?" when nothing is known."""
    total, _ = memory()
    if not total:
        return "?"
    room = total + sum(g["total"] for g in gpus())
    if need <= room * 0.7:
        return "yes"
    return "tight" if need <= room * 0.9 else "no"


def needs(file_size: int, kv: int | None) -> int:
    return file_size + (kv or 0) + OVERHEAD


def comfortable_context(f, limit: int = 8192) -> int:
    """The longest conversation this model and the memory that is free now allow, up to `limit`."""
    most = min(f.n_ctx or limit, limit)
    _, free = memory()
    if not free:
        return min(most, 4096)
    context = most
    while context > 1024 and needs(f.size, f.kv_bytes(context)) > free * 0.9 + sum(g["free"] for g in gpus()):
        context //= 2
    return context
