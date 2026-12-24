"""Finding GGUF models on Hugging Face and bringing them here, with nothing but the standard library."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

from .paths import L, models_dir

SITE = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


class HubError(OSError):
    unreachable = False


def _headers() -> dict:
    from .. import __version__

    h = {"User-Agent": f"llmcompoz/{__version__}"}
    token = os.environ.get("HF_TOKEN") or ""
    if not token:
        try:
            token = (Path.home() / ".cache/huggingface/token").read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            pass
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


class _KeepSecret(urllib.request.HTTPRedirectHandler):
    """Files are served from another host; the access token is not sent on to it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_KeepSecret)


def _open(url: str, headers: dict | None = None, timeout: int = 30):
    wanted = {k: v for k, v in {**_headers(), **(headers or {})}.items() if v}      # "" takes a header away
    try:
        return _opener.open(urllib.request.Request(url, headers=wanted), timeout=timeout)
    except urllib.error.HTTPError as error:
        reason = {401: L("Bu model Hugging Face hesabı ve koşullarının kabulünü istiyor.",
                         "This model asks you to sign in to Hugging Face and accept its terms first."),
                  403: L("Bu modelin koşullarını önce Hugging Face'te kabul etmen gerekiyor.",
                         "This model asks you to accept its terms on Hugging Face first."),
                  404: L("Hugging Face'te böyle bir model ya da dosya yok.", "There is no such model or file on Hugging Face."),
                  429: L("Hugging Face biraz beklememizi istiyor; birkaç dakika sonra yeniden dene.",
                         "Hugging Face asks for a pause; try again in a few minutes.")}.get(error.code)
        raise HubError(reason or L(f"Hugging Face {error.code} hatası verdi.", f"Hugging Face answered {error.code}.")) from None
    except urllib.error.URLError as error:
        problem = HubError(L(f"Hugging Face'e ulaşılamıyor: {error.reason}", f"Hugging Face cannot be reached: {error.reason}"))
        problem.unreachable = True
        raise problem from None


def _json(path: str, query: list[tuple[str, str]] | None = None):
    with _open(f"{SITE}{path}" + ("?" + urllib.parse.urlencode(query) if query else "")) as r:
        return json.load(r)


@dataclass
class HubModel:
    id: str
    downloads: int
    likes: int
    updated: str
    params: int | None
    arch: str
    context: int | None
    gated: bool

    @property
    def author(self) -> str:
        return self.id.split("/")[0]

    @property
    def short(self) -> str:
        return re.sub(r"[-_.]gguf$", "", self.id.split("/")[-1], flags=re.I)

    @property
    def page(self) -> str:
        return f"{SITE}/{self.id}"


def search(words: str, sort: str = "downloads", limit: int = 40) -> list[HubModel]:
    """sort: downloads, likes, lastModified or trendingScore."""
    query = [("filter", "gguf"), ("sort", sort), ("direction", "-1"), ("limit", str(limit))]
    query += [("expand[]", x) for x in ("downloads", "likes", "gguf", "gated", "lastModified")]
    if words.strip():
        query.insert(0, ("search", words.strip()))
    out = []
    for m in _json("/api/models", query):
        g = m.get("gguf") or {}
        out.append(HubModel(m["id"], m.get("downloads") or 0, m.get("likes") or 0, (m.get("lastModified") or "")[:10],
                            g.get("total"), g.get("architecture") or "", g.get("context_length"), bool(m.get("gated"))))
    return out


@dataclass
class HubFile:
    repo: str
    path: str
    size: int                         # of every part together
    parts: list[dict]                 # path, size and sha256 of each
    vision: dict | None = None        # the file that lets it see pictures, where there is one

    @property
    def here(self) -> bool:
        return all((models_dir() / self.repo / p["path"]).exists() for p in self.parts)

    def with_vision(self) -> "HubFile":
        """The model and its eyes, as one download."""
        return replace(self, parts=[*self.parts, self.vision], size=self.size + self.vision["size"], vision=None) if self.vision else self

    @property
    def quant(self) -> str:
        m = re.search(r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ|Q|TQ)\d(?:_[A-Z0-9]+)*|BF16|F16|FP16|F32)(?=[-_.]|$)",
                      re.sub(r"\.gguf$", "", self.path.split("/")[-1], flags=re.I))
        return m[1].upper().replace("FP16", "F16") if m else "?"

    @property
    def url(self) -> str:
        return file_url(self.repo, self.path)

    @property
    def local(self) -> Path:
        return models_dir() / self.repo / self.path


def file_url(repo: str, path: str) -> str:
    return f"{SITE}/{repo}/resolve/main/{urllib.parse.quote(path)}"


_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


_seen: dict[str, tuple[float, list]] = {}


def files(repo: str) -> list[HubFile]:
    """The models in a repository, small to large; a model cut into parts is one entry. Remembered for ten minutes."""
    then, known = _seen.get(repo, (0.0, []))
    if known and time.time() - then < 600:
        return known
    groups: dict[str, list[dict]] = {}
    eyes: list[dict] = []
    for item in _json(f"/api/models/{repo}/tree/main", [("recursive", "true")]):
        path = item.get("path", "")
        name = path.split("/")[-1].lower()
        if item.get("type") != "file" or not name.endswith(".gguf") or name.startswith("imatrix"):
            continue
        row = {"path": path, "size": item.get("size") or 0, "sha256": (item.get("lfs") or {}).get("oid", "")}
        if name.startswith("mmproj"):
            eyes.append(row)
            continue
        groups.setdefault(_PART.sub("", path), []).append(row)
    eyes.sort(key=lambda r: ("f16" not in r["path"].lower() or "bf16" in r["path"].lower(), r["size"]))
    out = []
    for rows in groups.values():
        rows.sort(key=lambda r: r["path"])
        out.append(HubFile(repo, rows[0]["path"], sum(r["size"] for r in rows), rows, eyes[0] if eyes else None))
    out.sort(key=lambda f: f.size)
    _seen[repo] = (time.time(), out)
    return out


def recommend(options: list[HubFile], verdict) -> HubFile | None:
    """The file most people want: Q4_K_M if it fits, otherwise the best that does."""
    fitting = [f for f in options if verdict(f) in ("yes", "?")] or [f for f in options if verdict(f) == "tight"]
    for wish in ("Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "Q5_K_M", "Q4_0", "Q8_0"):
        for f in fitting:
            if f.quant == wish:
                return f
    return fitting[len(fitting) // 2] if fitting else None


def peek(url: str):
    """Look inside a model on the server: a few megabytes of its start say everything about its shape."""
    from . import gguf

    try:
        return gguf.read(url, headers=_headers())
    except urllib.error.HTTPError as error:
        raise HubError(L(f"Hugging Face {error.code} hatası verdi.", f"Hugging Face answered {error.code}.")) from None
    except urllib.error.URLError as error:
        raise HubError(L(f"Hugging Face'e ulaşılamıyor: {error.reason}", f"Hugging Face cannot be reached: {error.reason}")) from None


class Cancelled(Exception):
    pass


def fetch(url: str, target: Path, size: int = 0, sha256: str = "", on_progress=None, should_stop=None,
          headers: dict | None = None) -> Path:
    """Download one file. It grows as target.part, goes on from there after an interruption, and gets its real name
    only when its size and checksum are right. on_progress(done, total)."""
    target = Path(target)
    if target.exists() and (not size or target.stat().st_size == size):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest, done = hashlib.sha256(), 0
    if part.exists():
        with open(part, "rb") as f:
            while chunk := f.read(1 << 22):
                digest.update(chunk)
                done += len(chunk)
                if should_stop and should_stop():
                    raise Cancelled
        if size and done > size:
            part.unlink()
            digest, done = hashlib.sha256(), 0
    failures = 0
    while not size or done < size:
        try:
            with _open(url, {**(headers or {}), **({"Range": f"bytes={done}-"} if done else {})}) as r:
                if done and r.status != 206:              # the server starts over, so do we
                    digest, done = hashlib.sha256(), 0
                total = size or done + int(r.headers.get("Content-Length") or 0)
                free = _free_space(target.parent)
                if free is not None and total - done > free - (200 << 20):
                    raise HubError(L(f"Diskte yer yok: {(total - done) / 1e9:.1f} GB gerekiyor, {free / 1e9:.1f} GB boş.",
                                     f"Not enough room on the disk: {(total - done) / 1e9:.1f} GB are needed, "
                                     f"{free / 1e9:.1f} GB are free."))
                with open(part, "ab" if done else "wb") as f:
                    while chunk := r.read(1 << 18):
                        f.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
                        failures = 0
                        if on_progress:
                            on_progress(done, total)
                        if should_stop and should_stop():
                            raise Cancelled
                if not size:
                    if total and done < total:
                        raise ConnectionError("the connection closed early")
                    break
                if done < size:
                    raise ConnectionError("the connection closed early")
        except HubError as error:
            if not error.unreachable or failures >= 5:
                raise
            failures += 1
        except (ConnectionError, TimeoutError, OSError) as error:
            if getattr(error, "errno", None) == 28:       # the disk is full
                raise
            failures += 1
            if failures > 5:
                raise HubError(L(f"İndirme durdu: {error}. Gelen kısım saklandı; yeniden dersen kaldığı yerden sürer.",
                               f"The download stopped: {error}. What has arrived is kept; try again to go on.")) from None
        if failures:
            for _ in range(2 ** failures * 5):
                if should_stop and should_stop():
                    raise Cancelled
                time.sleep(0.1)
    if (size and done != size) or (sha256 and digest.hexdigest() != sha256):
        part.unlink(missing_ok=True)
        raise HubError(L("Gelen dosya istenenle aynı değil (sağlama toplamı tutmuyor). Yeniden dene.",
                         "What arrived is not the file that was asked for (the checksum differs). Try again."))
    part.replace(target)
    return target


def _free_space(folder: Path) -> int | None:
    import shutil

    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None


def download(item: HubFile, on_progress=None, should_stop=None) -> Path:
    before = 0
    for part in item.parts:
        fetch(file_url(item.repo, part["path"]), models_dir() / item.repo / part["path"], part["size"], part["sha256"],
              (lambda d, _t, b=before: on_progress(b + d, item.size)) if on_progress else None, should_stop)
        before += part["size"]
    return item.local


# Small and medium models that are a good first download. (repository, what it is good for)
STARTERS = [
    ("unsloth/Qwen3-0.6B-GGUF", ("Çok küçük, hemen iner; her bilgisayarda çalışır", "Tiny and quick to fetch; runs on anything")),
    ("unsloth/Qwen3-1.7B-GGUF", ("8 GB bellekte rahat çalışır", "At ease in 8 GB of memory")),
    ("unsloth/Qwen3-4B-GGUF", ("Türkçesi iyi; 16 GB bellek için iyi bir başlangıç", "Good at many languages; a fine start with 16 GB")),
    ("unsloth/gemma-3-4b-it-GGUF", ("Google'ın modeli; akıcı Türkçe", "Google's model; fluent in many languages")),
    ("bartowski/Llama-3.2-3B-Instruct-GGUF", ("Meta'nın küçük modeli", "Meta's small model")),
    ("ggml-org/SmolVLM-500M-Instruct-GGUF", ("Resme bakar ve anlatır; küçük", "Looks at pictures and describes them; small")),
    ("bartowski/SmolLM2-135M-Instruct-GGUF", ("100 MB. Akıllı değil ama röntgen sayfası için ideal",
                                              "100 MB. Not clever, but ideal for the X-ray page")),
]
