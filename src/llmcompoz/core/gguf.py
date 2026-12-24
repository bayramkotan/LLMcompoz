"""GGUF, the file format of llama.cpp: reading what a model is, from a file or straight from the internet, and
writing our own models so that llama.cpp, LM Studio and Ollama can run them.

A GGUF file opens with a description of itself: key/value facts, then a table of every tensor with its shape, type
and place. Reading that part takes a few megabytes at most, however large the model is.
"""
from __future__ import annotations

import io
import os
import struct
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"GGUF"
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9

# tensor type: name, numbers in a block, bytes in a block
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
         17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
         21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
         24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
         30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
         40: ("NVFP4", 64, 36)}

# the families our own network (gguf_load.py) can take in
OPENABLE = ("llama", "qwen2", "qwen3", "gpt2")

FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4", 39: "NVFP4"}


class GGUFError(ValueError):
    pass


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]            # as the file has it: the fastest-moving axis first
    type: int
    offset: int                       # from the start of the data

    @property
    def count(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return TYPES[self.type][0] if self.type in TYPES else f"type {self.type}"

    @property
    def nbytes(self) -> int | None:
        if self.type not in TYPES:
            return None
        _, block, size = TYPES[self.type]
        return self.count // block * size


@dataclass
class ModelFile:
    """The facts of one GGUF file."""
    source: str
    size: int
    meta: dict
    tensors: list[Tensor]
    data_start: int
    parts: int = 1
    extra: dict = field(default_factory=dict)

    def get(self, key: str, default=None):
        """A fact by its short name: most carry the architecture in front, as in llama.block_count."""
        return self.meta.get(f"{self.arch}.{key}", self.meta.get(key, default))

    @property
    def arch(self) -> str:
        return self.meta.get("general.architecture", "?")

    @property
    def name(self) -> str:
        return self.meta.get("general.name") or Path(self.source).stem

    @property
    def n_params(self) -> int:
        return self.meta.get("general.parameter_count") if self.parts > 1 and self.meta.get(
            "general.parameter_count") else sum(t.count for t in self.tensors)

    @property
    def quant(self) -> str:
        ft = self.meta.get("general.file_type")
        if ft in FILE_TYPES:
            return FILE_TYPES[ft]
        weights: dict[str, int] = {}
        for t in self.tensors:
            weights[t.type_name] = weights.get(t.type_name, 0) + t.count
        return max(weights, key=weights.get) if weights else "?"

    def _int(self, key: str) -> int | None:
        value = self.get(key)
        if isinstance(value, list):                # some models give one number for each layer
            value = max((v for v in value if isinstance(v, int)), default=None)
        return value if isinstance(value, int) else None

    @property
    def n_layer(self):
        return self._int("block_count")

    @property
    def n_embd(self):
        return self._int("embedding_length")

    @property
    def n_head(self):
        return self._int("attention.head_count")

    @property
    def n_kv_head(self):
        return self._int("attention.head_count_kv") or self.n_head

    @property
    def n_ctx(self):
        return self._int("context_length")

    @property
    def n_experts(self) -> int:
        return self._int("expert_count") or 0

    @property
    def d_head(self):
        return self._int("attention.key_length") or (self.n_embd // self.n_head if self.n_embd and self.n_head else None)

    @property
    def n_vocab(self):
        tokens = self.meta.get("tokenizer.ggml.tokens")
        if isinstance(tokens, Skipped):
            return tokens.length
        return len(tokens) if tokens else self._int("vocab_size")

    @property
    def bits_per_weight(self) -> float | None:
        sizes = [t.nbytes for t in self.tensors]
        if not sizes or None in sizes:
            return None
        return sum(sizes) * 8 / sum(t.count for t in self.tensors)

    @property
    def chat_template(self) -> str:
        return self.meta.get("tokenizer.chat_template") or ""

    @property
    def is_embedding(self) -> bool:
        return "bert" in self.arch or self.get("pooling_type") not in (None, 0)

    def kv_bytes(self, tokens: int, bits: int = 16) -> int | None:
        """Memory for the keys and values of a conversation this long, on top of the weights."""
        if not (self.n_layer and self.n_kv_head and self.d_head):
            return None
        return 2 * self.n_layer * tokens * self.n_kv_head * self.d_head * bits // 8


@dataclass
class Skipped:
    """A long list that was stepped over; only its length was wanted."""
    length: int


class _Remote(io.RawIOBase):
    """A file on a web server, read in pieces as they are asked for."""

    CHUNK = 1 << 20

    def __init__(self, url: str, headers: dict | None = None, limit: int = 64 << 20):
        self.url, self.headers, self.pos, self.buffer, self.at, self.limit = url, headers or {}, 0, b"", 0, limit
        self.size = 0
        self.fetched = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.pos + n
        if not (self.at <= self.pos and end <= self.at + len(self.buffer)):
            keep = b""
            if self.at <= self.pos < self.at + len(self.buffer):
                keep = self.buffer[self.pos - self.at:]
            first, want = self.pos + len(keep), max(n - len(keep), self.CHUNK)
            if self.fetched + want > self.limit:
                raise GGUFError("the description at the start of this file is unusually long")
            req = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={first}-{first + want - 1}"})
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status != 206:
                    raise GGUFError("the server does not send parts of files")
                self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                got = r.read()
            self.fetched += len(got)
            self.buffer, self.at = keep + got, self.pos
        out = self.buffer[self.pos - self.at:end - self.at]
        self.pos += len(out)
        return out


def read(source: str | Path, full: bool = False, headers: dict | None = None) -> ModelFile:
    """Read the description of a GGUF file, on disk or at an http address. full: the whole vocabulary too."""
    source = str(source)
    if source.startswith(("http://", "https://")):
        return _parse(_Remote(source, headers), source, 0, full)
    try:
        with open(source, "rb") as fh:
            out = _parse(fh, source, os.path.getsize(source), full)
    except struct.error as error:
        raise GGUFError(f"{Path(source).name} is cut short: {error}") from None
    count = out.meta.get("split.count", 0)
    if isinstance(count, int) and count > 1:              # one model in several files
        others = sorted(Path(source).parent.glob(Path(source).name.replace("-00001-of-", "-*-of-")))
        out.parts, out.size = count, sum(p.stat().st_size for p in others)
    return out


def _parse(fh, source: str, size: int, full: bool) -> ModelFile:
    def raw(n: int) -> bytes:
        data = fh.read(n)
        if len(data) != n:
            raise GGUFError("the file ends in the middle of its description")
        return data

    def num(fmt: str):
        return struct.unpack("<" + fmt, raw(struct.calcsize("<" + fmt)))[0]

    def string() -> str:
        n = num("Q")
        if n > 1 << 26:
            raise GGUFError("this does not look like a GGUF file")
        return raw(n).decode("utf-8", errors="replace")

    def value(kind: int, depth: int = 0):
        if kind in _SCALAR:
            return num(_SCALAR[kind])
        if kind == _STRING:
            return string()
        if kind != _ARRAY or depth > 4:
            raise GGUFError(f"unknown kind of value: {kind}")
        inner, count = num("I"), num("Q")
        if not full and count > 1024:                     # a vocabulary: its length is all we want
            if inner in _SCALAR:
                fh.seek(count * struct.calcsize("<" + _SCALAR[inner]), 1)
            else:
                for _ in range(count):
                    if inner == _STRING:
                        fh.seek(num("Q"), 1)
                    else:
                        value(inner, depth + 1)
            return Skipped(count)
        if inner in _SCALAR:
            fmt = f"<{count}{_SCALAR[inner]}"
            return list(struct.unpack(fmt, raw(struct.calcsize(fmt))))
        return [value(inner, depth + 1) for _ in range(count)]

    if raw(4) != MAGIC:
        raise GGUFError(f"{Path(source).name} is not a GGUF file")
    version = num("I")
    if version not in (2, 3):
        raise GGUFError(f"GGUF version {version} is not supported")
    n_tensors, n_facts = num("Q"), num("Q")
    if n_tensors > 1_000_000 or n_facts > 1_000_000:
        raise GGUFError("this does not look like a GGUF file")
    meta, facts_start = {}, fh.tell()
    for _ in range(n_facts):
        key = string()
        meta[key] = value(num("I"))
    facts_end = fh.tell()
    tensors = []
    for _ in range(n_tensors):
        name, dims = string(), num("I")
        shape = tuple(num("Q") for _ in range(dims))
        tensors.append(Tensor(name, shape, num("I"), num("Q")))
    align = meta.get("general.alignment", 32)
    start = (fh.tell() + align - 1) // align * align
    out = ModelFile(source, size or getattr(fh, "size", 0), meta, tensors, start)
    out.facts = (facts_start, facts_end, n_facts)
    return out


# ------------------------------------------------------------------ writing
class Writer:
    def __init__(self) -> None:
        self.facts: list[bytes] = []
        self.tensors: list[tuple[str, tuple, int, bytes]] = []

    @staticmethod
    def _str(text: str | bytes) -> bytes:
        data = text.encode() if isinstance(text, str) else text
        return struct.pack("<Q", len(data)) + data

    def put(self, key: str, value) -> None:
        self.facts.append(self._str(key) + self._typed(value))

    def _typed(self, value) -> bytes:
        kind, data = self._value(value)
        return struct.pack("<I", kind) + data

    def _value(self, value) -> tuple[int, bytes]:
        if isinstance(value, bool):
            return 7, struct.pack("<?", value)
        if isinstance(value, int):
            return 4, struct.pack("<I", value)
        if isinstance(value, float):
            return 6, struct.pack("<f", value)
        if isinstance(value, (str, bytes)):
            return _STRING, self._str(value)
        # token kinds are signed in the format; every other whole number here is a count
        kind = {int: 5, float: 6}.get(type(value[0]), _STRING)
        body = b"".join(struct.pack("<i", v) if kind == 5 else struct.pack("<f", v) if kind == 6 else self._str(v)
                        for v in value)
        return _ARRAY, struct.pack("<IQ", kind, len(value)) + body

    def tensor(self, name: str, array) -> None:
        """array: numpy float32 or float16, in the usual order (rows first)."""
        kind = {"float32": 0, "float16": 1}[array.dtype.name]
        self.tensors.append((name, array.shape[::-1], kind, array.tobytes()))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table, offset = [], 0
        for name, shape, kind, data in self.tensors:
            table.append(self._str(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
                         + struct.pack("<IQ", kind, offset))
            offset += (len(data) + 31) // 32 * 32
        head = (MAGIC + struct.pack("<IQQ", 3, len(self.tensors), len(self.facts)) + b"".join(self.facts)
                + b"".join(table))
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as f:
            f.write(head + b"\0" * (-len(head) % 32))
            for *_, data in self.tensors:
                f.write(data + b"\0" * (-len(data) % 32))
        os.replace(tmp, path)


def pack_q8(array) -> bytes:
    """Rows of numbers in blocks of 32: one scale and 32 whole numbers from -127 to 127."""
    import numpy as np

    b = array.astype(np.float32).reshape(-1, 32)
    scale = np.abs(b).max(1, keepdims=True) / 127
    whole = np.rint(np.divide(b, scale, out=np.zeros_like(b), where=scale > 0)).astype(np.int8)
    return np.concatenate((scale.astype("<f2").view(np.uint8).reshape(-1, 2), whole.view(np.uint8)), 1).tobytes()


def rewrite(source: Path, target: Path, new: dict) -> Path:
    """Copy a file with some of its weights replaced. new: name -> float32 array, rows first. A replaced weight is
    stored in 8 bits where the rest is quantized, and in 16 where it is not."""
    import numpy as np

    f = read(source)
    if f.parts > 1:
        raise GGUFError("a model in several files cannot be rewritten")
    align = f.meta.get("general.alignment", 32)
    start, end, n_facts = f.facts
    q8 = next(k for k, v in TYPES.items() if v[0] == "Q8_0")
    table, plan, offset = [], [], 0
    for t in f.tensors:
        kind, size = t.type, t.nbytes
        if t.name in new:
            if new[t.name].shape != tuple(t.shape[::-1]):
                raise GGUFError(f"{t.name}: {new[t.name].shape} does not fit {t.shape[::-1]}")
            kind = q8 if TYPES[t.type][0] not in ("F32", "F16", "BF16") and t.shape[0] % 32 == 0 else 1
            size = t.count // 32 * 34 if kind == q8 else t.count * 2
        table.append(Writer._str(t.name) + struct.pack("<I", len(t.shape)) + struct.pack(f"<{len(t.shape)}Q", *t.shape) + struct.pack("<IQ", kind, offset))
        plan.append((t, kind, size))
        offset += (size + align - 1) // align * align
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(source, "rb") as old, open(part, "wb") as out:
        old.seek(start)
        out.write(MAGIC + struct.pack("<IQQ", 3, len(f.tensors), n_facts) + old.read(end - start) + b"".join(table))
        out.write(b"\0" * (-out.tell() % align))
        for t, kind, size in plan:
            if t.name in new:
                out.write(pack_q8(new[t.name]) if kind == q8 else new[t.name].astype(np.float16).tobytes())
            else:
                old.seek(f.data_start + t.offset)
                left = size
                while left:
                    chunk = old.read(min(left, 1 << 24))
                    if not chunk:
                        raise GGUFError(f"{Path(source).name} is cut short")
                    out.write(chunk)
                    left -= len(chunk)
            out.write(b"\0" * (-size % align))
    os.replace(part, target)
    return target


def why_not_exportable(config) -> tuple[str, str] | None:
    if config.family == "mixed":
        return ("llama.cpp yalnızca bilinen tarifleri çalıştırır: ağın ya tümüyle klasik (GPT-2) ya da tümüyle modern "
                "(Llama) olmalı. Bu ağda ikisinin parçaları karışık.",
                "llama.cpp runs known recipes only: a network must be all classic (GPT-2) or all modern (Llama). "
                "This one mixes parts of both.")
    return None


def export(project, path: Path, half: bool = True) -> Path:
    """Write a trained project as GGUF. half: 16-bit weights, half the size, with no visible difference."""
    import numpy as np
    import torch

    from .tokenizer import byte_alphabet

    cfg, tok, model = project.config, project.tokenizer, project.model
    problem = why_not_exportable(cfg)
    if problem:
        raise ValueError(problem[1])
    arch = cfg.family
    w = Writer()
    w.put("general.architecture", arch)
    w.put("general.name", project.name or "LLMcompoz model")
    w.put("general.file_type", 1 if half else 0)
    w.put(f"{arch}.context_length", cfg.block_size)
    w.put(f"{arch}.embedding_length", cfg.n_embd)
    w.put(f"{arch}.block_count", cfg.n_layer)
    w.put(f"{arch}.feed_forward_length", cfg.d_ff)
    w.put(f"{arch}.attention.head_count", cfg.n_head)
    if arch == "gpt2":
        w.put("gpt2.attention.layer_norm_epsilon", cfg.norm_eps)
    else:
        w.put("llama.attention.head_count_kv", cfg.kv_heads)
        w.put("llama.attention.layer_norm_rms_epsilon", cfg.norm_eps)
        w.put("llama.rope.dimension_count", cfg.d_head)
        w.put("llama.rope.freq_base", cfg.rope_theta)
        w.put("llama.vocab_size", cfg.vocab_size)

    normal, unknown, control = 1, 2, 3
    if tok.kind == "bpe":
        letters = byte_alphabet()
        text = ["".join(letters[b] for b in tok.token_bytes(i)) for i in range(tok.vocab_size)]
        text[0] = "<|endoftext|>"
        w.put("tokenizer.ggml.model", "gpt2")
        w.put("tokenizer.ggml.pre", "gpt-2")
        w.put("tokenizer.ggml.tokens", text)
        w.put("tokenizer.ggml.token_type", [control] + [normal] * (tok.vocab_size - 1))
        w.put("tokenizer.ggml.merges", [f"{text[a]} {text[b]}" for a, b in tok.merges] or ["Ġ Ġ"])
    else:
        # a vocabulary of single characters is what SentencePiece starts from; with no longer pieces it stays there
        text = ["<|endoftext|>", "<unk>"] + [c.replace(" ", "▁") for c in tok.chars]
        w.put("tokenizer.ggml.model", "llama")
        w.put("tokenizer.ggml.tokens", text)
        w.put("tokenizer.ggml.scores", [0.0] * len(text))
        w.put("tokenizer.ggml.token_type", [control, unknown] + [normal] * len(tok.chars))
        w.put("tokenizer.ggml.unknown_token_id", 1)
        w.put("tokenizer.ggml.add_space_prefix", False)
    w.put("tokenizer.ggml.bos_token_id", 0)
    w.put("tokenizer.ggml.eos_token_id", 0)
    w.put("tokenizer.ggml.add_bos_token", False)
    if project.chat:
        from .tune import jinja_for

        w.put("tokenizer.chat_template", jinja_for(project.chat))

    small = np.float16 if half else np.float32

    def add(name: str, p, whole: bool = False) -> None:
        w.tensor(name, p.detach().cpu().float().numpy().astype(np.float32 if whole or p.dim() == 1 else small))

    add("token_embd.weight", model.tokens.weight)
    if model.positions is not None:
        add("position_embd.weight", model.positions.weight, whole=True)
    for i, b in enumerate(model.blocks):
        pre = f"blk.{i}."
        for ours, theirs in ((b.norm1, "attn_norm"), (b.norm2, "ffn_norm")):
            for kind, p in ours.named_parameters():
                add(f"{pre}{theirs}.{kind}", p)
        a = b.attn
        if arch == "gpt2":
            add(pre + "attn_qkv.weight", torch.cat((a.q.weight, a.k.weight, a.v.weight)))
            add(pre + "attn_qkv.bias", torch.cat((a.q.bias, a.k.bias, a.v.bias)))
        else:
            for ours, theirs in ((a.q, "attn_q"), (a.k, "attn_k"), (a.v, "attn_v")):
                add(f"{pre}{theirs}.weight", ours.weight)
        linears = [(a.out, "attn_output"), (b.mlp.up, "ffn_up"), (b.mlp.down, "ffn_down")]
        if b.mlp.gate is not None:
            linears.append((b.mlp.gate, "ffn_gate"))
        for ours, theirs in linears:
            for kind, p in ours.named_parameters():
                add(f"{pre}{theirs}.{kind}", p)
    for kind, p in model.norm.named_parameters():
        add(f"output_norm.{kind}", p)
    if not cfg.tie:
        add("output.weight", model.head.weight)
    w.save(path)
    return Path(path)
