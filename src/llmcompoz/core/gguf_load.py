"""Pour a downloaded model into our own network (model.py) so that it can be opened and looked at.

llama.cpp runs these files many times faster; this is for seeing what happens inside. The weights are unpacked to
full numbers first, so a file needs four to seven times its size in memory here.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from . import gguf
from .config import ModelConfig
from .model import GPT
from .paths import L
from .tokenizer import GPT2_SPLIT, BPETokenizer, Tokenizer, byte_alphabet_inverse

ARCHS = gguf.OPENABLE


# ------------------------------------------------------------------ unpacking the weights
def unpack(kind: int, raw: np.ndarray) -> np.ndarray:
    """Quantized bytes to float32. Each block of a few numbers shares a scale; the numbers are small integers."""
    if kind not in gguf.TYPES:
        raise gguf.GGUFError(f"tensor type {kind} is not known here")
    name, per_block, size = gguf.TYPES[kind]
    if name == "F32":
        return raw.view("<f4").astype(np.float32)
    if name == "F16":
        return raw.view("<f2").astype(np.float32)
    if name == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    b = raw.reshape(-1, size)
    if name == "Q8_0":
        return (b[:, :2].view("<f2").astype(np.float32) * b[:, 2:].view(np.int8)).reshape(-1)
    if name == "Q4_0":
        q = np.concatenate((b[:, 2:] & 15, b[:, 2:] >> 4), 1).astype(np.float32) - 8
        return (b[:, :2].view("<f2").astype(np.float32) * q).reshape(-1)
    if name in ("Q4_1", "Q5_0", "Q5_1"):
        five, shifted = name[1] == "5", name[-1] == "1"
        at = 4 if shifted else 2                          # a scale, and for the _1 kinds the smallest value
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        q = b[:, at + (4 if five else 0):]
        q = np.concatenate((q & 15, q >> 4), 1)
        if five:
            q = q | np.unpackbits(b[:, at:at + 4], axis=1, bitorder="little") << 4
        low = b[:, 2:4].copy().view("<f2").astype(np.float32) if shifted else -16 * d
        return (d * q.astype(np.float32) + low).reshape(-1)
    if name in ("Q4_K", "Q5_K"):
        d, dmin = (b[:, i:i + 2].copy().view("<f2").astype(np.float32) for i in (0, 2))
        s = b[:, 4:16].astype(np.uint8)
        lo, hi = s[:, :4], s[:, 4:8]
        rest = s[:, 8:]
        scale = np.concatenate((lo & 63, (rest & 15) | ((lo >> 2) & 48)), 1)
        mins = np.concatenate((hi & 63, (rest >> 4) | ((hi >> 2) & 48)), 1)
        if name == "Q4_K":
            q = b[:, 16:].reshape(-1, 4, 32)
            q = np.stack((q & 15, q >> 4), 2).reshape(-1, 8, 32)
        else:
            high = np.unpackbits(b[:, 16:48], axis=1, bitorder="little").reshape(-1, 32, 8).transpose(0, 2, 1)
            q = b[:, 48:].reshape(-1, 4, 32)
            q = np.stack((q & 15, q >> 4), 2).reshape(-1, 8, 32) | (high << 4)
        return ((d * scale)[:, :, None] * q.astype(np.float32) - (dmin * mins)[:, :, None]).reshape(-1)
    if name == "Q6_K":
        low, high = b[:, :128].reshape(-1, 2, 64), b[:, 128:192].reshape(-1, 2, 32)
        scale = b[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = b[:, 208:].copy().view("<f2").astype(np.float32)
        low = np.concatenate((low & 15, low >> 4), 2).reshape(-1, 256)
        high = np.concatenate([(high >> n) & 3 for n in (0, 2, 4, 6)], 2).reshape(-1, 256)
        q = (low | (high << 4)).astype(np.float32) - 32
        return ((d * scale)[:, :, None] * q.reshape(-1, 16, 16)).reshape(-1)
    raise gguf.GGUFError(L(f"{name} türü burada açılamıyor; Q4_K_M, Q6_K, Q8_0 ya da F16 dosyası açılır.",
                           f"{name} weights cannot be unpacked here; a Q4_K_M, Q6_K, Q8_0 or F16 file can."))


# ------------------------------------------------------------------ its tokenizer
_LETTER, _SPACE_OR_WORD = r"[^\W\d_]", r"[^\s\w]|_"
_SPLITS = {
    # Llama 3 takes digits three at a time, Qwen one at a time
    "llama-bpe": re.compile(rf"'(?i:s|t|re|ve|m|ll|d)|(?:[^\r\n\w]|_)?{_LETTER}+|\d{{1,3}}| ?(?:{_SPACE_OR_WORD})+[\r\n]*"
                            r"|\s*[\r\n]+|\s+(?!\S)|\s+"),
    "qwen2": re.compile(rf"'(?i:s|t|re|ve|m|ll|d)|(?:[^\r\n\w]|_)?{_LETTER}+|\d| ?(?:{_SPACE_OR_WORD})+[\r\n]*"
                        r"|\s*[\r\n]+|\s+(?!\S)|\s+"),
    # SmolLM cuts digits apart first
    "smollm": re.compile(rf"'(?:s|t|re|ve|m|ll|d)| ?{_LETTER}+| ?\d| ?(?:{_SPACE_OR_WORD})+|\s+(?!\S)|\s+"),
}


class _Specials:
    """Marks such as <|im_start|> are one token when written out."""

    def _find_specials(self, texts: list[str], kinds: list[int] | None) -> None:
        self.specials = {t: i for i, t in enumerate(texts) if kinds and i < len(kinds) and kinds[i] in (3, 4) and t}
        self._mark = re.compile("|".join(re.escape(t) for t in sorted(self.specials, key=len, reverse=True))) \
            if self.specials else None

    def encode(self, text: str) -> list[int]:
        if not self._mark:
            return self._encode(text)
        out, at = [], 0
        for m in self._mark.finditer(text):
            out += self._encode(text[at:m.start()]) + [self.specials[m[0]]]
            at = m.end()
        return out + self._encode(text[at:])

    def label(self, token: int) -> str:
        return self.texts[token] if self.texts[token] in self.specials else Tokenizer.label(self, token)


class FileBPE(_Specials, BPETokenizer):
    """The byte-pair tokenizer a GGUF file carries."""

    kind = "file-bpe"

    def __init__(self, meta: dict):
        super().__init__()
        self.texts: list[str] = meta["tokenizer.ggml.tokens"]
        self.ids = {t: i for i, t in enumerate(self.texts)}
        self._find_specials(self.texts, meta.get("tokenizer.ggml.token_type"))
        back = byte_alphabet_inverse()
        self.vocab = [t.encode() if t in self.specials or any(c not in back for c in t)
                      else bytes(back[c] for c in t) for t in self.texts]
        self.split = _SPLITS.get(meta.get("tokenizer.ggml.pre", ""), GPT2_SPLIT)
        self.rank, self.joined = {}, []
        for row in meta.get("tokenizer.ggml.merges", []):
            a, b = row.split(" ")
            if a in self.ids and b in self.ids and a + b in self.ids:
                self.rank[(self.ids[a], self.ids[b])] = len(self.joined)
                self.joined.append(self.ids[a + b])
        self.merges = list(self.rank)
        from .tokenizer import byte_alphabet

        self.first = [self.ids.get(c, 0) for _, c in sorted(byte_alphabet().items())]
        self.eot_id = meta.get("tokenizer.ggml.eos_token_id")

    def _first_ids(self, piece: str) -> list[int]:
        return [self.first[b] for b in piece.encode()]

    def _merged_id(self, rank: int) -> int:
        return self.joined[rank]


class FileSPM(_Specials, Tokenizer):
    """SentencePiece as Llama 2 and Mistral use it: join the neighbours whose union has the best score."""

    kind = "file-spm"

    def __init__(self, meta: dict):
        self.texts = meta["tokenizer.ggml.tokens"]
        self.ids = {t: i for i, t in enumerate(self.texts)}
        self.scores = meta.get("tokenizer.ggml.scores") or [0.0] * len(self.texts)
        self._find_specials(self.texts, meta.get("tokenizer.ggml.token_type"))
        self.eot_id = meta.get("tokenizer.ggml.eos_token_id")
        self.unknown = meta.get("tokenizer.ggml.unknown_token_id", 0)
        self.prefix = meta.get("tokenizer.ggml.add_space_prefix", True)

    @property
    def vocab_size(self) -> int:
        return len(self.texts)

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        parts = list((" " if self.prefix else "") + text)
        parts = [p.replace(" ", "▁") for p in parts]
        while True:
            best = max(((self.scores[self.ids[a + b]], -i) for i, (a, b) in enumerate(zip(parts, parts[1:]))
                        if a + b in self.ids), default=None)
            if best is None:
                break
            i = -best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        out = []
        for p in parts:
            if p in self.ids:
                out.append(self.ids[p])
            else:
                out += [self.ids.get(f"<0x{b:02X}>", self.unknown) for b in p.encode()]
        return out

    def token_bytes(self, token: int) -> bytes:
        text = self.texts[token]
        if re.fullmatch(r"<0x[0-9A-F]{2}>", text):
            return bytes([int(text[3:5], 16)])
        return b"" if token == self.eot_id else text.replace("▁", " ").encode()


def file_tokenizer(meta: dict) -> Tokenizer:
    kind = meta.get("tokenizer.ggml.model")
    if kind == "gpt2":
        return FileBPE(meta)
    if kind == "llama":
        return FileSPM(meta)
    raise gguf.GGUFError(L(f"Bu dosyanın tokenizer türü ({kind}) burada desteklenmiyor.",
                           f"The tokenizer of this file ({kind}) is not supported here."))


# ------------------------------------------------------------------ the network
def config_of(f: gguf.ModelFile) -> ModelConfig:
    if f.arch not in ARCHS:
        raise gguf.GGUFError(L(f"Röntgen {', '.join(ARCHS)} ailelerini açar; bu dosya {f.arch}.",
                               f"The X-ray opens {', '.join(ARCHS)}; this file is {f.arch}."))
    if f.n_experts:
        raise gguf.GGUFError(L("Uzman karışımı (MoE) modeller röntgende açılmıyor.", "The X-ray does not open mixture-of-experts models."))
    common = dict(vocab_size=f.n_vocab, block_size=f.n_ctx, n_layer=f.n_layer, n_head=f.n_head, n_embd=f.n_embd,
                  n_ff=f._int("feed_forward_length") or 0, tie=not any(t.name == "output.weight" for t in f.tensors))
    if f.arch == "gpt2":
        return ModelConfig.classic(**common, norm_eps=f.get("attention.layer_norm_epsilon", 1e-5))
    if f.get("rope.scaling.type") not in (None, "none"):
        raise gguf.GGUFError(L("Esnetilmiş dönel konumlu modeller röntgende açılmıyor.", "The X-ray does not open models with stretched rotary positions."))
    return ModelConfig.modern(**common, n_kv_head=f.n_kv_head, head_dim=f.d_head,
                              norm_eps=f.get("attention.layer_norm_rms_epsilon", 1e-5),
                              rope_theta=float(f.get("rope.freq_base", 10000.0)),
                              rope_halves=f.arch.startswith("qwen"), qkv_bias=f.arch == "qwen2",
                              qk_norm=f.arch == "qwen3")


def names_for(cfg: ModelConfig, arch: str) -> dict[str, str]:
    """Our name for each weight, next to the name GGUF gives it."""
    out = {"tokens.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
    if cfg.position == "learned":
        out["positions.weight"] = "position_embd.weight"
    if cfg.norm == "layernorm":
        out["norm.bias"] = "output_norm.bias"
    if not cfg.tie:
        out["head.weight"] = "output.weight"
    kinds = ["weight"] + (["bias"] if cfg.bias else [])
    for i in range(cfg.n_layer):
        a, b = f"blocks.{i}.", f"blk.{i}."
        for ours, theirs in (("norm1", "attn_norm"), ("norm2", "ffn_norm")):
            for k in ["weight"] + (["bias"] if cfg.norm == "layernorm" else []):
                out[f"{a}{ours}.{k}"] = f"{b}{theirs}.{k}"
        for x in "qkv":
            for k in ["weight"] + (["bias"] if cfg.bias or cfg.qkv_bias else []):
                out[f"{a}attn.{x}.{k}"] = f"{b}attn_qkv.{k}" if arch == "gpt2" else f"{b}attn_{x}.{k}"
        if cfg.qk_norm:
            out[f"{a}attn.q_norm.weight"], out[f"{a}attn.k_norm.weight"] = b + "attn_q_norm.weight", b + "attn_k_norm.weight"
        for ours, theirs in [("attn.out", "attn_output"), ("mlp.up", "ffn_up"), ("mlp.down", "ffn_down")] \
                + ([("mlp.gate", "ffn_gate")] if cfg.mlp == "swiglu" else []):
            for k in kinds:
                out[f"{a}{ours}.{k}"] = f"{b}{theirs}.{k}"
    return out


def memory_needed(f: gguf.ModelFile) -> int:
    return f.n_params * 4


def load(path: str | Path, on_progress=None) -> tuple[GPT, Tokenizer, gguf.ModelFile]:
    f = gguf.read(path, full=True)
    if f.parts > 1:
        raise gguf.GGUFError(L("Birkaç dosyaya bölünmüş modeller röntgende açılmıyor.", "The X-ray does not open models split over several files."))
    cfg = config_of(f)
    if cfg.block_size > 2048 and cfg.position == "rope":
        cfg.block_size = 2048
    with torch.device("meta"):
        model = GPT(cfg)
    table = {t.name: t for t in f.tensors}
    data = np.memmap(path, mode="r", offset=f.data_start)
    names = names_for(cfg, f.arch)
    state = {}
    for n, (ours, theirs) in enumerate(names.items()):
        t = table.get(theirs)
        if t is None:
            raise gguf.GGUFError(f"{theirs} is missing from the file")
        full = unpack(t.type, np.array(data[t.offset:t.offset + t.nbytes])).reshape(t.shape[::-1])
        if ".attn_qkv." in theirs:                       # GPT-2 keeps the three in one matrix
            full = np.split(full, 3)["qkv".index(ours.split(".")[3])]
        state[ours] = torch.from_numpy(np.ascontiguousarray(full))
        if on_progress:
            on_progress(n + 1, len(names))
    if cfg.tie:
        state["head.weight"] = state["tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    if cfg.tie:
        model.head.weight = model.tokens.weight
    if model.rotary is not None:
        freq = cfg.rope_theta ** (-torch.arange(0, cfg.d_head, 2).float() / cfg.d_head)
        if "rope_freqs.weight" in table:                 # Llama 3.1 slows some of the rotations down
            t = table["rope_freqs.weight"]
            freq = freq / torch.from_numpy(unpack(t.type, np.array(data[t.offset:t.offset + t.nbytes])))
        model.rotary.freq = freq
    model.eval()
    return model, file_tokenizer(f.meta), f
