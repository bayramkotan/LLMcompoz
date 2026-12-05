"""Read a GGUF file's architecture without loading a single weight.

A GGUF file starts with a self-describing metadata block: magic, version,
tensor count, then key/value pairs, then a table describing every tensor.
All of that is plain bytes — no llama.cpp required to read it.

Why this matters for LLMcompoz: you can point at an 8 GB model file and
instantly answer "how many layers, what quantization, does it use grouped-query
attention, how much RAM will the KV cache eat?" — before downloading or loading
anything. That inspection is what turns a model browser into a teaching tool.

Format reference: the GGUF spec in the ggml repository.
"""
from __future__ import annotations

import struct
from pathlib import Path

MAGIC = b"GGUF"

# GGUF metadata value types
(UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32,
 BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64) = range(13)

_SCALAR = {
    UINT8: ("<B", 1), INT8: ("<b", 1),
    UINT16: ("<H", 2), INT16: ("<h", 2),
    UINT32: ("<I", 4), INT32: ("<i", 4),
    FLOAT32: ("<f", 4), BOOL: ("<?", 1),
    UINT64: ("<Q", 8), INT64: ("<q", 8),
    FLOAT64: ("<d", 8),
}

# general.file_type -> human name (llama.cpp's LLAMA_FTYPE_* enum)
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}


class GGUFError(Exception):
    pass


class _Reader:
    """Sequential little-endian reader over an open file object."""

    def __init__(self, fh):
        self.fh = fh

    def raw(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFError("unexpected end of file")
        return data

    def scalar(self, vtype: int):
        fmt, size = _SCALAR[vtype]
        return struct.unpack(fmt, self.raw(size))[0]

    def string(self) -> str:
        length = self.scalar(UINT64)
        return self.raw(length).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype in _SCALAR:
            return self.scalar(vtype)
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            item_type = self.scalar(UINT32)
            count = self.scalar(UINT64)
            # Long arrays (tokenizer vocabularies) are skipped by value but we
            # keep the length — that IS the vocab size, which we want.
            if item_type == STRING:
                if count > 4096:
                    for _ in range(count):
                        self.fh.seek(self.scalar(UINT64), 1)
                    return {"__len__": count}
                return [self.string() for _ in range(count)]
            if item_type in _SCALAR:
                _, size = _SCALAR[item_type]
                if count > 4096:
                    self.fh.seek(size * count, 1)
                    return {"__len__": count}
                return [self.scalar(item_type) for _ in range(count)]
            raise GGUFError(f"unsupported array item type {item_type}")
        raise GGUFError(f"unsupported value type {vtype}")


def read_metadata(path: str | Path, with_tensors: bool = True) -> dict:
    """Parse a GGUF file's header. Returns raw metadata plus tensor summary."""
    path = Path(path)
    with open(path, "rb") as fh:
        r = _Reader(fh)
        if r.raw(4) != MAGIC:
            raise GGUFError(f"{path.name} is not a GGUF file")
        version = r.scalar(UINT32)
        tensor_count = r.scalar(UINT64)
        kv_count = r.scalar(UINT64)

        meta: dict = {}
        for _ in range(kv_count):
            key = r.string()
            vtype = r.scalar(UINT32)
            meta[key] = r.value(vtype)

        tensors = []
        n_params = 0
        if with_tensors:
            for _ in range(tensor_count):
                name = r.string()
                n_dims = r.scalar(UINT32)
                dims = [r.scalar(UINT64) for _ in range(n_dims)]
                dtype = r.scalar(UINT32)
                offset = r.scalar(UINT64)
                count = 1
                for d in dims:
                    count *= d
                n_params += count
                tensors.append({"name": name, "dims": dims,
                                "dtype": dtype, "offset": offset})

    return {
        "version": version,
        "tensor_count": tensor_count,
        "metadata": meta,
        "tensors": tensors,
        "n_params": n_params,
        "file_size": path.stat().st_size,
    }


def to_model_info(path: str | Path):
    """Turn raw GGUF metadata into the engine-independent ModelInfo."""
    from .runtime.base import ModelInfo

    raw = read_metadata(path)
    meta = raw["metadata"]
    arch = meta.get("general.architecture")

    def arch_key(suffix, default=None):
        """Most shape keys are namespaced by architecture, e.g. llama.block_count."""
        return meta.get(f"{arch}.{suffix}", default) if arch else default

    vocab = meta.get("tokenizer.ggml.tokens")
    if isinstance(vocab, dict):
        vocab_size = vocab.get("__len__")
    elif isinstance(vocab, list):
        vocab_size = len(vocab)
    else:
        vocab_size = arch_key("vocab_size")

    ftype = meta.get("general.file_type")
    quant = FILE_TYPES.get(ftype, f"ftype={ftype}" if ftype is not None else None)

    return ModelInfo(
        name=meta.get("general.name") or Path(path).stem,
        path=str(path),
        engine="gguf",
        architecture=arch,
        n_params=raw["n_params"] or None,
        n_layer=arch_key("block_count"),
        n_head=arch_key("attention.head_count"),
        n_head_kv=arch_key("attention.head_count_kv"),
        n_embd=arch_key("embedding_length"),
        context_length=arch_key("context_length"),
        vocab_size=vocab_size,
        quantization=quant,
        file_size=raw["file_size"],
        extra={"gguf_version": raw["version"],
               "tensor_count": raw["tensor_count"]},
    )
