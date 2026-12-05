"""The GGUF header reader, against a file built byte by byte here.

The point of this parser is that it answers "what is this model" without
llama.cpp and without loading a weight, so the test builds a file with a known
architecture and checks every field comes back.
"""
from __future__ import annotations

import struct

import pytest

from llmcompoz.core.gguf_meta import GGUFError, read_metadata, to_model_info
from llmcompoz.core.runtime import ModelRegistry, runtime_for

UINT32, STRING, ARRAY = 4, 8, 9


def _str(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _str(key) + struct.pack("<I", vtype) + payload


def write_gguf(path, *, vocab: int = 5000, tensors: int = 3) -> None:
    """A small llama-shaped model with grouped-query attention and Q4_K_M weights."""
    pairs = [
        _kv("general.architecture", STRING, _str("llama")),
        _kv("general.name", STRING, _str("TinyTest-1B")),
        _kv("general.file_type", UINT32, struct.pack("<I", 15)),       # Q4_K_M
        _kv("llama.block_count", UINT32, struct.pack("<I", 22)),
        _kv("llama.attention.head_count", UINT32, struct.pack("<I", 32)),
        _kv("llama.attention.head_count_kv", UINT32, struct.pack("<I", 4)),
        _kv("llama.embedding_length", UINT32, struct.pack("<I", 2048)),
        _kv("llama.context_length", UINT32, struct.pack("<I", 8192)),
        _kv("tokenizer.ggml.tokens", ARRAY,
            struct.pack("<I", STRING) + struct.pack("<Q", vocab)
            + b"".join(_str(f"tok{i}") for i in range(vocab))),
    ]
    blocks = [
        _str(f"blk.{i}.attn_q.weight")
        + struct.pack("<I", 2) + struct.pack("<Q", 2048) + struct.pack("<Q", 2048)
        + struct.pack("<I", 0) + struct.pack("<Q", i * 1024)
        for i in range(tensors)
    ]
    path.write_bytes(b"GGUF" + struct.pack("<I", 3)
                     + struct.pack("<Q", len(blocks)) + struct.pack("<Q", len(pairs))
                     + b"".join(pairs) + b"".join(blocks))


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    return path


def test_header_reads_without_loading_weights(model_file):
    raw = read_metadata(model_file)
    assert raw["version"] == 3
    assert raw["tensor_count"] == 3
    assert raw["n_params"] == 3 * 2048 * 2048


def test_architecture_comes_back_whole(model_file):
    info = to_model_info(model_file)
    assert info.architecture == "llama"
    assert info.n_layer == 22
    assert (info.n_head, info.n_head_kv) == (32, 4)      # grouped-query attention
    assert info.n_embd == 2048
    assert info.context_length == 8192
    assert info.quantization == "Q4_K_M"
    assert info.vocab_size == 5000                        # a long array is counted, not kept


def test_kv_cache_follows_the_kv_heads(model_file):
    info = to_model_info(model_file)
    full = info.kv_cache_bytes()
    assert full and full > 0
    # 4 KV heads instead of 32 is exactly the eightfold saving the panel claims
    info.n_head_kv = info.n_head
    assert info.kv_cache_bytes() == full * 8


def test_a_file_that_is_not_gguf_is_reported(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("not a model", encoding="utf-8")
    with pytest.raises(GGUFError):
        read_metadata(bad)
    with pytest.raises(ValueError):
        runtime_for(bad)


def test_the_registry_finds_both_engines(tmp_path):
    (tmp_path / "sub").mkdir()
    write_gguf(tmp_path / "sub" / "tiny.gguf")
    folder = tmp_path / "a-transformers-model"
    folder.mkdir()
    (folder / "config.json").write_text(
        '{"model_type":"qwen2","num_hidden_layers":24,"num_attention_heads":14,'
        '"num_key_value_heads":2,"hidden_size":896,"max_position_embeddings":32768,'
        '"vocab_size":151936,"torch_dtype":"bfloat16"}', encoding="utf-8")

    found = {info.engine: info for info in ModelRegistry(tmp_path).scan()}
    assert set(found) == {"gguf", "hf"}
    assert found["gguf"].architecture == "llama"
    assert found["hf"].architecture == "qwen2" and found["hf"].n_layer == 24


def test_inspection_needs_no_engine_installed(model_file):
    """info() must work with neither llama_cpp nor transformers present."""
    runtime = runtime_for(model_file)
    assert runtime.info().n_layer == 22
    assert not runtime.loaded
