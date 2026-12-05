"""Tokenizers built from scratch — nothing hidden.

Two levels, so the GUI can teach the difference:

  * CharTokenizer  — simplest possible: one token per character. Great for
    seeing the whole pipeline end-to-end with zero surprises.
  * BPETokenizer   — byte-pair encoding, the real-world approach. Learns to
    merge frequent pairs so common sequences become single tokens.

Both expose the same tiny interface: train(text), encode(str)->list[int],
decode(list[int])->str, plus vocab_size. The Tokenizer panel can swap between
them and show, live, how a sentence splits into ids.
"""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path


class CharTokenizer:
    """One token per unique character. The 'hello world' of tokenizers."""

    def __init__(self) -> None:
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}

    def train(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"kind": "char", "stoi": self.stoi}, ensure_ascii=False),
            encoding="utf-8",
        )


class BPETokenizer:
    """Minimal byte-pair encoding, working on raw UTF-8 bytes.

    Start with 256 byte tokens, then repeatedly find the most frequent
    adjacent pair and merge it into a new token, until we reach vocab_size.
    This is the same core idea GPT-2 uses, stripped to its essence.
    """

    # A word, with the space in front of it, or a run of whitespace. Merging never crosses
    # one of these, which is what keeps "the cat the cat …" from collapsing into one giant
    # token: GPT-2 splits the same way before it merges anything.
    _PIECES = re.compile(r"\s*\S+|\s+")

    def __init__(self, target_vocab: int = 512) -> None:
        self.target_vocab = target_vocab
        self.merges: dict[tuple[int, int], int] = {}   # pair -> new id
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @classmethod
    def _split(cls, text: str) -> list[list[int]]:
        return [list(piece.encode("utf-8")) for piece in cls._PIECES.findall(text)]

    def train(self, text: str, on_merge=None) -> None:
        pieces = self._split(text)
        n_merges = max(0, self.target_vocab - 256)
        for i in range(n_merges):
            pairs = Counter()
            for ids in pieces:
                pairs.update(zip(ids, ids[1:]))
            if not pairs:
                break
            pair = pairs.most_common(1)[0][0]
            new_id = 256 + i
            pieces = [self._merge(ids, pair, new_id) for ids in pieces]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if on_merge:
                on_merge(i + 1, n_merges, pair, new_id)

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, s: str) -> list[int]:
        out: list[int] = []
        for ids in self._split(s):
            # the merges are applied in the order they were learned, within a piece only
            for pair, new_id in self.merges.items():
                ids = self._merge(ids, pair, new_id)
            out += ids
        return out

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")
