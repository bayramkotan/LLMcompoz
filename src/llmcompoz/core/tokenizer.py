"""Tokenizers written out in full: one token per character, and byte-pair encoding as GPT-2 does it."""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

EOT = "<|endoftext|>"                 # stands between documents: the model learns where a text ends


@lru_cache(maxsize=1)
def byte_alphabet() -> dict[int, str]:
    """GPT-2 writes every byte as one printable character, so a vocabulary is a plain list of strings:
    a space is Ġ, a line break Ċ."""
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    table, extra = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + extra)
            extra += 1
    return table


@lru_cache(maxsize=1)
def byte_alphabet_inverse() -> dict[str, int]:
    return {c: b for b, c in byte_alphabet().items()}


class Tokenizer:
    """What the rest of the program may ask of any tokenizer."""

    kind = ""
    eot_id: int | None = 0

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Token ids. The end-of-text mark is recognised where it is written out."""
        if EOT not in text or self.eot_id is None:
            return self._encode(text)
        out: list[int] = []
        for i, piece in enumerate(text.split(EOT)):
            if i:
                out.append(self.eot_id)
            out += self._encode(piece)
        return out

    def _encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def token_bytes(self, token: int) -> bytes:
        raise NotImplementedError

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(int(i)) for i in ids).decode("utf-8", errors="replace")

    def label(self, token: int) -> str:
        """The token as something to look at: spaces and line breaks are drawn."""
        if token == self.eot_id:
            return "⟨end⟩"
        raw = self.token_bytes(token)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return "".join(f"‹{b:02X}›" for b in raw)
        return text.replace(" ", "␣").replace("\n", "⏎").replace("\t", "⇥") or "∅"

    def to_dict(self) -> dict:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        from .paths import write_atomic

        write_atomic(Path(path), json.dumps(self.to_dict(), ensure_ascii=False))

    @staticmethod
    def load(path: Path) -> "Tokenizer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        kinds = {"char": CharTokenizer, "bpe": BPETokenizer}
        if raw.get("kind") not in kinds:
            raise ValueError(f"unknown tokenizer kind {raw.get('kind')!r} in {path}")
        return kinds[raw["kind"]].from_dict(raw)


class CharTokenizer(Tokenizer):
    kind = "char"
    unk_id = 1

    def __init__(self, chars: list[str] | None = None) -> None:
        self.chars = chars or []
        self.index = {c: i + 2 for i, c in enumerate(self.chars)}

    def train(self, text: str, on_progress=None) -> None:
        self.__init__(sorted(set(text.replace(EOT, ""))))

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 2

    def _encode(self, text: str) -> list[int]:
        get = self.index.get
        return [get(c, self.unk_id) for c in text]

    def token_bytes(self, token: int) -> bytes:
        if token == self.eot_id:
            return b""
        return "�".encode() if token == self.unk_id else self.chars[token - 2].encode()

    def to_dict(self) -> dict:
        return {"kind": "char", "chars": self.chars}

    @classmethod
    def from_dict(cls, raw: dict) -> "CharTokenizer":
        return cls(list(raw["chars"]))


# GPT-2's rule for cutting a text into pieces before anything is merged: a word with the space before it, a run of
# digits, a run of signs, white space. Merges never cross these cuts. ([^\W\d_] is "any letter".)
GPT2_SPLIT = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class BPETokenizer(Tokenizer):
    """Byte-pair encoding. Ids: 0 end of text, 1–256 the bytes, then one new token for each merge."""

    kind = "bpe"
    split = GPT2_SPLIT

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges: list[tuple[int, int]] = []
        self.rank: dict[tuple[int, int], int] = {}
        self.vocab: list[bytes] = [b""] + [bytes([b]) for b in range(256)]
        self._cache: dict[str, list[int]] = {}
        for pair in merges or []:
            self._add(tuple(pair))

    def _add(self, pair: tuple[int, int]) -> int:
        self.rank[pair] = len(self.merges)
        self.merges.append(pair)
        self.vocab.append(self.vocab[pair[0]] + self.vocab[pair[1]])
        return len(self.vocab) - 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int = 512, on_progress=None) -> None:
        """Again and again: find the most frequent neighbouring pair, make it one token.

        Each distinct piece is kept once with its count, and only the pieces that hold the merged pair are looked
        at again, which is what makes a megabyte take seconds.
        """
        self.__init__()
        counts = Counter()
        for part in text.split(EOT):
            counts.update(self.split.findall(part))
        words = [([b + 1 for b in w.encode()], n) for w, n in counts.items()]
        pairs: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, (ids, n) in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pairs[pair] += n
                where[pair].add(i)
        heap = [(-n, pair) for pair, n in pairs.items()]
        heapq.heapify(heap)
        goal = max(0, vocab_size - len(self.vocab))
        for done in range(goal):
            while heap and -heap[0][0] != pairs.get(heap[0][1], 0):       # counts that have changed since
                heapq.heappop(heap)
            if not heap or -heap[0][0] < 2:                               # nothing repeats any more
                break
            pair = heapq.heappop(heap)[1]
            new = self._add(pair)
            touched = set()
            for i in where.pop(pair):
                ids, n = words[i]
                for p in zip(ids, ids[1:]):
                    pairs[p] -= n
                    touched.add(p)
                ids[:] = _merge(ids, pair, new)
                for p in zip(ids, ids[1:]):
                    pairs[p] += n
                    where[p].add(i)
                    touched.add(p)
            pairs.pop(pair, None)
            for p in touched:
                if pairs.get(p, 0) > 0:
                    heapq.heappush(heap, (-pairs[p], p))
            if on_progress and (done % 16 == 0 or done == goal - 1):
                on_progress(done + 1, goal)

    def _encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in self.split.findall(text):
            ids = self._cache.get(piece)
            if ids is None:
                ids = self._encode_piece(piece)
                if len(self._cache) < 100_000:
                    self._cache[piece] = ids
            out += ids
        return out

    def _first_ids(self, piece: str) -> list[int]:
        return [b + 1 for b in piece.encode()]

    def _encode_piece(self, piece: str, limit: int | None = None) -> list[int]:
        """Join pairs in the order they were learned; limit: use only the first so many merges."""
        ids = self._first_ids(piece)
        limit = len(self.merges) if limit is None else limit
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, limit))
            r = self.rank.get(pair, limit)
            if r >= limit:
                break
            ids = _merge(ids, pair, self._merged_id(r))
        return ids

    def _merged_id(self, rank: int) -> int:
        return 257 + rank

    def encode_at(self, text: str, merges: int) -> list[int]:
        """How the text was cut when only the first `merges` merges had been learned."""
        return [i for piece in self.split.findall(text) for i in self._encode_piece(piece, merges)]

    def token_bytes(self, token: int) -> bytes:
        return self.vocab[token]

    def to_dict(self) -> dict:
        return {"kind": "bpe", "merges": self.merges}

    @classmethod
    def from_dict(cls, raw: dict) -> "BPETokenizer":
        return cls([tuple(p) for p in raw["merges"]])


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_tokenizer(kind: str, text: str, vocab_size: int = 512, on_progress=None) -> Tokenizer:
    if not text.strip():
        raise ValueError("the text is empty")
    if kind == "char":
        tok = CharTokenizer()
        tok.train(text)
    else:
        tok = BPETokenizer()
        tok.train(text, vocab_size, on_progress)
    return tok
