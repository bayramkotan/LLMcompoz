"""The numbers that define a network and the numbers that define a training run."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


def _pick(cls, raw: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 128             # how many tokens back the network can see
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    n_kv_head: int = 0                # 0: as many as n_head; fewer is grouped-query attention
    dropout: float = 0.0
    position: str = "learned"         # "learned" table, or "rope" rotation
    norm: str = "layernorm"           # or "rmsnorm"
    mlp: str = "gelu"                 # or "swiglu"
    n_ff: int = 0                     # 0: worked out from n_embd
    tie: bool = True                  # one table for reading tokens and for writing them
    bias: bool = True                 # biases in every linear layer
    qkv_bias: bool = False            # only in q, k, v (Qwen2), when bias is off
    qk_norm: bool = False             # Qwen3
    head_dim: int = 0                 # 0: n_embd / n_head
    rope_theta: float = 10000.0
    rope_halves: bool = False         # which numbers are rotated together: neighbours, or the two halves
    norm_eps: float = 1e-5

    @classmethod
    def classic(cls, **kw) -> "ModelConfig":
        """GPT-2, 2019."""
        return cls(**kw)

    @classmethod
    def modern(cls, **kw) -> "ModelConfig":
        """The recipe Llama made common: rotary positions, RMSNorm, SwiGLU, no biases."""
        return cls(**{**dict(position="rope", norm="rmsnorm", mlp="swiglu", bias=False), **kw})

    @property
    def family(self) -> str:
        """"gpt2" or "llama" when the parts match that recipe exactly, else "mixed"."""
        if (self.position, self.norm, self.mlp) == ("learned", "layernorm", "gelu") and self.bias \
                and self.kv_heads == self.n_head:
            return "gpt2"
        if (self.position, self.norm, self.mlp) == ("rope", "rmsnorm", "swiglu") and not self.bias \
                and not self.qkv_bias and not self.qk_norm and not self.rope_halves:
            return "llama"
        return "mixed"

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head

    @property
    def d_head(self) -> int:
        return self.head_dim or self.n_embd // self.n_head

    @property
    def d_ff(self) -> int:
        if self.n_ff:
            return self.n_ff
        if self.mlp == "swiglu":      # three matrices instead of two: 2/3 of the width costs the same
            return max(16, round(self.n_embd * 8 / 3 / 16) * 16)
        return 4 * self.n_embd

    def problem(self) -> tuple[str, str] | None:
        """Why this network cannot be built, in Turkish and English."""
        if not self.head_dim and self.n_embd % self.n_head:
            return (f"Genişlik ({self.n_embd}) kafa sayısına ({self.n_head}) tam bölünmüyor.",
                    f"The width ({self.n_embd}) does not divide by the number of heads ({self.n_head}).")
        if self.n_head % self.kv_heads:
            return (f"Kafa sayısı ({self.n_head}) K/V kafa sayısına ({self.kv_heads}) tam bölünmüyor.",
                    f"The number of heads ({self.n_head}) does not divide by the K/V heads ({self.kv_heads}).")
        if self.position == "rope" and self.d_head % 2:
            return (f"Dönel konum için kafa boyutu çift olmalı, şu an {self.d_head}.",
                    f"Rotary positions need an even head size; it is {self.d_head}.")
        return None

    def parts(self) -> dict[str, int]:
        """Exactly how many learned numbers each part holds; the sum is the model's parameter count."""
        d, h = self.n_embd, self.d_head
        b = 1 if self.bias else 0
        qb = 1 if self.bias or self.qkv_bias else 0
        norm = d * (2 if self.norm == "layernorm" else 1)
        q = self.n_head * h
        kv = self.kv_heads * h
        attn = q * (d + qb) + 2 * kv * (d + qb) + d * (q + b) + (2 * h if self.qk_norm else 0)
        ff = self.d_ff
        mlp = 2 * ff * (d + b) + d * (ff + b) if self.mlp == "swiglu" else ff * (d + b) + d * (ff + b)
        return {
            "tokens": self.vocab_size * d,
            "positions": self.block_size * d if self.position == "learned" else 0,
            "attention": self.n_layer * attn,
            "mlp": self.n_layer * mlp,
            "norms": (2 * self.n_layer + 1) * norm,
            "output": 0 if self.tie else self.vocab_size * d,
        }

    def n_params(self) -> int:
        return sum(self.parts().values())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        return _pick(cls, raw)


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    lr: float = 1e-3
    warmup: int = 50                  # steps to climb to the full learning rate
    lr_final: float = 0.1             # the cosine ends at this fraction of it
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 12
    sample_every: int = 100
    sample_tokens: int = 60
    val_fraction: float = 0.1
    seed: int = 1337
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "TrainConfig":
        return _pick(cls, raw)


@dataclass
class Sampling:
    temperature: float = 0.8          # below 1 sharpens the odds, above 1 flattens them, 0 always takes the best
    top_k: int = 0                    # keep only the k likeliest (0: all)
    top_p: float = 0.95               # keep the likeliest that together hold this share
    min_p: float = 0.0                # drop what is less likely than this share of the best one
    repeat_penalty: float = 1.0       # above 1 makes what was just said less likely
    max_tokens: int = 200
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
