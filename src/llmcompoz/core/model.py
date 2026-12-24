"""The network, small enough to read in one sitting.

One class covers two recipes: GPT-2's (learned positions, LayerNorm, GELU) and the one Llama made common (rotary
positions, RMSNorm, SwiGLU, grouped-query attention). Because the parts are the same ones, a Llama or Qwen file from
the internet can be poured into this very code (gguf_load.py) and looked at from the inside.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Divide a vector by its own typical size. LayerNorm without the average and without the shift."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: ModelConfig, dim: int | None = None) -> nn.Module:
    dim = dim or cfg.n_embd
    return RMSNorm(dim, cfg.norm_eps) if cfg.norm == "rmsnorm" else nn.LayerNorm(dim, eps=cfg.norm_eps)


class Rotary(nn.Module):
    """Position as rotation: the numbers of a query or key are taken in pairs, and each pair is turned by an angle
    that grows with the position. The product of two turned vectors depends only on how far apart they stand."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.halves = cfg.rope_halves
        d = cfg.d_head
        self.register_buffer("freq", cfg.rope_theta ** (-torch.arange(0, d, 2).float() / d), persistent=False)

    def forward(self, x, start: int):                         # x: (batch, heads, time, d_head)
        angle = torch.arange(start, start + x.size(2), device=x.device).float()[:, None] * self.freq
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        if self.halves:
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Each token asks a question (q), every earlier token shows a label (k), and what is taken is the content (v)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, h, qb = cfg.n_embd, cfg.d_head, cfg.bias or cfg.qkv_bias
        self.q = nn.Linear(d, cfg.n_head * h, bias=qb)
        self.k = nn.Linear(d, cfg.kv_heads * h, bias=qb)
        self.v = nn.Linear(d, cfg.kv_heads * h, bias=qb)
        self.out = nn.Linear(cfg.n_head * h, d, bias=cfg.bias)
        self.q_norm = make_norm(cfg, h) if cfg.qk_norm else None
        self.k_norm = make_norm(cfg, h) if cfg.qk_norm else None

    def forward(self, x, rotary=None, cache=None, keep=None):
        cfg = self.cfg
        B, T, _ = x.shape
        q = self.q(x).view(B, T, cfg.n_head, cfg.d_head).transpose(1, 2)
        k = self.k(x).view(B, T, cfg.kv_heads, cfg.d_head).transpose(1, 2)
        v = self.v(x).view(B, T, cfg.kv_heads, cfg.d_head).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        past = cache[0].size(2) if cache and cache[0] is not None else 0
        if rotary is not None:
            q, k = rotary(q, past), rotary(k, past)
        if cache is not None:                                 # generation: earlier keys and values are not recomputed
            if past:
                k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
            cache[0], cache[1] = k, v
        if cfg.kv_heads != cfg.n_head:                        # grouped-query: several heads share one k and v
            k = k.repeat_interleave(cfg.n_head // cfg.kv_heads, 1)
            v = v.repeat_interleave(cfg.n_head // cfg.kv_heads, 1)

        if keep is None:                                      # the same sums as below, in one fused operation
            drop = cfg.dropout if self.training else 0.0
            mask = None
            if past and T > 1:
                mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop,
                                               is_causal=mask is None and T > 1)
        else:
            score = q @ k.transpose(-2, -1) / math.sqrt(cfg.d_head)          # how well question and label match
            future = torch.ones(T, past + T, dtype=torch.bool, device=x.device).triu(past + 1)
            score = score.masked_fill(future, float("-inf"))                 # nobody may look ahead
            weight = score.softmax(-1)                                       # shares that add up to one
            keep.append(weight.detach())
            y = weight @ v                                                   # the contents, mixed in those shares
        return self.out(y.transpose(1, 2).reshape(B, T, cfg.n_head * cfg.d_head))


class MLP(nn.Module):
    """What each token does alone with what it has gathered."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up = nn.Linear(cfg.n_embd, cfg.d_ff, bias=cfg.bias)
        self.gate = nn.Linear(cfg.n_embd, cfg.d_ff, bias=cfg.bias) if cfg.mlp == "swiglu" else None
        self.down = nn.Linear(cfg.d_ff, cfg.n_embd, bias=cfg.bias)

    def forward(self, x):
        if self.gate is not None:
            return self.down(F.silu(self.gate(x)) * self.up(x))
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class Block(nn.Module):
    """Gather, then think; each time the result is added to what was there, never put in its place."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1, self.attn = make_norm(cfg), Attention(cfg)
        self.norm2, self.mlp = make_norm(cfg), MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rotary=None, cache=None, keep=None):
        x = x + self.drop(self.attn(self.norm1(x), rotary, cache, keep))
        return x + self.drop(self.mlp(self.norm2(x)))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        problem = cfg.problem()
        if problem:
            raise ValueError(problem[1])
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.positions = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.position == "learned" else None
        self.rotary = Rotary(cfg) if cfg.position == "rope" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie:
            self.head.weight = self.tokens.weight
        self.apply(self._init)
        for name, p in self.named_parameters():               # more layers add up: each starts quieter
            if name.endswith(("attn.out.weight", "mlp.down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, cache=None, trace=None):
        """Scores for the next token at every place. With targets, the loss too.

        cache: one [k, v] list per layer, for generation. trace: a dict that receives each layer's attention and the
        state after it (the X-ray page).
        """
        past = cache[0][0].size(2) if cache and cache[0][0] is not None else 0
        x = self.tokens(idx)
        if self.positions is not None:
            x = x + self.positions(torch.arange(past, past + idx.size(1), device=idx.device))
        x = self.drop(x)
        if trace is not None:
            trace["attention"], trace["states"] = [], [x.detach()]
        for i, block in enumerate(self.blocks):
            x = block(x, self.rotary, cache[i] if cache else None, trace["attention"] if trace is not None else None)
            if trace is not None:
                trace["states"].append(x.detach())
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def new_cache(self) -> list:
        return [[None, None] for _ in self.blocks]

    def count(self) -> int:
        return sum(p.numel() for p in self.parameters())
