"""Multi-head causal self-attention — kept deliberately explicit.

This is the heart of a transformer, so it lives in its own file rather than
being folded into the model. Every step maps to a line of the "Attention is
All You Need" formula, so the Learn panel can point at it directly.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # One linear layer produces query, key and value together (3 * n_embd).
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Lower-triangular mask so a position can only attend to the past.
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape                       # batch, time, channels
        q, k, v = self.qkv(x).split(C, dim=2)

        # Split channels into heads: (B, n_head, T, head_dim)
        def heads(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k, v = heads(q), heads(k), heads(v)

        # Scaled dot-product attention scores, then causal mask + softmax.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))

        y = att @ v                             # weighted sum of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # recombine heads
        return self.resid_drop(self.proj(y))
