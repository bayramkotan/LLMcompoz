"""Text generation helper — wraps GPT.generate with a tokenizer.

Kept thin: the sampling logic lives in the model (so it's next to the math);
this just turns a prompt string into ids, streams generated ids back through
the tokenizer, and hands decoded text to whoever is listening (CLI or GUI).
"""
from __future__ import annotations

import torch

from .model import GPT


def generate_text(model: GPT, tokenizer, prompt: str, max_new_tokens: int = 200,
                  temperature: float = 1.0, top_k: int | None = None,
                  device: str = "cpu", on_token=None) -> str:
    model.eval()
    model.to(device)
    ids = tokenizer.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out_ids: list[int] = []
    for tok_id in model.generate(idx, max_new_tokens, temperature, top_k):
        out_ids.append(tok_id)
        if on_token:
            # decode incrementally so the GUI can print token by token
            on_token(tokenizer.decode([tok_id]))
    return prompt + tokenizer.decode(out_ids)
