"""Seeing what a network does with a text: who looks at whom, and what each layer would say if it were the last."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class XRay:
    ids: list[int]
    labels: list[str]
    attention: list                   # per layer: (heads, T, T)
    lens: list                        # per layer, per place: [(label, share), ...]
    final: list                       # per place: [(label, share), ...] ten of them
    loss: list                        # surprise at each token, None for the first


@torch.no_grad()
def look(model, tokenizer, text: str, limit: int = 48) -> XRay:
    ids = tokenizer.encode(text)[:min(limit, model.cfg.block_size)]
    if not ids:
        raise ValueError("there is nothing to look at")
    trace: dict = {}
    logits = model(torch.tensor([ids], device=next(model.parameters()).device), trace=trace)[0].float()

    def best(scores, k):
        share = scores.softmax(-1).topk(min(k, scores.size(-1)))
        return [[(tokenizer.label(int(i)), float(p)) for p, i in zip(ps, ids_)] for ps, ids_ in zip(share.values, share.indices)]

    lens = [best(model.head(model.norm(state[0])).float(), 4) for state in trace["states"]]
    log = logits.log_softmax(-1)
    loss = [None] + [-float(log[t, ids[t + 1]]) for t in range(len(ids) - 1)]
    return XRay(ids, [tokenizer.label(i) for i in ids], [a[0].float().cpu().numpy() for a in trace["attention"]], lens,
                best(logits, 10), loss)


@torch.no_grad()
def neighbours(model, tokenizer, token: int, k: int = 12) -> list[tuple[str, float]]:
    """The tokens whose rows in the embedding table point the same way."""
    table = model.tokens.weight.float()
    near = torch.nn.functional.cosine_similarity(table, table[token][None], dim=-1)
    near[token] = -1
    top = near.topk(min(k, near.numel() - 1))
    return [(tokenizer.label(int(i)), float(v)) for v, i in zip(top.values, top.indices)]
