"""Choosing the next token from the scores, one at a time."""
from __future__ import annotations

import codecs
from dataclasses import dataclass
from typing import Callable, Iterator

import torch

from .config import Sampling


@dataclass
class Step:
    """One choice: what was written, and what else could have been."""
    token: int
    text: str                         # may be empty while a letter is still missing some of its bytes
    prob: float
    top: list[tuple[int, float]]


def shape_odds(logits: torch.Tensor, s: Sampling, recent: list[int] | None = None) -> torch.Tensor:
    """The scores of one place turned into the odds the die is thrown with."""
    logits = logits.float().clone()
    if s.repeat_penalty != 1.0 and recent:
        ids = torch.tensor(sorted(set(recent[-64:])), device=logits.device)
        old = logits[ids]
        logits[ids] = torch.where(old > 0, old / s.repeat_penalty, old * s.repeat_penalty)
    if s.temperature <= 0:
        odds = torch.zeros_like(logits)
        odds[logits.argmax()] = 1.0
        return odds
    if s.top_k and s.top_k < logits.numel():
        logits[logits < logits.topk(s.top_k).values[-1]] = float("-inf")
    odds = (logits / s.temperature).softmax(-1)
    if s.top_p < 1.0:
        ordered, order = odds.sort(descending=True)
        beyond = ordered.cumsum(0) - ordered >= s.top_p       # the one that crosses the line stays
        odds[order[beyond]] = 0
    if s.min_p > 0:
        odds[odds < s.min_p * odds.max()] = 0
    return odds / odds.sum()


@torch.no_grad()
def generate(model, tokenizer, prompt: str, s: Sampling | None = None,
             should_stop: Callable[[], bool] | None = None) -> Iterator[Step]:
    """Write on from the prompt. The model keeps its own keys and values, so each step costs one token."""
    s = s or Sampling()
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        limit = model.cfg.block_size
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = [tokenizer.eot_id if tokenizer.eot_id is not None else 0]
        rng = torch.Generator(device="cpu")
        rng.manual_seed(s.seed) if s.seed is not None else rng.seed()
        cache, feed = model.new_cache(), ids[-limit:]
        used = 0
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        written = ""
        for _ in range(s.max_tokens):
            if should_stop and should_stop():
                return
            if used + len(feed) > limit:                      # the window is full: go on with its later half
                cache, feed, used = model.new_cache(), ids[-max(1, limit // 2):], 0
            logits = model(torch.tensor([feed], device=device), cache=cache)[0, -1]
            used += len(feed)
            odds = shape_odds(logits, s, ids).cpu()
            token = int(torch.multinomial(odds, 1, generator=rng))
            best = odds.topk(min(10, odds.numel()))
            top = [(int(i), float(p)) for p, i in zip(best.values, best.indices) if p > 0]
            ids.append(token)
            if token == tokenizer.eot_id:
                return
            text = decoder.decode(tokenizer.token_bytes(token))
            written += text
            cut = min((written.find(x) for x in s.stop if x and x in written), default=-1)
            if cut >= 0:
                keep = cut - (len(written) - len(text))
                if keep > 0:
                    yield Step(token, text[:keep], float(odds[token]), top)
                return
            yield Step(token, text, float(odds[token]), top)
            feed = [token]
    finally:
        model.train(was_training)


def generate_text(model, tokenizer, prompt: str, s: Sampling | None = None, **kw) -> str:
    return "".join(step.text for step in generate(model, tokenizer, prompt, s, **kw))
