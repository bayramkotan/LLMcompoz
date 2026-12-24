"""The training loop with nothing hidden: take a batch, guess, measure, correct, repeat."""
from __future__ import annotations

import math
import time
from contextlib import nullcontext

import torch

from .config import TrainConfig
from .model import GPT
from .sampler import Sampling, generate_text


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def learning_rate(step: int, cfg: TrainConfig, total: int | None = None) -> float:
    """Climb for `warmup` steps, then come down along a half cosine."""
    total = total or cfg.steps
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    done = min(1.0, (step - cfg.warmup) / max(1, total - cfg.warmup))
    return cfg.lr * (cfg.lr_final + (1 - cfg.lr_final) * 0.5 * (1 + math.cos(math.pi * done)))


def get_batch(data: torch.Tensor, block: int, batch: int, device: str, rng=None):
    """Windows cut from random places; the answer at every place is simply the token that comes next."""
    starts = torch.randint(len(data) - block, (batch,), generator=rng)
    rows = data[starts[:, None] + torch.arange(block + 1)]
    return rows[:, :-1].to(device), rows[:, 1:].to(device)


class Trainer:
    """on_step(step, loss, lr), on_eval(step, train, val), on_sample(step, text) are called as it goes."""

    def __init__(self, model: GPT, tokenizer, ids: list[int], cfg: TrainConfig, start: int = 0, optimizer=None):
        self.cfg, self.tokenizer, self.step, self.total = cfg, tokenizer, start, start + cfg.steps
        self.device = pick_device(cfg.device)
        self.model = model.to(self.device)
        data = torch.tensor(ids, dtype=torch.long)
        block = model.cfg.block_size
        if len(data) < block + 2:
            raise ValueError(f"the text is {len(data)} tokens long; a context of {block} needs at least {block + 2}")
        cut = len(data) - max(block + 2, int(len(data) * cfg.val_fraction))
        enough = cut >= block + 2
        self.train_data, self.val_data = (data[:cut], data[cut:]) if enough else (data, None)
        # weight decay is for the big matrices; pulling norms and biases towards zero only harms them
        big = [p for p in model.parameters() if p.dim() >= 2]
        small = [p for p in model.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW([{"params": big, "weight_decay": cfg.weight_decay},
                                      {"params": small, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))
        if optimizer:
            self.opt.load_state_dict(optimizer)
        self.rng = torch.Generator().manual_seed(cfg.seed + start)
        self.stopped = False
        self.seconds = 0.0

    def stop(self) -> None:
        self.stopped = True

    def _auto(self):
        if self.device == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float | None]:
        """Loss on text it trains on, and on text it has never been shown."""
        self.model.eval()
        rng, out = torch.Generator().manual_seed(0), []
        for data in (self.train_data, self.val_data):
            if data is None:
                out.append(None)
                continue
            total = 0.0
            for _ in range(self.cfg.eval_batches):
                x, y = get_batch(data, self.model.cfg.block_size, self.cfg.batch_size, self.device, rng)
                with self._auto():
                    total += self.model(x, y)[1].item()
            out.append(total / self.cfg.eval_batches)
        self.model.train()
        return out[0], out[1]

    def sample(self) -> str:
        return generate_text(self.model, self.tokenizer, "",
                             Sampling(temperature=0.8, top_p=0.95, max_tokens=self.cfg.sample_tokens, seed=7))

    def run(self, on_step=None, on_eval=None, on_sample=None) -> None:
        cfg, begun = self.cfg, time.perf_counter()
        self.model.train()

        def look(step: int, last: bool = False) -> None:
            if on_eval and (last or step % cfg.eval_every == 0):
                on_eval(step, *self.evaluate())
            if on_sample and (last or step % cfg.sample_every == 0):
                on_sample(step, self.sample())

        look(self.step)
        while self.step < self.total and not self.stopped:
            lr = learning_rate(self.step, cfg, self.total)
            for group in self.opt.param_groups:
                group["lr"] = lr
            x, y = get_batch(self.train_data, self.model.cfg.block_size, cfg.batch_size, self.device, self.rng)
            with self._auto():
                loss = self.model(x, y)[1]                    # guess every next token, measure the surprise
            self.opt.zero_grad(set_to_none=True)
            loss.backward()                                   # how much did each number contribute to it?
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.opt.step()                                   # move each one a little the other way
            self.step += 1
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"the loss became {value} at step {self.step}; try a lower learning rate")
            self.seconds = time.perf_counter() - begun
            if on_step:
                on_step(self.step, value, lr)
            if self.step < self.total and not self.stopped:
                look(self.step)
        look(self.step, last=True)
        self.seconds = time.perf_counter() - begun
        self.model.eval()
