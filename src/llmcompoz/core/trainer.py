"""The training loop — explicit, with callbacks so the GUI can watch it live.

No framework Trainer here on purpose. You can read every line of what happens
per step: fetch a batch, forward, compute loss, backward, clip, step. The
`on_step` and `on_eval` callbacks let the Train panel draw the loss curve and
stream logs without the core knowing anything about Qt.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .config import ModelConfig, TrainConfig, save_config
from .model import GPT


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Pick batch_size random windows of length block_size.

    x is the window, y is the same window shifted by one — the model learns to
    predict the next token at every position.
    """
    # Shrink the window if the split is shorter than block_size (tiny datasets).
    bs = min(block_size, len(data) - 1)
    hi = len(data) - bs
    ix = torch.randint(hi, (batch_size,))
    x = torch.stack([data[i:i + bs] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + bs] for i in ix])
    return x.to(device), y.to(device)


class Trainer:
    def __init__(self, model: GPT, mcfg: ModelConfig, tcfg: TrainConfig):
        self.model = model
        self.mcfg = mcfg
        self.tcfg = tcfg
        self.device = resolve_device(tcfg.device)
        self.model.to(self.device)
        self.opt = torch.optim.AdamW(
            model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
        )
        self._stop = False

    def stop(self) -> None:
        """Let the GUI request an early, clean stop between steps."""
        self._stop = True

    @torch.no_grad()
    def estimate_loss(self, train_data, val_data):
        self.model.eval()
        out = {}
        for split, data in (("train", train_data), ("val", val_data)):
            if data is None:
                continue
            losses = torch.zeros(self.tcfg.eval_iters)
            for k in range(self.tcfg.eval_iters):
                xb, yb = get_batch(data, self.mcfg.block_size,
                                   self.tcfg.batch_size, self.device)
                _, loss = self.model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        self.model.train()
        return out

    def train(self, train_data, val_data=None, on_step=None, on_eval=None):
        torch.manual_seed(self.tcfg.seed)
        self.model.train()
        for step in range(self.tcfg.max_steps):
            if self._stop:
                break
            xb, yb = get_batch(train_data, self.mcfg.block_size,
                               self.tcfg.batch_size, self.device)
            _, loss = self.model(xb, yb)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
            self.opt.step()

            if on_step:
                on_step(step, loss.item())
            if on_eval and step % self.tcfg.eval_interval == 0:
                on_eval(step, self.estimate_loss(train_data, val_data))
        return self.model

    def save_checkpoint(self, tag: str = "latest"):
        out = Path(self.tcfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / f"model_{tag}.pt")
        save_config(self.mcfg, out / f"model_{tag}.json")
        return out / f"model_{tag}.pt"
