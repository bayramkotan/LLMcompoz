"""Teaching a finished model something more: to answer questions, or your own way of answering.

A model of your own is small enough to be trained whole. For a downloaded one the weights stay as they are and two
narrow matrices are laid beside each of the larger ones (LoRA); only those learn. At the end they are added in, and the
result is written as a new GGUF file.
"""
from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from .config import Sampling
from .model import GPT
from .paths import L
from .qa import Pair
from .sampler import generate_text
from .trainer import learning_rate, pick_device

# where the two matrices are laid; the thinking layer is left out for the small ranks people use
PLACES = ("attn.q", "attn.k", "attn.v", "attn.out", "mlp.up", "mlp.gate", "mlp.down")


class LoRA(nn.Module):
    """W stays; what is learned is B·A, a change of low rank. B starts at zero, so at first nothing changes at all."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        self.base.weight.add_((self.b @ self.a).to(self.base.weight.dtype) * self.scale)
        return self.base


def add_lora(model: GPT, rank: int = 8, alpha: float | None = None) -> int:
    """Lay the matrices beside every large one. Returns how many numbers will learn."""
    for p in model.parameters():
        p.requires_grad_(False)
    count = 0
    for block in model.blocks:
        for place in PLACES:
            part, name = place.split(".")
            old = getattr(getattr(block, part), name)
            if old is None:
                continue
            new = LoRA(old, rank, alpha or 2 * rank)
            setattr(getattr(block, part), name, new)
            count += new.a.numel() + new.b.numel()
    return count


def merge_lora(model: GPT) -> list[str]:
    """Add what was learned into the weights and take the matrices away. Returns the names of the changed weights."""
    changed = []
    for i, block in enumerate(model.blocks):
        for place in PLACES:
            part, name = place.split(".")
            layer = getattr(getattr(block, part), name)
            if isinstance(layer, LoRA):
                setattr(getattr(block, part), name, layer.merged())
                changed.append(f"blocks.{i}.{place}.weight")
    for p in model.parameters():
        p.requires_grad_(True)
    return changed


# ------------------------------------------------------------------ how a question is written down for a model
class PlainFormat:
    """For our own models: words they already have letters for. {"user": "Soru:", "answer": "Cevap:"}"""

    def __init__(self, words: dict):
        self.words = words

    def prompt(self, question: str) -> str:
        return f"{self.words['user']} {question.strip()}\n{self.words['answer']}"

    def both(self, question: str, answer: str) -> tuple[str, str]:
        return self.prompt(question), f" {answer.strip()}"

    end = ""


WORDS = {"tr": {"user": "Soru:", "answer": "Cevap:"}, "en": {"user": "Question:", "answer": "Answer:"}}


def jinja_for(words: dict) -> str:
    """The same format as a chat template, so that an exported file chats in other programs too."""
    return ("{% for m in messages %}{% if m['role'] == 'user' %}" + words["user"] + " {{ m['content'] | trim }}\n" + words["answer"]
            + "{% elif m['role'] == 'assistant' %} {{ m['content'] | trim }}<|endoftext|>{% endif %}{% endfor %}")


class FileFormat:
    """For a downloaded model: its own chat template, so it goes on hearing questions the way it was taught to."""

    def __init__(self, meta: dict):
        texts = meta["tokenizer.ggml.tokens"]
        word = lambda key: texts[meta[key]] if isinstance(meta.get(key), int) and meta[key] < len(texts) else ""
        self.bos, self.eos = word("tokenizer.ggml.bos_token_id"), word("tokenizer.ggml.eos_token_id")
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token")) and bool(self.bos)
        self.template = None
        raw = meta.get("tokenizer.chat_template")
        if raw:
            try:
                import jinja2.sandbox                     # comes with PyTorch

                env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

                def refuse(message):
                    raise jinja2.TemplateError(message)

                env.globals.update(raise_exception=refuse, strftime_now=time.strftime)
                self.template = env.from_string(raw)
                self._render([{"role": "user", "content": "x"}], True)
            except Exception:                             # a template that asks for more than this; plain marks do
                self.template = None

    def _render(self, messages: list[dict], ask: bool) -> str:
        if self.template is not None:
            text = self.template.render(messages=messages, add_generation_prompt=ask, bos_token=self.bos, eos_token=self.eos, enable_thinking=False)
        else:
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + ("<|im_start|>assistant\n" if ask else "")
        return self.bos + text if self.add_bos and not text.startswith(self.bos) else text

    def prompt(self, question: str) -> str:
        return self._render([{"role": "user", "content": question}], True)

    def both(self, question: str, answer: str) -> tuple[str, str]:
        ask = self.prompt(question)
        whole = self._render([{"role": "user", "content": question}, {"role": "assistant", "content": answer}], False)
        # the answer with whatever mark the template closes it with
        return (ask, whole[len(ask):].rstrip("\n")) if whole.startswith(ask) else (ask, answer + (self.eos or "<|im_end|>"))


# ------------------------------------------------------------------ the training
class Tuner:
    """on_step(step, loss, lr), on_eval(step, train, val) are called as it goes. Only the answers are graded: the
    questions are read, but nobody asks the model to be able to write them."""

    def __init__(self, model: GPT, tokenizer, pairs: list[Pair], form, steps: int = 200, batch: int = 8, lr: float = 5e-4,
                 rank: int = 0, longest: int = 256, seed: int = 7, device: str = "auto"):
        self.model, self.tokenizer, self.form = model, tokenizer, form
        self.steps, self.batch, self.lr, self.rank, self.step = steps, batch, lr, rank, 0
        self.device, self.stopped, self.seconds = pick_device(device), False, 0.0
        limit = min(longest, model.cfg.block_size)
        rows, self.skipped = [], 0
        if tokenizer.kind == "char":
            words = "".join(q + a for q, a in pairs)
            strange = sum(c not in tokenizer.chars for c in words) / max(1, len(words))
            if strange > 0.02:
                raise ValueError(L(f"Bu model harf harf öğrendi ve soruların harflerinden %{strange * 100:.0f} kadarını hiç görmedi. BPE ile eğitilmiş bir model seç.",
                                   f"This model learned letter by letter and has never seen {strange * 100:.0f}% of the letters in the questions. Choose one trained with BPE."))
        for q, a in pairs:
            ask, reply = form.both(q, a)
            head, tail = tokenizer.encode(ask), tokenizer.encode(reply)
            if not form.__class__ is FileFormat and tokenizer.eot_id is not None:
                tail = tail + [tokenizer.eot_id]
            if len(head) + len(tail) > limit + 1 or not tail:
                self.skipped += 1
                continue
            rows.append((head + tail, len(head)))
        if len(rows) < 4:
            raise ValueError(L(f"En az 4 soru-cevap gerekiyor; {len(rows)} tane kullanılabildi, {self.skipped} tanesi {limit} token'dan uzun.",
                               f"At least 4 pairs are needed; {len(rows)} could be used and {self.skipped} are longer than {limit} tokens."))
        random.Random(seed).shuffle(rows)
        keep = max(1, len(rows) // 10) if len(rows) >= 20 else 0
        self.hidden, self.rows = rows[:keep], rows[keep:]
        self.random = random.Random(seed)
        self.learning = add_lora(model, rank) if rank else sum(p.numel() for p in model.parameters())
        model.to(self.device)
        self.opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def stop(self) -> None:
        self.stopped = True

    def _table(self, rows):
        wide = max(len(ids) for ids, _ in rows) - 1
        x = torch.zeros(len(rows), wide, dtype=torch.long)
        y = torch.full((len(rows), wide), -100)           # -100 is not graded
        for i, (ids, start) in enumerate(rows):
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[i, start - 1:len(ids) - 1] = torch.tensor(ids[start:])
        return x.to(self.device), y.to(self.device)

    def _auto(self):
        from contextlib import nullcontext

        return torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float | None]:
        self.model.eval()
        out = []
        for rows in (self.rows[:self.batch * 2], self.hidden[:self.batch * 2]):
            if not rows:
                out.append(None)
                continue
            with self._auto():
                out.append(sum(self.model(*self._table([r]))[1].item() for r in rows) / len(rows))
        self.model.train()
        return out[0], out[1]

    def run(self, on_step=None, on_eval=None) -> None:
        begun, warm = time.perf_counter(), max(2, self.steps // 20)
        from .config import TrainConfig

        plan = TrainConfig(steps=self.steps, lr=self.lr, warmup=warm)
        every = max(1, self.steps // 8)
        self.model.train()
        if on_eval:
            on_eval(0, *self.evaluate())
        pool: list = []
        while self.step < self.steps and not self.stopped:
            for group in self.opt.param_groups:
                group["lr"] = learning_rate(self.step, plan)
            while len(pool) < self.batch:                 # every example is seen before any is seen again
                fresh = list(self.rows)
                self.random.shuffle(fresh)
                pool += fresh
            rows, pool = pool[:self.batch], pool[self.batch:]
            with self._auto():
                loss = self.model(*self._table(rows))[1]
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
            self.opt.step()
            self.step += 1
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"the loss became {value} at step {self.step}")
            self.seconds = time.perf_counter() - begun
            if on_step:
                on_step(self.step, value, self.opt.param_groups[0]["lr"])
            if on_eval and self.step % every == 0 and self.step < self.steps and not self.stopped:
                on_eval(self.step, *self.evaluate())
        if on_eval:
            on_eval(self.step, *self.evaluate())
        self.model.to("cpu").eval()


def answer(model: GPT, tokenizer, form, question: str, tokens: int = 60) -> str:
    s = Sampling(temperature=0, max_tokens=tokens, stop=["\n" + form.words["user"]] if isinstance(form, PlainFormat) else [])
    said = generate_text(model, tokenizer, form.prompt(question), s)
    for mark in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
        said = said.split(mark)[0]
    return said.strip()


def tuned_project(source, words: dict):
    """A copy of a project to be taught answering; the one it came from stays as it is."""
    from .project import Project

    return Project(name=f"{source.name or 'model'} {L('soru-cevap', 'answers')}", text=source.text, text_name=source.text_name, tokenizer=source.tokenizer,
                   config=copy.deepcopy(source.config), train=copy.deepcopy(source.train), model=copy.deepcopy(source.model), step=source.step,
                   losses=list(source.losses), evals=list(source.evals), samples=list(source.samples), seconds=source.seconds, chat=dict(words))


def write_tuned(source: Path, model: GPT, changed: list[str], target: Path) -> Path:
    """The downloaded file again with the changed weights in it; everything else is copied as it stands."""
    from . import gguf
    from .gguf_load import names_for

    f = gguf.read(source)
    names = names_for(model.cfg, f.arch)
    state = model.state_dict()
    new = {}
    for ours in changed:
        theirs = names[ours]
        if ".attn_qkv." in theirs:                        # GPT-2 keeps the three in one matrix
            stem = ours.rsplit(".", 2)[0]
            new[theirs] = torch.cat([state[f"{stem}.{x}.weight"] for x in "qkv"]).numpy()
        else:
            new[theirs] = state[ours].float().numpy()
    return gguf.rewrite(source, target, new)
