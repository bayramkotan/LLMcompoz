"""The core, exercised the way the window drives it."""
from __future__ import annotations

import torch

from llmcompoz.core.config import ModelConfig, TrainConfig
from llmcompoz.core.model import GPT
from llmcompoz.core.sampler import generate_text
from llmcompoz.core.tokenizer import BPETokenizer, CharTokenizer
from llmcompoz.core.trainer import Trainer, get_batch

TEXT = "the cat sat on the mat. the cat ate the rat. " * 40


def test_char_tokenizer_round_trips():
    tok = CharTokenizer()
    tok.train(TEXT)
    assert tok.vocab_size == len(set(TEXT))
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_bpe_round_trips_and_does_not_collapse():
    """Merging must stop at word boundaries: without that, repetitive text folded into
    a single token and the characters-per-token figure went to the length of the text."""
    tok = BPETokenizer(target_vocab=300)
    tok.train(TEXT)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert 2 < len(TEXT) / len(ids) < 12          # a believable compression, not 1800
    assert [tok.decode([i]) for i in tok.encode("the cat")] == ["the", " cat"]


def test_bpe_handles_non_ascii():
    text = "bir varmış bir yokmuş, evvel zaman içinde " * 20
    tok = BPETokenizer(target_vocab=320)
    tok.train(text)
    assert tok.decode(tok.encode(text)) == text


def test_parameter_count_matches_the_built_model():
    cfg = ModelConfig(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_embd=64)
    model = GPT(cfg)
    real = sum(p.numel() for p in model.parameters())
    # the estimate leaves out layer norms and biases, so it sits just under the real count
    assert 0.9 < cfg.n_params() / real < 1.0


def test_batches_fit_a_text_shorter_than_the_context():
    data = torch.arange(20)
    x, y = get_batch(data, block_size=128, batch_size=4, device="cpu")
    assert x.shape == y.shape and x.shape[0] == 4
    assert torch.equal(x[:, 1:], y[:, :-1])       # y is x shifted by one


def test_training_lowers_the_loss_and_generation_runs():
    tok = CharTokenizer()
    tok.train(TEXT)
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=2, n_head=2, n_embd=64)
    model = GPT(cfg)
    data = torch.tensor(tok.encode(TEXT), dtype=torch.long)

    seen: list[float] = []
    trainer = Trainer(model, cfg, TrainConfig(max_steps=60, batch_size=16, device="cpu"))
    trainer.train(data, None, on_step=lambda s, loss: seen.append(loss))
    assert len(seen) == 60
    assert sum(seen[-10:]) / 10 < sum(seen[:10]) / 10

    out = generate_text(model, tok, "the ", max_new_tokens=30, device="cpu")
    assert out.startswith("the ") and len(out) > 4


def test_stop_ends_training_between_steps():
    tok = CharTokenizer()
    tok.train(TEXT)
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=16, n_layer=1, n_head=1, n_embd=32)
    trainer = Trainer(GPT(cfg), cfg, TrainConfig(max_steps=1000, batch_size=4, device="cpu"))
    data = torch.tensor(tok.encode(TEXT), dtype=torch.long)

    steps: list[int] = []

    def on_step(step, _loss):
        steps.append(step)
        if step == 5:
            trainer.stop()

    trainer.train(data, None, on_step=on_step)
    assert len(steps) < 20          # it stopped, it did not run all thousand
