import math

import pytest

from llmcompoz.core.config import ModelConfig
from llmcompoz.core.corpora import CORPORA
from llmcompoz.core.tokenizer import EOT, Tokenizer, train_tokenizer


@pytest.mark.parametrize("kind", ["bpe", "char"])
def test_tokenizer_round_trip(kind, tmp_path):
    text = "Çığ düştü, şöyle bir ünlem: aaah! 12345 " * 30 + EOT + "ığüşöç"
    tok = train_tokenizer(kind, text, 320)
    assert tok.decode(tok.encode(text.replace(EOT, ""))) == text.replace(EOT, "")
    assert tok.eot_id in tok.encode(text)
    tok.save(tmp_path / "t.json")
    again = Tokenizer.load(tmp_path / "t.json")
    assert again.encode(text) == tok.encode(text) and again.vocab_size == tok.vocab_size


def test_bpe_handles_what_it_never_saw_and_replays_its_merges():
    tok = train_tokenizer("bpe", "low lower lowest " * 40, 270)
    assert tok.decode(tok.encode("日本語 🙂")) == "日本語 🙂"
    counts = [len(tok.encode_at("lowest lower", n)) for n in range(len(tok.merges) + 1)]
    assert counts[0] == len("lowest lower") and counts == sorted(counts, reverse=True)
    assert counts[-1] == len(tok.encode("lowest lower"))


def test_corpora_are_the_same_every_time():
    for c in CORPORA:
        text = c.make()
        assert len(text) > 5000 and text == c.make()


@pytest.mark.parametrize("cfg", [
    ModelConfig.classic(vocab_size=100, n_layer=2, n_head=4, n_embd=32, block_size=16),
    ModelConfig.modern(vocab_size=100, n_layer=2, n_head=4, n_kv_head=1, n_embd=32, block_size=16),
    ModelConfig.modern(vocab_size=100, n_layer=3, n_head=2, n_embd=48, block_size=16, tie=False, qk_norm=True, qkv_bias=True, head_dim=32),
    ModelConfig(vocab_size=100, n_layer=1, n_head=2, n_embd=32, block_size=16, position="rope", norm="rmsnorm"),
])
def test_parameter_count_is_exact_and_the_cache_changes_nothing(cfg):
    torch = pytest.importorskip("torch")
    from llmcompoz.core.model import GPT

    model = GPT(cfg).eval()
    assert model.count() == cfg.n_params() == sum(cfg.parts().values())
    ids = torch.randint(100, (1, 12))
    whole = model(ids)
    cache = model.new_cache()
    steps = torch.cat([model(ids[:, :5], cache=cache)] + [model(ids[:, i:i + 1], cache=cache) for i in range(5, 12)], 1)
    assert torch.allclose(whole, steps, atol=1e-5)
    # nothing may look ahead: changing the last token must leave every earlier place as it was
    other = ids.clone()
    other[0, -1] = (other[0, -1] + 1) % 100
    assert torch.equal(whole[:, :-1], model(other)[:, :-1])


def test_config_says_what_is_wrong():
    assert ModelConfig(n_embd=100, n_head=3).problem()
    assert ModelConfig.modern(n_embd=128, n_head=4, n_kv_head=3).problem()
    assert ModelConfig.modern(n_embd=128, n_head=4, n_kv_head=2).problem() is None


def test_training_learns_saves_and_goes_on(small):
    from llmcompoz.core.project import Project
    from llmcompoz.core.sampler import Sampling, generate_text
    from llmcompoz.core.trainer import Trainer

    assert abs(small.evals[0][1] - math.log(small.config.vocab_size)) < 0.6
    assert small.evals[-1][1] < 2.0
    p = Project.load(small.folder)
    s = Sampling(temperature=0, max_tokens=12)
    assert generate_text(p.model, p.tokenizer, "Ali", s) == generate_text(small.model, small.tokenizer, "Ali", s)
    t = Trainer(p.model, p.tokenizer, p.tokenizer.encode(p.text), p.train, p.step, p.optimizer)
    losses = []
    t.run(lambda step, loss, lr: losses.append(loss))
    assert t.step == 120 and losses[0] < 2.5                # it went on; it did not begin again


def test_a_stopped_training_keeps_its_step(small):
    from llmcompoz.core.trainer import Trainer

    t = Trainer(small.model, small.tokenizer, small.tokenizer.encode(small.text), small.train)
    t.run(lambda step, loss, lr: t.stop() if step == 7 else None)
    assert t.step == 7


def test_sampling():
    torch = pytest.importorskip("torch")
    from llmcompoz.core.sampler import Sampling, shape_odds

    z = torch.tensor([3.0, 2.0, 1.0, -5.0])
    assert shape_odds(z, Sampling(temperature=0)).tolist() == [1, 0, 0, 0]
    assert int((shape_odds(z, Sampling(temperature=1, top_p=1, top_k=2)) > 0).sum()) == 2
    assert int((shape_odds(z, Sampling(temperature=1, top_p=0.5)) > 0).sum()) == 1
    assert shape_odds(z, Sampling(temperature=1, top_p=1, repeat_penalty=1.5), [0])[0] < shape_odds(z, Sampling(temperature=1, top_p=1))[0]


@pytest.mark.parametrize("recipe", ["modern", "classic"])
def test_gguf_there_and_back(recipe, small, tmp_path):
    torch = pytest.importorskip("torch")
    from llmcompoz.core import gguf, gguf_load
    from llmcompoz.core.model import GPT

    if recipe == "classic":
        small.config = ModelConfig.classic(vocab_size=small.config.vocab_size, n_layer=2, n_head=4, n_embd=32, block_size=32)
        small.model = GPT(small.config).eval()
    out = gguf.export(small, tmp_path / "x.gguf", half=False)
    info = gguf.read(out)
    assert (info.arch, info.n_layer, info.n_params) == (small.config.family, 2, small.config.n_params())
    model, tok, _ = gguf_load.load(out)
    text = "Ayşe topu aldı, ığüşöç!"
    assert tok.encode(text) == small.tokenizer.encode(text)
    ids = torch.tensor([tok.encode(text)[:30]])
    assert torch.allclose(model(ids), small.model(ids), atol=1e-4)


def test_gguf_refuses_nonsense(tmp_path):
    from llmcompoz.core import gguf

    for name, raw in (("a", b""), ("b", b"GGUF"), ("c", b"GGUF" + b"\xff" * 200), ("d", b"hello" * 50)):
        (tmp_path / name).write_bytes(raw)
        with pytest.raises(gguf.GGUFError):
            gguf.read(tmp_path / name)


def test_xray(small):
    from llmcompoz.core import xray

    x = xray.look(small.model, small.tokenizer, "Ali topu aldı.")
    n = len(x.ids)
    assert len(x.attention) == 2 and x.attention[0].shape == (4, n, n) and len(x.lens) == 3
    assert abs(x.attention[0][0].sum(-1) - 1).max() < 1e-4
    # the last row of the lens is the model's own answer
    assert x.lens[-1][-1][0][0] == x.final[-1][0][0]
    assert len(xray.neighbours(small.model, small.tokenizer, x.ids[0], 5)) == 5


def test_settings_survive_damage(home):
    from llmcompoz.core.paths import Settings

    s = Settings()
    s["theme"] = "darkroom"
    assert Settings()["theme"] == "darkroom"
    s.path.write_text("{broken", encoding="utf-8")
    assert Settings()["theme"] == "galley" and s.path.with_suffix(".broken.json").exists()
    s.path.write_text('{"theme": 5, "server_port": 99}', encoding="utf-8")
    assert (Settings()["theme"], Settings()["server_port"]) == ("galley", 99)


def test_only_project_folders_are_deleted(small, tmp_path):
    from llmcompoz.core.project import delete_project

    with pytest.raises(ValueError):
        delete_project(tmp_path)
    delete_project(small.folder)
    assert not small.folder.exists() and tmp_path.exists()
