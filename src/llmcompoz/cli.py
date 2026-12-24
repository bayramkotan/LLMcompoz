"""llmcompoz on the command line. With no command it opens the window."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .core.paths import L, human_bytes, human_count, settings



def out(*parts, **kw) -> None:
    print(*parts, **kw, flush=True)


def fail(text: str, code: int = 2) -> int:
    print(text, file=sys.stderr)
    return code


class _Bar:
    """One line that is written over while something comes in."""

    def __init__(self) -> None:
        self.begun, self.last, self.first = time.monotonic(), 0.0, None

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        self.first = done if self.first is None else self.first
        if not sys.stdout.isatty() or now - self.last < 0.2 and done != total:
            return
        self.last = now
        share = done / total if total else 0
        speed = (done - self.first) / max(0.1, now - self.begun)
        left = (total - done) / speed if speed else 0
        out(f"\r{'█' * int(30 * share):<30} {share:6.1%}  {human_bytes(done)} / {human_bytes(total)}  "
            f"{human_bytes(speed)}/s  {int(left // 60)}:{int(left % 60):02}  ", end="\n" if done == total else "")


def need_torch() -> bool:
    from .core.deps import has_torch

    if has_torch():
        return True
    fail(L("Bunun için PyTorch gerekiyor. Kurmak için:  llmcompoz setup torch",
           "This needs PyTorch. To install it:  llmcompoz setup torch"))
    return False


# ------------------------------------------------------------------ commands
def cmd_gui(_a) -> int:
    from .gui.app import main

    return main()


def cmd_info(_a) -> int:
    from .core import engine, machine
    from .core.deps import has_torch
    from .core.paths import data_dir, models_dir

    total, free = machine.memory()
    out(f"LLMcompoz {__version__}   Python {sys.version.split()[0]}")
    out(f"{L('klasör', 'folder'):<10} {data_dir()}")
    out(f"{L('modeller', 'models'):<10} {models_dir()}")
    out(f"{L('bellek', 'memory'):<10} {human_bytes(total)} ({human_bytes(free)} {L('boş', 'free')})")
    for g in machine.gpus():
        out(f"{'GPU':<10} {g['name']}, {human_bytes(g['total'])}")
    if has_torch():
        import torch

        from .core.trainer import pick_device

        out(f"{'PyTorch':<10} {torch.__version__}  ({pick_device()})")
    else:
        out(f"{'PyTorch':<10} {L('yok. Kendi modelini eğitmek için: llmcompoz setup torch', 'not here. To train models: llmcompoz setup torch')}")
    path = engine.locate()
    if path:
        out(f"{'llama.cpp':<10} {engine.version(path)}  {path}")
    else:
        out(f"{'llama.cpp':<10} {L('yok. Hazır model çalıştırmak için: llmcompoz setup engine', 'not here. To run downloaded models: llmcompoz setup engine')}")
    return 0


def cmd_setup(a) -> int:
    if a.what == "torch":
        from .core.deps import install_torch

        out(L("PyTorch uygulamanın kendi klasörüne kuruluyor; sistemin Python'una dokunulmuyor.",
              "Installing PyTorch into the program's own folder; the system's Python is not touched."))
        install_torch("gpu" if a.gpu else "cpu", lambda line, _f: line and out("  " + line))
    elif a.what == "engine":
        from .core import engine

        path = engine.install(a.variant or "", _Bar())
        out(f"llama.cpp {engine.version(path)}  {path}")
    else:
        from .core.shortcut import create

        for what, path in create():
            out(f"{what}: {path}")
    return 0


def cmd_corpora(_a) -> int:
    from .core.corpora import CORPORA

    for c in CORPORA:
        out(f"{c.id:<13} {L(*c.name)}\n{'':<13} {L(*c.about)}")
    return 0


def _text(name: str) -> tuple[str, str]:
    from .core.corpora import CORPORA, corpus

    if name in {c.id for c in CORPORA}:
        return corpus(name).make(), name
    return Path(name).read_text(encoding="utf-8", errors="replace"), Path(name).name


def cmd_tokenize(a) -> int:
    from .core.tokenizer import train_tokenizer

    text, _ = _text(a.text)
    tok = train_tokenizer("char" if a.char else "bpe", text, a.vocab)
    sample = a.sample or text[:120]
    ids = tok.encode(sample)
    out(f"{L('sözlük', 'vocabulary')} {tok.vocab_size}, {len(sample)} {L('harf', 'letters')} → {len(ids)} {L('token', 'tokens')}")
    out("|".join(tok.label(i) for i in ids))
    out(" ".join(map(str, ids)))
    return 0


def cmd_train(a) -> int:
    if not need_torch():
        return 1
    from .core.config import ModelConfig, TrainConfig
    from .core.project import Project
    from .core.tokenizer import train_tokenizer

    if a.resume:
        from .core import library

        item = library.find(a.resume)
        if not item or item.kind != "own":
            return fail(L(f"böyle bir proje yok: {a.resume}", f"there is no such project: {a.resume}"))
        p = Project.load(item.path)
        p.train.steps, p.train.warmup = a.steps, 0
    else:
        if not a.text:
            return fail(L("ne üzerinde eğitilsin? Bir metin dosyası ya da: llmcompoz corpora",
                          "train on what? A text file, or one of: llmcompoz corpora"))
        text, name = _text(a.text)
        char = a.char or name in ("names", "sums") and not a.vocab
        tok = train_tokenizer("char" if char else "bpe", text, a.vocab or 512)
        make = ModelConfig.classic if a.classic else ModelConfig.modern
        cfg = make(vocab_size=tok.vocab_size, n_layer=a.layers, n_head=a.heads, n_embd=a.width, block_size=a.context,
                   n_kv_head=0 if a.classic else a.kv_heads)
        if cfg.problem():
            return fail(L(*cfg.problem()))
        p = Project(name=a.name or f"{name} {time.strftime('%d.%m %H.%M')}", text=text, text_name=name, tokenizer=tok,
                    config=cfg, train=TrainConfig(steps=a.steps, batch_size=a.batch, lr=a.lr,
                                                  warmup=min(50, a.steps // 10 + 1), eval_every=max(1, a.steps // 10),
                                                  sample_every=max(1, a.steps // 5)))
    from .core.model import GPT
    from .core.trainer import Trainer

    p.model = p.model or GPT(p.config)
    ids = p.tokenizer.encode(p.text)
    t = Trainer(p.model, p.tokenizer, ids, p.train, p.step, p.optimizer)
    out(f"{p.name}: {human_count(p.config.n_params())} {L('parametre', 'parameters')}, {human_count(len(ids))} {L('token', 'tokens')}, {t.device}")

    def on_eval(step, train, val) -> None:
        p.evals.append([step, train, val])
        out(f"\r{step:>7}  loss {train:.3f}" + (f"  val {val:.3f}" if val is not None else "") + " " * 30)

    def on_step(step, loss, _lr) -> None:
        p.losses.append([step, loss])
        if sys.stdout.isatty() and step % 5 == 0:
            out(f"\r{step:>7}  loss {loss:.3f}", end="")

    def on_sample(step, text) -> None:
        p.samples.append([step, text])
        out(f"         “{text.strip()[:160]}”")

    try:
        t.run(on_step, on_eval, on_sample)
    except KeyboardInterrupt:
        out("\n" + L("durduruldu, bu noktası kaydediliyor", "stopped, saving it as it is"))
    p.step, p.seconds, p.optimizer = t.step, p.seconds + t.seconds, t.opt.state_dict()
    folder = p.save()
    out(f"{folder}\n  llmcompoz generate compoz/{folder.name} \"...\"")
    return 0


def _item(name: str):
    from .core import library

    item = library.find(name)
    if item is None:
        fail(L(f"böyle bir model yok ya da ad birden çok modele uyuyor: {name}\n  llmcompoz models",
               f"no such model, or the name fits several: {name}\n  llmcompoz models"))
    return item


def _sampling(a):
    from .core.config import Sampling

    return Sampling(temperature=a.temp, top_k=a.top_k, top_p=a.top_p, max_tokens=a.tokens, seed=a.seed)


def _runtime(item):
    from .core import engine
    from .core.runtime import Runtime

    if item.kind == "own" and not need_torch():
        return None
    if item.kind == "gguf" and engine.locate() is None:
        fail(L("Bunun için llama.cpp gerekiyor. Kurmak için:  llmcompoz setup engine",
               "This needs llama.cpp. To install it:  llmcompoz setup engine"))
        return None
    rt = Runtime()
    rt.load(item)
    return rt


def cmd_generate(a) -> int:
    item = _item(a.model)
    rt = item and _runtime(item)
    if not rt:
        return 1
    out(a.prompt, end="")
    for p in rt.complete(a.prompt, _sampling(a)):
        out(p.text, end="")
    out()
    rt.unload()
    return 0


def cmd_chat(a) -> int:
    item = _item(a.model)
    rt = item and _runtime(item)
    if not rt:
        return 1
    messages = [{"role": "system", "content": a.system}] if a.system else []
    out(f"{item.name}, {L('bağlam', 'context')} {rt.context}. {L('Çıkmak için boş satır.', 'An empty line ends it.')}")
    try:
        while True:
            said = input("\n> ").strip()
            if not said:
                break
            messages.append({"role": "user", "content": said})
            answer, thinking = "", False
            try:
                for p in rt.chat(messages, _sampling(a)):
                    if p.thinking and not thinking:
                        thinking = True
                        out(L("(düşünüyor)", "(thinking)"))
                    answer += p.text
                    out(p.text, end="")
                    if p.done:
                        out(f"\n  {p.tokens} {L('token', 'tokens')}, {p.per_second:.1f}/s", end="")
            except KeyboardInterrupt:
                pass
            out()
            messages.append({"role": "assistant", "content": answer})
    except (EOFError, KeyboardInterrupt):
        out()
    rt.unload()
    return 0


def cmd_models(a) -> int:
    from .core import gguf, library
    from .core.paths import models_dir

    if a.inspect:
        known = None if Path(a.inspect).exists() or "://" in a.inspect else library.find(a.inspect)
        if known and known.kind == "own":
            c = known.project["config"]
            for k, v in [("name", known.name), ("parameters", human_count(c.n_params())), ("steps", known.project["step"]),
                         *((k, v) for k, v in c.to_dict().items())]:
                out(f"{k:<22} {v}")
            return 0
        f = gguf.read(known.path if known else a.inspect)
        rows = [("name", f.name), ("architecture", f.arch), ("parameters", human_count(f.n_params)), ("weights", f.quant),
                ("size", human_bytes(f.size)), ("layers", f.n_layer), ("width", f.n_embd),
                ("heads", f"{f.n_head}, K/V {f.n_kv_head}"), ("context", f.n_ctx), ("vocabulary", f.n_vocab),
                ("KV cache, 4096 tokens", human_bytes(f.kv_bytes(4096)))]
        for k, v in rows:
            out(f"{k:<22} {v}")
        return 0
    items = library.scan()
    for i in items:
        what = i.error or (i.info.quant if i.info else L("eğittiğin", "yours"))
        out(f"{i.id:<48} {human_count(i.params):>6}  {human_bytes(i.size) if i.size else '':>8}  {what}")
    if not items:
        out(L(f"Henüz model yok. {models_dir()}\n  llmcompoz search qwen3", f"No models yet. {models_dir()}\n  llmcompoz search qwen3"))
    return 0


def cmd_search(a) -> int:
    from .core import hub

    for m in hub.search(" ".join(a.words), limit=a.limit):
        out(f"{m.id:<58} {human_count(m.params):>6}  {human_count(m.downloads):>6} ↓" + ("  🔒" if m.gated else ""))
    return 0


def cmd_pull(a) -> int:
    from .core import hub, machine

    options = hub.files(a.repo)
    if not options:
        return fail(L("bu depoda GGUF dosyası yok", "there is no GGUF file in this repository"))
    if a.list:
        for f in options:
            out(f"{f.quant:<12} {human_bytes(f.size):>9}  {f.path}")
        return 0
    if a.quant:
        chosen = next((f for f in options if a.quant.lower() in (f.quant.lower(), f.path.lower())), None)
        if not chosen:
            return fail(L("böyle bir dosya yok: ", "no such file: ") + a.quant + "\n  " + ", ".join(f.quant for f in options))
    else:
        chosen = hub.recommend(options, lambda f: machine.verdict(machine.needs(f.size, None)))
        if not chosen:
            return fail(L("hiçbiri bu bilgisayarın belleğine sığmıyor; --quant ile yine de seçebilirsin",
                          "none of them fits this computer's memory; --quant picks one anyway"))
    out(f"{chosen.path}  {human_bytes(chosen.size)}")
    out(hub.download(chosen, _Bar()))
    return 0


def cmd_serve(a) -> int:
    from .core.runtime import Runtime
    from .core.server import Server

    rt = Runtime()
    if a.model:
        item = _item(a.model)
        rt = item and _runtime(item)
        if not rt:
            return 1

    def show(e: dict) -> None:
        if e["kind"] == "request":
            out(f"{time.strftime('%H:%M:%S')}  {e['method']} {e['path']}  {e['status']}  {e['ms']:.0f} ms  {e['note']}")
        else:
            out(f"{time.strftime('%H:%M:%S')}  {L('yükleniyor', 'loading')} {e['text']}")

    server = Server(rt, show)
    if a.lan and not a.key:
        out(L("Uyarı: anahtar yok; ağındaki herkes bu modeli kullanabilir. --key ile anahtar koy.",
              "Note: there is no key, so anyone on your network can use this model. Set one with --key."))
    server.start(a.port, a.lan, a.key or "", a.cors)
    out(f"http://localhost:{server.port}/v1   ({L('durdurmak için Ctrl+C', 'Ctrl+C stops it')})")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
        rt.unload()
    return 0


def cmd_export(a) -> int:
    from .core import gguf

    item = _item(a.model)
    if not item or not need_torch():
        return 1
    if item.kind != "own":
        return fail(L("bu zaten bir GGUF dosyası", "this is a GGUF file already"))
    from .core.project import Project

    p = Project.load(item.path)
    problem = gguf.why_not_exportable(p.config)
    if problem:
        return fail(L(*problem))
    target = Path(a.output or f"{Path(item.path).name}.gguf")
    out(gguf.export(p, target, half=not a.f32), human_bytes(target.stat().st_size))
    return 0


def cmd_tune(a) -> int:
    if not need_torch():
        return 1
    from .core import gguf_load, library, qa, tune
    from .core.paths import language
    from .core.project import Project, slug

    item = library.find(a.model)
    if item is None or item.error:
        return fail(L(f"{a.model} bulunamadı.", f"There is no model called {a.model}."))
    pairs = qa.parse(Path(a.data).read_text(encoding="utf-8-sig")) if a.data else qa.ready(language())
    own = item.kind == "own"
    if own:
        source = Project.load(item.path)
        p = tune.tuned_project(source, source.chat or tune.WORDS[language()])
        model, tok, form, rank = p.model, p.tokenizer, tune.PlainFormat(p.chat), a.rank or 0
    else:
        model, tok, f = gguf_load.load(item.path)
        form, rank = tune.FileFormat(f.meta), a.rank or 8
    t = tune.Tuner(model, tok, pairs, form, a.steps or (400 if own else 60), a.batch or (16 if own else 4), a.lr or (1e-3 if own else 5e-4), rank)
    print(L(f"{len(pairs)} çift, öğrenen sayı {human_count(t.learning)}", f"{len(pairs)} pairs, {human_count(t.learning)} numbers learning"))
    try:
        t.run(None, lambda step, train, val: print(f"{step:>6}  {L('öğretilen', 'taught')} {train:.3f}" + (f"  {L('gösterilmeyen', 'not shown')} {val:.3f}" if val is not None else ""), flush=True))
    except KeyboardInterrupt:
        model.to("cpu").eval()
    changed = tune.merge_lora(model) if rank else []
    for q, _ in pairs[:3]:
        print(f"\n> {q}\n  {tune.answer(model, tok, form, q)}")
    if own:
        if a.name:
            p.name = a.name
        p.step, p.optimizer = p.step + t.step, None
        out = p.save()
    else:
        from .core.paths import models_dir

        out = tune.write_tuned(item.path, model, changed, models_dir() / "compoz" / f"{slug(a.name) if a.name else item.path.stem + '-tuned'}.gguf")
    print(L(f"\nKaydedildi: {out}", f"\nSaved: {out}"))
    return 0


def cmd_learn(a) -> int:
    from .learn.lessons import LESSONS

    if not a.lesson:
        for n, lesson in enumerate(LESSONS, 1):
            out(f"{n:>2}  {lesson.id:<14} {L(*lesson.title)}")
        return 0
    lesson = next((x for n, x in enumerate(LESSONS, 1) if a.lesson in (x.id, str(n))), None)
    if not lesson:
        return fail(L("böyle bir ders yok; liste için: llmcompoz learn", "no such lesson; for the list: llmcompoz learn"))
    out(f"{L(*lesson.title)}\n\n{L(*lesson.simple)}\n\n{L(*lesson.deep)}")
    if lesson.formula:
        out(f"\n    {L(*lesson.formula)}")
    for title, where in lesson.reading:
        out(f"\n  {title}\n  {where}", end="")
    out()
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmcompoz", description=L(
        "Sıfırdan dil modeli kur ya da hazır olanları çalıştır. Komut verilmezse pencere açılır.",
        "Build a language model from nothing, or run ready-made ones. With no command the window opens."))
    p.add_argument("--version", action="version", version=f"LLMcompoz {__version__}")
    sub = p.add_subparsers(dest="command", metavar=L("komut", "command"))

    def add(name, func, tr, en):
        c = sub.add_parser(name, help=L(tr, en), description=L(tr, en))
        c.set_defaults(func=func)
        return c

    def sampling(c, tokens):
        c.add_argument("--temp", type=float, default=0.8)
        c.add_argument("--top-p", type=float, default=0.95)
        c.add_argument("--top-k", type=int, default=0)
        c.add_argument("--tokens", type=int, default=tokens)
        c.add_argument("--seed", type=int)

    add("gui", cmd_gui, "pencereyi aç", "open the window")
    add("info", cmd_info, "sürüm, bellek, PyTorch, llama.cpp", "version, memory, PyTorch, llama.cpp")
    c = add("setup", cmd_setup, "PyTorch'u, llama.cpp'yi ya da masaüstü kısayolunu kur",
            "install PyTorch, llama.cpp or a desktop shortcut")
    c.add_argument("what", choices=["torch", "engine", "shortcut"])
    c.add_argument("--gpu", action="store_true", help=L("PyTorch'un ekran kartı sürümü (Linux'ta ~3 GB)", "PyTorch's GPU build (about 3 GB on Linux)"))
    c.add_argument("--variant", help="cpu, vulkan, metal")
    add("corpora", cmd_corpora, "programla gelen metinler", "the texts that come with the program")
    c = add("tokenize", cmd_tokenize, "bir metinden tokenizer eğit ve sonucu göster", "train a tokenizer on a text and show the result")
    c.add_argument("text")
    c.add_argument("--sample")
    c.add_argument("--vocab", type=int, default=512)
    c.add_argument("--char", action="store_true")
    c = add("train", cmd_train, "model eğit", "train a model")
    c.add_argument("text", nargs="?", help=L("metin dosyası ya da programla gelen bir metin", "a text file, or a text that comes with the program"))
    c.add_argument("--name")
    c.add_argument("--resume", metavar="MODEL", help=L("bu projeyi eğitmeye devam et", "go on training this project"))
    for flag, default in (("steps", 1000), ("batch", 32), ("layers", 4), ("heads", 4), ("kv-heads", 2), ("width", 128), ("context", 128)):
        c.add_argument(f"--{flag}", type=int, default=default)
    c.add_argument("--vocab", type=int, default=0)
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--char", action="store_true")
    c.add_argument("--classic", action="store_true", help=L("GPT-2 tarifi; verilmezse Llama tarifi", "the GPT-2 recipe instead of Llama's"))
    c = add("generate", cmd_generate, "bir metnin devamını yazdır", "write on from a text")
    c.add_argument("model")
    c.add_argument("prompt", nargs="?", default="")
    sampling(c, 200)
    c = add("chat", cmd_chat, "terminalde sohbet et", "talk to a model in the terminal")
    c.add_argument("model")
    c.add_argument("--system")
    sampling(c, 1024)
    c = add("models", cmd_models, "bu bilgisayardaki modeller", "the models on this computer")
    c.add_argument("--inspect", metavar=L("MODEL_DOSYA_YA_DA_ADRES", "MODEL_FILE_OR_URL"))
    c = add("search", cmd_search, "Hugging Face'te ara", "search Hugging Face")
    c.add_argument("words", nargs="*")
    c.add_argument("--limit", type=int, default=20)
    c = add("pull", cmd_pull, "Hugging Face'ten model indir", "download a model from Hugging Face")
    c.add_argument("repo")
    c.add_argument("--quant", help="Q4_K_M, Q8_0 …")
    c.add_argument("--list", action="store_true")
    c = add("serve", cmd_serve, "OpenAI uyumlu sunucu başlat", "start an OpenAI-compatible server")
    c.add_argument("model", nargs="?")
    c.add_argument("--port", type=int, default=settings()["server_port"])
    c.add_argument("--lan", action="store_true", help=L("ağdaki diğer bilgisayarlara da aç", "open it to the other computers on the network"))
    c.add_argument("--key")
    c.add_argument("--cors", action="store_true", help=L("web sayfalarının da kullanmasına izin ver", "let web pages use it too"))
    c = add("tune", cmd_tune, "bir modele soru cevaplamayı öğret (ince ayar)", "teach a model to answer (fine-tuning)")
    c.add_argument("model")
    c.add_argument("data", nargs="?", help=L("soru-cevap dosyası; yoksa hazır set", "file of questions and answers; the ready set without it"))
    c.add_argument("--steps", type=int)
    c.add_argument("--batch", type=int)
    c.add_argument("--lr", type=float)
    c.add_argument("--rank", type=int, help=L("LoRA derecesi", "LoRA rank"))
    c.add_argument("--name")
    c = add("export", cmd_export, "eğittiğin modeli GGUF dosyası yap", "write a model you trained as a GGUF file")
    c.add_argument("model")
    c.add_argument("-o", "--output")
    c.add_argument("--f32", action="store_true")
    c = add("learn", cmd_learn, "dersler", "the lessons")
    c.add_argument("lesson", nargs="?")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    if not a.command:
        return cmd_gui(a)
    try:
        return a.func(a)
    except KeyboardInterrupt:
        out()
        return 130
    except BrokenPipeError:
        import os

        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        return fail(f"{type(error).__name__ if not str(error) else error}", 1)
