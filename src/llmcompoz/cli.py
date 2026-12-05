"""llmcompoz — Qt-free command line interface.

Mirrors the GUI's teaching flow as commands, so the whole pipeline works
without a display (SSH, CI, headless training). Each subcommand maps to one
GUI panel:

    llmcompoz tokenize  data.txt --bpe 512      # Tokenizer panel
    llmcompoz train     data.txt --steps 2000   # Train panel
    llmcompoz generate  "Once upon" --ckpt ...  # Generate panel
    llmcompoz models                            # Hazır modeller panel
    llmcompoz learn attention                   # Öğren panel
    llmcompoz info                              # version + device

Deliberately Qt-free so it imports fast and runs anywhere torch runs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_info(_args) -> int:
    print(f"LLMcompoz {__version__}")
    try:
        import torch
        print(f"torch {torch.__version__}  device={_device()}")
    except ImportError:
        print("torch not installed")
    return 0


def cmd_tokenize(args) -> int:
    from .core.tokenizer import CharTokenizer, BPETokenizer
    text = Path(args.file).read_text(encoding="utf-8")
    if args.bpe:
        tok = BPETokenizer(target_vocab=args.bpe)
        tok.train(text, on_merge=lambda i, n, p, nid: None)
    else:
        tok = CharTokenizer()
        tok.train(text)
    print(f"vocab_size = {tok.vocab_size}")
    sample = text[:60].replace("\n", " ")
    print(f"sample     : {sample!r}")
    print(f"ids        : {tok.encode(text[:60])}")
    return 0


def cmd_train(args) -> int:
    import torch
    from .core.tokenizer import CharTokenizer
    from .core.config import ModelConfig, TrainConfig
    from .core.model import GPT
    from .core.trainer import Trainer

    text = Path(args.file).read_text(encoding="utf-8")
    tok = CharTokenizer()
    tok.train(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:] if len(data) - n > 8 else None

    # For tiny inputs, keep the context window sane so batches are meaningful.
    block_size = min(128, max(8, len(train_data) // 4))
    mcfg = ModelConfig(vocab_size=tok.vocab_size, block_size=block_size)
    tcfg = TrainConfig(max_steps=args.steps, out_dir=args.out)
    model = GPT(mcfg)
    print(f"params = {mcfg.n_params():,}  device = {_device()}")

    trainer = Trainer(model, mcfg, tcfg)
    trainer.train(
        train_data, val_data,
        on_step=lambda s, l: (s % 100 == 0) and print(f"step {s:5d}  loss {l:.4f}"),
        on_eval=lambda s, d: print(f"  eval  train {d.get('train', 0):.4f}  val {d.get('val', 0):.4f}"),
    )
    path = trainer.save_checkpoint()
    print(f"saved -> {path}")
    return 0


def cmd_generate(args) -> int:
    import torch
    from .core.config import load_model_config
    from .core.model import GPT
    # NOTE: a char tokenizer must be reloaded/rebuilt from the training text;
    # this scaffold keeps it simple and expects --data for the vocab.
    from .core.tokenizer import CharTokenizer
    from .core.sampler import generate_text

    tok = CharTokenizer()
    tok.train(Path(args.data).read_text(encoding="utf-8"))

    mcfg = load_model_config(Path(args.ckpt).with_suffix(".json"))
    model = GPT(mcfg)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))

    generate_text(
        model, tok, args.prompt, max_new_tokens=args.tokens,
        temperature=args.temp, top_k=args.top_k, device="cpu",
        on_token=lambda t: (sys.stdout.write(t), sys.stdout.flush()),
    )
    print()
    return 0


def cmd_learn(args) -> int:
    """The same notes the Öğren tab shows, for people who live in a terminal."""
    from .learn import content

    if not args.topic:
        for stage, topics in content.by_stage().items():
            print(f"\n{stage}")
            for t in topics:
                print(f"  {t['id']:<14} {t['title']}")
        print("\n  llmcompoz learn <id>")
        return 0
    topic = content.find(args.topic)
    if topic is None:
        ids = ", ".join(t["id"] for t in content.TOPICS)
        print(f"böyle bir konu yok: {args.topic}\nkonular: {ids}", file=sys.stderr)
        return 2
    print(f"{topic['title']}\n{'=' * len(topic['title'])}\n")
    print(topic["body"])
    return 0


def cmd_models(args) -> int:
    """List local models, or inspect one in detail."""
    from .core.runtime import ModelRegistry, runtime_for

    if args.inspect:
        info = runtime_for(args.inspect).info()
        print(f"{info.name}  [{info.engine}]")
        for line in info.summary_lines():
            print("  ", line)
        if info.vocab_size:
            print("   Sözlük      :", f"{info.vocab_size:,}")
        return 0

    reg = ModelRegistry(args.dir)
    models = reg.scan()
    print(f"Model dizini: {reg.root}")
    if not models:
        print("(boş — henüz model yok)")
        return 0
    for m in models:
        size = m.human_size()
        arch = m.architecture or "?"
        quant = f"  {m.quantization}" if m.quantization else ""
        print(f"  {m.name:<40} {arch:<10} {size:>10}{quant}")
    print(f"\nToplam: {len(models)} model, {reg.total_size()/1024**3:.2f} GB")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmcompoz", description=__doc__)
    p.add_argument("--version", action="version", version=f"LLMcompoz {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="show version and device").set_defaults(func=cmd_info)

    t = sub.add_parser("tokenize", help="tokenize a text file")
    t.add_argument("file")
    t.add_argument("--bpe", type=int, default=0, help="BPE target vocab size (0 = char)")
    t.set_defaults(func=cmd_tokenize)

    tr = sub.add_parser("train", help="train a model on a text file")
    tr.add_argument("file")
    tr.add_argument("--steps", type=int, default=2000)
    tr.add_argument("--out", default="checkpoints")
    tr.set_defaults(func=cmd_train)

    m = sub.add_parser("models", help="list or inspect local models")
    m.add_argument("--dir", default=None, help="models directory")
    m.add_argument("--inspect", metavar="PATH",
                   help="show full architecture of one model (.gguf or HF folder)")
    m.set_defaults(func=cmd_models)

    lrn = sub.add_parser("learn", help="the teaching notes from the Öğren tab")
    lrn.add_argument("topic", nargs="?", help="topic id; omit to list them")
    lrn.set_defaults(func=cmd_learn)

    g = sub.add_parser("generate", help="generate text from a checkpoint")
    g.add_argument("prompt")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--data", required=True, help="training text (to rebuild vocab)")
    g.add_argument("--tokens", type=int, default=200)
    g.add_argument("--temp", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=None)
    g.set_defaults(func=cmd_generate)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
