import hashlib
import http.server
import json
import os
import re
import sys
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["LLMCOMPOZ_QUIET"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home for the program, so no test touches anyone's own models or settings."""
    monkeypatch.setenv("LLMCOMPOZ_HOME", str(tmp_path / "app"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(k, "127.0.0.1,localhost")
    return tmp_path / "app"


@pytest.fixture
def small(home):
    """A little project, trained for a moment."""
    pytest.importorskip("torch")
    from llmcompoz.core.config import ModelConfig, TrainConfig
    from llmcompoz.core.model import GPT
    from llmcompoz.core.project import Project
    from llmcompoz.core.tokenizer import train_tokenizer
    from llmcompoz.core.trainer import Trainer

    text = "Ali topu aldı. Ayşe topu verdi. Kedi süt içti. " * 120
    tok = train_tokenizer("bpe", text, 300)
    cfg = ModelConfig.modern(vocab_size=tok.vocab_size, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, block_size=32)
    p = Project(name="small", text=text, text_name="mine", tokenizer=tok, config=cfg,
                train=TrainConfig(steps=60, batch_size=16, lr=5e-3, warmup=5, eval_every=30, eval_batches=2, sample_every=30))
    p.model = GPT(cfg)
    t = Trainer(p.model, tok, tok.encode(text), p.train)
    t.run(lambda s, loss, lr: p.losses.append([s, loss]), lambda s, a, b: p.evals.append([s, a, b]), lambda s, x: p.samples.append([s, x]))
    p.step, p.optimizer = t.step, t.opt.state_dict()
    p.save()
    return p


class Hub(http.server.BaseHTTPRequestHandler):
    """As much of Hugging Face as the program uses."""
    protocol_version = "HTTP/1.1"
    blob = b""
    break_after = 0                                       # hang up once after this many bytes
    lie = False                                           # announce another checksum
    eyes = False                                          # the repository has an mmproj file

    def log_message(self, *a):
        pass

    def do_GET(self):
        cls = type(self)
        if self.path.startswith("/api/models?"):
            return self.reply(json.dumps([{"id": "me/tiny-GGUF", "downloads": 5, "likes": 1, "gguf": {"total": 9000, "architecture": "llama"}}]).encode())
        if "/tree/main" in self.path:
            sha = "0" * 64 if cls.lie else hashlib.sha256(cls.blob).hexdigest()
            eyes = [{"type": "file", "path": "mmproj-F16.gguf", "size": len(cls.blob), "lfs": {"oid": sha}}] if cls.eyes else []
            return self.reply(json.dumps([*eyes, {"type": "file", "path": "tiny-Q8_0.gguf", "size": len(cls.blob), "lfs": {"oid": sha}},
                                          {"type": "file", "path": "README.md", "size": 3}]).encode())
        if "/resolve/main/" in self.path:
            m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            first = int(m[1]) if m else 0
            last = min(int(m[2]), len(cls.blob) - 1) if m and m[2] else len(cls.blob) - 1
            body = cls.blob[first:last + 1]
            self.send_response(206 if m else 200)
            self.send_header("Content-Length", str(len(body)))
            if m:
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(cls.blob)}")
            self.end_headers()
            if cls.break_after:
                self.wfile.write(body[:cls.break_after])
                self.wfile.flush()
                cls.break_after = 0
                self.close_connection = True
                self.connection.shutdown(2)
                return
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def reply(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_hub(home, monkeypatch):
    from llmcompoz.core import hub

    cls = type("ThisHub", (Hub,), {})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(hub, "SITE", f"http://127.0.0.1:{server.server_address[1]}")
    hub._seen.clear()
    yield cls
    server.shutdown()


ENGINE = '''#!{python}
import http.server, json, os, sys
if "--version" in sys.argv:
    print("version: 1 (test)"); sys.exit()
port, key = int(sys.argv[sys.argv.index("--port") + 1]), os.environ["LLAMA_API_KEY"]
name = sys.argv[sys.argv.index("--alias") + 1]
if "broken" in name:
    print("error: this model is broken", flush=True); sys.exit(1)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers["Authorization"] != "Bearer " + key:
            self.send_response(401); self.end_headers(); return
        self.send_response(200); self.end_headers()
        said = body["messages"][-1]["content"] if "messages" in body else body["prompt"]
        if isinstance(said, list):
            said = "sees" + str(sum(x["type"] == "image_url" for x in said)) if "--mmproj" in sys.argv else "blind"
        if not body.get("stream"):
            self.wfile.write(json.dumps({{"model": name, "choices": [{{"index": 0, "message": {{"role": "assistant", "content": said.upper()}}}}], "usage": {{"completion_tokens": 2}}}}).encode()); return
        rows = [{{"choices": [{{"delta": {{"reasoning_content": "hm"}}}}]}}] + [{{"choices": [{{"delta": {{"content": w + " "}}}}]}} for w in said.upper().split()]
        rows.append({{"choices": [{{"delta": {{}}, "finish_reason": "stop"}}], "usage": {{"completion_tokens": 3, "prompt_tokens": 4}}, "timings": {{"predicted_per_second": 50.0}}}})
        for r in rows: self.wfile.write(b"data: " + json.dumps(r).encode() + b"\\n\\n")
        self.wfile.write(b"data: [DONE]\\n\\n")
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def fake_engine(home, tmp_path):
    if os.name == "nt":
        pytest.skip("the stand-in engine is a script")
    from llmcompoz.core.paths import settings

    path = tmp_path / "llama-server"
    path.write_text(ENGINE.format(python=sys.executable))
    path.chmod(0o755)
    settings()["engine_path"] = str(path)
    return path
