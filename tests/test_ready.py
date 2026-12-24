"""Downloading, the library, the engine and the server."""
import json
import socket
import threading
import urllib.error
import urllib.request

import pytest


def ask(server, path, body=None, headers=None):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{server.port}{path}", data, {"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(r, timeout=60) as a:
            raw = a.read()
            return a.status, json.loads(raw) if not raw.startswith(b"data:") else raw.decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())["error"]["message"]


@pytest.fixture
def tiny(small, fake_hub, tmp_path):
    from llmcompoz.core import gguf

    fake_hub.blob = gguf.export(small, tmp_path / "tiny.gguf").read_bytes()
    return fake_hub


def test_search_peek_and_download(tiny, home):
    from llmcompoz.core import hub, library

    assert hub.search("tiny")[0].id == "me/tiny-GGUF"
    f, = hub.files("me/tiny-GGUF")
    assert f.quant == "Q8_0" and hub.peek(f.url).n_layer == 2
    seen = []
    assert hub.download(f, lambda a, b: seen.append((a, b))).read_bytes() == tiny.blob
    assert seen[-1] == (len(tiny.blob), len(tiny.blob))
    assert [i.id for i in library.scan() if i.kind == "gguf"] == ["tiny-q8-0"]


def test_a_broken_line_goes_on_where_it_stopped(tiny):
    from llmcompoz.core import hub

    f, = hub.files("me/tiny-GGUF")
    tiny.break_after = 5000
    assert hub.download(f).read_bytes() == tiny.blob


def test_a_stopped_download_goes_on(tiny):
    from llmcompoz.core import hub

    f, = hub.files("me/tiny-GGUF")
    with pytest.raises(hub.Cancelled):
        hub.download(f, None, lambda: True)
    assert not f.local.exists()
    assert hub.download(f).exists()


def test_a_wrong_file_is_not_kept(tiny):
    from llmcompoz.core import hub

    tiny.lie = True
    f, = hub.files("me/tiny-GGUF")
    with pytest.raises(hub.HubError):
        hub.download(f)
    assert not f.local.exists()


def test_a_model_that_sees(tiny, fake_engine):
    from llmcompoz.core import hub, library
    from llmcompoz.core.config import Sampling
    from llmcompoz.core.runtime import Runtime

    tiny.eyes = True
    f, = hub.files("me/tiny-GGUF")
    whole = f.with_vision()
    assert whole.size == 2 * f.size and not whole.here
    hub.download(whole)
    assert whole.here
    item, = [i for i in library.scan() if i.kind == "gguf"]
    assert item.vision.name == "mmproj-F16.gguf"
    rt = Runtime()
    rt.load(item)
    said = rt.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": "?"}]}], Sampling())
    assert "".join(p.text for p in said).strip() == "SEES1"
    rt.unload()
    library.delete(item)
    assert not item.path.parent.exists()


@pytest.fixture
def server(tiny, fake_engine):
    from llmcompoz.core import hub
    from llmcompoz.core.runtime import Runtime
    from llmcompoz.core.server import Server

    hub.download(hub.files("me/tiny-GGUF")[0])
    events = []
    s = Server(Runtime(), events.append)
    s.start(0)
    s.events = events
    yield s
    s.stop()
    s.runtime.unload()


def test_server_answers_with_both_kinds_of_model(server):
    say = {"messages": [{"role": "user", "content": "merhaba dünya"}], "max_tokens": 8}
    assert {m["id"] for m in ask(server, "/v1/models")[1]["data"]} == {"tiny-q8-0", "compoz/small"}
    assert ask(server, "/v1/chat/completions", say)[0] == 503
    code, a = ask(server, "/v1/chat/completions", {**say, "model": "tiny-q8-0"})
    assert code == 200 and a["choices"][0]["message"]["content"] == "MERHABA DÜNYA" and a["model"] == "tiny-q8-0"
    stream = ask(server, "/v1/chat/completions", {**say, "stream": True, "model": "gpt-4o"})[1]
    assert stream.rstrip().endswith("[DONE]")
    code, a = ask(server, "/v1/chat/completions", {**say, "model": "compoz/small"})
    assert code == 200 and a["usage"]["completion_tokens"] <= 8 and server.runtime.own
    stream = ask(server, "/v1/completions", {"model": "compoz/small", "prompt": "Ali", "stream": True, "max_tokens": 4})[1]
    assert "text_completion" in stream and stream.rstrip().endswith("[DONE]")
    assert [e for e in server.events if e["kind"] == "load"]


def test_server_refuses_what_it_should(server):
    assert ask(server, "/v1/models", headers={"Host": "evil.example"})[0] == 403
    assert ask(server, "/v1/chat/completions", b"{}", {"Content-Type": "text/plain"})[0] == 415
    assert ask(server, "/v1/chat/completions", b"{oops")[0] == 400
    assert ask(server, "/v1/chat/completions", {"model": "nope"})[0] == 404
    assert ask(server, "/v1/chat/completions", {"model": "compoz/small"})[0] == 400
    assert ask(server, "/nothing")[0] == 404
    server.start(0, key="secret")
    assert ask(server, "/v1/models")[0] == 401
    assert ask(server, "/v1/models", headers={"Authorization": "Bearer secret"})[0] == 200


def test_requests_for_different_models_take_turns(server):
    got = []
    def one(name):
        got.append(ask(server, "/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": "a b"}], "max_tokens": 5})[0])
    threads = [threading.Thread(target=one, args=(n,)) for n in ("tiny-q8-0", "compoz/small") * 4]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert got == [200] * 8


def test_a_taken_port_is_reported(server):
    from llmcompoz.core.server import Server

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(OSError):
            Server(server.runtime).start(s.getsockname()[1])


def test_thoughts_are_kept_apart_and_failures_explained(server, home):
    from llmcompoz.core import library
    from llmcompoz.core.engine import EngineError
    from llmcompoz.core.sampler import Sampling

    rt = server.runtime
    item = library.find("tiny-q8-0")
    rt.load(item)
    pieces = list(rt.chat([{"role": "user", "content": "bir iki"}], Sampling()))
    assert "".join(p.thinking for p in pieces) == "hm" and "".join(p.text for p in pieces) == "BIR IKI "
    assert pieces[-1].done and pieces[-1].tokens == 3 and pieces[-1].per_second == 50
    item = library.find("tiny-q8-0")
    item.id = "broken"
    with pytest.raises(EngineError, match="broken"):
        rt.load(item)
    assert not rt.loaded


def test_command_line(small, home, capsys, tmp_path):
    from llmcompoz.cli import main

    assert not main(["models"])
    assert "compoz/small" in capsys.readouterr().out
    assert not main(["generate", "compoz/small", "Ali", "--tokens", "5"])
    assert not main(["export", "compoz/small", "-o", str(tmp_path / "o.gguf")])
    assert not main(["models", "--inspect", str(tmp_path / "o.gguf")])
    assert not main(["learn"]) and not main(["learn", "attention"]) and not main(["info"]) and not main(["corpora"])
    assert main(["generate", "nothing", "x"])
