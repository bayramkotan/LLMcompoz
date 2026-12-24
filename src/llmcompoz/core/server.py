"""This computer as a language model server, speaking the same language as OpenAI's.

Programs written for that service (editors, chat windows, scripts) work with the address changed to
http://localhost:1234/v1. Which model answers is chosen by the "model" field of each request; one that is not loaded
yet is loaded first.
"""
from __future__ import annotations

import hmac
import json
import threading
import time
import urllib.error
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from . import library
from .config import Sampling
from .engine import EngineError
from .runtime import Runtime, error_text

MAX_BODY = 64 << 20


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


class Server:
    def __init__(self, runtime: Runtime, on_event: Callable[[dict], None] | None = None):
        self.runtime, self.on_event = runtime, on_event or (lambda e: None)
        self.http: ThreadingHTTPServer | None = None
        self.key, self.cors, self.autoload = "", False, True
        self.host, self.port, self.active = "127.0.0.1", 0, 0
        self.turn = threading.Lock()                      # changing the model waits for answers under way
        self.idle = threading.Condition(self.turn)

    @property
    def running(self) -> bool:
        return self.http is not None

    def start(self, port: int = 1234, lan: bool = False, key: str = "", cors: bool = False, autoload: bool = True) -> None:
        self.stop()
        self.key, self.cors, self.autoload, self.host = key, cors, autoload, "0.0.0.0" if lan else "127.0.0.1"
        handler = type("Handler", (_Handler,), {"app": self})
        self.http = _Http((self.host, port), handler)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()

    def stop(self) -> None:
        http, self.http = self.http, None
        if http:
            http.shutdown()
            http.server_close()

    # ------------------------------------------------------------------ one request at the model
    def enter(self, wanted: str | None) -> None:
        """Make sure the wanted model is the loaded one, and keep it so until leave()."""
        rt = self.runtime
        with self.idle:
            if wanted and self.autoload and not (rt.loaded and _same(rt.item, wanted)):
                item = library.find(wanted)
                if item is None:
                    if not rt.loaded:
                        raise ApiError(404, f"there is no model called {wanted!r} here; GET /v1/models lists them",
                                       "model_not_found")
                    # many programs send a fixed name such as gpt-4o; the loaded model answers then
                else:
                    while self.active:
                        self.idle.wait()
                    self.on_event({"kind": "load", "text": item.id})
                    try:
                        rt.load(item)
                    except EngineError as error:
                        raise ApiError(500, str(error), "server_error") from None
            if not rt.loaded:
                raise ApiError(503, "no model is loaded; name one in the \"model\" field (GET /v1/models lists them)",
                               "server_error")
            self.active += 1

    def leave(self) -> None:
        with self.idle:
            self.active -= 1
            self.idle.notify_all()


def _same(item, wanted: str) -> bool:
    return wanted.lower() in (item.id, item.name.lower())


class _Http(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = __import__("os").name != "nt"   # on Windows it would let two servers share the port

    def handle_error(self, request, client_address) -> None:
        pass                                              # a visitor who hung up is not an error


class _Handler(BaseHTTPRequestHandler):
    app: Server
    protocol_version = "HTTP/1.1"
    server_version = "LLMcompoz"
    sys_version = ""

    def log_message(self, *_args) -> None:
        pass

    # ------------------------------------------------------------------ plumbing
    def _head(self, status: int, kind: str, length: int | None = None) -> None:
        self.status = status
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if length is None:
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Content-Length", str(length))
        if self.app.cors:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self._head(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def _event(self, body: dict | str) -> None:
        text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
        self.wfile.write(f"data: {text}\n\n".encode())
        self.wfile.flush()

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "Content-Length is not a number") from None
        if length > MAX_BODY:
            self.close_connection = True
            raise ApiError(413, "the request is too large")
        # a web page may post plain text to any address without asking; JSON it may not
        raw = self.rfile.read(length)
        if "json" not in self.headers.get("Content-Type", ""):
            raise ApiError(415, "send JSON, with the header Content-Type: application/json")
        try:
            body = json.loads(raw)
        except ValueError as error:
            raise ApiError(400, f"the body is not valid JSON: {error}") from None
        if not isinstance(body, dict):
            raise ApiError(400, "the body must be a JSON object")
        return body

    def _allowed(self) -> None:
        # a page on the internet that points its own name at this computer still sends that name here
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if self.app.host == "127.0.0.1" and host not in ("localhost", "127.0.0.1", "::1", ""):
            raise ApiError(403, "this server answers to localhost only")
        if self.app.key:
            sent = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(sent.encode(), self.app.key.encode()):
                raise ApiError(401, "the API key is missing or wrong", "authentication_error")

    def _run(self, work) -> None:
        begun, self.status, self.note = time.perf_counter(), 0, ""
        path = self.path.split("?")[0].rstrip("/") or "/"
        try:
            self._allowed()
            work(path)
        except ApiError as error:
            self._json(error.status, {"error": {"message": str(error), "type": error.kind, "code": error.status}})
            self.note = str(error)
        except EngineError as error:
            if not self.status:
                self._json(500, {"error": {"message": str(error), "type": "server_error", "code": 500}})
            self.note = str(error)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.note = "the caller hung up"
            self.close_connection = True
        self.app.on_event({"kind": "request", "method": self.command, "path": path, "status": self.status,
                           "ms": (time.perf_counter() - begun) * 1000, "from": self.client_address[0], "note": self.note})

    def do_OPTIONS(self) -> None:
        self.send_response(204 if self.app.cors else 403)
        if self.app.cors:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ------------------------------------------------------------------ what it offers
    def do_GET(self) -> None:
        self._run(self._get)

    def _get(self, path: str) -> None:
        rt = self.app.runtime
        if path in ("/v1/models", "/models"):
            rows = [{"id": i.id, "object": "model", "created": int(i.path.stat().st_mtime), "owned_by":
                     "you" if i.kind == "own" else i.info.meta.get("general.organization") or "local",
                     "loaded": bool(rt.loaded and rt.item.id == i.id)} for i in library.scan() if not i.error]
            self._json(200, {"object": "list", "data": rows})
        elif path == "/health":
            self._json(200, {"status": "ok", "model": rt.item.id if rt.loaded else None})
        elif path == "/":
            from .. import __version__

            self._json(200, {"name": "LLMcompoz", "version": __version__, "endpoints": [
                "GET /v1/models", "POST /v1/chat/completions", "POST /v1/completions", "POST /v1/embeddings"]})
        else:
            raise ApiError(404, f"there is nothing at {path}", "not_found")

    def do_POST(self) -> None:
        self._run(self._post)

    def _post(self, path: str) -> None:
        body = self._body()
        path = path if path.startswith("/v1/") else "/v1" + path
        if path not in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings"):
            raise ApiError(404, f"there is nothing at {path}", "not_found")
        self.app.enter(body.get("model"))
        try:
            if self.app.runtime.own:
                self._answer_own(path, body)
            else:
                self._pass_on(path, body)
        finally:
            self.app.leave()

    def _pass_on(self, path: str, body: dict) -> None:
        """llama.cpp speaks this protocol itself, tools and JSON schemas included; hand the request over whole."""
        rt = self.app.runtime
        body["model"] = rt.item.id
        try:
            answer = rt.engine.request(path, body, timeout=3600)
        except urllib.error.HTTPError as error:
            raise ApiError(error.code, error_text(error)) from None
        except OSError as error:
            raise ApiError(502, f"llama.cpp does not answer: {error}", "server_error") from None
        with answer:
            if body.get("stream"):
                self._head(200, "text/event-stream; charset=utf-8")
                for line in answer:
                    self.wfile.write(line)
                    if line == b"\n":
                        self.wfile.flush()
                self.note = rt.item.id
            else:
                data = answer.read()
                self._head(200, "application/json; charset=utf-8", len(data))
                self.wfile.write(data)
                try:
                    used = json.loads(data).get("usage", {}).get("completion_tokens")
                    self.note = rt.item.id + (f", {used} tokens" if used else "")
                except ValueError:
                    pass

    def _answer_own(self, path: str, body: dict) -> None:
        rt = self.app.runtime
        if path == "/v1/embeddings":
            raise ApiError(501, "models trained here do not make embeddings; load an embedding model")
        chat = path == "/v1/chat/completions"
        try:
            s = Sampling(temperature=float(_or(body, "temperature", 0.8)), top_p=float(_or(body, "top_p", 0.95)),
                         top_k=int(_or(body, "top_k", 0)), seed=body.get("seed"),
                         max_tokens=int(_or(body, "max_completion_tokens", _or(body, "max_tokens", 200))),
                         stop=[body["stop"]] if isinstance(body.get("stop"), str) else list(body.get("stop") or []))
            if chat:
                messages = [{"role": m["role"], "content": _plain(m.get("content"))} for m in body["messages"]]
                pieces = rt.chat(messages, s)
            else:
                prompt = body.get("prompt", "")
                pieces = rt.complete(prompt if isinstance(prompt, str) else "".join(prompt), s)
        except (KeyError, TypeError, ValueError) as error:
            raise ApiError(400, f"the request is not complete: {error!r}") from None
        base = {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24], "created": int(time.time()),
                "model": rt.item.id}
        kind = "chat.completion" if chat else "text_completion"
        if body.get("stream"):
            self._head(200, "text/event-stream; charset=utf-8")
            kind = "chat.completion.chunk" if chat else kind
            for p in _closing(pieces):
                choice = {"index": 0, "finish_reason": p.reason if p.done else None}
                choice.update({"delta": {} if p.done else {"role": "assistant", "content": p.text}} if chat
                              else {"text": p.text})
                self._event({**base, "object": kind, "choices": [choice]})
                if p.done:
                    self.note = f"{rt.item.id}, {p.tokens} tokens"
            self._event("[DONE]")
            return
        text, end = "", None
        for p in pieces:
            text += p.text
            end = p
        choice = {"index": 0, "finish_reason": end.reason}
        choice.update({"message": {"role": "assistant", "content": text}} if chat else {"text": text})
        self._json(200, {**base, "object": kind, "choices": [choice], "usage": {
            "prompt_tokens": end.prompt_tokens, "completion_tokens": end.tokens,
            "total_tokens": end.prompt_tokens + end.tokens}})
        self.note = f"{rt.item.id}, {end.tokens} tokens"


def _closing(pieces):
    """Go through an answer and let go of the model at once if the caller hangs up half way."""
    try:
        yield from pieces
    finally:
        pieces.close()


def _or(body: dict, key: str, default):
    value = body.get(key)
    return default if value is None else value


def _plain(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""
