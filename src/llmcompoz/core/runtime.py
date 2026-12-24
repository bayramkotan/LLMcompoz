"""The model that is loaded now, whichever kind it is. The chat page and the server both speak to this."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
from dataclasses import dataclass, replace
from typing import Callable, Iterator

from . import machine
from .config import Sampling
from .engine import Engine, EngineError
from .library import Item
from .paths import settings


@dataclass
class Piece:
    """A bit of an answer. thinking: the model's notes to itself, which some models write first."""
    text: str = ""
    thinking: str = ""
    done: bool = False
    tokens: int = 0
    prompt_tokens: int = 0
    per_second: float = 0.0
    reason: str = ""


class Runtime:
    def __init__(self) -> None:
        self.engine = Engine()
        self.item: Item | None = None
        self.own = None                                   # a Project, when the loaded model is one of ours
        self.lock = threading.RLock()                     # loading, and one answer at a time from our own models
        self.listeners: list[Callable[[], None]] = []

    @property
    def loaded(self) -> bool:
        return self.item is not None and (self.own is not None or self.engine.running)

    @property
    def context(self) -> int:
        return self.own.config.block_size if self.own else self.engine.context

    def _tell(self) -> None:
        for listener in list(self.listeners):
            listener()

    def load(self, item: Item, context: int = 0, should_stop=None) -> None:
        with self.lock:
            if self.loaded and self.item.id == item.id and (not context or context == self.context):
                return
            self._drop()
            try:
                if item.kind == "own":
                    from .project import Project

                    self.own = Project.load(item.path)
                else:
                    if item.info is None:
                        raise EngineError(item.error or "this file cannot be read")
                    self.engine.start(item.path, context or settings()["context"] or machine.comfortable_context(item.info),
                                      item.info.is_embedding, should_stop, item.id, item.vision)
                self.item = item
            finally:
                self._tell()

    def _drop(self) -> None:
        self.engine.stop()
        self.item = self.own = None

    def unload(self) -> None:
        with self.lock:
            self._drop()
        self._tell()

    # ------------------------------------------------------------------ answers
    def chat(self, messages: list[dict], s: Sampling, should_stop: Callable[[], bool] | None = None) -> Iterator[Piece]:
        if not self.loaded:
            raise EngineError("no model is loaded")
        if self.own:
            said = next((_words(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
            words = self.own.chat
            if words:                                     # taught to answer (tune.py)
                s = replace(s, stop=[*s.stop, "\n" + words["user"]])
                yield from self._own(f"{words['user']} {said.strip()}\n{words['answer']}", s, should_stop, True)
            else:                                         # never taught that: it writes on from what was said
                yield from self._own(said, s, should_stop)
        else:
            yield from self._engine("/v1/chat/completions", {"messages": messages}, s, should_stop)

    def complete(self, prompt: str, s: Sampling, should_stop: Callable[[], bool] | None = None) -> Iterator[Piece]:
        if not self.loaded:
            raise EngineError("no model is loaded")
        if self.own:
            yield from self._own(prompt, s, should_stop)
        else:
            yield from self._engine("/v1/completions", {"prompt": prompt}, s, should_stop)

    def _own(self, prompt: str, s: Sampling, should_stop, trim: bool = False) -> Iterator[Piece]:
        from .sampler import generate

        with self.lock:
            own, n, begun = self.own, 0, time.perf_counter()
            for step in generate(own.model, own.tokenizer, prompt, s, should_stop):
                n += 1
                text = step.text.lstrip() if trim else step.text
                if text:
                    trim = False
                    yield Piece(text)
        yield Piece(done=True, tokens=n, prompt_tokens=len(own.tokenizer.encode(prompt)),
                    per_second=n / max(1e-6, time.perf_counter() - begun),
                    reason="length" if n >= s.max_tokens else "stop")

    def _engine(self, path: str, body: dict, s: Sampling, should_stop) -> Iterator[Piece]:
        body = {**body, "stream": True, "stream_options": {"include_usage": True}, "temperature": s.temperature,
                "top_k": s.top_k, "top_p": s.top_p, "min_p": s.min_p, "repeat_penalty": s.repeat_penalty,
                "max_tokens": s.max_tokens}
        if s.seed is not None:
            body["seed"] = s.seed
        if s.stop:
            body["stop"] = s.stop
        try:
            answer = self.engine.request(path, body)
        except urllib.error.HTTPError as error:
            raise EngineError(error_text(error)) from None
        except OSError as error:
            raise EngineError(f"llama.cpp does not answer: {error}") from None
        n, begun, last = 0, None, Piece(done=True)
        with answer:                                      # leaving early closes the line, which stops the engine
            for line in answer:
                if should_stop and should_stop():
                    last.reason = "stopped"
                    break
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise EngineError(event["error"].get("message", "llama.cpp reported an error"))
                usage, timings = event.get("usage"), event.get("timings")
                if usage:
                    last.tokens, last.prompt_tokens = usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)
                if timings:
                    last.per_second = timings.get("predicted_per_second") or 0.0
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or choice
                    text, thinking = delta.get("content") or delta.get("text") or "", delta.get("reasoning_content") or ""
                    if choice.get("finish_reason"):
                        last.reason = choice["finish_reason"]
                    if text or thinking:
                        begun = begun or time.perf_counter()
                        n += 1
                        yield Piece(text, thinking)
        last.tokens = last.tokens or n
        if not last.per_second and begun:
            last.per_second = n / max(1e-6, time.perf_counter() - begun)
        yield last


def _words(content) -> str:
    """The text of a message, whether it is plain or a list of texts and pictures."""
    return content if isinstance(content, str) else " ".join(x.get("text", "") for x in content or [])


def error_text(error: urllib.error.HTTPError) -> str:
    try:
        return json.loads(error.read())["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return f"the engine answered {error.code}"
