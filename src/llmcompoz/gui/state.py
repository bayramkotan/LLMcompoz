"""What outlives the pages: the model being made, the one that is loaded, training and downloads under way."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from ..core import hub, library
from ..core.config import ModelConfig, TrainConfig
from ..core.corpora import corpus
from ..core.paths import L, language, settings
from ..core.project import Project
from ..core.runtime import Runtime
from ..core.server import Server
from .widgets import Job


class Training(QObject):
    """One training run, wherever the person is looking. The thread writes into the project; the pages are told
    a few times a second that there is news."""

    news = Signal()
    ended = Signal(str)                                   # "" when all is well, else what went wrong

    def __init__(self, state: "State"):
        super().__init__()
        self.state, self.job, self.trainer, self.speed, self.doing = state, None, None, 0.0, ""
        self.ticker = QTimer(self, interval=200)
        self.ticker.timeout.connect(self._tick)
        self.marks: list[tuple[float, int]] = []
        self.first = self.target = 0

    @property
    def running(self) -> bool:
        return self.job is not None

    def start(self, project: Project) -> None:
        if self.running:
            return
        if not project.name:
            project.name = f"{self.state.text_label()} {time.strftime('%d.%m %H.%M')}"
        self.first, self.target = project.step, project.step + project.train.steps
        self.doing, self.marks, self.speed, self.project = L("Metin token'lara çevriliyor", "Turning the text into tokens"), [], 0.0, project
        self.job = Job(lambda _report, stopped: self._work(project, stopped), None, lambda _r: self._end(""),
                       lambda e: self._end(_training_error(e)), lambda: self._end(""))
        self.ticker.start()
        self.news.emit()

    def _work(self, p: Project, stopped):
        import torch

        from ..core.model import GPT
        from ..core.trainer import Trainer

        if p.model is None:
            torch.manual_seed(p.train.seed)
            p.model = GPT(p.config)
            p.losses, p.evals, p.samples, p.seconds = [], [], [], 0.0
        ids = p.tokenizer.encode(p.text)
        before, saved = p.seconds, time.time()
        t = self.trainer = Trainer(p.model, p.tokenizer, ids, p.train, p.step, p.optimizer)
        if stopped():
            t.stop()
        self.doing = ""

        def keep() -> None:
            p.step, p.seconds, p.optimizer = t.step, before + t.seconds, t.opt.state_dict()
            p.save()

        def on_eval(step, train, val):
            nonlocal saved
            p.evals.append([step, train, val])
            if time.time() - saved > 120:                 # a power cut costs two minutes, not the night
                keep()
                saved = time.time()

        try:
            t.run(lambda step, loss, lr: p.losses.append([step, loss]), on_eval,
                  lambda step, text: p.samples.append([step, text]))
        finally:
            p.model.to("cpu").eval()
        keep()
        self.trainer = None
        return True

    def _tick(self) -> None:
        if self.trainer:
            self.marks = (self.marks + [(time.perf_counter(), self.trainer.step)])[-40:]
            (a, i), (b, j) = self.marks[0], self.marks[-1]
            self.speed = (j - i) / (b - a) if b > a else 0.0
        self.news.emit()

    def stop(self) -> None:
        if self.job:
            self.doing = L("Son adım bitiyor", "Finishing the last step")
            self.job.stop()
            if self.trainer:
                self.trainer.stop()

    def _end(self, error: str) -> None:
        self.ticker.stop()
        self.job = self.trainer = None
        self.doing = ""
        self.ended.emit(error)
        self.state.library_changed.emit()
        self.state.project_changed.emit()


def _training_error(error: Exception) -> str:
    words = str(error)
    if isinstance(error, FloatingPointError):
        return L("Kayıp sonsuza gitti: adımlar fazla büyük. Öğrenme hızını düşürüp yeniden başlat.",
                 "The loss ran to infinity: the steps are too large. Lower the learning rate and start again.")
    if "tokens long" in words:
        return L("Metin bu bağlam uzunluğu için fazla kısa. Daha uzun bir metin seç ya da bağlamı küçült.",
                 "The text is too short for this context. Choose a longer text or a smaller context.")
    if "out of memory" in words.lower():
        return L("Bellek yetmedi. Yığını, genişliği ya da bağlamı küçült.", "Memory ran out. Lower the batch, the width or the context.")
    return words


class Tuning(QObject):
    """Teaching a model to answer; it goes on whichever page is open."""

    news = Signal()
    ended = Signal(str)

    def __init__(self, state: "State"):
        super().__init__()
        self.state, self.job, self.tuner, self.doing = state, None, None, ""
        self.losses, self.evals, self.before, self.after = [], [], {}, {}
        self.steps = self.learning = 0
        self.seconds, self.result, self.speaker = 0.0, None, None
        self.ticker = QTimer(self, interval=200)
        self.ticker.timeout.connect(self._tick)

    @property
    def running(self) -> bool:
        return self.job is not None

    def start(self, item, pairs, asked, steps, batch, lr, rank, lang) -> None:
        if self.running:
            return
        self.losses, self.evals, self.before, self.after = [], [], {}, {}
        self.steps, self.learning, self.seconds, self.result, self.speaker = steps, 0, 0.0, None, None
        self.doing = L("Model açılıyor", "Opening the model")
        self.job = Job(lambda _r, stopped: self._work(item, pairs, asked, steps, batch, lr, rank, lang, stopped), None, lambda _r: self._end(""),
                       lambda e: self._end(_training_error(e)), lambda: self._end(""))
        self.ticker.start()
        self.news.emit()

    def _work(self, item, pairs, asked, steps, batch, lr, rank, lang, stopped):
        from ..core import gguf_load, tune
        from ..core.project import Project

        own = item.kind == "own"
        if own:
            source = Project.load(item.path)
            p = tune.tuned_project(source, source.chat or tune.WORDS[lang])
            model, tok, form = p.model, p.tokenizer, tune.PlainFormat(p.chat)
        else:
            model, tok, f = gguf_load.load(item.path)
            form = tune.FileFormat(f.meta)
        self.doing = L("Öğretmeden önce ne cevap veriyor?", "What does it answer before being taught?")
        for q in asked:
            if stopped():
                raise InterruptedError
            self.before[q] = tune.answer(model, tok, form, q, 32)
        self.doing = L("Örnekler token'lara çevriliyor", "Turning the examples into tokens")
        t = self.tuner = tune.Tuner(model, tok, pairs, form, steps, batch, lr, rank)
        self.learning = t.learning
        if stopped():
            t.stop()
        self.doing = L("İlk ölçüm yapılıyor", "Taking the first measure")

        def on_step(step, loss, _lr):
            self.doing = ""
            self.losses.append([step, loss])

        t.run(on_step, lambda *a: self.evals.append(list(a)))
        self.seconds = t.seconds
        self.doing = L("Öğrenilen değişiklik ağırlıklara ekleniyor ve yazılıyor", "Adding what was learned to the weights and writing them")
        changed = tune.merge_lora(model) if rank else []
        for q in asked:
            self.after[q] = tune.answer(model, tok, form, q, 32)
        if own:
            p.step += t.step
            p.seconds += t.seconds
            p.optimizer = None
            self.result = p.save()
        else:
            from ..core.paths import models_dir

            base = item.path.stem.split("-Q")[0].split("-F16")[0]
            target, n = models_dir() / "compoz" / f"{base}-tuned.gguf", 2
            while target.exists():
                target, n = target.with_name(f"{base}-tuned-{n}.gguf"), n + 1
            self.result = tune.write_tuned(item.path, model, changed, target)
        self.speaker = (model, tok, form)
        self.tuner = None
        return True

    def ask_more(self, question: str) -> None:
        if self.speaker:
            from ..core import tune

            def done(said: str) -> None:
                self.after[question] = said
                self.news.emit()

            Job(lambda _r, _s: tune.answer(*self.speaker, question, 40), None, done)

    def _tick(self) -> None:
        if self.tuner:
            self.seconds = self.tuner.seconds
        self.news.emit()

    def stop(self) -> None:
        if self.job:
            self.job.stop()
            if self.tuner:
                self.tuner.stop()

    def _end(self, error: str) -> None:
        self.ticker.stop()
        self.job = self.tuner = None
        self.doing = ""
        self.state.library_changed.emit()
        self.ended.emit(error)


class Download:
    def __init__(self, item: hub.HubFile):
        self.item, self.done, self.total, self.status, self.error = item, 0, item.size, "wait", ""
        self.job: Job | None = None
        self.speed, self.mark = 0.0, (0.0, 0)

    @property
    def name(self) -> str:
        return self.item.local.name


class Downloads(QObject):
    """One file at a time; the rest wait. What has arrived is kept, so a stopped download can go on."""

    changed = Signal()
    finished = Signal(object)

    def __init__(self):
        super().__init__()
        self.rows: list[Download] = []

    def add(self, item: hub.HubFile) -> None:
        old = next((d for d in self.rows if d.item.local == item.local), None)
        if old is None:
            self.rows.append(Download(item))
        elif old.status in ("stopped", "error"):
            old.status, old.error = "wait", ""
        self._next()

    def _next(self) -> None:
        if not any(d.status == "run" for d in self.rows):
            d = next((d for d in self.rows if d.status == "wait"), None)
            if d:
                d.status, d.mark = "run", (time.perf_counter(), d.done)
                d.job = Job(lambda report, stopped: self._work(d, report, stopped), lambda a, b: self._progress(d, a, b),
                            lambda _r: self._over(d, "done"), lambda e: self._over(d, "error", str(e)),
                            lambda: self._over(d, "stopped"))
        self.changed.emit()

    @staticmethod
    def _work(d: Download, report, stopped):
        last = 0.0

        def progress(done, total):
            nonlocal last
            now = time.perf_counter()
            if now - last > 0.2 or done >= (total or 0):
                last = now
                report(done, total)

        return hub.download(d.item, progress, stopped)

    def _progress(self, d: Download, done: int, total: int) -> None:
        now = time.perf_counter()
        then, was = d.mark
        if now - then > 1:
            rate = max(0.0, (done - was) / (now - then))
            d.speed = rate if not d.speed else d.speed * 0.6 + rate * 0.4
            d.mark = (now, done)
        d.done, d.total = done, total or d.total
        self.changed.emit()

    def _over(self, d: Download, status: str, error: str = "") -> None:
        d.status, d.error, d.job, d.speed = status, error, None, 0.0
        if status == "done":
            self.finished.emit(d)
        self._next()

    def stop(self, d: Download) -> None:
        if d.job:
            d.job.stop()
        elif d.status == "wait":
            d.status = "stopped"
            self.changed.emit()

    def forget(self, d: Download) -> None:
        if d in self.rows and d.status not in ("run",):
            self.rows.remove(d)
            self.changed.emit()

    @property
    def active(self) -> Download | None:
        return next((d for d in self.rows if d.status == "run"), None)


class State(QObject):
    project_changed = Signal()
    library_changed = Signal()
    runtime_changed = Signal()
    server_event = Signal(object)

    def __init__(self):
        super().__init__()
        self.runtime = Runtime()
        self.runtime.listeners.append(self.runtime_changed.emit)
        self.server = Server(self.runtime, self.server_event.emit)
        self.training, self.downloads = Training(self), Downloads()
        self.tuning = Tuning(self)
        self.downloads.finished.connect(lambda _d: self.library_changed.emit())
        self.project = Project()
        self.server_log: list[dict] = []
        self.server_event.connect(self._log)
        self.server_started = 0.0
        self.use_corpus("stories-tr" if language() == "tr" else "stories-en")

    def _log(self, event: dict) -> None:
        self.server_log = (self.server_log + [{**event, "time": time.time()}])[-500:]

    # ------------------------------------------------------------------ the model being made
    def use_corpus(self, corpus_id: str) -> None:
        c = corpus(corpus_id)
        self.use_text(c.make(), corpus_id)

    def use_text(self, text: str, name: str) -> None:
        old = self.project
        vocab = old.config.vocab_size
        cfg = ModelConfig.modern(n_kv_head=2) if not old.text else ModelConfig.from_dict(old.config.to_dict())
        cfg.vocab_size = vocab
        train = TrainConfig.from_dict(old.train.to_dict()) if old.text else TrainConfig(steps=400, eval_every=40, sample_every=40)
        self.project = Project(text=text, text_name=name, config=cfg, train=train)
        self.project_changed.emit()

    def set_tokenizer(self, tokenizer) -> None:
        self.fresh()
        self.project.tokenizer = tokenizer
        self.project.config.vocab_size = tokenizer.vocab_size
        self.project_changed.emit()

    def fresh(self) -> None:
        """The design changes; what was trained stays in the library and a new model begins here."""
        p = self.project
        if p.model is not None:
            self.project = Project(text=p.text, text_name=p.text_name, tokenizer=p.tokenizer,
                                   config=ModelConfig.from_dict(p.config.to_dict()), train=TrainConfig.from_dict(p.train.to_dict()))

    def open_project(self, project: Project) -> None:
        self.project = project
        self.project_changed.emit()

    def text_label(self) -> str:
        name = self.project.text_name
        try:
            return L(*corpus(name).name)
        except StopIteration:
            return Path(name).name or L("Kendi metnin", "Your text")

    # ------------------------------------------------------------------ ready models
    def items(self) -> list[library.Item]:
        return library.scan()

    def start_server(self) -> None:
        s = settings()
        self.server.start(s["server_port"], s["server_lan"], s["server_key"], s["server_cors"])
        self.server_started = time.time()

    def close(self) -> None:
        self.training.stop()
        self.tuning.stop()
        for d in self.downloads.rows:
            self.downloads.stop(d)
        self.server.stop()
        for job in list(Job.alive):
            job.stop()
        self.runtime.engine.stop()
