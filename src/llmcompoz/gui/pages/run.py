"""Training, writing, and looking inside."""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPen
from PySide6.QtWidgets import QComboBox, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QSizePolicy, QStackedWidget, QWidget

from ...core import deps, library
from ...core.corpora import corpus
from ...core.paths import L, human_bytes, human_count
from ...core.config import Sampling
from .. import theme
from ..widgets import (CENTER, LEFT, Bars, Canvas, card, Choice, Dial, Figure, LossChart, Notice, Sorts, button, column, hold, row,
                       say, scroll, text)
from .base import Page
from .make import train_name


def clock(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return L(f"{seconds} sn", f"{seconds} s")
    if seconds < 3600:
        return L(f"{seconds // 60} dk {seconds % 60} sn", f"{seconds // 60} min {seconds % 60} s")
    return L(f"{seconds // 3600} sa {seconds % 3600 // 60} dk", f"{seconds // 3600} h {seconds % 3600 // 60} min")


class RateCurve(Canvas):
    """The learning rate over the run: a short climb, then a long half cosine."""

    def __init__(self):
        super().__init__(38)
        self.setFixedHeight(theme.px(38))
        self.cfg, self.at = None, 0.0

    def set(self, cfg, at: float) -> None:
        self.cfg, self.at = cfg, at
        self.update()

    def draw(self, g, w, h) -> None:
        if not self.cfg:
            return
        total, warm = max(1, self.cfg.steps), min(self.cfg.warmup, self.cfg.steps)
        points = []
        for i in range(0, w + 1, 3):
            s = i / w * total
            if s < warm:
                v = s / warm
            else:
                v = self.cfg.lr_final + (1 - self.cfg.lr_final) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
            points.append(QPointF(i, 3 + (h - 6) * (1 - v)))
        g.setPen(QPen(QColor(theme.p.soft), 1.5))
        g.drawPolyline(points)
        if self.at:
            i = min(len(points) - 1, int(self.at * (len(points) - 1)))
            g.setBrush(QColor(theme.p.cyan))
            g.setPen(Qt.PenStyle.NoPen)
            g.drawEllipse(points[i], 4, 4)


class TrainingPage(Page):
    key, lessons, on_strip = "training", ["loss", "backprop", "lr", "overfit"], True

    def __init__(self, state):
        super().__init__(state)
        self.notice = self.torch_notice()
        self.chart, self.rate = LossChart(), RateCurve()
        self.story = text("", "lead")
        self.figures = {k: Figure(n, tip=t) for k, n, t in (
            ("step", L("adım", "step"), ""), ("loss", L("kayıp", "loss"), L("Gösterilmeyen metindeki şaşkınlık", "Surprise on text it was not shown")),
            ("choices", L("kararsız kaldığı seçenek", "options it wavers between"), L("Şaşkınlık (perplexity): e üzeri kayıp", "Perplexity: e to the loss")),
            ("speed", L("adım / saniye", "steps a second"), ""), ("left", L("kalan", "left"), ""))}
        self.steps = Dial(L("Adım", "Steps"), [50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 5000, 8000, 12000, 20000], 400)
        self.batch = Dial(L("Yığın", "Batch"), [4, 8, 12, 16, 24, 32, 48, 64, 96, 128], 32, L("Her adımda kaç parça okur", "Passages read at each step"))
        self.lr = Dial(L("Öğrenme hızı", "Learning rate"), [1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 3e-2, 1e-1], 1e-3, "",
                       lambda v: f"{v:g}")
        self.dropout = Dial("Dropout", [0.0, 0.05, 0.1, 0.15, 0.2, 0.3], 0.0, "", lambda v: f"{v:.0%}")
        for d in (self.steps, self.batch, self.lr, self.dropout):
            d.changed.connect(lambda _v: self._apply())
        self.start = button(L("Eğitimi başlat", "Start training"), self.toggle, "primary")
        self.name = text("", "small")
        self.problem = text("", "bad")
        self.samples = QListWidget()
        self.samples.setWordWrap(True)
        self.samples.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.samples.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.samples.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.samples.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        side = column(self.start, self.name, self.steps, self.batch, self.lr, self.rate, self.dropout, None, self.problem, spacing=11, margins=(16, 16, 16, 14))
        left = hold(side, "sheet")
        left.setFixedWidth(theme.px(250))
        above = card(self.chart, row(*self.figures.values(), None, spacing=30), self.story)
        above.layout().setStretch(0, 1)
        below = card(text(L("Aynı modelin, eğitim boyunca yazdıkları", "What the same model writes as it learns"), "head"), self.samples, spacing=6)
        below.layout().setStretch(1, 1)
        main = column(above, below, spacing=14)
        main.setStretch(0, 6)
        main.setStretch(1, 4)
        body = row(left, hold(main), spacing=14)
        body.setStretch(1, 1)
        self.frame(L("Eğitim", "Training"),
                   L("Ağ metinden rastgele parçalar okur, her yerde sıradaki token'ı tahmin eder, yanıldıkça bütün sayılarını biraz düzeltir.",
                     "The network reads random passages, guesses the next token at every place, and corrects all its numbers a little when it is wrong."),
                   self.notice, body)
        self.layout().setStretch(2, 1)
        self.count = -1
        state.project_changed.connect(self.show_project)
        state.training.news.connect(self.show_news)
        state.training.ended.connect(self._ended)
        self.show_project()

    def enter(self) -> None:
        self.notice.setVisible(not deps.has_torch())
        self.show_project()

    def _apply(self) -> None:
        t = self.state.project.train
        t.steps, t.batch_size, t.lr = self.steps.value, self.batch.value, self.lr.value
        t.warmup = max(5, min(200, t.steps // 10))
        t.eval_every = t.sample_every = max(10, t.steps // 10)
        self.state.project.config.dropout = self.dropout.value
        if self.state.project.model is not None:
            for m in self.state.project.model.modules():
                if type(m).__name__ == "Dropout":
                    m.p = self.dropout.value
        self.show_news()
        self.notes_changed.emit()

    def toggle(self) -> None:
        if self.state.training.running:
            self.start.setEnabled(False)
            return self.state.training.stop()
        self.begin()

    def begin(self) -> None:
        say(self.problem, "")
        if not self.need_torch():
            return
        p = self.state.project
        wrong = p.config.problem()
        if wrong:
            return say(self.problem, L(*wrong))
        if not p.text:
            return self.go.emit("text")
        if p.tokenizer is None:                           # straight here without the tokens page: use the text's own advice
            from ...core.tokenizer import train_tokenizer

            try:
                c = corpus(p.text_name)
                kind, size = c.tokenizer, c.vocab
            except StopIteration:
                kind, size = "bpe", 512
            self.start.setEnabled(False)
            self.story.setText(L("Önce tokenizer eğitiliyor.", "First the tokenizer is trained."))
            words = p.text
            self.work(lambda r, s: train_tokenizer(kind, words, size), None, lambda t: (self.state.set_tokenizer(t), self.begin()),
                      lambda e: say(self.problem, str(e)))
            return
        self._apply()
        self.state.training.start(p)

    def show_project(self) -> None:
        t, c = self.state.project.train, self.state.project.config
        self.steps.set(t.steps), self.batch.set(t.batch_size), self.lr.set(t.lr), self.dropout.set(c.dropout)
        self.count = -1
        self.show_news()

    def show_news(self) -> None:
        p, run = self.state.project, self.state.training
        busy = run.running
        for d in (self.steps, self.batch, self.lr, self.dropout):
            d.setEnabled(not busy)
        self.start.setEnabled(not (busy and run.job.stopping.is_set()))
        self.start.setText(L("Durdur", "Stop") if busy else L("Eğitime devam et", "Go on training") if p.model is not None and p.step else
                           L("Eğitimi başlat", "Start training"))
        self.name.setText(p.name and L(f"Kayıtlı: {p.name}", f"Saved: {p.name}") or
                          L("Bitince ya da durdurunca kendiliğinden kaydedilir.", "Saved by itself when it ends or is stopped."))
        if not self.isVisible():
            return
        step = p.losses[-1][0] if p.losses else 0
        last = run.target if busy else step or p.train.steps
        vocab = p.config.vocab_size
        self.chart.set(p.losses, list(p.evals), vocab if p.tokenizer else 0, last)
        self.rate.set(p.train, (step - run.first) / max(1, run.target - run.first) if busy else 0)
        f = self.figures
        f["step"].set(f"{step}" + (f" / {run.target}" if busy else ""))
        value = next((v for v in (p.evals[-1][2], p.evals[-1][1]) if v is not None), None) if p.evals else None
        f["loss"].set(f"{value:.3f}" if value is not None else "–")
        f["choices"].set(f"{math.exp(min(value, 20)):.1f}" if value is not None else "–")
        f["speed"].set(f"{run.speed:.1f}" if busy and run.speed else "–")
        f["left"].set(clock((run.target - step) / run.speed) if busy and run.speed else (clock(p.seconds) if p.seconds else "–"))
        f["left"].label.setText(L("kalan", "left") if busy or not p.seconds else L("sürdü", "taken"))
        self.story.setText(run.doing or self._tell(value, vocab, step, busy))
        if self.count != len(p.samples):
            self.count = len(p.samples)
            self.samples.clear()
            for s, words in reversed(p.samples):
                item = QListWidgetItem(f"{s:>6}  " + (words.strip().replace("\n", " ⏎ ") or L("(boş)", "(empty)")))
                item.setFont(theme.mono(9.5))
                self.samples.addItem(item)

    def _tell(self, value, vocab: int, step: int, busy: bool) -> str:
        """What is going on, in a sentence."""
        p = self.state.project
        if busy and value is None:
            return L("Hiçbir şey bilmeden ne kadar şaşırıyor, önce o ölçülüyor.", "First comes how surprised it is while it knows nothing.")
        if value is None or not p.losses:
            return L("Başlatınca her adım burada görünür. Kesik çizgi, hiçbir şey bilmeyen bir modelin kaybıdır.",
                     "Every step appears here once you start. The dashed line is the loss of a model that knows nothing.")
        share = value / math.log(max(2, vocab))
        lows = [e[2] for e in p.evals if e[2] is not None]
        if len(lows) > 3 and lows[-1] > min(lows) * 1.05 and p.evals[-1][1] < lows[-1] * 0.9:
            return L("İki çizgi ayrılıyor: model metni ezberlemeye başladı. Daha çok metin ver, ağı küçült ya da burada dur.",
                     "The two lines are parting: the model has begun to memorise. Give it more text, make it smaller, or stop here.")
        if share > 0.85:
            return L("Henüz rastgele yazıyor. İlk öğreneceği şey hangi parçaların sık geçtiği.", "It still writes at random. The first thing it will learn is which pieces are common.")
        if share > 0.5:
            return L("Sık parçaları öğrendi; şimdi hangisinin hangisinden sonra geldiğini öğreniyor.", "It knows the common pieces and is learning which follows which.")
        if share > 0.25:
            return L("Kelimeler oluştu. Sıra cümle kalıplarında.", "Words have formed. Sentence patterns are next.")
        return L("Cümle kalıplarını tutturuyor. " + ("Kaybın düşüşü yavaşladıysa durdurabilirsin." if busy else "Yazdır sayfasında dene."),
                 "It gets the sentence patterns right. " + ("If the fall has slowed you can stop." if busy else "Try it on the Write page."))

    def _ended(self, error: str) -> None:
        say(self.problem, error)
        self.show_project()

    def code(self):
        p = self.state.project
        c, t = p.config, p.train
        classic = " --classic" if c.family == "gpt2" else ""
        return [(L("Terminalde", "In the terminal"),
                 f"llmcompoz train {train_name(p)} --steps {t.steps} --batch {t.batch_size} --lr {t.lr:g} --layers {c.n_layer} "
                 f"--heads {c.n_head} --kv-heads {c.kv_heads} --width {c.n_embd} --context {c.block_size}{classic}"),
                (L("Döngünün özü, PyTorch ile", "The heart of the loop, in PyTorch"),
                 "for step in range(" + str(t.steps) + "):\n    x, y = get_batch(data, " + f"{c.block_size}, {t.batch_size}" + ")\n"
                 "    _, loss = model(x, y)\n    opt.zero_grad()\n    loss.backward()\n    clip_grad_norm_(model.parameters(), 1.0)\n    opt.step()")]


# ------------------------------------------------------------------ writing
class SamplingDials(QWidget):
    changed = Signal()

    def __init__(self, s: Sampling, own: bool = True):
        super().__init__()
        self.temperature = Dial(L("Sıcaklık", "Temperature"), [round(i * 0.05, 2) for i in range(41)], s.temperature,
                                L("Düşük: tekdüze. Yüksek: sürprizli.", "Low: predictable. High: surprising."), lambda v: f"{v:.2f}")
        self.top_p = Dial("Top-p", [round(i * 0.05, 2) for i in range(1, 21)], s.top_p, "", lambda v: f"{v:.2f}")
        self.top_k = Dial("Top-k", [0, 1, 2, 3, 5, 10, 20, 40, 64, 100, 200], s.top_k, "", lambda v: str(v) if v else L("hepsi", "all"))
        self.min_p = Dial("Min-p", [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3], s.min_p, "", lambda v: f"{v:g}" if v else L("kapalı", "off"))
        self.repeat = Dial(L("Tekrar cezası", "Repeat penalty"), [1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5], s.repeat_penalty, "", lambda v: f"{v:g}" if v > 1 else L("kapalı", "off"))
        self.length = Dial(L("En çok token", "Most tokens"), [20, 50, 100, 200, 300, 500, 800] if own else [128, 256, 512, 1024, 2048, 4096, 8192, 16384], s.max_tokens)
        dials = (self.temperature, self.top_p, self.top_k, self.min_p, self.repeat, self.length)
        for d in dials:
            d.changed.connect(lambda _v: self.changed.emit())
        self.setLayout(column(*dials, spacing=9))

    def value(self) -> Sampling:
        return Sampling(self.temperature.value, self.top_k.value, self.top_p.value, self.min_p.value, self.repeat.value, self.length.value)


class WritePage(Page):
    key, lessons, on_strip = "write", ["sampling", "cache", "instruct"], True

    def __init__(self, state):
        super().__init__(state)
        self.empty = Notice()
        self.prompt = QPlainTextEdit()
        self.prompt.setFixedHeight(theme.px(74))
        self.prompt.setPlaceholderText(L("Nasıl başlasın? Boş bırakırsan kendi başlar.", "How should it begin? Leave it empty and it starts by itself."))
        self.prompt.textChanged.connect(lambda: self.pause.start())
        self.pause = QTimer(self, singleShot=True, interval=250)
        self.pause.timeout.connect(self._look)
        self.dials = SamplingDials(Sampling())
        self.dials.changed.connect(lambda: (self._odds(), self.notes_changed.emit()))
        self.run = button(L("Yazdır", "Write"), self.toggle, "primary")
        self.sorts = Sorts(ids=False, selectable=True)
        self.sorts.clicked.connect(self._explain)
        self.sorts.message = L("Yazdıkça token'lar burada dizilir. Birine tıkla, yerine ne gelebilirdi gör.",
                               "Tokens are set here as they are written. Click one to see what could have stood in its place.")
        self.bars, self.which = Bars(10), text("", "head")
        self.why, self.stats = text("", "small"), text("", "small")
        left = card(self.dials)
        left.setFixedWidth(theme.px(228))
        centre = column(self.prompt, row(self.run, button(L("Temizle", "Clear"), self._clear), None, spacing=10), self.stats, scroll(self.sorts), spacing=10)
        centre.setStretch(3, 1)
        right = hold(column(card(self.which, self.why, self.bars, spacing=8), None))
        right.setFixedWidth(theme.px(268))
        centre.setContentsMargins(16, 14, 16, 14)
        body = row(column(left, None), hold(centre, "sheet"), right, spacing=14)
        body.setStretch(1, 1)
        self.frame(L("Yazdır", "Write"),
                   L("Model her adımda olasılık dağıtır, zar atılır, seçilen token metne eklenir. Ayarlar yalnızca zarı değiştirir, modeli değil.",
                     "At each step the model gives out odds, a die is thrown and the chosen token joins the text. The dials change the die, not the model."),
                   self.empty, body)
        self.layout().setStretch(2, 1)
        self.steps, self.logits, self.job, self.shown = [], None, None, None
        self.redraw = QTimer(self, interval=60)
        self.redraw.timeout.connect(self._draw)
        state.project_changed.connect(self.show_project)
        state.training.ended.connect(lambda _e: self.show_project())

    def enter(self) -> None:
        self.show_project()

    def show_project(self) -> None:
        p, busy = self.state.project, self.state.training.running
        ready = p.trained and not busy
        self.run.setEnabled(ready)
        self.empty.setVisible(not ready)
        if busy:
            self.empty.offer(L("Eğitim sürüyor; bitince ya da durdurunca burada yazdırabilirsin.", "Training is under way; you can write here when it ends or is stopped."),
                             L("Eğitime bak", "See the training"), lambda: self.go.emit("training"))
        elif not ready:
            self.empty.offer(L("Yazacak bir model yok. Önce eğit ya da kitaplıktan bir modelini aç.", "There is no model to write with. Train one first, or open one of yours from the library."),
                             L("Eğitime git", "Go to training"), lambda: self.go.emit("training"))
        if ready and self.shown is not p.model:
            self.shown = p.model
            self._clear()
            try:
                self.prompt.setPlainText(corpus(p.text_name).prompt)
            except StopIteration:
                self.prompt.setPlainText("")
            self._look()

    def _look(self) -> None:
        """The odds of the very next token, before any die is thrown."""
        p = self.state.project
        if not p.trained or self.state.training.running or self.job:
            return
        import torch

        ids = p.tokenizer.encode(self.prompt.toPlainText())[-p.config.block_size:] or [p.tokenizer.eot_id or 0]
        with torch.no_grad():
            self.logits = p.model(torch.tensor([ids]))[0, -1]
        self.sorts.selected = -1
        self.sorts.update()
        self._odds()
        self.notes_changed.emit()

    def _odds(self) -> None:
        if self.logits is None or self.sorts.selected >= 0:
            return
        from ...core.sampler import shape_odds

        odds = shape_odds(self.logits, self.dials.value())
        best = odds.topk(min(10, odds.numel()))
        tok = self.state.project.tokenizer
        self.which.setText(L("Sıradaki token", "The next token"))
        self.bars.set([(tok.label(int(i)), float(v)) for v, i in zip(best.values, best.indices) if v > 0])
        left = int((odds > 0).sum())
        self.why.setText(L(f"Bu ayarlarla zar {left} token arasında atılıyor.", f"With these settings the die is thrown among {left} tokens."))

    def toggle(self) -> None:
        if self.job:
            self.job.stop()
            return
        from ...core.sampler import generate

        p, s, prompt = self.state.project, self.dials.value(), self.prompt.toPlainText()
        self.steps, self.sorts.selected = [], -1
        self.run.setText(L("Durdur", "Stop"))
        self.stats.setText("")
        self.begun = time.perf_counter()
        steps = self.steps

        def work(_report, stopped):
            for step in generate(p.model, p.tokenizer, prompt, s, stopped):
                steps.append(step)
            return True

        self.job = self.work(work, None, lambda _r: self._over(), lambda e: (self._over(), self.stats.setText(str(e))), self._over)
        self.redraw.start()

    def _over(self) -> None:
        self.redraw.stop()
        self.job = None
        self._draw()
        self.run.setText(L("Yeniden yazdır", "Write again"))
        spent = time.perf_counter() - self.begun
        self.stats.setText(L(f"{len(self.steps)} token, saniyede {len(self.steps) / max(spent, 1e-6):.0f}",
                             f"{len(self.steps)} tokens, {len(self.steps) / max(spent, 1e-6):.0f} a second"))

    def _draw(self) -> None:
        tok = self.state.project.tokenizer
        if tok:
            steps = list(self.steps)
            self.sorts.set([(tok.label(s.token), s.token) for s in steps], [min(1.0, -math.log(max(s.prob, 1e-6)) / 5) for s in steps], theme.p.magenta)
            if not self.job:
                self.why.setText(L("Pembe: modelin emin olmadığı yerler.", "Pink: where the model was unsure.") if steps else self.why.text())

    def _clear(self) -> None:
        if not self.job:
            self.steps = []
            self.sorts.selected = -1
            self.sorts.set([])
            self.stats.setText("")
            self.run.setText(L("Yazdır", "Write"))
            self._look()

    def _explain(self, i: int) -> None:
        if i >= len(self.steps):
            return
        step, tok = self.steps[i], self.state.project.tokenizer
        self.which.setText(L(f"{i + 1}. token: “{tok.label(step.token)}”", f"Token {i + 1}: “{tok.label(step.token)}”"))
        self.bars.set([(tok.label(t), v) for t, v in step.top], tok.label(step.token))
        self.why.setText(L("Bu ayarlarla başka seçenek kalmamıştı.", "With these settings there was no other choice.") if len(step.top) < 2 else
                         L(f"Zar %{step.prob * 100:.1f} olasılıkla bunu seçti. Listedekiler de gelebilirdi.",
                           f"The die chose it with a chance of {step.prob * 100:.1f}%. Any of those listed could have come."))

    def code(self):
        p, s = self.state.project, self.dials.value()
        name = f"compoz/{p.folder.name}" if p.folder else "compoz/model"
        prompt = self.prompt.toPlainText()[:40].replace("\n", " ")
        return [(L("Terminalde", "In the terminal"), f'llmcompoz generate {name} "{prompt}" --temp {s.temperature:g} --top-p {s.top_p:g} --tokens {s.max_tokens}'),
                (L("Python'da", "In Python"), "from llmcompoz.core import library, project, sampler\n\n"
                 f"p = project.Project.load(library.find(\"{name}\").path)\ns = sampler.Sampling(temperature={s.temperature:g}, top_p={s.top_p:g})\n"
                 f"print(sampler.generate_text(p.model, p.tokenizer, \"{prompt}\", s))")]


# ------------------------------------------------------------------ looking inside
class Heat(Canvas):
    """Who looks at whom: each row is a token, each column one it may look at."""

    over = Signal(int, int)

    def __init__(self):
        super().__init__(240)
        self.data, self.labels, self.cell = None, [], (-1, -1)
        self.setMouseTracking(True)

    def set(self, data, labels: list[str]) -> None:
        self.data, self.labels = data, labels
        self.update()

    def _geometry(self):
        n = len(self.labels)
        left, top = theme.px(84), theme.px(74)
        size = max(4.0, min((self.width() - left - 4) / n, (self.height() - top - 4) / n, theme.px(46)))
        return n, left, top, size

    def draw(self, g, w, h) -> None:
        if self.data is None:
            return
        n, left, top, size = self._geometry()
        f = theme.mono(min(9.5, max(6, size * 0.55)))
        for r in range(n):
            for c in range(n):
                box = QRectF(left + c * size, top + r * size, size - 1, size - 1)
                if c > r:
                    g.fillRect(box, theme.color(theme.p.rule, 0.35))
                    continue
                v = float(self.data[r][c])
                g.fillRect(box, theme.mix(theme.p.field, theme.p.cyan, v ** 0.6))
                if size > theme.px(34):
                    self.write(g, box, f"{v:.2f}".lstrip("0"), theme.on(theme.mix(theme.p.sheet, theme.p.cyan, v ** 0.6)), theme.mono(8), CENTER)
        for i, label in enumerate(self.labels):
            here_r, here_c = i == self.cell[0], i == self.cell[1]
            self.write(g, QRectF(0, top + i * size, left - 7, size), label[-10:], theme.p.ink if here_r else theme.p.soft, f,
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            g.save()
            g.translate(left + i * size + size / 2, top - 6)
            g.rotate(-60)
            self.write(g, QRectF(0, -8, theme.px(90), 16), label[:10], theme.p.ink if here_c else theme.p.soft, f, LEFT)
            g.restore()
        r, c = self.cell
        if 0 <= c <= r < n:
            g.setPen(QPen(QColor(theme.p.magenta), 2))
            g.setBrush(Qt.BrushStyle.NoBrush)
            g.drawRect(QRectF(left + c * size - 0.5, top + r * size - 0.5, size, size))

    def mouseMoveEvent(self, event) -> None:
        if self.data is None:
            return
        n, left, top, size = self._geometry()
        c, r = int((event.position().x() - left) // size), int((event.position().y() - top) // size)
        cell = (r, c) if 0 <= c <= r < n else (-1, -1)
        if cell != self.cell:
            self.cell = cell
            self.over.emit(*cell)
            self.update()


class HeadGrid(Canvas):
    """All heads of a layer at once, small; click one to see it large."""

    picked = Signal(int)

    def __init__(self):
        super().__init__(60)
        self.data, self.head = None, 0
        self.setFixedHeight(theme.px(66))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set(self, data, head: int) -> None:
        self.data, self.head = data, head
        self.images = []
        low, high = QColor(theme.p.field), QColor(theme.p.cyan)
        import numpy as np

        for a in data:
            v = np.clip(a, 0, 1)[..., None] ** 0.6
            rgb = np.array([low.red(), low.green(), low.blue()]) * (1 - v) + np.array([high.red(), high.green(), high.blue()]) * v
            rgb = np.ascontiguousarray(rgb.astype("uint8"))
            self.images.append(QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy())
        self.update()

    def _size(self) -> float:
        return min(theme.px(62), self.width() / max(1, len(self.data)) - 4)

    def draw(self, g, w, h) -> None:
        if self.data is None:
            return
        size = self._size()
        g.setRenderHint(g.RenderHint.SmoothPixmapTransform, False)
        for i, im in enumerate(self.images):
            box = QRectF(i * (size + 4) + 1.5, 1.5, size, size)
            g.drawImage(box, im)
            g.setPen(QPen(QColor(theme.p.magenta if i == self.head else theme.p.rule), 2.5 if i == self.head else 1))
            g.drawRect(box)

    def mousePressEvent(self, event) -> None:
        if self.data is not None:
            i = int(event.position().x() // (self._size() + 4))
            if i < len(self.data):
                self.picked.emit(i)


class Lens(Canvas):
    """What each layer would write next if it were the last one. Up is deeper."""

    clicked = Signal(int)

    def __init__(self):
        super().__init__(200)
        self.xray, self.place = None, -1

    def set(self, xray) -> None:
        self.xray, self.place = xray, len(xray.labels) - 1
        self.setMinimumHeight(theme.px(19) * (len(xray.lens) + 2))
        self.setMinimumWidth(theme.px(70) + len(xray.labels) * theme.px(62))
        self.update()

    def draw(self, g, w, h) -> None:
        if not self.xray:
            return
        x, n = self.xray, len(self.xray.labels)
        left, line = theme.px(66), theme.px(19)
        step = min(theme.px(110), (w - left) / n)
        layers = len(x.lens)
        for t, label in enumerate(x.labels):
            self.write(g, QRectF(left + t * step, (layers + .15) * line, step - 3, line), label, None, theme.mono(9, True), CENTER)
        for row_, layer in enumerate(reversed(x.lens)):
            index = layers - 1 - row_
            name = L("giriş", "input") if index == 0 else L(f"katman {index}", f"layer {index}")
            self.write(g, QRectF(0, row_ * line, left - 8, line), name, theme.p.soft, theme.font(8.5), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for t in range(n):
                label, share = layer[t][0]
                face = theme.mix(theme.p.field, theme.p.cyan, share ** 0.7)
                box = QRectF(left + t * step, row_ * line, step - 2, line - 2)
                g.fillRect(box, face)
                self.write(g, box, label[:9], theme.on(face), theme.mono(8), CENTER)


class XrayPage(Page):
    key, lessons = "xray", ["lens", "attention", "embedding"]

    def __init__(self, state):
        super().__init__(state)
        self.notice = self.torch_notice()
        self.source = QComboBox()
        self.source.setMinimumWidth(theme.px(290))
        self.source.activated.connect(lambda _i: self.look())
        self.line = QLineEdit()
        self.line.setFont(theme.mono(11))
        self.line.setMaxLength(300)
        self.line.returnPressed.connect(self.look)
        self.button = button(L("Bak", "Look"), self.look, "primary")
        self.said = text("", "small")
        self.view = Choice([("attention", L("Kim kime bakıyor", "Who looks at whom")), ("lens", L("Katman katman", "Layer by layer")),
                            ("surprise", L("Şaşkınlık", "Surprise")), ("near", L("Komşular", "Neighbours"))], kind="tab")
        self.view.changed.connect(self._view)
        self.stack = QStackedWidget()
        self.stack.setObjectName("plain")
        # attention
        self.layer = Dial(L("Katman", "Layer"), [1], 1)
        self.layer.changed.connect(lambda _v: self._attention())
        self.grid, self.heat, self.reading = HeadGrid(), Heat(), text("", "soft")
        self.grid.picked.connect(self._head)
        self.heat.over.connect(self._hover)
        self.heat.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        side = hold(column(self.layer, text(L("Kafalar. Birine tıkla.", "Heads. Click one."), "small"), self.reading, None, spacing=10))
        side.setFixedWidth(theme.px(220))
        first = column(self.grid, self.heat, spacing=8)
        first.setStretch(1, 1)
        one = row(side, hold(first), spacing=18)
        one.setStretch(1, 1)
        self.stack.addWidget(hold(one))
        self.lens = Lens()
        area = scroll(self.lens)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        two = column(text(L("Her satır bir katman, en üstte son katman. Kutuda, model o katmanda dursaydı sıradaki token için ne yazardı.",
                            "Each row is a layer, the last on top. In the box: what the model would write next if it stopped at that layer."), "soft"), area, spacing=10)
        two.setStretch(1, 1)
        self.stack.addWidget(hold(two))
        self.sorts, self.after, self.where = Sorts(selectable=True), Bars(10), text("", "head")
        self.sorts.clicked.connect(self._place)
        self.stack.addWidget(hold(column(text(L("Pembe koyulaştıkça token modeli şaşırtmış. Birine tıkla, orada ne beklediğini gör.",
                                                "The deeper the pink, the more the token surprised the model. Click one to see what it expected there."), "soft"),
                                         self.sorts, self.where, self.after, None, spacing=12)))
        self.tokens, self.near, self.near_of = Sorts(selectable=True), Bars(12, theme.p.yellow), text("", "head")
        self.tokens.clicked.connect(self._near)
        self.stack.addWidget(hold(column(text(L("Bir token'a tıkla: token tablosunda aynı yöne bakan satırlar, yani modelin birbirine yakın gördüğü parçalar.",
                                                "Click a token: the rows of the token table that point the same way, the pieces the model holds to be alike."), "soft"),
                                         self.tokens, self.near_of, self.near, None, spacing=12)))
        body = row(self.source, self.line, self.button, spacing=10)
        body.setStretch(1, 1)
        inside = card(self.view, self.stack, spacing=12)
        inside.layout().setStretch(1, 1)
        self.frame(L("Röntgen", "X-ray"),
                   L("Bir modelin içini aç: kendi eğittiğin ya da indirdiğin. İndirilen dosya bu programın kendi transformer'ına dökülür ve orada çalışır.",
                     "Open a model up: one you trained or one you downloaded. A downloaded file is poured into this program's own transformer and runs there."),
                   self.notice, body, self.said, inside, spacing=11)
        self.layout().setStretch(4, 1)
        self.xray = self.model = self.tokenizer = None
        self.name, self.head, self.job, self.held = "", 0, None, (None, None)
        self.items: dict[str, library.Item] = {}
        state.library_changed.connect(lambda: self.isVisible() and self._fill())
        self._fill()

    def enter(self) -> None:
        self.notice.setVisible(not deps.has_torch())
        self._fill()
        if self.xray is None and deps.has_torch():
            if not self.line.text():
                self.line.setText(self._example())
            self.look()

    def open(self, item: library.Item) -> None:
        self._fill()
        self.source.setCurrentIndex(max(0, self.source.findData(item.id)))
        self.line.setText(self._example())
        self.line.setCursorPosition(0)
        self.look()

    def _example(self) -> str:
        key = self.source.currentData()
        p = self.items[key].project if key in self.items and self.items[key].kind == "own" else None
        name = p["text_name"] if p else self.state.project.text_name if key == "" else ""
        examples = {"names": self._first_line(), "stories-tr": "Bir gün Elif parkta bir kedi buldu.", "stories-en": "One day, Lily found a cat in the park.",
                    "sums": "27+58=85", "shakespeare": "ROMEO:\nWhat light is this?"}
        if name in examples:
            return examples[name]
        if key and not p:
            return "The capital of France is Paris, and the capital of Turkey is"
        try:                                              # a model of the person's own text: its first words
            words = open(self.items[key].path / "corpus.txt", encoding="utf-8").read(300) if p else self.state.project.text[:300]
        except OSError:
            words = ""
        return " ".join(words.replace("<|endoftext|>", " ").split())[:60]

    @staticmethod
    def _first_line() -> str:
        return corpus("names").make().split("<|endoftext|>")[0].strip().split("\n")[0]

    def _fill(self) -> None:
        from ...core.gguf import OPENABLE

        before = self.source.currentData()
        self.source.clear()
        if self.state.project.trained:
            self.source.addItem(L(f"Şu anki: {self.state.project.name or 'model'}", f"Current: {self.state.project.name or 'model'}"), "")
        self.items = {}
        for item in self.state.items():
            if item.kind == "own" and item.path == self.state.project.folder:
                continue
            if item.kind == "own" or item.info and item.info.arch in OPENABLE and item.info.n_params < 4e9:
                self.items[item.id] = item
                self.source.addItem(item.name + (f"  ({human_count(item.params)})" if item.params else ""), item.id)
        at = self.source.findData(before)
        if at >= 0:
            self.source.setCurrentIndex(at)
        if not self.source.count():
            self.said.setText(L("Bakılacak model yok. Bir model eğit ya da Keşfet sayfasından küçük bir model indir (SmolLM2 135M ideal).",
                                "There is no model to look at. Train one, or download a small one on the Discover page (SmolLM2 135M is ideal)."))
        self.button.setEnabled(self.source.count() > 0)

    def look(self) -> None:
        if self.job or not self.source.count():
            return
        if not self.need_torch():
            return
        key, words = self.source.currentData(), self.line.text() or self._example()
        if not words:
            return self.said.setText(L("Bakılacak bir cümle yaz.", "Type a sentence to look at."))
        if key == "" and self.state.training.running:
            return self.said.setText(L("Bu model eğitiliyor; bitince bakabilirsin.", "This model is being trained; look when it ends."))
        item = self.items.get(key)
        if item and item.kind == "gguf":
            from ...core.machine import memory

            need = item.info.n_params * 4
            if need > memory()[1] * 0.95:
                return self.said.setText(L(f"Bu modeli açmak {human_bytes(need)} boş bellek ister; daha küçük bir model seç.",
                                           f"Opening this model takes {human_bytes(need)} of free memory; choose a smaller one."))
        held, project = self.held, self.state.project
        self.button.setEnabled(False)
        self.said.setText(L("Model açılıyor", "Opening the model"))

        def work(_report, _stopped):
            from ...core import gguf_load, xray
            from ...core.project import Project

            if key == "":
                model, tok = project.model, project.tokenizer
            elif held[0] == key:
                model, tok = held[1]
            elif item.kind == "own":
                p = Project.load(item.path)
                model, tok = p.model, p.tokenizer
            else:
                model, tok, _f = gguf_load.load(item.path)
            return key, model, tok, xray.look(model, tok, words)

        self.job = self.work(work, None, self._seen, self._failed)

    def _failed(self, error) -> None:
        self.job = None
        self.button.setEnabled(True)
        self.said.setText(str(error))

    def _seen(self, result) -> None:
        key, self.model, self.tokenizer, x = result
        self.held = (key, (self.model, self.tokenizer)) if key else (None, None)
        self.job = None
        self.button.setEnabled(True)
        c = self.model.cfg
        self.said.setText(L(f"{human_count(c.n_params())} parametre, {c.n_layer} katman, {c.n_head} kafa, genişlik {c.n_embd}. {len(x.ids)} token.",
                            f"{human_count(c.n_params())} parameters, {c.n_layer} layers, {c.n_head} heads, width {c.n_embd}. {len(x.ids)} tokens."))
        self.xray = x
        self.layer.steps = list(range(1, c.n_layer + 1))
        self.layer.slider.setRange(0, c.n_layer - 1)
        self.layer.set(min(self.layer.value if self.layer.slider.value() else c.n_layer // 2 + 1, c.n_layer))
        self.head = min(self.head, c.n_head - 1)
        self._attention()
        self.lens.set(x)
        pieces = list(zip(x.labels, x.ids))
        self.sorts.set(pieces, [0.0 if v is None else min(1.0, v / 9) for v in x.loss], theme.p.magenta)
        self.sorts.choose(min(len(pieces) - 1, len(pieces) // 2))
        self.tokens.set(pieces)
        self.tokens.choose(max(range(len(pieces)), key=lambda i: len(pieces[i][0])))
        self.notes_changed.emit()

    def _view(self, key: str) -> None:
        order = ["attention", "lens", "surprise", "near"]
        self.stack.setCurrentIndex(order.index(key))
        self.lessons = {"attention": ["attention", "gqa"], "lens": ["lens", "residual"], "surprise": ["loss"], "near": ["embedding"]}[key]
        self.notes_changed.emit()

    def _attention(self) -> None:
        if self.xray:
            data = self.xray.attention[self.layer.value - 1]
            self.head = min(self.head, len(data) - 1)
            self.grid.set(data, self.head)
            self.heat.set(data[self.head], self.xray.labels)
            self._hover(-1, -1)

    def _head(self, i: int) -> None:
        self.head = i
        self._attention()

    def _hover(self, r: int, c: int) -> None:
        data, labels = self.xray.attention[self.layer.value - 1][self.head], self.xray.labels
        if r < 0:
            n = len(labels)
            habits = {L("bir önceki token'a", "the previous token"): sum(float(data[i][i - 1]) for i in range(1, n)) / max(1, n - 1),
                      L("kendine", "itself"): sum(float(data[i][i]) for i in range(1, n)) / max(1, n - 1),
                      L("ilk token'a", "the first token"): sum(float(data[i][0]) for i in range(1, n)) / max(1, n - 1)}
            name, share = max(habits.items(), key=lambda x: x[1])
            self.reading.setText(L(f"{self.head + 1}. kafa ortalama %{share * 100:.0f} ağırlıkla {name} bakıyor." if share > 0.3 else
                                   f"{self.head + 1}. kafa bakışını dağıtıyor; belirgin bir alışkanlığı yok.",
                                   f"Head {self.head + 1} gives {share * 100:.0f}% of its look to {name} on average." if share > 0.3 else
                                   f"Head {self.head + 1} spreads its look; it has no clear habit."))
        else:
            self.reading.setText(L(f"“{labels[r]}”, bakışının %{float(data[r][c]) * 100:.0f} kadarını “{labels[c]}” parçasına veriyor.",
                                   f"“{labels[r]}” gives {float(data[r][c]) * 100:.0f}% of its look to “{labels[c]}”."))

    def _place(self, i: int) -> None:
        x = self.xray
        self.where.setText(L(f"“{x.labels[i]}” sonrasında ne bekliyordu?", f"What did it expect after “{x.labels[i]}”?"))
        self.after.set(x.final[i], x.labels[i + 1] if i + 1 < len(x.labels) else "")

    def _near(self, i: int) -> None:
        from ...core.xray import neighbours

        self.near_of.setText(L(f"“{self.xray.labels[i]}” parçasına en yakınlar", f"Nearest to “{self.xray.labels[i]}”"))
        self.near.set([(a, max(0.0, v)) for a, v in neighbours(self.model, self.tokenizer, self.xray.ids[i], 12)])

    def code(self):
        key = self.source.currentData()
        item = self.items.get(key)
        if item and item.kind == "gguf":
            first = f"from llmcompoz.core import gguf_load, library, xray\n\nmodel, tok, _ = gguf_load.load(library.find(\"{item.id}\").path)\n"
        else:
            name = item.id if item else f"compoz/{self.state.project.folder.name}" if self.state.project.folder else "compoz/model"
            first = f"from llmcompoz.core import library, project, xray\n\np = project.Project.load(library.find(\"{name}\").path)\nmodel, tok = p.model, p.tokenizer\n"
        return [(L("Python'da", "In Python"), first + f"x = xray.look(model, tok, \"{self.line.text()[:40]}\")\nprint(x.attention[0].shape)   # {L('kafa, token, token', 'heads, tokens, tokens')}\nprint(x.lens[-1][-1])")]


__all__ = ["TrainingPage", "WritePage", "XrayPage", "SamplingDials", "clock"]
