"""Teaching a finished model to answer, or to answer your way."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QHeaderView, QLineEdit, QPlainTextEdit, QTableWidget, QTableWidgetItem

from ...core import deps, library, qa
from ...core.gguf import OPENABLE
from ...core.paths import L, human_bytes, human_count, language
from .. import theme
from ..dialogs import tell
from ..widgets import Choice, Dial, Figure, LossChart, button, card, column, hold, row, say, text
from .base import Page
from .run import clock


class TunePage(Page):
    key, lessons = "tune", ["instruct", "lora"]
    chat = Signal(object)

    def __init__(self, state):
        super().__init__(state)
        self.run = state.tuning
        self.notice = self.torch_notice()
        self.model = QComboBox()
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.activated.connect(lambda _i: self._picked())
        self.about = text("", "small")
        self.method = Choice([("whole", L("Bütün ağ", "The whole network")), ("lora", "LoRA")])
        self.method.changed.connect(lambda _v: self._method())
        self.rank = Dial(L("LoRA derecesi", "LoRA rank"), [2, 4, 8, 16, 32, 64], 8, L("Büyüdükçe daha çok şey öğrenir, daha çok yer tutar", "Higher learns more and takes more room"))
        self.steps = Dial(L("Adım", "Steps"), [20, 40, 60, 100, 150, 200, 300, 400, 600, 800, 1200, 2000], 400)
        self.batch = Dial(L("Yığın", "Batch"), [1, 2, 4, 8, 16, 32], 16)
        self.lr = Dial(L("Öğrenme hızı", "Learning rate"), [1e-5, 3e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3], 1e-3, "", lambda v: f"{v:g}")
        for d in (self.rank, self.steps, self.batch, self.lr):
            d.changed.connect(lambda _v: self.notes_changed.emit())
        self.start = button(L("Öğret", "Teach"), self.toggle, "primary")
        self.problem = text("", "bad")
        left = card(text(L("Hangi model?", "Which model?"), "head"), self.model, self.about, self.method, self.rank, self.steps, self.batch, self.lr, self.start,
                    self.problem, None, spacing=10)
        left.setFixedWidth(theme.px(256))

        self.words = QPlainTextEdit()
        self.words.setFont(theme.mono(9.5))
        self.words.setPlaceholderText(L("Soru: …\nCevap: …", "Question: …\nAnswer: …"))
        self.pause = QTimer(self, singleShot=True, interval=400)
        self.pause.timeout.connect(self._count)
        self.words.textChanged.connect(lambda: self.pause.start())
        self.count = text("", "small", False)
        pairs = card(row(text(L("Sorular ve cevaplar", "Questions and answers"), "head", False), None, self.count),
                     self.words, row(button(L("Hazır set", "Ready set"), self._ready), button(L("Dosyadan aç…", "Open a file…"), self._open), None), spacing=8)
        pairs.layout().setStretch(1, 1)
        self.chart = LossChart()
        self.figures = [Figure(L("öğrenen", "learning")), Figure(L("süre", "time"))]
        self.story = text("", "soft")
        chart = card(self.chart, row(*self.figures, None, spacing=18), self.story, spacing=8)
        chart.layout().setStretch(0, 1)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([L("Soru", "Question"), L("Önce", "Before"), L("Sonra", "After")])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for c in range(3):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.ask = QLineEdit()
        self.ask.setPlaceholderText(L("Kendi sorunu da ekle", "Add a question of your own"))
        self.ask.returnPressed.connect(self._add)
        self.done_row = hold(row(text(L("Model hazır ve kitaplıkta.", "The model is ready and in the library."), "", False), None,
                                 button(L("Sohbet et", "Chat with it"), lambda: self.chat.emit(self._made()), "primary")))
        self.done_row.hide()
        proof = card(text(L("Aynı soru, öğretmeden önce ve sonra", "The same question, before teaching and after"), "head"), self.table, self.ask, self.done_row, spacing=8)
        proof.layout().setStretch(1, 1)
        top = row(pairs, chart, spacing=14)
        top.setStretch(0, 5)
        top.setStretch(1, 6)
        main = column(top, proof, spacing=14)
        main.setStretch(0, 6)
        main.setStretch(1, 5)
        body = row(left, hold(main), spacing=14)
        body.setStretch(1, 1)
        self.frame(L("İnce ayar", "Fine-tune"),
                   L("Eğitilmiş bir modele soru cevaplamayı ya da senin istediğin gibi cevap vermeyi öğret. Özgün model olduğu gibi kalır.",
                     "Teach a trained model to answer questions, or to answer the way you want. The original stays as it is."), self.notice, body)
        self.layout().setStretch(2, 1)
        self.items: dict[str, library.Item] = {}
        self.pairs: list = []
        self.asked: list[str] = []
        self.run.news.connect(self.show_news)
        self.run.ended.connect(self._ended)
        state.library_changed.connect(lambda: self.isVisible() and self._fill())
        self._ready()
        self._fill()

    def enter(self) -> None:
        self.notice.setVisible(not deps.has_torch())
        self._fill()
        self.show_news()

    # ------------------------------------------------------------------ choices
    def _fill(self) -> None:
        before = self.model.currentData()
        self.model.clear()
        self.items = {}
        folder = self.state.project.folder
        for i in sorted(self.state.items(), key=lambda i: not (i.kind == "own" and i.path == folder)):
            if i.kind == "own" and i.project["step"] or i.info and i.info.arch in OPENABLE and not i.info.is_embedding and i.info.n_params < 2.5e9 and i.info.parts == 1:
                self.items[i.id] = i
                self.model.addItem(i.name + f"  ({human_count(i.params)})", i.id)
        at = self.model.findData(before)
        self.model.setCurrentIndex(at if at >= 0 else 0 if self.items else -1)
        self._picked(fresh=before != self.model.currentData())
        self.start.setEnabled(bool(self.items) or self.run.running)

    def _picked(self, fresh: bool = True) -> None:
        i = self.items.get(self.model.currentData())
        if i is None:
            return self.about.setText(L("Önce bir model eğit ya da Keşfet sayfasından küçük bir model indir (Qwen3 0.6B, SmolLM2 135M).",
                                        "Train a model first, or download a small one on the Discover page (Qwen3 0.6B, SmolLM2 135M)."))
        own = i.kind == "own"
        self.method.button_for("whole").setEnabled(own)
        if fresh and not self.run.running:
            self.method.set("whole" if own else "lora")
            self.steps.set(400 if own else 60), self.batch.set(16 if own else 4), self.lr.set(1e-3 if own else 5e-4)
        self.about.setText(L("Zaten soru cevaplıyor; üstüne öğretilir.", "It answers already; this adds to it.") if own and i.project["chat"] else
                           L("Kendi modelin. Küçük olduğu için bütün ağ eğitilebilir.", "Your own model. It is small enough to train whole.") if own else
                           L(f"İndirilen model. Eğitirken yaklaşık {human_bytes(i.info.n_params * 6)} bellek ister.",
                             f"A downloaded model. Training takes about {human_bytes(i.info.n_params * 6)} of memory."))
        self._method()

    def _method(self) -> None:
        self.rank.setVisible(self.method.value == "lora")
        self.notes_changed.emit()

    def _ready(self) -> None:
        self.words.setPlainText(qa.to_text(qa.ready(language()), language()))
        self._count()
        self.asked = L("Merhaba|3 artı 4 kaç eder?|Fransa ülkesinin başkenti neresidir?|Gökyüzü ne renktir?", "Hello|What is 3 plus 4?|What is the capital of France?|What colour is the sky?").split("|")
        self._table()

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window(), L("Soru-cevap dosyası", "File of questions and answers"), str(Path.home()),
                                              L("Metin ve JSON (*.txt *.jsonl *.json *.tsv *.md);;Hepsi (*)", "Text and JSON (*.txt *.jsonl *.json *.tsv *.md);;All (*)"))
        if not path:
            return
        try:
            pairs = qa.parse(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError) as error:
            return tell(self.window(), str(error))
        if not pairs:
            return tell(self.window(), L("Dosyada soru-cevap bulunamadı. Şöyle olmalı:\n\nSoru: …\nCevap: …\n\nya da her satırda {\"question\": …, \"answer\": …}",
                                         "No pairs were found in the file. It should look like this:\n\nQuestion: …\nAnswer: …\n\nor {\"question\": …, \"answer\": …} on each line"))
        self.words.setPlainText(qa.to_text(pairs, language()))
        self._count()
        self.asked = [q for q, _ in pairs[:4]]
        self._table()

    def _count(self) -> None:
        self.pairs = qa.parse(self.words.toPlainText())
        self.count.setText(L(f"{len(self.pairs)} çift", f"{len(self.pairs)} pairs"))
        self.notes_changed.emit()

    def _add(self) -> None:
        words = self.ask.text().strip()
        if words and words not in self.asked:
            self.asked.append(words)
            self.ask.clear()
            self._table()
            if self.run.result and not self.run.running:
                self.run.ask_more(words)

    def _table(self) -> None:
        self.table.setRowCount(len(self.asked))
        for r, q in enumerate(self.asked):
            for c, words in enumerate((q, self.run.before.get(q, ""), self.run.after.get(q, ""))):
                cell = QTableWidgetItem(words)
                if c == 1:
                    cell.setForeground(theme.color(theme.p.soft))
                elif c == 2:
                    cell.setForeground(theme.color(theme.p.green))
                self.table.setItem(r, c, cell)

    # ------------------------------------------------------------------ running
    def toggle(self) -> None:
        if self.run.running:
            self.start.setEnabled(False)
            return self.run.stop()
        say(self.problem, "")
        i = self.items.get(self.model.currentData())
        if i is None or not self.need_torch():
            return
        if self.state.training.running:
            return say(self.problem, L("Eğitim sürüyor; önce bitsin.", "Training is under way; let it end first."))
        self._count()
        if len(self.pairs) < 4:
            return say(self.problem, L("En az 4 soru-cevap gerekiyor.", "At least 4 pairs are needed."))
        if i.kind == "gguf":
            from ...core.machine import memory

            need, free = i.info.n_params * 6, memory()[1]
            if need > free:
                return say(self.problem, L(f"Bu model için {human_bytes(need)} boş bellek gerekiyor, {human_bytes(free)} var.",
                                           f"This model needs {human_bytes(need)} of free memory; there is {human_bytes(free)}."))
        self.done_row.hide()
        self.run.start(i, list(self.pairs), list(self.asked), self.steps.value, self.batch.value, self.lr.value,
                       self.rank.value if self.method.value == "lora" else 0, language())
        self._table()

    def show_news(self) -> None:
        r = self.run
        for w in (self.model, self.method, self.rank, self.steps, self.batch, self.lr):
            w.setEnabled(not r.running)
        if not r.running and self.model.currentData() in self.items:
            self.method.button_for("whole").setEnabled(self.items[self.model.currentData()].kind == "own")
        self.start.setText(L("Durdur", "Stop") if r.running else L("Öğret", "Teach"))
        self.start.setEnabled(bool(self.items) and not (r.running and r.job.stopping.is_set()))
        if not self.isVisible():
            return
        self.chart.set(r.losses, list(r.evals), 0, r.steps or self.steps.value)
        self.figures[0].set(human_count(r.learning) if r.learning else "–")
        self.figures[1].set(clock(r.seconds) if r.seconds else "–")
        self.story.setText(r.doing or L("Yalnızca cevaplar puanlanır. Pembe çizgi, hiç gösterilmeyen soruların kaybıdır.",
                                        "Only the answers are graded. The pink line is the loss on questions it was never shown."))
        self._table()
        self.done_row.setVisible(r.result is not None and not r.running)

    def _ended(self, error: str) -> None:
        say(self.problem, error)
        self.show_news()

    def _made(self) -> library.Item | None:
        return next((i for i in self.state.items() if i.path == self.run.result), None)

    def code(self):
        i = self.items.get(self.model.currentData())
        name = i.id if i else "compoz/model"
        rank = f" --rank {self.rank.value}" if self.method.value == "lora" else ""
        rows = [(L("Terminalde, hazır setle", "In the terminal, with the ready set"), f"llmcompoz tune {name} --steps {self.steps.value} --batch {self.batch.value} --lr {self.lr.value:g}{rank}"),
                (L("Kendi dosyanla", "With a file of your own"), f"llmcompoz tune {name} sorular.jsonl{rank}")]
        if rank:
            rows.append((L("LoRA'nın özü", "The heart of LoRA"), "y = W @ x + B @ (A @ x) * scale\n\n" + L("# W donmuş, yalnızca A ve B öğrenir", "# W is frozen; only A and B learn")
                         + f"\nA = randn({self.rank.value}, d_in)\nB = zeros(d_out, {self.rank.value})"))
        return rows
