from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem

from ...core import library
from ...core.corpora import corpus
from ...core.config import ModelConfig, TrainConfig
from ...core.paths import L, human_count, language
from ...core.project import Project
from .. import theme
from ..dialogs import tell
from ..strip import Pipeline
from ..widgets import button, card, column, row, text
from .base import Page


class HomePage(Page):
    key, lessons = "home", ["model"]
    quick, chat = Signal(), Signal(object)

    def __init__(self, state):
        super().__init__(state)
        self.first = button(L("İlk modelimi kur ve eğit", "Build and train my first model"), self._quick, "primary")
        self.first.setMinimumHeight(theme.px(38))
        self.other = button(L("Hazır bir modelle sohbet et", "Chat with a ready-made model"), self._ready)
        self.other.setMinimumHeight(theme.px(38))
        self.about = text(L("Bir iki dakikada: hikâye metni, tokenizer, 4 katmanlı bir ağ, 300 adım eğitim. Sonunda kendi hikâyesini yazar.",
                            "In a minute or two: a text of tales, a tokenizer, a network of 4 layers, 300 steps of training. At the end it writes a tale of its own."), "soft")
        self.ready = text("", "soft")
        for lab in (self.about, self.ready):
            lab.setFixedWidth(theme.px(300))
        self.table = QTableWidget(0, 4)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(theme.px(30))
        self.table.setVerticalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        self.table.horizontalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellActivated.connect(lambda r, _c: self._open(r))
        self.table.cellDoubleClicked.connect(lambda r, _c: self._open(r))
        self.title = text(L("Bilgisayarındaki modeller", "Models on your computer"), "head")
        self.none = text(L("Henüz yok. Yukarıdaki iki düğmeden biriyle başla.", "None yet. Begin with one of the two buttons above."), "soft")
        box = card(self.title, self.none, self.table)
        box.layout().setStretch(2, 1)
        doors = row(column(row(self.first, None), self.about, None, spacing=8), column(row(self.other, None), self.ready, None, spacing=8), None, spacing=40)
        self.frame(L("Bir dil modeli, parça parça", "A language model, piece by piece"),
                   L("Metni token'lara böl, ağı kur, eğit, içine bak. Ya da başkalarının eğittiği modelleri bilgisayarında çalıştır.",
                     "Cut a text into tokens, build the network, train it, look inside. Or run models others have trained, on your own computer."),
                   Pipeline(), doors, box, None, spacing=18)
        self.layout().setStretch(3, 0)
        self.layout().setStretch(4, 1)
        self.items: list[library.Item] = []
        state.library_changed.connect(lambda: self.isVisible() and self.enter())

    def enter(self) -> None:
        self.items = self.state.items()
        ready = [i for i in self.items if i.info and not i.info.is_embedding]
        self.ready.setText(L(f"{len(ready)} hazır modelin var. İnternet gerekmez.", f"You have {len(ready)} ready to use. No internet needed.") if ready else
                           L("Önce bir model indirilir; en küçükleri 100 ila 500 MB. Sonrası internetsiz çalışır.",
                             "A model is downloaded first; the smallest are 100 to 500 MB. After that no internet is needed."))
        self.table.setRowCount(min(8, len(self.items)))
        for r, i in enumerate(self.items[:8]):
            kind = L(f"senin, {i.project['step']} adım", f"yours, {i.project['step']} steps") if i.kind == "own" else i.info.quant if i.info else "?"
            what = L("Aç", "Open") if i.kind == "own" else L("Sohbet et", "Chat") if i.info else ""
            for c, words in enumerate((i.name, human_count(i.params), kind, what)):
                cell = QTableWidgetItem(words)
                if c:
                    cell.setForeground(theme.color(theme.p.cyan if c == 3 else theme.p.soft))
                self.table.setItem(r, c, cell)
        self.table.setFixedHeight(theme.px(30) * self.table.rowCount() + 4)
        self.table.setVisible(bool(self.items))
        self.none.setVisible(not self.items)

    def _open(self, r: int) -> None:
        i = self.items[r]
        if i.kind == "gguf":
            return self.chat.emit(i) if i.info and not i.info.is_embedding else None
        if self.state.training.running:
            return tell(self.window(), L("Eğitim sürüyor; önce bitmesini bekle ya da durdur.", "Training is under way; wait for it to end or stop it first."))
        if self.need_torch():
            self.work(lambda r, s: Project.load(i.path), None, lambda p: (self.state.open_project(p), self.go.emit("write")), lambda e: tell(self.window(), str(e)))

    def _quick(self) -> None:
        if self.state.training.running:
            return self.go.emit("training")
        if not self.need_torch():
            return
        name = "stories-tr" if language() == "tr" else "stories-en"
        c = corpus(name)
        cfg = ModelConfig.modern(vocab_size=512, n_layer=4, n_head=4, n_embd=128, n_kv_head=2, block_size=128)
        self.state.open_project(Project(text=c.make(), text_name=name, config=cfg, train=TrainConfig(steps=300, warmup=30, eval_every=30, sample_every=30, eval_batches=5)))
        self.quick.emit()

    def _ready(self) -> None:
        self.go.emit("chat" if any(i.info for i in self.items) else "discover")

    def code(self):
        return [(L("Aynısı terminalde", "The same in the terminal"), f"llmcompoz train {'stories-tr' if language() == 'tr' else 'stories-en'} --steps 300"),
                (L("Bütün komutlar", "Every command"), "llmcompoz --help")]

