"""The library, finding models, and the server."""
from __future__ import annotations

import socket
import time

from PySide6.QtCore import QTimer, Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHeaderView, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QSpinBox, QTableWidget, QTableWidgetItem, QWidget)

from ...core import gguf, hub, library, machine
from ...core.paths import L, human_bytes, human_count, settings
from ...core.project import Project
from .. import theme
from ..dialogs import ask_text, confirm, tell
from ..state import Download
from ..widgets import Choice, Code, Figure, Progress, button, card, clear, column, copy, hold, row, say, text
from .base import Page


def fits(size: int, kv: int | None = None) -> tuple[str, str]:
    v = machine.verdict(machine.needs(size, kv))
    return v, {"yes": L("rahat çalışır", "runs with ease"), "tight": L("ucu ucuna", "a tight fit"), "no": L("sığmaz", "does not fit"), "?": "?"}[v]


def fit_color(v: str) -> str:
    return {"yes": theme.p.green, "tight": theme.p.yellow, "no": theme.p.magenta}.get(v, theme.p.soft)


def table(headers: list[str], stretch: int = 0) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.setShowGrid(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    t.setTabKeyNavigation(False)
    for c in range(len(headers)):
        t.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == stretch else QHeaderView.ResizeMode.ResizeToContents)
        if c != stretch:
            t.horizontalHeaderItem(c).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    t.horizontalHeaderItem(stretch).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return t


def fill(t: QTableWidget, r: int, cells: list, data=None, colors: dict | None = None) -> None:
    for c, words in enumerate(cells):
        item = QTableWidgetItem(str(words))
        if c == 0:
            item.setData(Qt.ItemDataRole.UserRole, data)
        if colors and c in colors:
            item.setForeground(theme.color(colors[c]))
        t.setItem(r, c, item)


class LibraryPage(Page):
    key, lessons = "library", ["quant", "gqa"]
    chat, xray, compare = Signal(object), Signal(object), Signal(object)

    def __init__(self, state):
        super().__init__(state)
        self.search = QLineEdit()
        self.search.setPlaceholderText(L("Kitaplıkta ara", "Search the library"))
        self.search.setMaximumWidth(theme.px(280))
        self.search.textChanged.connect(lambda _t: self.show_items())
        self.table = table([L("Model", "Model"), L("Parametre", "Parameters"), L("Biçim", "Format"), L("Boyut", "Size"), L("Burada", "Here")])
        self.table.itemSelectionChanged.connect(self._details)
        self.table.cellDoubleClicked.connect(lambda *_a: self._primary())
        self.title, self.sub, self.facts = text("", "head"), text("", "small"), QTableWidget(0, 2)
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.facts.verticalHeader().hide()
        self.facts.horizontalHeader().hide()
        self.facts.setShowGrid(False)
        self.facts.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.facts.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.facts.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.facts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.facts.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.actions = column(spacing=7)
        self.side = card(self.title, self.sub, self.facts, self.actions, spacing=9)
        self.side.setFixedWidth(theme.px(310))
        self.side.layout().setStretch(2, 1)
        self.total = text("", "small")
        rows = card(self.table, self.total, spacing=6, pad=12)
        rows.layout().setStretch(0, 1)
        body = row(rows, self.side, spacing=14)
        body.setStretch(0, 1)
        self.frame(L("Kitaplık", "Library"),
                   L("Bu bilgisayardaki bütün modeller: kendi yaptıkların, indirdiklerin ve LM Studio ile Jan klasörlerindekiler.",
                     "Every model on this computer: the ones you made, the ones you downloaded, and those in LM Studio's and Jan's folders."),
                   row(self.search, None, button(L("Yenile", "Refresh"), self.refresh), button(L("Dosya ekle…", "Add a file…"), self.add_file),
                       button(L("Yeni model indir", "Download a new model"), lambda: self.go.emit("discover"), "primary")), body)
        self.layout().setStretch(2, 1)
        self.items: list[library.Item] = []
        self.progress = None
        state.library_changed.connect(lambda: self.isVisible() and self.refresh())
        state.runtime_changed.connect(lambda: self.isVisible() and self._details())

    def enter(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        self.work(lambda r, s: library.scan(), None, self._found, lambda e: self.total.setText(str(e)))

    def _found(self, items) -> None:
        self.items = items
        self.show_items()

    def show_items(self) -> None:
        chosen = self.current()
        words = self.search.text().lower().split()
        rows = [i for i in self.items if all(w in (i.name + i.id).lower() for w in words)]
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, i in enumerate(rows):
            if i.kind == "own":
                fill(self.table, r, [i.name, human_count(i.params), L("senin", "yours"), human_bytes(i.size) if i.size else "", L("rahat", "with ease")],
                     i, {4: theme.p.green, 2: theme.p.violet})
            elif i.info is None:
                fill(self.table, r, [i.name, "", "?", human_bytes(i.size), L("okunamıyor", "unreadable")], i, {4: theme.p.magenta})
            else:
                v, words_ = fits(i.size, i.info.kv_bytes(4096))
                fill(self.table, r, [i.name, human_count(i.params), i.info.quant, human_bytes(i.size), words_.replace(" çalışır", "").replace("runs ", "")], i, {4: fit_color(v)})
        at = next((r for r, i in enumerate(rows) if chosen and i.id == chosen.id), 0)
        self.table.blockSignals(False)
        if rows:
            self.table.selectRow(at)
        self._details()
        size = sum(i.size for i in rows)
        self.total.setText(L(f"{len(rows)} model, {human_bytes(size)}", f"{len(rows)} models, {human_bytes(size)}") if self.items else
                           L("Henüz model yok. Bir tane indir ya da kendi modelini eğit.", "No models yet. Download one, or train your own."))

    def current(self) -> library.Item | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole) if rows else None

    def _facts(self, rows: list[tuple[str, str]]) -> None:
        self.facts.setRowCount(len(rows))
        for r, (a, b) in enumerate(rows):
            left, right = QTableWidgetItem(a), QTableWidgetItem(b)
            left.setForeground(theme.color(theme.p.soft))
            right.setToolTip(b)
            self.facts.setItem(r, 0, left)
            self.facts.setItem(r, 1, right)

    def _details(self) -> None:
        clear(self.actions)
        i = self.current()
        self.side.setVisible(i is not None)
        if not i:
            return
        loaded = self.state.runtime.loaded and self.state.runtime.item.id == i.id
        self.title.setText(i.name)
        self.sub.setText(i.id + (L(", şu an yüklü", ", loaded now") if loaded else ""))
        add = self.actions.addWidget
        if i.kind == "own":
            p, c = i.project, i.project["config"]
            loss = next((v for v in reversed(p["loss"]) if v is not None), None)
            self._facts([(L("Aile", "Family"), {"gpt2": "GPT-2", "llama": "Llama"}.get(c.family, L("karışık", "mixed"))), (L("Katman", "Layers"), str(c.n_layer)),
                         (L("Genişlik", "Width"), str(c.n_embd)), (L("Kafa", "Heads"), f"{c.n_head}, K/V {c.kv_heads}"), (L("Bağlam", "Context"), str(c.block_size)),
                         (L("Sözlük", "Vocabulary"), str(c.vocab_size)), (L("Adım", "Steps"), str(p["step"])),
                         (L("Kayıp", "Loss"), f"{loss:.3f}" if loss is not None else "–"), (L("Metin", "Text"), p["text_name"]),
                         (L("Tarih", "Date"), time.strftime("%d.%m.%Y %H:%M", time.localtime(p["created"])))])
            add(button(L("Bu modeli aç", "Open this model"), self.open_project, "primary"))
            add(button(L("GGUF dosyası yap…", "Make a GGUF file…"), self.export))
            self.actions.addLayout(row(button(L("Röntgen", "X-ray"), lambda: self.xray.emit(i)), button(L("Yeniden adlandır", "Rename"), self.rename)))
        elif i.info is None:
            self._facts([(L("Sorun", "Problem"), i.error), (L("Dosya", "File"), str(i.path))])
        else:
            f = i.info
            context = machine.comfortable_context(f)
            self._facts([(L("Mimari", "Architecture"), f.arch), (L("Parametre", "Parameters"), human_count(f.n_params)),
                         (L("Kuantizasyon", "Quantization"), f"{f.quant}, {f.bits_per_weight or 0:.1f} bit"), (L("Katman", "Layers"), str(f.n_layer)),
                         (L("Genişlik", "Width"), str(f.n_embd)), (L("Kafa", "Heads"), f"{f.n_head}, K/V {f.n_kv_head}"),
                         (L("En uzun bağlam", "Longest context"), human_count(f.n_ctx)), (L("Sözlük", "Vocabulary"), human_count(f.n_vocab)),
                         (L("Burada rahat", "At ease here"), f"{context} " + L("token", "tokens")),
                         (L("KV önbelleği", "KV cache"), f"{human_bytes(f.kv_bytes(context))}"),
                         (L("Sohbet şablonu", "Chat template"), L("var", "yes") if f.chat_template else L("yok", "no")),
                         (L("Yer", "Place"), i.origin or str(i.path.parent))])
            if loaded:
                add(button(L("Sohbete git", "Go to the chat"), lambda: self.chat.emit(i), "primary"))
                add(button(L("Bellekten çıkar", "Unload"), self.state.runtime.unload))
            elif not f.is_embedding:
                add(button(L("Yükle ve sohbet et", "Load and chat"), lambda: self.chat.emit(i), "primary"))
            line = row(button(L("Katmanlarını karşılaştır", "Compare its layers"), lambda: self.compare.emit(i)))
            if f.arch in gguf.OPENABLE and f.n_params < 4e9:
                line.addWidget(button(L("Röntgen", "X-ray"), lambda: self.xray.emit(i)))
            self.actions.addLayout(line)
        self.actions.addLayout(row(button(L("Klasörünü aç", "Open its folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(
            str(i.path if i.kind == "own" else i.path.parent))), "link"), None, button(L("Sil", "Delete"), self.delete, "link")))
        self.notes_changed.emit()

    def _primary(self) -> None:
        i = self.current()
        if i and i.kind == "own":
            self.open_project()
        elif i and i.info and not i.info.is_embedding:
            self.chat.emit(i)

    def open_project(self) -> None:
        i = self.current()
        if self.state.training.running:
            return tell(self.window(), L("Eğitim sürüyor; önce bitmesini bekle ya da durdur.", "Training is under way; wait for it to end or stop it first."))
        if self.need_torch():
            self.work(lambda r, s: Project.load(i.path), None, lambda p: (self.state.open_project(p), self.go.emit("write")),
                      lambda e: tell(self.window(), str(e)))

    def rename(self) -> None:
        i = self.current()
        name = ask_text(self.window(), L("Yeni ad", "New name"), i.name)
        if name:
            if self.state.project.folder == i.path:
                self.state.project.rename(name)
            else:
                Project(folder=i.path).rename(name)
            self.state.library_changed.emit()

    def export(self) -> None:
        i = self.current()
        why = gguf.why_not_exportable(i.project["config"])
        if why:
            return tell(self.window(), L(*why))
        if not self.need_torch():
            return
        path, _ = QFileDialog.getSaveFileName(self.window(), L("GGUF dosyası", "GGUF file"), str(library.models_dir() / "compoz" / f"{i.path.name}.gguf"), "GGUF (*.gguf)")
        if not path:
            return
        from pathlib import Path

        target = Path(path if path.endswith(".gguf") else path + ".gguf")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.work(lambda r, s: gguf.export(Project.load(i.path), target, True) or True, None, lambda _r: (
            self.state.library_changed.emit(), tell(self.window(), L(f"Yazıldı: {target}\n\nBu dosyayı LM Studio, Ollama ve llama.cpp de açar.",
                                                                     f"Written: {target}\n\nLM Studio, Ollama and llama.cpp open this file too."))),
                  lambda e: tell(self.window(), str(e)))

    def add_file(self) -> None:
        path = QFileDialog.getExistingDirectory(self.window(), L("GGUF dosyalarının klasörü", "Folder with GGUF files"))
        if path:
            s = settings()
            s["extra_model_dirs"] = sorted({*s["extra_model_dirs"], path})
            self.refresh()

    def delete(self) -> None:
        i = self.current()
        place = L(f"\n\nBu dosya {i.origin} klasöründe; oradan da silinir.", f"\n\nThis file is in {i.origin}'s folder and goes from there too.") if i.origin else ""
        if not confirm(self.window(), L(f"“{i.name}” diskten silinsin mi? Geri alınamaz.", f"Delete “{i.name}” from the disk? This cannot be undone.") + place,
                       L("Sil", "Delete")):
            return
        if self.state.training.running and self.state.project.folder == i.path:
            return tell(self.window(), L("Bu model eğitiliyor.", "This model is being trained."))
        if self.state.runtime.item and self.state.runtime.item.id == i.id:
            self.state.runtime.unload()
        try:
            library.delete(i)
        except (OSError, ValueError) as error:
            return tell(self.window(), str(error))
        if self.state.project.folder == i.path:
            self.state.project.folder, self.state.project.name = None, ""
        self.state.library_changed.emit()

    def code(self):
        i = self.current()
        rows = [(L("Terminalde", "In the terminal"), "llmcompoz models")]
        if i:
            rows.append((L("Bu model", "This model"), f"llmcompoz models --inspect {i.id}"))
            rows.append((L("GGUF yap", "Make a GGUF"), f"llmcompoz export {i.id}") if i.kind == "own" else (L("Sohbet", "Chat"), f"llmcompoz chat {i.id}"))
        return rows


# ------------------------------------------------------------------ finding models
class DownloadRow(QWidget):
    def __init__(self, page: "DiscoverPage", d: Download):
        super().__init__()
        self.d, self.page = d, page
        self.name = text(d.name, wrap=False)
        self.progress = Progress()
        self.again = button("", self._press)
        self.forget = button(L("Kaldır", "Remove"), lambda: page.state.downloads.forget(d), "link")
        box = row(column(self.name, self.progress, spacing=2), self.again, self.forget, spacing=12)
        box.setStretch(0, 1)
        self.setLayout(box)
        self.show_state()

    def show_state(self) -> None:
        d = self.d
        share = d.done / d.total if d.total else 0
        speed = f", {human_bytes(d.speed)}/s" if d.speed else ""
        left = ""
        if d.speed and d.total:
            from .run import clock

            left = L(", kalan ", ", ") + clock((d.total - d.done) / d.speed) + L("", " left")
        words = {"wait": L("Sırada", "Waiting"), "run": f"{human_bytes(d.done)} / {human_bytes(d.total)}{speed}{left}",
                 "done": L("İndi, sağlaması tutuyor", "Downloaded, checksum matches"), "error": d.error,
                 "stopped": L(f"Durduruldu, {human_bytes(d.done)} saklandı", f"Stopped, {human_bytes(d.done)} kept")}[d.status]
        self.progress.show_at(1.0 if d.status == "done" else share, words)
        self.again.setText({"wait": L("Vazgeç", "Cancel"), "run": L("Durdur", "Stop"), "done": L("Sohbet et", "Chat")}.get(d.status, L("Sürdür", "Go on")))
        self.forget.setVisible(d.status != "run")

    def _press(self) -> None:
        if self.d.status in ("wait", "run"):
            self.page.state.downloads.stop(self.d)
        elif self.d.status == "done":
            item = next((i for i in library.scan() if i.path == self.d.item.local), None)
            if item:
                self.page.chat.emit(item)
        else:
            self.page.state.downloads.add(self.d.item)


class DiscoverPage(Page):
    key, lessons = "discover", ["quant", "instruct"]
    chat, compare = Signal(object), Signal(object)

    def __init__(self, state):
        super().__init__(state)
        self.words = QLineEdit()
        self.words.setPlaceholderText(L("Hugging Face'te ara: qwen, gemma, türkçe, coder…", "Search Hugging Face: qwen, gemma, coder…"))
        self.words.returnPressed.connect(self.search)
        self.sort = QComboBox()
        for key, name in (("downloads", L("En çok indirilen", "Most downloaded")), ("likes", L("En çok beğenilen", "Most liked")),
                          ("trendingScore", L("Şu sıralar gözde", "Trending")), ("lastModified", L("En yeni", "Newest"))):
            self.sort.addItem(name, key)
        self.sort.activated.connect(lambda _i: self.search())
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(lambda now, _b: now and self._open(now.data(Qt.ItemDataRole.UserRole)))
        self.said = text("", "small")
        self.title, self.sub = text("", "head"), text("", "small")
        self.files = table([L("Tür", "Type"), L("Boyut", "Size"), L("Bu bilgisayarda", "On this computer")], 2)
        self.files.itemSelectionChanged.connect(self._picked)
        self.files.cellDoubleClicked.connect(lambda *_a: self.fetch())
        self.advice = text("", "soft")
        self.eyes = QCheckBox("")
        self.eyes.setChecked(True)
        self.eyes.toggled.connect(lambda _v: self._picked())
        self.inside = button(L("İndirmeden içine bak", "Look inside without downloading"), self.peek)
        self.get = button(L("İndir", "Download"), self.fetch, "primary")
        self.web = button(L("Hugging Face sayfası", "Its page on Hugging Face"), self._web, "link")
        self.queue = column(spacing=8)
        self.queue_box = card(text(L("İndirmeler", "Downloads"), "head"), self.queue, spacing=8)
        right = column(row(column(self.title, self.sub, spacing=2), None, self.web), self.files, self.advice, self.eyes,
                       row(None, self.inside, self.get), spacing=10, margins=(16, 14, 16, 14))
        right.setStretch(1, 1)
        left = card(self.said, self.list, spacing=6, pad=10)
        left.layout().setStretch(1, 1)
        left.setFixedWidth(theme.px(320))
        side = column(hold(right, "sheet"), self.queue_box, spacing=12)
        side.setStretch(0, 1)
        body = row(left, hold(side), spacing=14)
        body.setStretch(1, 1)
        find = button(L("Ara", "Search"), self.search)
        top = row(self.words, self.sort, find, spacing=8)
        top.setStretch(0, 1)
        ram, _ = machine.memory()
        cards = ", ".join(f"{g['name']} ({human_bytes(g['total'])})" for g in machine.gpus())
        self.frame(L("Keşfet", "Discover"),
                   L("Hugging Face'teki on binlerce hazır modelden bilgisayarına uygun olanı bul. ", "Find one that suits your computer among tens of thousands on Hugging Face. ")
                   + L(f"Bu bilgisayarda {human_bytes(ram)} bellek var" + (f" ve {cards}." if cards else "."), f"This computer has {human_bytes(ram)} of memory" + (f" and {cards}." if cards else ".")),
                   top, body)
        self.layout().setStretch(2, 1)
        self.repo, self.options, self.rows = "", [], {}
        self.asked = 0
        state.downloads.changed.connect(self._queue)
        self._starters()
        self._queue()

    def enter(self) -> None:
        self.words.setFocus()
        if not self.list.currentItem():
            self.list.setCurrentRow(0)

    def _add(self, repo: str, title: str, sub: str) -> None:
        item = QListWidgetItem(f"{title}\n{sub}")
        item.setData(Qt.ItemDataRole.UserRole, repo)
        item.setToolTip(repo)
        self.list.addItem(item)

    def _starters(self) -> None:
        self.said.setText(L("İlk indirme için iyi seçenekler", "Good first downloads"))
        self.list.blockSignals(True)
        self.list.clear()
        for repo, why in hub.STARTERS:
            self._add(repo, repo.split("/")[1].removesuffix("-GGUF"), L(*why))
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)

    def search(self) -> None:
        words = self.words.text().strip()
        if not words and self.sort.currentIndex() == 0:
            return self._starters()
        self.said.setText(L("Aranıyor", "Searching"))
        self.asked += 1
        mine, sort = self.asked, self.sort.currentData()
        self.work(lambda r, s: hub.search(words, sort), None, lambda found: mine == self.asked and self._found(found),
                  lambda e: mine == self.asked and self.said.setText(str(e)))

    def _found(self, models) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for m in models:
            bits = [human_count(m.params) if m.params else "", L(f"{human_count(m.downloads)} indirme", f"{human_count(m.downloads)} downloads"), m.author]
            if m.gated:
                bits.append(L("giriş ister", "needs sign-in"))
            self._add(m.id, m.short, ", ".join(b for b in bits if b))
        self.list.blockSignals(False)
        self.said.setText(L(f"{len(models)} model", f"{len(models)} models") if models else L("Bu adla bir GGUF modeli bulunamadı.", "No GGUF model by that name was found."))
        if models:
            self.list.setCurrentRow(0)

    def _open(self, repo: str) -> None:
        self.repo, self.options = repo, []
        self.title.setText(repo.split("/")[-1])
        self.sub.setText(L(f"{repo.split('/')[0]} yayımladı", f"Published by {repo.split('/')[0]}"))
        self.files.setRowCount(0)
        self.advice.setText(L("Dosyalar getiriliyor", "Fetching the files"))
        self._picked()
        self.work(lambda r, s: (repo, hub.files(repo)), None, self._listed, lambda e: repo == self.repo and self.advice.setText(str(e)))

    def _listed(self, result) -> None:
        repo, options = result
        if repo != self.repo:
            return
        self.options = options
        best = hub.recommend(options, lambda f: fits(f.size)[0])
        self.files.setRowCount(len(options))
        for r, f in enumerate(options):
            v, words = fits(f.size)
            if f.local.exists():
                words, v = L("sende var", "you have it"), "?"
            fill(self.files, r, [f.quant if f.quant != "?" else f.path.split("/")[-1], human_bytes(f.size), words], f, {2: fit_color(v)})
            self.files.item(r, 0).setToolTip(f.path)
            if f is best:
                self.files.selectRow(r)
                self.files.scrollToItem(self.files.item(r, 0))
        self.advice.setText(L("Bu depoda GGUF dosyası yok.", "There is no GGUF file in this repository.") if not options else
                            L(f"Önerilen: {best.quant}. Bu bilgisayarda çalışan en iyi denge.", f"Suggested: {best.quant}, the best balance that runs on this computer.") if best else
                            L("Bu model bu bilgisayar için fazla büyük; daha küçüğünü ara.", "This model is too large for this computer; look for a smaller one."))
        self._picked()
        self.notes_changed.emit()

    def current(self) -> hub.HubFile | None:
        rows = self.files.selectionModel().selectedRows()
        return self.files.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole) if rows else None

    def _wanted(self) -> hub.HubFile | None:
        f = self.current()
        return f.with_vision() if f and f.vision and self.eyes.isChecked() else f

    def _picked(self) -> None:
        f = self.current()
        self.get.setEnabled(f is not None and not self._wanted().here)
        self.inside.setEnabled(f is not None)
        self.eyes.setVisible(bool(f and f.vision))
        if f and f.vision:
            self.eyes.setText(L(f"Resim görebilir. Gözlerini de indir ({human_bytes(f.vision['size'])})", f"Can see pictures. Fetch its eyes too ({human_bytes(f.vision['size'])})"))
        wanted = self._wanted()
        self.get.setText(L(f"İndir, {human_bytes(wanted.size)}", f"Download, {human_bytes(wanted.size)}") if f else L("İndir", "Download"))

    def fetch(self) -> None:
        f = self._wanted()
        if f and not f.here:
            self.state.downloads.add(f)

    def peek(self) -> None:
        f = self.current()
        self.advice.setText(L("Dosyanın yalnızca başı okunuyor", "Reading only the start of the file"))
        self.inside.setEnabled(False)
        self.work(lambda r, s: hub.peek(f.url), None, lambda info: self._peeked(f, info),
                  lambda e: (self.advice.setText(str(e)), self.inside.setEnabled(True)))

    def _peeked(self, f, info) -> None:
        self.inside.setEnabled(True)
        self.advice.setText(L("Dosyanın yalnızca başı okundu.", "Only the start of the file was read."))
        self.compare.emit(library.Item(f.repo + "/" + f.path, f.local.stem, "gguf", f.local, f.size, info))

    def _web(self) -> None:
        if self.repo:
            QDesktopServices.openUrl(QUrl(f"https://huggingface.co/{self.repo}"))

    def _queue(self) -> None:
        rows = self.state.downloads.rows
        if [id(d) for d in rows] != list(self.rows):
            clear(self.queue)
            self.rows = {}
            for d in rows:
                self.rows[id(d)] = DownloadRow(self, d)
                self.queue.addWidget(self.rows[id(d)])
        for w in self.rows.values():
            w.show_state()
        self.queue_box.setVisible(bool(rows))

    def code(self):
        f = self.current()
        rows = [(L("Terminalde", "In the terminal"), f"llmcompoz search {self.words.text() or 'qwen3'}")]
        if self.repo:
            rows.append((L("Dosyaları gör", "See the files"), f"llmcompoz pull {self.repo} --list"))
        if f:
            rows.append((L("İndir", "Download"), f"llmcompoz pull {f.repo} --quant {f.quant}"))
        return rows


# ------------------------------------------------------------------ the server
def own_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))                   # nothing is sent; the system only picks the way out
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class ServerPage(Page):
    key, lessons = "server", ["cache", "instruct"]

    def __init__(self, state):
        super().__init__(state)
        s = settings()
        self.switch = button(L("Sunucuyu başlat", "Start the server"), self.toggle, "primary")
        self.address = text("", "figure", False)
        self.address.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy = button(L("Adresi kopyala", "Copy the address"), lambda: copy(self.address.text(), self.copy))
        self.status, self.problem = text("", "soft"), text("", "bad")
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(s["server_port"])
        self.port.setFixedWidth(theme.px(110))
        self.port.valueChanged.connect(lambda v: self._set("server_port", v))
        self.lan = QCheckBox(L("Ağımdaki öteki cihazlar da kullansın", "Let other devices on my network use it"))
        self.lan.setChecked(s["server_lan"])
        self.lan.toggled.connect(lambda v: self._set("server_lan", v))
        self.cors = QCheckBox(L("Web sayfaları da istek gönderebilsin (CORS)", "Let web pages send requests (CORS)"))
        self.cors.setChecked(s["server_cors"])
        self.cors.toggled.connect(lambda v: self._set("server_cors", v))
        self.keyline = QLineEdit(s["server_key"])
        self.keyline.setPlaceholderText(L("Anahtar yok", "No key"))
        self.keyline.setFont(theme.mono(9.5))
        self.keyline.textChanged.connect(lambda v: self._set("server_key", v.strip()))
        self.make = button(L("Üret", "Make one"), self._make_key)
        self.model = QComboBox()
        self.model.activated.connect(self._load)
        self.warning = text("", "bad")
        self.kind = Choice([("curl", "curl"), ("python", "Python"), ("js", "JavaScript"), ("apps", L("Programlarda", "In programs"))], kind="tab")
        self.kind.changed.connect(lambda _v: self._snippet())
        self.snippet = Code()
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setPlaceholderText(L("Gelen istekler burada görünür.", "Requests appear here as they come."))
        self.numbers = [Figure(L("istek", "requests")), Figure(L("ortalama süre", "average time"))]
        left = hold(column(text(L("Cevap verecek model", "The model that answers"), "head"), self.model,
                           text(L("Bir istek başka bir modelin adını söylerse o model kendiliğinden yüklenir.", "If a request names another model, that one is loaded by itself."), "small"),
                           text(L("Kapı (port)", "Port"), "head"), self.port, text(L("Kim erişebilir", "Who can reach it"), "head"), self.lan, self.cors,
                           text(L("API anahtarı", "API key"), "head"), row(self.keyline, self.make), self.warning, None, spacing=9, margins=(16, 14, 16, 14)), "sheet")
        left.setFixedWidth(theme.px(320))
        right = column(self.kind, self.snippet, row(text(L("İstekler", "Requests"), "head"), None, *self.numbers, spacing=26), self.log, spacing=10, margins=(16, 14, 16, 14))
        right.setStretch(3, 1)
        body = row(left, hold(right, "sheet"), spacing=14)
        body.setStretch(1, 1)
        self.frame(L("Sunucu", "Server"),
                   L("Bilgisayarını bir dil modeli sunucusuna çevir. OpenAI ile aynı dili konuşur: o servis için yazılmış programlarda yalnızca adresi değiştirmek yeter.",
                     "Turn your computer into a language model server. It speaks OpenAI's language, so programs written for that service need only a new address."),
                   card(row(self.switch, self.address, self.copy, None, spacing=16), self.status, self.problem, spacing=8), body)
        self.layout().setStretch(2, 1)
        state.server_event.connect(self._event)
        state.runtime_changed.connect(self.show_state)
        state.library_changed.connect(lambda: self.isVisible() and self._models())
        self.busy = False
        for e in state.server_log:
            self._line(e)
        self.ticker = QTimer(self, interval=5000)
        self.ticker.timeout.connect(lambda: self.isVisible() and self.show_state())
        self.ticker.start()
        self.show_state()

    def enter(self) -> None:
        self._models()
        self.show_state()

    def _models(self) -> None:
        self.model.clear()
        self.model.addItem(L("İstek gelince yükle", "Load on request"), None)
        rt = self.state.runtime
        for i in self.state.items():
            if not i.error:
                self.model.addItem(i.name, i)
                if rt.loaded and rt.item.id == i.id:
                    self.model.setCurrentIndex(self.model.count() - 1)

    def _load(self, _index: int) -> None:
        item = self.model.currentData()
        if item is None:
            return self.state.runtime.unload()
        if item.kind == "gguf" and not self.need_engine() or item.kind == "own" and not self.need_torch():
            return
        self.busy = True
        say(self.problem, "")
        self.show_state()
        self.work(lambda r, s: self.state.runtime.load(item, 0, s) or True, None, lambda _r: self._loaded(""), lambda e: self._loaded(str(e)), lambda: self._loaded(""))

    def _loaded(self, error: str) -> None:
        self.busy = False
        say(self.problem, error)
        self._models()
        self.show_state()

    def _set(self, key: str, value) -> None:
        settings()[key] = value
        self.show_state()
        if self.state.server.running:                     # it takes effect at once
            self._start()

    def _make_key(self) -> None:
        import secrets

        self.keyline.setText("compoz-" + secrets.token_urlsafe(18))

    def toggle(self) -> None:
        if self.state.server.running:
            self.state.server.stop()
            self.show_state()
        else:
            from ...core import engine

            if engine.locate() is None and any(i.kind == "gguf" for i in self.state.items()) and not self.need_engine():
                return
            self._start()

    def _start(self) -> None:
        say(self.problem, "")
        try:
            self.state.start_server()
        except (OSError, OverflowError):
            say(self.problem, L(f"{settings()['server_port']} numaralı kapı kullanımda. Başka bir sayı dene; LM Studio da 1234'ü kullanır.",
                                   f"Port {settings()['server_port']} is taken. Try another number; LM Studio uses 1234 too."))
        self.show_state()

    def show_state(self) -> None:
        s, server, rt = settings(), self.state.server, self.state.runtime
        on = server.running
        host = own_address() if s["server_lan"] else "localhost"
        self.address.setText(f"http://{host}:{server.port if on else s['server_port']}/v1")
        self.address.setEnabled(on)
        self.copy.setVisible(on)
        self.switch.setText(L("Sunucuyu durdur", "Stop the server") if on else L("Sunucuyu başlat", "Start the server"))
        model = L("Model yükleniyor.", "Loading the model.") if self.busy else L(f"{rt.item.name} yüklü.", f"{rt.item.name} is loaded.") if rt.loaded else \
            L("Model ilk istekte yüklenecek.", "The model is loaded at the first request.")
        self.status.setText((L("Açık. ", "On. ") if on else L("Kapalı. ", "Off. ")) + model)
        say(self.warning, L("Ağa açık ve anahtar yok: aynı ağdaki herkes kullanabilir. Bir anahtar üret.",
                               "Open to the network without a key: anyone on it can use this. Make a key.") if s["server_lan"] and not s["server_key"] else "")
        self._snippet()
        self._numbers()
        self.notes_changed.emit()

    def _snippet(self) -> None:
        s, base = settings(), self.address.text()
        rt = self.state.runtime
        model = rt.item.id if rt.loaded else next((i.id for i in self.state.items() if not i.error), "model")
        key = s["server_key"]
        ask = L("Merhaba, kendini tanıt.", "Hello, introduce yourself.")
        auth = f' \\\n  -H "Authorization: Bearer {key}"' if key else ""
        self.snippet.set({
            "curl": f'curl {base}/chat/completions \\\n  -H "Content-Type: application/json"{auth} \\\n'
                    f"  -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"{ask}\"}}]}}'",
            "python": f'from openai import OpenAI          # pip install openai\n\nclient = OpenAI(base_url="{base}", api_key="{key or "yok"}")\n'
                      f'answer = client.chat.completions.create(\n    model="{model}",\n    messages=[{{"role": "user", "content": "{ask}"}}],\n    stream=True)\n'
                      'for part in answer:\n    print(part.choices[0].delta.content or "", end="")',
            "js": f'const r = await fetch("{base}/chat/completions", {{\n  method: "POST",\n  headers: {{ "Content-Type": "application/json"'
                  + (f', Authorization: "Bearer {key}"' if key else "") + f' }},\n  body: JSON.stringify({{ model: "{model}", messages: [{{ role: "user", content: "{ask}" }}] }})\n}});\n'
                  'console.log((await r.json()).choices[0].message.content);',
            "apps": L(f"VS Code (Continue, Cline), Open WebUI, Obsidian eklentileri ve benzerlerinde\n“OpenAI uyumlu” seçeneğini aç ve şunları gir:\n\n"
                      f"Adres:    {base}\nAnahtar:  {key or 'herhangi bir şey'}\nModel:    {model}",
                      f"In VS Code (Continue, Cline), Open WebUI, Obsidian plugins and the like,\nchoose “OpenAI compatible” and enter:\n\n"
                      f"Address:  {base}\nKey:      {key or 'anything'}\nModel:    {model}")}[self.kind.value])

    def _line(self, e: dict) -> None:
        when = time.strftime("%H:%M:%S", time.localtime(e["time"]))
        if e["kind"] == "request":
            self.log.appendPlainText(f"{when}  {e['status'] or '---'}  {e['method']:<4} {e['path']:<24} {e['ms']:>7.0f} ms  {e['note']}")
        else:
            self.log.appendPlainText(f"{when}  {L('yükleniyor', 'loading')}: {e['text']}")

    def _event(self, event: dict) -> None:
        self._line({"time": time.time(), **event})
        self._numbers()

    def _numbers(self) -> None:
        asked = [e for e in self.state.server_log if e["kind"] == "request" and e["method"] == "POST" and e["status"] == 200]
        self.numbers[0].set(str(len(asked)))
        self.numbers[1].set(f"{sum(e['ms'] for e in asked) / len(asked) / 1000:.1f} s" if asked else "–")

    def code(self):
        s = settings()
        flags = f" --port {s['server_port']}" + (" --lan" if s["server_lan"] else "") + (f" --key {s['server_key']}" if s["server_key"] else "") + (" --cors" if s["server_cors"] else "")
        return [(L("Penceresiz, terminalden", "Without a window, from the terminal"), "llmcompoz serve" + flags),
                (L("Modelleri listele", "List the models"), f"curl {self.address.text()}/models")]


__all__ = ["LibraryPage", "DiscoverPage", "ServerPage"]
