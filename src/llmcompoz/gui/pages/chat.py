"""Talking to a model: conversations are kept as small files in the program's own folder."""
from __future__ import annotations

import base64
import json
import time
import uuid
from pathlib import Path

from PySide6.QtCore import QBuffer, QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap, QTextCharFormat, QTextCursor, QTextDocument, QTextFormat
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QLabel, QListWidget, QListWidgetItem, QMenu, QPlainTextEdit, QScrollArea,
                               QSizePolicy)

from ...core import library
from ...core.paths import L, data_dir, human_count, settings, write_atomic
from ...core.config import Sampling
from .. import icons, theme
from ..dialogs import ask_text, confirm, tell
from ..widgets import button, card, clear, column, copy, hold, row, scroll, text
from .base import Page
from .run import SamplingDials


def folder() -> Path:
    return data_dir() / "chats"


def new_chat() -> dict:
    return {"id": uuid.uuid4().hex[:12], "title": "", "created": time.time(), "changed": time.time(), "model": "", "system": "", "messages": []}


def saved_chats() -> list[dict]:
    out = []
    for path in folder().glob("*.json") if folder().exists() else []:
        try:
            chat = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(chat.get("messages"), list):
                out.append({**new_chat(), **chat})
        except (OSError, ValueError, AttributeError):
            continue
    return sorted(out, key=lambda c: -c["changed"])


def packed(image: QImage) -> str:
    """A picture as text: at most 1024 points wide, because the model looks at no more than that."""
    if max(image.width(), image.height()) > 1024:
        image = image.scaled(1024, 1024, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    flat = QImage(image.size(), QImage.Format.Format_RGB32)  # JPEG has no see-through parts; paper goes behind them
    flat.fill(Qt.GlobalColor.white)
    g = QPainter(flat)
    g.drawImage(0, 0, image)
    g.end()
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    flat.save(buffer, "JPEG", 88)
    return "data:image/jpeg;base64," + base64.b64encode(bytes(buffer.data())).decode()


def _thumb(data: str) -> QLabel:
    lab, pix = QLabel(), QPixmap()
    try:
        pix.loadFromData(base64.b64decode(data.split(",", 1)[1]))
    except (ValueError, IndexError):
        pass
    if not pix.isNull():
        lab.setPixmap(pix.scaledToHeight(theme.px(110), Qt.TransformationMode.SmoothTransformation))
    return lab


def _content(turn: dict):
    if not turn.get("images"):
        return turn["content"]
    return [*({"type": "image_url", "image_url": {"url": x}} for x in turn["images"]), {"type": "text", "text": turn["content"]}]


def dressed(words: str) -> str:
    """Markdown as rich text, with code on a sheet of its own and long lines allowed to wrap."""
    if not words:
        return ""
    doc = QTextDocument()
    doc.setDefaultFont(theme.font(10.5))
    doc.setMarkdown(words, QTextDocument.MarkdownFeature.MarkdownNoHTML | QTextDocument.MarkdownFeature.MarkdownDialectGitHub)
    cursor, block = QTextCursor(doc), doc.begin()
    while block.isValid():
        look = block.blockFormat()
        if look.hasProperty(QTextFormat.Property.BlockCodeFence) or look.hasProperty(QTextFormat.Property.BlockCodeLanguage) or look.nonBreakableLines():
            look.setNonBreakableLines(False)
            look.setBackground(theme.color(theme.p.field))
            cursor.setPosition(block.position())
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
            cursor.setBlockFormat(look)
            ink = QTextCharFormat()
            ink.setFontFamilies(["Compoz Mono", "monospace"])
            cursor.mergeCharFormat(ink)
        else:
            look.setLineHeight(125, 1)                    # per cent
            cursor.setPosition(block.position())
            cursor.setBlockFormat(look)
        block = block.next()
    return doc.toHtml()


class Message(QFrame):
    """One turn. What the person says stands on a sheet; the answer is plain text on the page."""

    def __init__(self, page: "ChatPage", turn: dict):
        super().__init__()
        self.page, self.turn = page, turn
        mine = turn["role"] == "user"
        self.setObjectName("mine" if mine else "")
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.body.setOpenExternalLinks(True)
        self.body.setTextFormat(Qt.TextFormat.PlainText if mine else Qt.TextFormat.RichText)
        self.body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.think = QLabel()
        self.think.setObjectName("small")
        self.think.setWordWrap(True)
        self.think.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.think.hide()
        self.unfold = button("", self._fold, "link")
        self.unfold.hide()
        self.note = text("", "small", False)
        self.note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.copy = button(L("Kopyala", "Copy"), lambda: copy(self.turn["content"], self.copy), "link")
        self.again = button(L("Yeniden yaz", "Write again"), page.again, "link")
        self.foot = hold(row(self.copy, self.again, self.note, spacing=14, stretch_last=True))
        self.foot.setVisible(not mine)
        shown = row(*[_thumb(x) for x in turn.get("images", [])], None, spacing=8)
        self.setLayout(column(shown, self.unfold, self.think, self.body, self.foot, spacing=5, margins=(14, 10, 14, 10) if mine else (2, 4, 2, 6)))
        self.open = False
        self.show_turn()

    def _fold(self) -> None:
        self.open = not self.open
        self.show_turn()

    def show_turn(self, live: bool = False) -> None:
        t = self.turn
        words = t["content"] or (("…" if live else "") if not t.get("thinking") else "")
        self.body.setText(words if t["role"] == "user" else dressed(words))
        self.body.setVisible(bool(words))
        thinking = t.get("thinking", "").strip()
        self.unfold.setVisible(bool(thinking))
        if thinking:
            busy = live and not t["content"]
            self.unfold.setText(L("Düşünüyor", "Thinking") if busy else L("Düşünceleri gizle", "Hide its thoughts") if self.open else L("Düşüncelerini göster", "Show its thoughts"))
            self.think.setText(thinking if self.open or not busy else thinking[-400:])
            self.think.setVisible(self.open or busy)
        self.foot.setVisible(t["role"] == "assistant" and not live)
        bits = [t["model"]] if t.get("model") else []
        if t.get("tokens"):
            bits.append(L(f"{t['tokens']} token, saniyede {t.get('speed', 0):.1f}", f"{t['tokens']} tokens, {t.get('speed', 0):.1f} a second"))
        if t.get("cut"):
            bits.append(L("yarıda kesildi", "cut short"))
        self.note.setText(", ".join(bits))


class Entry(QPlainTextEdit):
    send = Signal()
    picture = Signal(QImage)

    def canInsertFromMimeData(self, source) -> bool:
        return source.hasImage() or source.hasUrls() or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source) -> None:
        """Pasting and dropping: a picture goes to the model, anything else is text."""
        paths = [u.toLocalFile() for u in source.urls() if u.isLocalFile()]
        images = [QImage(p) for p in paths if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"))]
        if not images and source.hasImage():
            images = [QImage(source.imageData())]
        for image in images:
            self.picture.emit(image)
        if not images:
            super().insertFromMimeData(source)

    def __init__(self):
        super().__init__()
        self.textChanged.connect(self._fit)
        self._fit()

    def _fit(self) -> None:
        lines = max(1, min(8, int(self.document().size().height())))
        self.setFixedHeight(int(lines * self.fontMetrics().lineSpacing() + theme.px(24)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self, self._fit)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return self.send.emit()
        super().keyPressEvent(event)


class ChatPage(Page):
    room = Signal()
    key, lessons = "chat", ["instruct", "sampling", "cache"]

    def __init__(self, state):
        super().__init__(state)
        self.list = QListWidget()
        self.list.setFixedWidth(theme.px(190))
        self.list.itemClicked.connect(lambda i: self.open(i.data(Qt.ItemDataRole.UserRole)))
        self.list.itemActivated.connect(lambda i: self.open(i.data(Qt.ItemDataRole.UserRole)))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.model = QComboBox()
        self.model.setMinimumWidth(theme.px(280))
        self.model.activated.connect(lambda _i: self.load())
        self.status = text("", "small", False)
        self.unload = button(L("Bellekten çıkar", "Unload"), state.runtime.unload)
        self.tune = button(L("Ayarlar", "Settings"), self._toggle_tune)
        self.tune.setCheckable(True)
        self.space = column(spacing=14, margins=(4, 8, 10, 8))
        self.space.addStretch(1)
        inner = hold(self.space)
        self.area: QScrollArea = scroll(inner)
        self.area.viewport().installEventFilter(self)
        self.entry = Entry()
        self.entry.setPlaceholderText(L("Bir şey yaz. Enter gönderir, Shift+Enter satır atlar.", "Write something. Enter sends, Shift+Enter starts a new line."))
        self.entry.send.connect(self.send)
        self.attach = button("", self._pick_picture, tip=L("Resim ekle. Sürükleyip bırakabilir ya da yapıştırabilirsin.", "Add a picture. You can also drop or paste one."))
        self.attach.setIcon(icons.icon("image", theme.p.ink, theme.px(20)))
        self.attach.setIconSize(QSize(theme.px(20), theme.px(20)))
        self.attach.setAccessibleName(L("Resim ekle", "Add a picture"))
        self.entry.picture.connect(self.add_picture)
        self.pictures: list[str] = []
        self.tray = row(spacing=8)
        self.tray_box = hold(self.tray)
        self.tray_box.hide()
        self.go_button = button(L("Gönder", "Send"), self.send, "primary")
        self.system = QPlainTextEdit()
        self.system.setPlaceholderText(L("Örnek: Kısa ve Türkçe cevap ver.", "For example: Answer briefly."))
        self.system.setFixedHeight(theme.px(84))
        self.system.textChanged.connect(self._system)
        self.dials = SamplingDials(Sampling(temperature=0.7, top_p=0.95, top_k=40, max_tokens=2048), own=False)
        self.panel = scroll(hold(column(text(L("Modele not (sistem mesajı)", "Note to the model (system prompt)"), "head"), self.system, self.dials, None, spacing=10,
                                        margins=(4, 0, 12, 0))))
        self.panel.setFixedWidth(theme.px(270))
        self.panel.hide()
        entry = row(self.attach, self.entry, self.go_button, spacing=10)
        entry.setStretch(1, 1)
        entry.setAlignment(self.attach, Qt.AlignmentFlag.AlignBottom)
        entry.setAlignment(self.go_button, Qt.AlignmentFlag.AlignBottom)
        self.problem = text("", "bad")
        self.problem.hide()
        middle = column(self.area, self.problem, self.tray_box, entry, spacing=8)
        middle.setStretch(0, 1)
        middle.setContentsMargins(16, 10, 14, 14)
        chats = card(button(L("Yeni sohbet", "New chat"), self.fresh), self.list, spacing=8, pad=10)
        chats.layout().setStretch(1, 1)
        body = row(chats, hold(middle, "sheet"), self.panel, spacing=14)
        body.setStretch(1, 1)
        self.frame(L("Sohbet", "Chat"),
                   L("Hiçbir şey bilgisayarından çıkmaz: model burada çalışır, konuşmalar burada saklanır.",
                     "Nothing leaves your computer: the model runs here and the conversations are kept here."),
                   row(self.model, self.unload, self.status, None, self.tune, spacing=10), body)
        self.layout().setStretch(2, 1)
        self.chat, self.widgets, self.job, self.loading, self.live = new_chat(), [], None, None, None
        self.items: list[library.Item] = []
        self.stick, self.waiting = True, False
        self.area.verticalScrollBar().rangeChanged.connect(lambda _a, b: self.stick and self.area.verticalScrollBar().setValue(b))
        self.area.verticalScrollBar().sliderMoved.connect(lambda v: setattr(self, "stick", v >= self.area.verticalScrollBar().maximum() - 30))
        self.paint = QTimer(self, interval=70)
        self.paint.timeout.connect(self._paint)
        state.library_changed.connect(lambda: self.isVisible() and self._models())
        state.runtime_changed.connect(self._runtime)
        self._list()
        self._models()
        self._show()

    def eventFilter(self, _obj, event) -> bool:
        if event.type() == QEvent.Type.Wheel:
            bar = self.area.verticalScrollBar()
            self.stick = event.angleDelta().y() < 0 and bar.value() >= bar.maximum() - 60
        return False

    def enter(self) -> None:
        self._models()
        self._runtime()
        self.entry.setFocus()

    # ------------------------------------------------------------------ the model
    def _models(self) -> None:
        self.items = [i for i in self.state.items() if not i.error and not (i.info and i.info.is_embedding)]
        rt, before = self.state.runtime, self.model.currentIndex()
        wanted = rt.item.id if rt.loaded else self.chat["model"] or (self.model.itemData(before) if before > 0 else "")
        self.model.clear()
        self.model.addItem(L("Bir model seç", "Choose a model") if self.items else L("Henüz model yok", "No models yet"), "")
        for i in self.items:
            self.model.addItem(i.name + (f"  ({human_count(i.params)})" if i.params else ""), i.id)
        self.model.setCurrentIndex(max(0, self.model.findData(wanted)))
        self._runtime()

    def choose(self, item: library.Item) -> None:
        self._models()
        self.model.setCurrentIndex(max(0, self.model.findData(item.id)))
        self.load()

    def chosen(self) -> library.Item | None:
        return next((i for i in self.items if i.id == self.model.currentData()), None)

    def load(self, then=None) -> None:
        item = self.chosen()
        if item is None:
            return
        if item.kind == "gguf" and not self.need_engine() or item.kind == "own" and not self.need_torch():
            return
        if self.job:
            self.job.stop()
        if self.loading:
            self.loading.mute()
        self._error("")
        begun = time.time()
        self.loading = self.work(lambda r, stop: self.state.runtime.load(item, 0, stop) or True, None, lambda _r: self._loaded(begun, then),
                                 lambda e: self._loaded(begun, None, str(e)), lambda: self._loaded(begun, None))
        self._runtime()

    def _loaded(self, begun: float, then, error: str = "") -> None:
        self.loading = None
        self._error(error)
        self._runtime()
        waiting, self.waiting = self.waiting, False
        if not error and (then or waiting):
            (then or self.send)()

    def _error(self, words: str) -> None:
        self.problem.setText(words)
        self.problem.setVisible(bool(words))

    def _runtime(self) -> None:
        rt = self.state.runtime
        self.unload.setVisible(rt.loaded)
        self.attach.setVisible(bool(self.chosen() and self.chosen().vision))
        if self.loading:
            self.status.setText(L("Yükleniyor. Büyük modellerde bir dakika sürebilir.", "Loading. Large models can take a minute."))
        elif rt.loaded:
            own = L(", soru cevaplamaz; yazdığını sürdürür. İnce ayar sayfasında öğretebilirsin", ", does not answer; it writes on. Teach it on the Fine-tune page") if rt.own and not rt.own.chat else ""
            self.attach.setVisible(bool(rt.item.vision))
            self.status.setText(L(f"Hazır, bağlam {rt.context} token", f"Ready, context {rt.context} tokens") + own)
        elif not self.items:
            self.status.setText(L("Keşfet sayfasından bir model indir ya da kendi modelini eğit.", "Download one on the Discover page, or train your own."))
        else:
            self.status.setText("")

    # ------------------------------------------------------------------ conversations
    def _list(self) -> None:
        self.chats = saved_chats()
        self.list.clear()
        for c in self.chats:
            item = QListWidgetItem(c["title"] or L("Adsız", "Untitled"))
            item.setData(Qt.ItemDataRole.UserRole, c["id"])
            item.setToolTip(time.strftime("%d.%m.%Y %H:%M", time.localtime(c["changed"])))
            self.list.addItem(item)
            if c["id"] == self.chat["id"]:
                self.list.setCurrentItem(item)

    def _save(self) -> None:
        if self.chat["messages"]:
            self.chat["changed"] = time.time()
            write_atomic(folder() / f"{self.chat['id']}.json", json.dumps(self.chat, ensure_ascii=False, indent=1))
            self._list()

    def fresh(self) -> None:
        self._halt()
        system = self.chat["system"]
        self.chat = {**new_chat(), "system": system}
        self.list.setCurrentRow(-1)
        self._show()
        self.entry.setFocus()

    def open(self, chat_id: str) -> None:
        if chat_id != self.chat["id"]:
            self._halt()
            self.chat = next((c for c in self.chats if c["id"] == chat_id), self.chat)
            self._show()
            self._models()

    def _menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        if not item:
            return
        chat = next(c for c in self.chats if c["id"] == item.data(Qt.ItemDataRole.UserRole))
        path = folder() / f"{chat['id']}.json"
        menu = QMenu(self)
        rename, export, delete = menu.addAction(L("Yeniden adlandır", "Rename")), menu.addAction(L("Metin olarak kaydet…", "Save as text…")), menu.addAction(L("Sil", "Delete"))
        did = menu.exec(self.list.mapToGlobal(pos))
        if did is rename:
            name = ask_text(self.window(), L("Yeni ad", "New name"), chat["title"])
            if name:
                chat["title"] = name
                if chat["id"] == self.chat["id"]:
                    self.chat["title"] = name
                write_atomic(path, json.dumps(chat, ensure_ascii=False, indent=1))
        elif did is export:
            target, _ = QFileDialog.getSaveFileName(self.window(), L("Metin olarak kaydet", "Save as text"), str(Path.home() / f"{chat['title'][:40] or 'chat'}.md"), "Markdown (*.md)")
            if target:
                who = {"user": L("Sen", "You"), "assistant": L("Model", "Model")}
                try:
                    Path(target).write_text(f"# {chat['title']}\n\n" + "\n\n".join(f"**{who.get(m['role'], m['role'])}:** {m['content']}" for m in chat["messages"]) + "\n", encoding="utf-8")
                except OSError as error:
                    tell(self.window(), str(error))
        elif did is delete and confirm(self.window(), L(f"“{chat['title']}” silinsin mi?", f"Delete “{chat['title']}”?"), L("Sil", "Delete")):
            path.unlink(missing_ok=True)
            if chat["id"] == self.chat["id"]:
                self._halt()
                self.chat = new_chat()
                self._show()
        self._list()

    def _show(self) -> None:
        clear(self.space)
        self.widgets = []
        self.system.blockSignals(True)
        self.system.setPlainText(self.chat["system"])
        self.system.blockSignals(False)
        if not self.chat["messages"]:
            ideas = L("Bana kısa bir masal anlat.|Fotosentezi bir çocuğa anlatır gibi anlat.|Python'da bir metindeki kelimeleri sayan bir fonksiyon yaz.",
                      "Tell me a short tale.|Explain photosynthesis as you would to a child.|Write a Python function that counts the words in a text.").split("|")
            self.space.addStretch(1)
            self.space.addWidget(text(L("Bir model seç ve yaz. Şunlardan biriyle de başlayabilirsin:", "Choose a model and write. Or begin with one of these:"), "soft"))
            for idea in ideas:
                self.space.addLayout(row(button(idea, lambda x=idea: (self.entry.setPlainText(x), self.send()), "link"), None))
            self.space.addStretch(2)
        else:
            for turn in self.chat["messages"]:
                self._add(turn)
            self.space.addStretch(1)
            self._last()
        self.stick = True

    def _add(self, turn: dict) -> Message:
        m = Message(self, turn)
        self.widgets.append(m)
        self.space.addWidget(m)
        return m

    def _last(self) -> None:
        for w in self.widgets:
            w.again.setVisible(w is self.widgets[-1])

    # ------------------------------------------------------------------ pictures
    def _pick_picture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.window(), L("Resim ekle", "Add a picture"), str(Path.home()),
                                              L("Resimler (*.png *.jpg *.jpeg *.webp *.bmp *.gif)", "Pictures (*.png *.jpg *.jpeg *.webp *.bmp *.gif)"))
        if path:
            self.add_picture(QImage(path))

    def add_picture(self, image: QImage) -> None:
        item = self.chosen()
        if image.isNull():
            return self._error(L("Bu resim açılamadı.", "This picture could not be opened."))
        if not item or not item.vision:
            return self._error(L("Bu model resim göremez. Keşfet sayfasında “Resim görebilir” yazan bir model indir.",
                                 "This model cannot see pictures. Download one marked “Can see pictures” on the Discover page."))
        self._error("")
        self.pictures = [*self.pictures, packed(image)][-4:]
        self._tray()

    def _tray(self) -> None:
        clear(self.tray)
        for i, x in enumerate(self.pictures):
            def drop(i=i) -> None:
                del self.pictures[i]
                self._tray()

            self.tray.addWidget(hold(column(_thumb(x), button(L("Çıkar", "Remove"), drop, "link"), spacing=2)))
        self.tray.addStretch(1)
        self.tray_box.setVisible(bool(self.pictures))

    # ------------------------------------------------------------------ asking
    def _system(self) -> None:
        self.chat["system"] = self.system.toPlainText()

    def _toggle_tune(self) -> None:
        self.wide = self.tune.isChecked()
        self.panel.setVisible(self.wide)
        self.room.emit()

    def send(self) -> None:
        if self.job:
            self.job.stop()
            return
        words = self.entry.toPlainText().strip()
        if self.pictures and not words:
            words = L("Bu resimde ne var?", "What is in this picture?")
            self.entry.setPlainText(words)
        if not words:
            return
        if self.loading:                                  # it goes as soon as the model is there
            self.waiting = True
            return self.status.setText(L("Model yüklenince gönderilecek.", "It will be sent when the model has loaded."))
        if not self.state.runtime.loaded:
            if self.chosen() is None:
                if len(self.items) != 1:
                    return self._error(L("Önce yukarıdan bir model seç.", "Choose a model above first.") if self.items else
                                       L("Henüz model yok. Keşfet sayfasından bir tane indir.", "There is no model yet. Download one on the Discover page."))
                self.model.setCurrentIndex(1)
            return self.load(self.send)
        self.entry.clear()
        if not self.chat["messages"]:
            clear(self.space)
            self.chat["title"] = " ".join(words.split())[:48]
        else:
            self.space.takeAt(self.space.count() - 1)
        turn = {"role": "user", "content": words}
        if self.pictures:
            turn["images"], self.pictures = self.pictures, []
            self._tray()
        self.chat["messages"].append(turn)
        self._add(turn)
        self._answer()

    def again(self) -> None:
        if self.job or not self.chat["messages"] or self.chat["messages"][-1]["role"] != "assistant":
            return
        if not self.state.runtime.loaded:
            if self.chosen() is None:
                return self._error(L("Önce yukarıdan bir model seç.", "Choose a model above first."))
            return self.load(self.again)
        self.chat["messages"].pop()
        self.widgets.pop().deleteLater()
        self.space.takeAt(self.space.count() - 1)
        self._answer()

    def _answer(self) -> None:
        rt = self.state.runtime
        self._error("")
        messages = [{"role": m["role"], "content": _content(m) if rt.item.vision else m["content"]} for m in self.chat["messages"]]
        if self.chat["system"].strip():
            messages.insert(0, {"role": "system", "content": self.chat["system"].strip()})
        turn = {"role": "assistant", "content": "", "thinking": "", "model": rt.item.name}
        self.chat["messages"].append(turn)
        self.chat["model"] = rt.item.id
        self.live = self._add(turn)
        self.live.show_turn(True)
        self.space.addStretch(1)
        self._last()
        self.stick = True
        self.go_button.setText(L("Durdur", "Stop"))
        s = self.dials.value()
        if rt.own:
            s.max_tokens = min(s.max_tokens, 200)
            if rt.own.chat:                               # a network this small needs a steady hand
                s.temperature = min(s.temperature, 0.2)

        def work(_report, stopped):
            for piece in rt.chat(messages, s, stopped):
                if piece.done:
                    turn.update(tokens=piece.tokens, speed=round(piece.per_second, 1), cut=piece.reason in ("length", "stopped"))
                else:
                    turn["content"] += piece.text
                    turn["thinking"] += piece.thinking
            return True

        self.job = self.work(work, None, lambda _r: self._over(), lambda e: self._over(str(e)), self._over)
        self.paint.start()

    def _paint(self) -> None:
        if self.live:
            begun = time.perf_counter()
            self.live.show_turn(True)
            self.paint.setInterval(int(max(70, (time.perf_counter() - begun) * 4000)))   # long answers are drawn less often

    def _over(self, error: str = "") -> None:
        self.paint.stop()
        self.job = None
        self.go_button.setText(L("Gönder", "Send"))
        self._error(error)
        if self.live:
            turn = self.live.turn
            turn["content"] = turn["content"].strip()
            if not turn["content"] and not turn.get("thinking"):
                if turn in self.chat["messages"]:
                    self.chat["messages"].remove(turn)
                self.widgets.remove(self.live)
                self.live.deleteLater()
            else:
                self.live.show_turn()
        self.live = None
        self._save()
        self.notes_changed.emit()

    def _halt(self) -> None:
        """Leave the conversation that is open: what was written so far is kept."""
        if self.job:
            self.job.mute()
            self.live and self.live.turn.update(cut=True)
            self._over()

    def code(self):
        rt = self.state.runtime
        name = rt.item.id if rt.loaded else self.model.currentData() or "model"
        s = self.dials.value()
        return [(L("Terminalde sohbet", "Chat in the terminal"), f"llmcompoz chat {name} --temp {s.temperature:g}"),
                (L("Sunucuya sorarak", "By asking the server"), f'curl http://localhost:{settings()["server_port"]}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n'
                 f'  -d \'{{"model": "{name}", "temperature": {s.temperature:g}, "messages": [{{"role": "user", "content": "…"}}]}}\'')]


__all__ = ["ChatPage"]
