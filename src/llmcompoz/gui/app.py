"""The window."""
from __future__ import annotations

import os
import sys
import tempfile
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QStackedWidget, QVBoxLayout, QWidget

from .. import __version__
from ..core import shortcut
from ..core.paths import L, data_dir, human_bytes, settings
from ..learn.lessons import lesson
from . import icons, theme
from .dialogs import EngineDialog, SettingsDialog, ThemeDialog, TorchDialog, about, confirm, tell
from .pages.base import area_color
from .pages.chat import ChatPage
from .pages.home import HomePage
from .pages.learn import AcademyPage, ComparePage
from .pages.make import NetworkPage, TextPage, TokensPage
from .pages.ready import DiscoverPage, LibraryPage, ServerPage
from .pages.run import TrainingPage, WritePage, XrayPage
from .pages.tune import TunePage
from .state import State
from .strip import STAGES, Strip
from .widgets import Choice, Code, Job, button, clear, column, hold, prose, row, scroll, text

SITE = "https://github.com/bayramkotan/LLMcompoz"


def groups() -> list[tuple[str, list[tuple[str, str]]]]:
    return [("", [("home", L("Başlangıç", "Home"))]),
            (L("Kendi modelini kur", "Build your own"), [("text", L("Metin", "Text")), ("tokens", L("Token", "Tokens")), ("network", L("Ağ", "Network")),
                                                         ("training", L("Eğitim", "Training")), ("write", L("Yazdır", "Write")), ("tune", L("İnce ayar", "Fine-tune")), ("xray", L("Röntgen", "X-ray"))]),
            (L("Hazır model çalıştır", "Run ready-made ones"), [("library", L("Kitaplık", "Library")), ("discover", L("Keşfet", "Discover")),
                                                                ("chat", L("Sohbet", "Chat")), ("server", L("Sunucu", "Server"))]),
            (L("Öğren", "Learn"), [("academy", L("Akademi", "Academy")), ("compare", L("Yan yana", "Side by side"))])]


PAGES = {"home": HomePage, "text": TextPage, "tokens": TokensPage, "network": NetworkPage, "training": TrainingPage, "write": WritePage, "tune": TunePage, "xray": XrayPage,
         "library": LibraryPage, "discover": DiscoverPage, "chat": ChatPage, "server": ServerPage, "academy": AcademyPage, "compare": ComparePage}


class Notes(QWidget):
    """Beside every page: what is going on here, and the same thing as commands."""

    def __init__(self, open_lesson):
        super().__init__()
        self.setObjectName("notes")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedWidth(theme.px(300))
        self.open_lesson, self.page, self.shown = open_lesson, None, None
        self.tab = Choice([("words", L("Anlatım", "Explained")), ("code", L("Kod", "Code"))], kind="tab")
        self.tab.changed.connect(lambda _v: self.refresh(True))
        self.level = Choice([("simple", L("Sade", "Plain")), ("deep", L("Derin", "In depth"))], settings()["level"])
        self.level.changed.connect(lambda v: (settings().__setitem__("level", v), self.refresh(True)))
        self.space = column(spacing=10, margins=(0, 0, 8, 0))
        self.area = scroll(hold(self.space))
        box = column(self.tab, self.area, row(self.level, None), spacing=10, margins=(18, 14, 10, 14))
        box.setStretch(1, 1)
        self.setLayout(box)
        self.later = QTimer(self, singleShot=True, interval=120)
        self.later.timeout.connect(self.refresh)

    def show_page(self, page) -> None:
        self.page = page
        self.level.set(settings()["level"])
        self.refresh(True)

    def refresh(self, force: bool = False) -> None:
        if not self.page or not self.isVisible() and not force:
            return
        words = self.tab.value == "words"
        what = (self.page.key, tuple(self.page.lessons), settings()["level"]) if words else (self.page.key, tuple(self.page.code()))
        self.level.setVisible(words)
        if what == self.shown and not force:
            return
        self.shown = what
        clear(self.space)
        add = self.space.addWidget
        if words:
            lessons = [lesson(x) for x in self.page.lessons] or [lesson("model")]
            for one in lessons:
                add(text(L(*one.title), "head"))
                add(prose(L(*(one.deep if settings()["level"] == "deep" else one.simple))))
                if one.formula and settings()["level"] == "deep":
                    add(text(L(*one.formula), "mono"))
                add(button(L("Akademi'de dene", "Try it in the Academy") if one.demo else L("Akademi'de aç", "Open in the Academy"), lambda i=one.id: self.open_lesson(i), "link"))
                self.space.addSpacing(8)
        else:
            rows = self.page.code()
            add(text(L("Bu sayfanın yaptığını terminalden ya da kendi programından da yapabilirsin. Ayarları değiştirdikçe satırlar da değişir.",
                       "What this page does you can also do in the terminal or in a program of your own. The lines follow your settings."), "small"))
            for name, words_ in rows:
                add(text(name, "head"))
                add(Code(words_))
        self.space.addStretch(1)


class Window(QMainWindow):
    def __init__(self, state: State):
        super().__init__()
        self.state = state
        self.setWindowTitle("LLMcompoz")
        self.pages: dict[str, QWidget] = {}
        self.current = "home"
        self.store = QSettings(str(data_dir() / "window.ini"), QSettings.Format.IniFormat)
        self.resize(1440, 900)
        self.setMinimumSize(1160, 660)
        place = self.store.value("geometry")
        if isinstance(place, QByteArray):
            self.restoreGeometry(place)
        self.news = QTimer(self, singleShot=True, interval=1500)
        self.news.timeout.connect(self.check_updates)
        state.training.news.connect(self._status)
        state.training.ended.connect(lambda _e: self._status())
        state.tuning.news.connect(self._status)
        state.tuning.ended.connect(lambda _e: self._status())
        state.downloads.changed.connect(self._status)
        state.runtime_changed.connect(self._status)
        state.downloads.finished.connect(lambda d: self.say(L(f"{d.name} indi.", f"{d.name} has been downloaded.")))
        for i, key in enumerate(PAGES):
            if i < 10:
                QShortcut(QKeySequence(f"Ctrl+{(i + 1) % 10}"), self, lambda k=key: self.show_page(k))
        self.build()
        if settings()["check_updates"] and "LLMCOMPOZ_QUIET" not in os.environ:
            self.news.start()

    # ------------------------------------------------------------------ putting it together
    def build(self) -> None:
        theme.use(settings()["theme"])
        QApplication.instance().setStyleSheet(with_marks(theme.stylesheet()))
        QApplication.instance().setFont(theme.font(10))
        for page in self.pages.values():
            page.drop()
        old = self.centralWidget()
        self.pages, self.buttons = {}, {}
        side = QWidget()
        side.setObjectName("side")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        side.setFixedWidth(theme.px(206))
        box = QVBoxLayout(side)
        box.setContentsMargins(12, 16, 12, 12)
        box.setSpacing(1)
        name = QLabel("LLMcompoz")
        name.setFont(theme.font(15, True, "Compoz Display"))
        name.setStyleSheet("font-family: 'Compoz Display'; font-size: %spt; font-weight: 700; color: #FFFFFF;" % theme.pt(15))
        badge = QLabel()
        badge.setPixmap(icon().pixmap(theme.px(30), theme.px(30)))
        head = row(badge, name, None, spacing=9)
        head.setContentsMargins(6, 0, 0, 8)
        box.addLayout(head)
        self.group = QButtonGroup(self)
        for title, rows in groups():
            if title:
                lab = QLabel(title)
                lab.setObjectName("group")
                box.addWidget(lab)
            for key, words in rows:
                b = button(words, lambda k=key: self.show_page(k))
                b.setIcon(icons.icon(key, "#FFFFFF" if key == "home" or theme.p.name[1] == "High contrast" else area_color(key, True), theme.px(18)))
                b.setIconSize(QSize(theme.px(18), theme.px(18)))
                b.setCheckable(True)
                b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                self.group.addButton(b)
                self.buttons[key] = b
                box.addWidget(b)
        box.addStretch(1)
        looks = button(L(f"Tema: {L(*theme.p.name)}", f"Theme: {L(*theme.p.name)}"), self.choose_theme)
        looks.setIcon(icons.icon("palette", "#CDD5F0", theme.px(18)))
        looks.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        box.addWidget(looks)
        self.strip = Strip(self.state)
        self.strip.go.connect(self.show_page)
        self.stack = QStackedWidget()
        self.notes = Notes(self.open_lesson)
        middle = QVBoxLayout()
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(0)
        middle.addWidget(self.strip)
        middle.addWidget(self.stack, 1)
        whole = QWidget()
        whole.setObjectName("room")
        line = QHBoxLayout(whole)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        line.addWidget(side)
        line.addLayout(middle, 1)
        line.addWidget(self.notes)
        self.setCentralWidget(whole)
        if old:
            old.deleteLater()
        self.setFont(theme.font(10))
        for part in (self.menuBar(), self.statusBar()):
            part.setFont(theme.font(10))
        self._menus()
        self.left, self.right = QLabel(), QLabel()
        bar = self.statusBar()
        for w in bar.findChildren(QLabel):
            bar.removeWidget(w)
            w.deleteLater()
        self.left, self.right = QLabel(), QLabel()
        bar.addWidget(self.left, 1)
        bar.addPermanentWidget(self.right)
        bar.setSizeGripEnabled(False)
        self.show_page(self.current)
        self._status()

    def page(self, key: str):
        """Pages are made when they are first wanted; that keeps the start quick."""
        if key not in self.pages:
            page = PAGES[key](self.state)
            page.go.connect(self.show_page)
            page.notes_changed.connect(lambda k=key: k == self.current and self.notes.later.start())
            if key == "chat":
                page.room.connect(self._place_notes)
            if key == "home":
                page.quick.connect(self._quick)
            for signal, target in (("chat", self._chat), ("xray", self._xray), ("compare", self._compare)):
                if key in ("home", "library", "discover", "tune") and hasattr(page, signal):
                    getattr(page, signal).connect(target)
            self.pages[key] = page
            self.stack.addWidget(scroll(page))
        return self.pages[key]

    def show_page(self, key: str) -> None:
        page = self.page(key)
        self.current = key
        self.buttons[key].setChecked(True)
        self.strip.setVisible(key in STAGES)
        self.strip.current = key
        self.strip.update()
        self.stack.setCurrentIndex(list(self.pages).index(key))
        self.stack.setFocus()
        self._place_notes()
        page.enter()
        self.notes.show_page(page)

    def open_lesson(self, lesson_id: str) -> None:
        self.show_page("academy")
        self.pages["academy"].open(lesson_id)

    def _quick(self) -> None:
        self.show_page("training")
        self.pages["training"].begin()

    def _chat(self, item) -> None:
        self.show_page("chat")
        self.pages["chat"].choose(item)

    def _xray(self, item) -> None:
        self.page("xray").line.setText("")
        self.page("xray").xray = True                     # the page must not open its own choice first
        self.show_page("xray")
        self.pages["xray"].xray = None
        self.pages["xray"].open(item)

    def _compare(self, item) -> None:
        self.page("compare").open(item)
        self.show_page("compare")

    # ------------------------------------------------------------------ menus
    def _menus(self) -> None:
        bar = self.menuBar()
        bar.clear()

        def add(menu, words, what, keys=None):
            a = menu.addAction(words)
            a.triggered.connect(lambda _=False: what())
            if keys:
                a.setShortcut(keys)
            return a

        m = bar.addMenu(L("&Dosya", "&File"))
        add(m, L("Metin dosyası aç…", "Open a text file…"), lambda: (self.show_page("text"), self.pages["text"].open_file()), QKeySequence.StandardKey.Open)
        add(m, L("Yeni sohbet", "New chat"), lambda: (self.show_page("chat"), self.pages["chat"].fresh()), QKeySequence.StandardKey.New)
        add(m, L("Programın klasörünü aç", "Open the program's folder"), lambda: (data_dir().mkdir(parents=True, exist_ok=True), QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir())))))
        m.addSeparator()
        add(m, L("Çık", "Quit"), self.close, QKeySequence("Ctrl+Q"))
        m = bar.addMenu(L("&Görünüm", "&View"))
        for i, (_title, rows) in enumerate(groups()):
            if i:
                m.addSeparator()
            for key, words in rows:
                at = list(PAGES).index(key)
                a = add(m, words + (f"\tCtrl+{(at + 1) % 10}" if at < 10 else ""), lambda k=key: self.show_page(k))
        m.addSeparator()
        a = m.addAction(L("Anlatım ve kod paneli", "Notes and code beside the page"))
        a.setCheckable(True)
        a.setChecked(settings()["explain_open"])
        a.setShortcut("F9")
        a.toggled.connect(self._notes)
        add(m, L("Tema…", "Theme…"), self.choose_theme)
        m = bar.addMenu(L("&Araçlar", "&Tools"))
        add(m, L("PyTorch'u kur ya da güncelle…", "Install or update PyTorch…"), lambda: TorchDialog(self).exec() and self.state.project_changed.emit())
        add(m, L("llama.cpp'yi kur ya da güncelle…", "Install or update llama.cpp…"), lambda: EngineDialog(self).exec() and self.state.runtime_changed.emit())
        m.addSeparator()
        add(m, L("Masaüstüne kısayol koy", "Create a desktop shortcut"), self._shortcut)
        m.addSeparator()
        add(m, L("Ayarlar…", "Settings…"), self.settings, "Ctrl+,")
        m = bar.addMenu(L("&Yardım", "&Help"))
        add(m, L("Akademi", "Academy"), lambda: self.show_page("academy"), "F1")
        add(m, L("GitHub sayfası", "GitHub page"), lambda: QDesktopServices.openUrl(QUrl(SITE)))
        add(m, L("Sorun bildir", "Report a problem"), lambda: QDesktopServices.openUrl(QUrl(SITE + "/issues")))
        add(m, L("Yeni sürüm var mı?", "Is there a new version?"), lambda: self.check_updates(True))
        m.addSeparator()
        add(m, L("Hakkında", "About"), lambda: about(self))

    def _place_notes(self) -> None:
        """The notes give way in a narrow window, and in the academy, which says it all itself."""
        self.notes.setVisible(settings()["explain_open"] and self.current != "academy" and not self.pages[self.current].wide and self.width() >= theme.px(1220))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.pages:
            self._place_notes()

    def _notes(self, on: bool) -> None:
        settings()["explain_open"] = on
        self._place_notes()
        self.notes.refresh(True)

    def choose_theme(self) -> None:
        ThemeDialog(self, lambda: QTimer.singleShot(0, self, self.build)).exec()

    def settings(self) -> None:
        SettingsDialog(self, self.state, lambda: QTimer.singleShot(0, self, self.build)).exec()
        self._status()

    def _shortcut(self) -> None:
        try:
            made = shortcut.create()
        except (OSError, RuntimeError) as error:
            return tell(self, str(error))
        tell(self, L("Hazır:\n", "Done:\n") + "\n".join(str(path) for _kind, path in made))

    # ------------------------------------------------------------------ the bottom line
    def say(self, words: str) -> None:
        self.statusBar().showMessage(words, 6000)

    def _status(self) -> None:
        bits, run, d, rt = [], self.state.training, self.state.downloads.active, self.state.runtime
        if run.running:
            step = run.project.losses[-1][0] if run.project.losses else 0
            bits.append(L(f"Eğitim: {step} / {run.target}", f"Training: {step} / {run.target}"))
        tuning = self.state.tuning
        if tuning.running:
            bits.append(L("İnce ayar: ", "Fine-tuning: ") + f"{tuning.losses[-1][0] if tuning.losses else 0} / {tuning.steps}")
        if d:
            bits.append(L(f"İniyor: {d.name} %{100 * d.done / max(1, d.total):.0f}", f"Downloading {d.name}: {100 * d.done / max(1, d.total):.0f}%"))
        if self.state.server.running:
            bits.append(L(f"Sunucu açık: {self.state.server.port}", f"Server on: {self.state.server.port}"))
        self.left.setText("    ".join(bits))
        self.right.setText(L(f"Yüklü: {rt.item.name}", f"Loaded: {rt.item.name}") + (f" ({human_bytes(rt.item.size)})" if rt.item.size else "") if rt.loaded else "")

    def check_updates(self, asked: bool = False) -> None:
        def look(_report, _stopped):
            import json
            import urllib.request

            with urllib.request.urlopen("https://pypi.org/pypi/llmcompoz/json", timeout=8) as r:
                return json.load(r)["info"]["version"]

        def found(newest: str) -> None:
            number = lambda v: tuple(int(x) if x.isdigit() else 0 for x in v.split("."))
            if number(newest) > number(__version__):
                words = L(f"Yeni sürüm var: {newest}", f"A new version is out: {newest}")
                tell(self, words + "\n\npip install -U llmcompoz") if asked else self.say(words + "  (pip install -U llmcompoz)")
            elif asked:
                tell(self, L(f"{__version__} en yeni sürüm.", f"{__version__} is the newest version."))

        Job(look, None, found, lambda e: asked and tell(self, L("PyPI'ye ulaşılamadı.", "PyPI could not be reached.")))

    def closeEvent(self, event) -> None:
        if self.state.training.running and "LLMCOMPOZ_QUIET" not in os.environ and not confirm(
                self, L("Eğitim sürüyor. Durdurulup kaydedilsin ve program kapansın mı?", "Training is under way. Stop, save and close?"), L("Durdur ve kapat", "Stop and close")):
            return event.ignore()
        self.store.setValue("geometry", self.saveGeometry())
        run = self.state.training
        job = run.job
        self.state.close()
        if job:
            self.setCursor(Qt.CursorShape.WaitCursor)
            job.thread_.join(60)                          # it saves on its way out
        for page in self.pages.values():
            page.drop()
        event.accept()


def with_marks(sheet: str) -> str:
    """Style sheets take pictures from files only, so the tick and the arrows are written out in the theme's colours."""
    folder = Path(tempfile.gettempdir()) / f"llmcompoz-{os.getuid() if hasattr(os, 'getuid') else 'u'}"
    marks = {"@CHECK@": ("M3 8.5l3.2 3.2L13 5", theme.on(theme.color(theme.p.accent)).name(), 2.4), "@DOWN@": ("M3 5.5l5 5 5-5", theme.p.soft, 2), "@UP@": ("M3 10.5l5-5 5 5", theme.p.soft, 2)}
    for mark, (path, ink, wide) in marks.items():
        target = folder / f"{mark.strip('@').lower()}-{ink.strip('#')}.svg"
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            target.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="{path}" fill="none" stroke="{ink}" stroke-width="{wide}"/></svg>', encoding="utf-8")
            sheet = sheet.replace(mark, target.as_posix())
        except OSError:
            sheet = sheet.replace(f"image: url({mark});", "")
    return sheet


def icon() -> QIcon:
    raw = resources.files("llmcompoz") / "assets" / "icons" / "llmcompoz.png"
    pix = QPixmap()
    if raw.is_file():
        pix.loadFromData(raw.read_bytes())
    return QIcon(pix)


def main(argv: list[str] | None = None) -> int:
    if os.name == "nt":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("kotan.llmcompoz")
    app = QApplication.instance() or QApplication(argv or sys.argv[:1])
    app.setApplicationName("LLMcompoz")
    app.setDesktopFileName("llmcompoz")
    app.setStyle("Fusion")
    theme.load_fonts()
    app.setWindowIcon(icon())
    window = Window(State())
    window.show()
    return app.exec()
