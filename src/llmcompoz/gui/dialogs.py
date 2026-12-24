"""Windows over the window: settings, installing PyTorch and llama.cpp, about."""
from __future__ import annotations

import shlex
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QFileDialog, QGridLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QWidget)

from .. import __version__
from ..core import deps, engine, library, machine
from ..core.paths import DEFAULTS, L, data_dir, human_bytes, models_dir, settings
from . import theme
from .widgets import Choice, Code, Dial, Job, Progress, button, column, hold, row, rule, text


class Dialog(QDialog):
    def __init__(self, parent, title: str, width: int = 560):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(theme.px(width))
        self.jobs: list[Job] = []

    def done(self, code: int) -> None:
        for job in self.jobs:
            job.mute()
        super().done(code)


class TorchDialog(Dialog):
    """PyTorch does the arithmetic of making models. It is large, so it comes only when it is needed."""

    def __init__(self, parent):
        super().__init__(parent, L("PyTorch'u kur", "Install PyTorch"))
        self.setObjectName("room")
        cards = machine.gpus()
        self.variant = Choice([("cpu", L("İşlemci için", "For the processor")), ("gpu", L("NVIDIA ekran kartı için", "For an NVIDIA card"))],
                              "gpu" if any("nvidia" in g["name"].lower() for g in cards) else "cpu")
        self.variant.changed.connect(lambda _v: self._show())
        self.about, self.command = text("", "soft"), Code()
        self.progress = Progress(lambda: self.job.stop())
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(300)
        self.log.setMinimumHeight(theme.px(120))
        self.log.hide()
        self.go = button(L("Kur", "Install"), self._start, "primary")
        self.setLayout(column(
            text(L("PyTorch'u kur", "Install PyTorch"), "title"),
            text(L("Model kurmak ve eğitmek için gereken hesap kütüphanesi. Yalnızca bu programın klasörüne iner; sistemindeki "
                   "Python'a ve öteki programlara dokunmaz. Hazır model çalıştırmak için gerekmez.",
                   "The library that does the arithmetic of building and training. It goes only into this program's own folder; your "
                   "system's Python and other programs are left alone. Running ready-made models does not need it.")),
            self.variant, self.about, text(L("Çalışacak komut", "The command that runs"), "head"), self.command, self.progress, self.log,
            row(None, button(L("Kapat", "Close"), self.reject), self.go), spacing=12, margins=(24, 22, 24, 20)))
        self.job = None
        self._show()

    def _show(self) -> None:
        cpu = self.variant.value == "cpu"
        self.about.setText(L("Yaklaşık 200 MB iner. Küçük modeller için yeterlidir.", "About 200 MB to download. Enough for small models.") if cpu else
                           L("Yaklaşık 3 GB iner. Eğitim ekran kartında onlarca kat hızlanır.",
                             "About 3 GB to download. Training on the card is tens of times faster."))
        try:
            self.command.set(shlex.join(deps.torch_command(self.variant.value)))
            self.go.setEnabled(True)
        except RuntimeError as error:
            self.command.set(str(error))
            self.go.setEnabled(False)

    def _start(self) -> None:
        self.go.setEnabled(False)
        self.variant.setEnabled(False)
        self.log.show()
        self.progress.show_at(None, L("Hazırlanıyor", "Getting ready"))
        variant = self.variant.value
        self.job = Job(lambda report, stopped: deps.install_torch(variant, report, stopped) or True, self._line, self._done, self._failed,
                       lambda: self._failed(L("Durduruldu.", "Stopped.")))
        self.jobs.append(self.job)

    def _line(self, words: str, share: float | None) -> None:
        if words:
            self.log.appendPlainText(words)
            if words.startswith(("Installing", "Kuruluyor")):
                self.progress.show_at(None, L("Dosyalar yerleştiriliyor", "Putting the files in place"))
        else:
            self.progress.show_at(share, L(f"İndiriliyor, %{share * 100:.0f}", f"Downloading, {share * 100:.0f}%"))

    def _done(self, _r) -> None:
        deps.activate()
        self.accept()

    def _failed(self, error) -> None:
        self.progress.hide()
        self.log.appendPlainText(str(error))
        self.go.setEnabled(True)
        self.variant.setEnabled(True)


class EngineDialog(Dialog):
    """llama.cpp, the engine that runs downloaded models."""

    def __init__(self, parent):
        super().__init__(parent, L("llama.cpp'yi kur", "Install llama.cpp"))
        names = {"cpu": L("İşlemci", "Processor"), "vulkan": L("Ekran kartı (Vulkan)", "Graphics card (Vulkan)"),
                 "metal": L("Apple ekran kartı (Metal)", "Apple graphics (Metal)")}
        self.variant = Choice([(v, names[v]) for v, _ in engine.variants()])
        self.progress = Progress(lambda: self.job.stop())
        self.problem = text("", "bad")
        self.problem.hide()
        self.go = button(L("Kur", "Install"), self._start, "primary")
        found = engine.locate()
        self.setLayout(column(
            text(L("llama.cpp'yi kur", "Install llama.cpp"), "title"),
            text(L("İndirdiğin modelleri çalıştıran açık kaynak motor; LM Studio ve Ollama da bunu kullanır. Projenin GitHub'daki "
                   "resmî derlemesi (30 ila 60 MB) bu programın klasörüne iner.",
                   "The open source engine that runs downloaded models; LM Studio and Ollama use it too. The project's official build on "
                   "GitHub (30 to 60 MB) goes into this program's own folder.")),
            *([text(L(f"Şu an kullanılan: {found}", f"In use now: {found}"), "small")] if found else []),
            self.variant, self.progress, self.problem,
            row(button(L("Bende var, yerini göster", "I have it, show where"), self._point, "link"), None,
                button(L("Kapat", "Close"), self.reject), self.go), spacing=12, margins=(24, 22, 24, 20)))
        self.job = None

    def _start(self) -> None:
        self.go.setEnabled(False)
        self.problem.hide()
        self.progress.show_at(None, L("Son sürüm aranıyor", "Looking for the newest build"))
        variant = self.variant.value
        self.job = Job(lambda report, stopped: engine.install(variant, report, stopped),
                       lambda a, b: self.progress.show_at(a / b if b else None, f"{human_bytes(a)} / {human_bytes(b)}"),
                       lambda _r: self.accept(), self._failed, lambda: self._failed(L("Durduruldu.", "Stopped.")))
        self.jobs.append(self.job)

    def _failed(self, error) -> None:
        self.progress.hide()
        self.problem.setText(str(error))
        self.problem.show()
        self.go.setEnabled(True)

    def _point(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, engine.PROGRAM, str(Path.home()), f"{engine.PROGRAM};;*")
        if path:
            try:
                engine.version(Path(path))
            except engine.EngineError as error:
                return self._failed(error)
            settings()["engine_path"] = path
            self.accept()


class Swatch(QPushButton):
    """A theme as a very small window of itself."""

    def __init__(self, key: str):
        super().__init__()
        self.key, self.p = key, theme.THEMES[key]
        self.setObjectName("swatch")
        self.setCheckable(True)
        self.setFixedSize(theme.px(126), theme.px(84))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(L(*self.p.name))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        g, q = QPainter(self), self.p
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setPen(Qt.PenStyle.NoPen)
        w, h = self.width(), self.height()
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(3, 3, w - 6, h - 6), 8, 8)
        g.setClipPath(shape)
        g.fillRect(self.rect(), QColor(q.room))
        g.fillRect(QRectF(0, 0, w * 0.2, h), QColor(q.side))
        night = theme.THEMES["night"]
        for i, c in enumerate((night.cyan, night.magenta, night.yellow)):
            g.fillRect(QRectF(8, 14 + i * 9, w * 0.2 - 13, 3), QColor(c))
        g.setBrush(QColor(q.sheet))
        g.drawRoundedRect(QRectF(w * 0.27, 10, w * 0.66, h * 0.46), 4, 4)
        for i, c in enumerate((q.cyan, q.magenta, q.yellow, q.green, q.violet)):
            g.setBrush(QColor(c))
            g.drawRoundedRect(QRectF(w * 0.32 + i * w * 0.115, 16, w * 0.09, 10), 2, 2)
        g.setBrush(QColor(q.accent))
        g.drawRoundedRect(QRectF(w * 0.32, 33, w * 0.26, 9), 3, 3)
        g.setPen(QColor(q.ink))
        g.setFont(theme.font(8.5, True))
        g.drawText(QRectF(w * 0.27, h * 0.62, w * 0.7, h * 0.3), Qt.AlignmentFlag.AlignVCenter, L(*q.name))
        g.end()


class ThemePicker(QWidget):
    def __init__(self, on_look):
        super().__init__()
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        self.group = QButtonGroup(self)
        now = settings()["theme"] if settings()["theme"] in theme.THEMES else "night"
        for i, key in enumerate(theme.THEMES):
            b = Swatch(key)
            b.setChecked(key == now)
            self.group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: (settings().__setitem__("theme", k), on_look()))
            grid.addWidget(b, i // 4, i % 4)
        self.setLayout(row(hold(grid), None))


class ThemeDialog(Dialog):
    def __init__(self, parent, on_look):
        super().__init__(parent, L("Tema", "Theme"), 600)
        self.setLayout(column(text(L("Tema", "Theme"), "title"), ThemePicker(on_look), row(None, button(L("Kapat", "Close"), self.accept, "primary")),
                              spacing=14, margins=(24, 20, 24, 18)))


class SettingsDialog(Dialog):
    """Everything takes effect at once; there is nothing to save."""

    def __init__(self, parent, state, on_look):
        super().__init__(parent, L("Ayarlar", "Settings"), 720)
        s, self.state = settings(), state
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(13)
        grid.setColumnStretch(1, 1)
        self.grid, self.line = grid, 0

        lang = Choice([("", L("Sistem", "System")), ("tr", "Türkçe"), ("en", "English")], s["language"])
        lang.changed.connect(lambda v: (s.__setitem__("language", v), on_look()))
        self._add(L("Dil", "Language"), lang)
        look = ThemePicker(on_look)
        self._add(L("Görünüm", "Appearance"), look)
        size = Choice([(0.9, L("Küçük", "Small")), (1.0, L("Normal", "Normal")), (1.15, L("Büyük", "Large")), (1.3, L("Çok büyük", "Larger"))],
                      s["font_scale"])
        size.changed.connect(lambda v: (s.__setitem__("font_scale", v), on_look()))
        self._add(L("Yazı boyu", "Text size"), size)
        self.grid.addWidget(rule(), self._next(), 0, 1, 2)

        self.folder = QLineEdit(str(models_dir()))
        self.folder.setReadOnly(True)
        self._add(L("Model klasörü", "Model folder"), row(self.folder, button(L("Değiştir", "Change"), self._folder)),
                  L("LM Studio, Jan ve Hugging Face klasörlerindeki modeller de kitaplıkta kendiliğinden görünür.",
                    "Models in the folders of LM Studio, Jan and Hugging Face appear in the library by themselves."))
        found, build = engine.locate(), engine.installed_build()
        where = f"{build['tag']}, {build['variant']}" if build else str(found) if found else L("kurulu değil", "not installed")
        self._add("llama.cpp", row(text(where, wrap=False), None, button(L("Kur ya da güncelle", "Install or update"), self._engine)))
        self._add("PyTorch", row(text(L("hazır", "ready") if deps.has_torch() else L("kurulu değil", "not installed"), wrap=False), None,
                                 button(L("Kur ya da güncelle", "Install or update"), self._torch)))
        steps = [0, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
        context = Dial(L("Bağlam", "Context"), steps, s["context"],
                       L("Modelin görebileceği en uzun geçmiş. Uzadıkça bellek ister.", "The longest past a model can see. Longer takes more memory."),
                       lambda v: f"{v} " + L("token", "tokens") if v else L("belleğe göre", "by memory"))
        context.changed.connect(lambda v: s.__setitem__("context", v))
        self._add(L("Hazır modeller", "Ready models"), context)
        layers = QSpinBox()
        layers.setRange(-1, 999)
        layers.setSpecialValueText(L("kendiliğinden", "automatic"))
        layers.setValue(s["gpu_layers"])
        layers.valueChanged.connect(lambda v: s.__setitem__("gpu_layers", v))
        threads = QSpinBox()
        threads.setRange(0, 256)
        threads.setSpecialValueText(L(f"kendiliğinden ({machine.cores()})", f"automatic ({machine.cores()})"))
        threads.setValue(s["threads"])
        threads.valueChanged.connect(lambda v: s.__setitem__("threads", v))
        self._add("", row(column(text(L("Ekran kartına konacak katman", "Layers on the graphics card"), "small"), layers, spacing=3),
                          column(text(L("İşlemci çekirdeği", "Processor cores"), "small"), threads, spacing=3), spacing=16))
        self.grid.addWidget(rule(), self._next(), 0, 1, 2)
        updates = QCheckBox(L("Açılışta yeni sürüm var mı diye bak", "Look for a new version at start"))
        updates.setChecked(s["check_updates"])
        updates.toggled.connect(lambda v: s.__setitem__("check_updates", v))
        self._add(L("Güncelleme", "Updates"), updates)
        self.setLayout(column(text(L("Ayarlar", "Settings"), "title"), grid,
                              row(button(L("Varsayılanlara dön", "Back to defaults"), lambda: self._reset(on_look), "link"), None,
                                  button(L("Kapat", "Close"), self.accept, "primary")), spacing=18, margins=(24, 22, 24, 20)))

    def _next(self) -> int:
        self.line += 1
        return self.line

    def _add(self, name: str, what, note: str = "") -> None:
        n = self._next()
        if note:
            what = column(what, text(note, "small"), spacing=4)
        lab = QLabel(name)
        self.grid.addWidget(lab, n, 0, Qt.AlignmentFlag.AlignTop if note or name == L("Hazır modeller", "Ready models") else Qt.AlignmentFlag.AlignVCenter)
        self.grid.addLayout(what, n, 1) if hasattr(what, "addLayout") else self.grid.addWidget(what, n, 1)

    def _folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, L("Model klasörü", "Model folder"), str(models_dir()))
        if path:
            settings()["models_dir"] = path
            self.folder.setText(path)
            self.state.library_changed.emit()

    def _engine(self) -> None:
        if EngineDialog(self).exec():
            self.state.runtime_changed.emit()

    def _torch(self) -> None:
        if TorchDialog(self).exec():
            self.state.project_changed.emit()

    def _reset(self, on_look) -> None:
        for key in ("theme", "font_scale", "context", "gpu_layers", "threads", "check_updates", "engine_path"):
            settings()[key] = DEFAULTS[key]
        self.accept()
        on_look()


def about(parent) -> None:
    total, _ = machine.memory()
    try:
        import importlib.metadata as meta

        torch = meta.version("torch") if deps.has_torch() else L("yok", "none")
    except Exception:
        torch = "?"
    d = Dialog(parent, "LLMcompoz", 480)
    build = engine.installed_build()
    facts = "\n".join(f"{a:<11}{b}" for a, b in [
        ("PyTorch", torch), ("llama.cpp", build.get("tag") or (L("var", "found") if engine.locate() else L("yok", "none"))),
        (L("Bellek", "Memory"), human_bytes(total)), (L("Kart", "Card"), ", ".join(g["name"] for g in machine.gpus()) or L("yok", "none")),
        (L("Modeller", "Models"), str(len(library.scan()))), (L("Klasör", "Folder"), str(data_dir()))])
    code = Code(facts)
    links = QLabel('<a style="color:%s" href="https://github.com/bayramkotan/LLMcompoz">github.com/bayramkotan/LLMcompoz</a>' % theme.p.cyan)
    links.setOpenExternalLinks(True)
    d.setLayout(column(text(f"LLMcompoz {__version__}", "title"),
                       text(L("Kendi dil modelini sıfırdan kur, ne yaptığını gör; hazır modelleri kendi bilgisayarında çalıştır. "
                              "Bayram Kotan, MIT lisansı.",
                              "Build your own language model from nothing and see what it does; run ready-made ones on your own computer. "
                              "Bayram Kotan, MIT licence.")),
                       links, code, text(L("Yazı tipleri: Archivo ve JetBrains Mono (SIL Open Font License).",
                                           "Typefaces: Archivo and JetBrains Mono (SIL Open Font License)."), "small"),
                       row(None, button(L("Kapat", "Close"), d.accept, "primary")), spacing=12, margins=(24, 22, 24, 20)))
    d.exec()


def confirm(parent, words: str, yes: str) -> bool:
    box = QMessageBox(QMessageBox.Icon.NoIcon, "LLMcompoz", words, parent=parent)
    ok = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
    box.addButton(L("Vazgeç", "Cancel"), QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is ok


def tell(parent, words: str) -> None:
    box = QMessageBox(QMessageBox.Icon.NoIcon, "LLMcompoz", words, parent=parent)
    box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    box.addButton(L("Tamam", "OK"), QMessageBox.ButtonRole.AcceptRole)
    box.exec()


def ask_text(parent, words: str, value: str = "") -> str | None:
    d = Dialog(parent, "LLMcompoz", 420)
    line = QLineEdit(value)
    line.selectAll()
    ok = button(L("Tamam", "OK"), d.accept, "primary")
    ok.setDefault(True)
    d.setLayout(column(text(words), line, row(None, button(L("Vazgeç", "Cancel"), d.reject), ok), spacing=12, margins=(22, 20, 22, 18)))
    return line.text().strip() or None if d.exec() else None


__all__ = ["TorchDialog", "EngineDialog", "SettingsDialog", "about", "confirm", "tell", "ask_text"]
