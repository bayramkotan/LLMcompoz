from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import QWidget

from ...core import deps
from ...core.paths import L
from ..dialogs import EngineDialog, TorchDialog
from .. import icons, theme
from ..widgets import Canvas, Job, Notice, column, row, text


AREAS = {"text": "cyan", "tokens": "cyan", "network": "cyan", "training": "cyan", "write": "cyan", "tune": "cyan", "xray": "cyan",
         "library": "magenta", "discover": "magenta", "chat": "magenta", "server": "magenta", "academy": "yellow", "compare": "yellow"}


def area_color(key: str, deep: bool = False) -> str:
    """deep: for the menu on the left, whose ground is dark in every theme."""
    return getattr(theme.THEMES["night"] if deep else theme.p, AREAS.get(key, "accent"))


class Mark(Canvas):
    """The page's icon on a tile of its area's colour."""

    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setFixedSize(theme.px(46), theme.px(46))

    def draw(self, g, w, h) -> None:
        color = area_color(self.key)
        g.setPen(Qt.PenStyle.NoPen)
        g.setBrush(theme.color(color))
        g.drawRoundedRect(QRectF(0, 0, w, h), 12, 12)
        icons.paint(g, self.key, QRectF(w * 0.2, h * 0.2, w * 0.6, h * 0.6), theme.on(theme.color(color)).name())


class Page(QWidget):
    """A page of the window. `lessons` are the explanations beside it, code() what the same thing is in the terminal."""

    key = ""
    lessons: list[str] = []
    wide = False                                          # it needs the room of the notes just now
    on_strip = False                                      # one of the stages of the model being made
    notes_changed = Signal()
    go = Signal(str)

    def __init__(self, state):
        super().__init__()
        self.state = state
        self.jobs: list[Job] = []

    def code(self) -> list[tuple[str, str]]:
        """(what it is, text to copy)"""
        return []

    def enter(self) -> None:
        """The page comes into view."""

    def frame(self, title: str, lead: str, *body, spacing: int = 14):
        head = row(Mark(self.key), column(text(title, "title"), text(lead, "lead"), spacing=1), spacing=14)
        head.setStretch(1, 1)
        self.setLayout(column(head, *body, spacing=spacing,
                              margins=(24, 18, 22, 16)))

    def work(self, *args) -> Job:
        job = Job(*args)
        self.jobs.append(job)
        return job

    def drop(self) -> None:
        """The window is being rebuilt."""
        for job in self.jobs:
            job.mute()

    # ------------------------------------------------------------------ what a page may need first
    def torch_notice(self) -> Notice:
        n = Notice(L("Model kurmak ve eğitmek için PyTorch gerekiyor. Programın kendi klasörüne iner, sistemine dokunmaz.",
                     "Building and training need PyTorch. It goes into the program's own folder and leaves your system alone."),
                   L("PyTorch'u kur", "Install PyTorch"), self.need_torch)
        n.setVisible(not deps.has_torch())
        return n

    def need_torch(self) -> bool:
        if deps.has_torch():
            return True
        if TorchDialog(self.window()).exec():
            self.state.project_changed.emit()
        return deps.has_torch()

    def need_engine(self) -> bool:
        from ...core import engine

        if engine.locate():
            return True
        if EngineDialog(self.window()).exec():
            self.state.runtime_changed.emit()
        return engine.locate() is not None
