from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from ...core import deps
from ...core.paths import L
from ..dialogs import EngineDialog, TorchDialog
from ..widgets import Job, Notice, column, text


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
        self.setLayout(column(column(text(title, "title"), text(lead, "lead"), spacing=2), *body, spacing=spacing,
                              margins=(28, 20, 26, 18)))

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
