"""The window, without a screen."""
import sys
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from llmcompoz.core.paths import settings
from llmcompoz.learn.lessons import LESSONS


@pytest.fixture
def window(home):
    from llmcompoz.gui import app, theme

    qt = QApplication.instance() or QApplication([])
    qt.setStyle("Fusion")
    theme.load_fonts()
    w = app.Window(app.State())
    w.show()

    def wait(until, seconds=60):
        end = time.time() + seconds
        while time.time() < end and not until():
            qt.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            time.sleep(0.005)
        assert until()

    w.wait = wait
    w.pump = lambda seconds=0.2: pump(qt, seconds)
    yield w
    w.close()


def pump(qt, seconds):
    end = time.time() + seconds
    while time.time() < end:
        qt.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


@pytest.mark.parametrize("language,look,size", [("tr", "night", 1.0), ("en", "day", 1.3), ("tr", "contrast", 0.9), ("en", "aurora", 1.0), ("tr", "plum", 1.15), ("en", "peach", 1.0), ("tr", "mint", 1.0), ("en", "graphite", 1.0)])
def test_every_page_opens_and_explains_itself(window, fake_hub, language, look, size):
    from llmcompoz.gui.app import PAGES

    settings().values.update(language=language, theme=look, font_scale=size)
    window.build()
    for key in PAGES:
        window.show_page(key)
        window.pump(0.1)
        assert window.stack.currentWidget().widget() is window.pages[key]
        window.notes.tab.button_for("code").click()
        window.pages[key].code()
        window.notes.tab.button_for("words").click()
        assert not window.grab().isNull()
        if size == 1.0 and key != "academy":              # beside the menu and the notes of a window as it first opens
            # letters come out up to 4% wider on Windows: elsewhere, leave room for that
            room = (1440 - 206 - 300) / (1 if sys.platform == "win32" else 1.05)
            assert window.pages[key].minimumSizeHint().width() <= room, key


def test_every_lesson_opens(window):
    window.show_page("academy")
    for level in ("simple", "deep"):
        window.pages["academy"].level.button_for(level).click()
        for one in LESSONS:
            window.pages["academy"].open(one.id)
            window.pump(0.02)
            assert window.pages["academy"].shown == one.id


def test_from_text_to_written_line(window, home):
    pytest.importorskip("torch")
    state = window.state
    state.use_text("Ali topu aldı. Ayşe topu verdi. Kedi süt içti. " * 200, "mine")
    window.show_page("tokens")
    window.wait(lambda: state.project.tokenizer is not None)
    window.show_page("network")
    net = window.pages["network"]
    net.size.button_for("tiny").click()
    net.recipe.button_for("classic").click()
    assert state.project.config.family == "gpt2" and state.project.config.n_layer == 2
    window.show_page("training")
    page = window.pages["training"]
    page.steps.slider.setValue(0)
    page.start.click()
    assert state.training.running
    window.wait(lambda: not state.training.running, 120)
    assert page.problem.text() == "" and state.project.step == 50 and (state.project.folder / "model.pt").exists()
    window.show_page("write")
    write = window.pages["write"]
    write.run.click()
    window.wait(lambda: write.job is None)
    assert write.steps
    write.sorts.choose(0)
    window.show_page("xray")
    window.wait(lambda: window.pages["xray"].xray is not None)
    # changing the design leaves the trained model in the library and begins a new one
    folder = state.project.folder
    window.show_page("network")
    net.layers.slider.setValue(5)
    assert state.project.model is None and state.project.folder is None and (folder / "model.pt").exists()


def test_stopping_a_training_saves_it(window, home):
    pytest.importorskip("torch")
    state = window.state
    state.use_text("Ali topu aldı. " * 900, "mine")
    window.show_page("training")
    page = window.pages["training"]
    page.steps.slider.setValue(len(page.steps.steps) - 1)
    state.project.config.n_embd = 32
    page.start.click()
    window.wait(lambda: len(state.project.losses) > 5)
    page.start.click()
    window.wait(lambda: not state.training.running)
    assert 5 < state.project.step < 20000 and state.project.folder.exists()


def test_download_load_chat_and_serve(window, small, fake_hub, fake_engine, tmp_path):
    from llmcompoz.core import gguf, hub, library

    fake_hub.blob = gguf.export(small, tmp_path / "x.gguf").read_bytes()
    f, = hub.files("me/tiny-GGUF")
    window.state.downloads.add(f)
    window.wait(lambda: window.state.downloads.rows[0].status == "done")
    window.show_page("library")
    window._chat(library.find("tiny-q8-0"))
    chat = window.pages["chat"]
    window.wait(lambda: window.state.runtime.loaded)
    chat.entry.setPlainText("merhaba <b>dünya</b>")
    chat.send()
    window.wait(lambda: chat.job is None and len(chat.chat["messages"]) == 2)
    turn = chat.chat["messages"][-1]
    assert turn["content"].startswith("MERHABA") and turn["thinking"] == "hm"
    chat.again()
    window.wait(lambda: chat.job is None)
    assert len(chat.chat["messages"]) == 2
    saved = chat.chat["id"]
    chat.fresh()
    chat.open(saved)
    assert len(chat.widgets) == 2
    window._compare(library.find("tiny-q8-0"))
    assert window.pages["compare"].tree.topLevelItemCount() == 5
    window.pages["compare"]._build()
    assert window.state.project.config.kv_heads == 2
    window.show_page("server")
    page = window.pages["server"]
    page.port.setValue(18423)
    page.toggle()
    assert window.state.server.running
    page.toggle()
    assert not window.state.server.running


def test_teaching_from_the_page(window, small):
    from llmcompoz.core.qa import to_text

    window.show_page("tune")
    page = window.pages["tune"]
    page.words.setPlainText(to_text([("kim", "Ali"), ("ne", "top"), ("kedi", "süt"), ("nasıl", "iyi")] * 2, "tr"))
    page.asked = ["kim"]
    page.steps.set(20)
    page.start.click()
    window.wait(lambda: not window.state.tuning.running)
    assert page.problem.text() == "" and window.state.tuning.after["kim"] is not None
    made = page._made()
    assert made.kind == "own" and made.project["chat"] and page.done_row.isVisibleTo(page)
    window._chat(made)
    window.wait(lambda: window.state.runtime.loaded)


def test_a_picture_goes_with_the_question(window, fake_hub, fake_engine, small, tmp_path):
    from PySide6.QtGui import QImage

    from llmcompoz.core import gguf, hub, library

    fake_hub.blob, fake_hub.eyes = gguf.export(small, tmp_path / "x.gguf").read_bytes(), True
    hub.download(hub.files("me/tiny-GGUF")[0].with_vision())
    window._chat(library.find("tiny-q8-0"))
    chat = window.pages["chat"]
    window.wait(lambda: window.state.runtime.loaded)
    image = QImage(3000, 1000, QImage.Format.Format_ARGB32)
    image.fill(0)
    chat.add_picture(image)
    assert len(chat.pictures) == 1
    chat.send()
    window.wait(lambda: chat.job is None and len(chat.chat["messages"]) == 2)
    assert chat.chat["messages"][-1]["content"] == "SEES1" and not chat.pictures


def test_the_window_opens_without_pytorch(window, monkeypatch):
    from llmcompoz.core import deps

    monkeypatch.setattr(deps, "has_torch", lambda: False)
    window.build()
    for key in ("home", "training", "write", "xray", "network", "library"):
        window.show_page(key)
        window.pump(0.05)
    assert window.pages["training"].notice.isVisibleTo(window.pages["training"])
