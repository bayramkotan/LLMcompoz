"""The window, built offscreen and walked the way a reader walks it."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication            # noqa: E402

from llmcompoz.gui import theme                        # noqa: E402
from llmcompoz.gui.main_window import STAGES, MainWindow   # noqa: E402


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(theme.stylesheet())
    return application


def test_every_stage_builds(app):
    window = MainWindow()
    assert window.stack.count() == len(STAGES)
    for index in range(window.stack.count()):
        window._go(index)
        app.processEvents()
        assert window.stack.currentIndex() == index


def test_the_chain_unlocks_stage_by_stage(app):
    """Each stage says what is missing rather than offering a dead button."""
    window = MainWindow()
    ws = window.ws
    ws.text = ""
    assert ws.blocker("tokenizer")          # no text yet
    ws.set_text("the cat sat on the mat. " * 20)
    assert ws.blocker("tokenizer") is None
    assert ws.blocker("train")              # no tokenizer yet

    from llmcompoz.core.tokenizer import CharTokenizer
    tok = CharTokenizer()
    tok.train(ws.text)
    ws.set_tokenizer(tok, "char")
    assert ws.blocker("train") is None
    assert ws.blocker("generate")           # no model yet


def test_new_text_drops_the_tokenizer_trained_on_the_old_one(app):
    window = MainWindow()
    ws = window.ws
    from llmcompoz.core.tokenizer import CharTokenizer
    ws.set_text("aaa bbb")
    tok = CharTokenizer()
    tok.train(ws.text)
    ws.set_tokenizer(tok, "char")
    assert ws.tokenizer is not None
    ws.set_text("completely different letters: xyz")
    assert ws.tokenizer is None              # its vocabulary no longer matches


def test_model_panel_tracks_the_dials(app):
    window = MainWindow()
    panel = window.stack.widget(2)
    panel.d_layer.set_value(4)
    panel.d_embd.set_value(128)
    panel.d_head.set_value(4)
    app.processEvents()
    cfg = window.ws.model_config
    assert (cfg.n_layer, cfg.n_embd, cfg.n_head) == (4, 128, 4)
    assert panel.s_head_dim.value.text() == "32"

    panel.d_head.set_value(5)                # 128 is not divisible by 5
    app.processEvents()
    assert panel.s_head_dim.value.text() == "✗"


def test_tokenizer_panel_shows_the_split(app):
    window = MainWindow()
    data, tokens = window.stack.widget(0), window.stack.widget(1)
    data.editor.setPlainText("the cat sat on the mat. " * 20)
    data.commit()
    tokens.train_tokenizer()
    tokens.probe.setText("the cat")
    app.processEvents()
    assert len(tokens.strip.pieces) == len("the cat")      # char tokenizer: one chip a letter
