"""Open the installed program's window without a screen, go through every page, and close it.

0.1.1 could be installed but its window never opened, and nothing noticed. This is what notices.
"""
import os
import tempfile
import time


def run() -> int:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["LLMCOMPOZ_QUIET"] = "1"
    os.environ["LLMCOMPOZ_HOME"] = tempfile.mkdtemp()

    from PySide6.QtWidgets import QApplication

    import llmcompoz
    from llmcompoz.gui import app, theme

    qt = QApplication([])
    theme.load_fonts()
    assert not app.icon().isNull(), "the icon is missing"
    window = app.Window(app.State())
    window.show()
    for key in app.PAGES:
        window.show_page(key)
        end = time.time() + 0.3
        while time.time() < end:
            qt.processEvents()
        assert not window.grab().isNull(), key
    window.close()
    print(f"llmcompoz {llmcompoz.__version__} from {llmcompoz.__file__}: {len(app.PAGES)} pages open")
    return 0


if __name__ == "__main__":
    run()
