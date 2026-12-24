"""Colours, type and the stylesheet.

The idea is a composing room: a language model sets text piece by piece as a typesetter set metal type. Paper, ink and
the three printing colours are all there is, and the colours carry meaning everywhere: cyan is the query, magenta the
key, yellow the value, and in charts cyan is what the model was taught, magenta what it was never shown.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

from PySide6.QtGui import QColor, QFont, QFontDatabase

from ..core.paths import settings


@dataclass(frozen=True)
class Palette:
    name: tuple[str, str]
    room: str                         # the window
    sheet: str                        # fields and lists
    ink: str
    soft: str                         # secondary text
    rule: str                         # lines
    cyan: str
    magenta: str
    yellow: str
    dark: bool = False


THEMES = {
    "galley": Palette(("Prova", "Galley"), "#E8ECED", "#FBFCFC", "#142029", "#55646E", "#C3CCD0", "#007FA8", "#BE1E68", "#D49A00"),
    "darkroom": Palette(("Karanlık oda", "Darkroom"), "#1D262D", "#28333C", "#E9EEF0", "#A3B1BA", "#43515C", "#45BCE6", "#F273A8", "#F0C033", True),
    "blueprint": Palette(("Ozalit", "Blueprint"), "#12355B", "#194471", "#F2F7FB", "#B4CBE0", "#3B6490", "#6FD3F2", "#FF9AC0", "#FFD75E", True),
    "contrast": Palette(("Yüksek karşıtlık", "High contrast"), "#FFFFFF", "#FFFFFF", "#000000", "#2B2B2B", "#6E6E6E", "#005E80", "#9C0050", "#7A5200"),
}

p: Palette = THEMES["galley"]


def use(name: str) -> None:
    global p
    p = THEMES.get(name, THEMES["galley"])


def load_fonts() -> None:
    folder = resources.files("llmcompoz") / "assets" / "fonts"
    for f in folder.iterdir():
        if f.name.endswith(".ttf"):
            QFontDatabase.addApplicationFontFromData(f.read_bytes())


def scale() -> float:
    return settings()["font_scale"]


def pt(size: float) -> float:
    return round(size * scale(), 1)


def px(size: float) -> int:
    return round(size * scale())


def font(size: float = 10, bold: bool = False, family: str = "Compoz Text") -> QFont:
    f = QFont([family, "Segoe UI", "Noto Sans", "sans-serif"] if family != "Compoz Mono" else [family, "monospace"])
    f.setPointSizeF(pt(size))
    f.setBold(bold)
    return f


def mono(size: float = 9.5, bold: bool = False) -> QFont:
    return font(size, bold, "Compoz Mono")


def color(value: str, alpha: float = 1.0) -> QColor:
    c = QColor(value)
    c.setAlphaF(alpha)
    return c


def mix(a: str, b: str, share: float) -> QColor:
    """share 0 is a, 1 is b."""
    x, y = QColor(a), QColor(b)
    share = max(0.0, min(1.0, share))
    return QColor(*(round(m + (n - m) * share) for m, n in
                    ((x.red(), y.red()), (x.green(), y.green()), (x.blue(), y.blue()))))


def on(background: QColor) -> QColor:
    """Ink or paper, whichever can be read on this."""
    light = 0.299 * background.red() + 0.587 * background.green() + 0.114 * background.blue()
    return QColor("#10181E") if light > 140 else QColor("#FFFFFF")


def stylesheet() -> str:
    hover = mix(p.room, p.ink, 0.08).name()
    press = mix(p.room, p.ink, 0.16).name()
    pick = mix(p.sheet, p.cyan, 0.22).name()
    plate, plate_text = p.ink, p.room
    plate_hover = mix(p.ink, p.cyan, 0.35).name()
    return f"""
* {{ color: {p.ink}; }}
QWidget {{ background: transparent; }}
QMainWindow, QDialog, QMessageBox, QFileDialog, #room {{ background: {p.room}; }}
QToolTip {{ background: {p.ink}; color: {p.room}; border: none; padding: 5px 7px; }}
QMenuBar {{ background: {p.room}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 9px; background: transparent; }}
QMenuBar::item:selected {{ background: {hover}; }}
QMenu {{ background: {p.sheet}; border: 1px solid {p.rule}; padding: 4px 0; }}
QMenu::item {{ padding: 6px 28px 6px 22px; }}
QMenu::item:selected {{ background: {pick}; }}
QMenu::item:disabled {{ color: {p.soft}; }}
QMenu::separator {{ height: 1px; background: {p.rule}; margin: 4px 0; }}

QLabel#title {{ font-family: "Compoz Display"; font-size: {pt(21)}pt; font-weight: 700; }}
QLabel#head {{ font-size: {pt(12)}pt; font-weight: 700; }}
QLabel#soft {{ color: {p.soft}; }}
QLabel#small {{ color: {p.soft}; font-size: {pt(9)}pt; }}
QLabel#lead {{ color: {p.soft}; font-size: {pt(10.5)}pt; }}
QLabel#figure {{ font-family: "Compoz Display"; font-size: {pt(16)}pt; font-weight: 700; }}
QLabel#mono {{ font-family: "Compoz Mono"; font-size: {pt(9.5)}pt; }}
QLabel#bad {{ color: {p.magenta}; }}
QLabel[link="true"] {{ color: {p.cyan}; }}

#side {{ background: {mix(p.room, p.ink, 0.045).name()}; border-right: 1px solid {p.rule}; }}
#side QPushButton {{ text-align: left; border: none; border-left: 3px solid transparent; border-radius: 0;
    padding: {px(7)}px 12px {px(7)}px 15px; background: transparent; }}
#side QPushButton:hover {{ background: {hover}; }}
#side QPushButton:checked {{ background: {p.room}; border-left: 3px solid {p.cyan}; font-weight: 700; }}
#side QPushButton:focus {{ background: {hover}; }}
#side QLabel#group {{ color: {p.soft}; font-size: {pt(9)}pt; padding: 14px 12px 4px 14px; }}
#notes {{ background: {p.sheet}; border-left: 1px solid {p.rule}; }}
#sheet {{ background: {p.sheet}; border: 1px solid {p.rule}; }}
#notice {{ background: {mix(p.sheet, p.yellow, 0.22).name()}; border-left: 4px solid {p.yellow}; }}
#line {{ background: {p.rule}; max-height: 1px; min-height: 1px; }}

QPushButton {{ background: {p.sheet}; border: 1px solid {p.rule}; border-radius: 3px; padding: {px(6)}px 14px; }}
QPushButton:hover {{ background: {hover}; border-color: {p.soft}; }}
QPushButton:pressed {{ background: {press}; }}
QPushButton:focus {{ border: 1px solid {p.cyan}; }}
QPushButton:disabled {{ color: {mix(p.room, p.ink, 0.4).name()}; background: transparent; }}
QPushButton#primary {{ background: {plate}; color: {plate_text}; border: 1px solid {plate}; font-weight: 700; }}
QPushButton#primary:hover {{ background: {plate_hover}; border-color: {plate_hover}; }}
QPushButton#primary:focus {{ border: 1px solid {p.cyan}; }}
QPushButton#primary:disabled {{ background: {p.rule}; border-color: {p.rule}; color: {p.soft}; }}
QPushButton#link {{ background: transparent; border: none; color: {p.cyan}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}
QPushButton#link:focus {{ text-decoration: underline; }}
QPushButton#choice {{ border-radius: 0; border: 1px solid {p.rule}; margin-left: -1px; padding: {px(5)}px 12px; }}
QPushButton#choice:checked {{ background: {p.ink}; color: {p.room}; border-color: {p.ink}; }}
QPushButton#tab {{ background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0; padding: 5px 2px; margin-right: 14px; color: {p.soft}; }}
QPushButton#tab:checked {{ color: {p.ink}; border-bottom: 2px solid {p.ink}; font-weight: 700; }}

QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p.sheet}; border: 1px solid {p.rule}; border-radius: 3px; padding: {px(5)}px 8px;
    selection-background-color: {p.cyan}; selection-color: {on(QColor(p.cyan)).name()}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {p.cyan}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {p.soft}; background: transparent; }}
QPlainTextEdit#code, QTextBrowser#plain {{ border: none; background: transparent; padding: 0; }}
QPlainTextEdit#code {{ font-family: "Compoz Mono"; font-size: {pt(9)}pt; }}
QPlainTextEdit#log {{ font-family: "Compoz Mono"; font-size: {pt(9)}pt; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url(@DOWN@); width: 10px; height: 10px; }}
QSpinBox::up-button, QSpinBox::down-button {{ border: none; background: transparent; width: 20px; }}
QSpinBox::up-arrow {{ image: url(@UP@); width: 9px; height: 9px; }}
QSpinBox::down-arrow {{ image: url(@DOWN@); width: 9px; height: 9px; }}
QComboBox QAbstractItemView {{ background: {p.sheet}; border: 1px solid {p.rule}; selection-background-color: {pick}; selection-color: {p.ink}; outline: 0; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: {px(15)}px; height: {px(15)}px; border: 1px solid {p.soft}; border-radius: 2px; background: {p.sheet}; }}
QCheckBox::indicator:checked {{ background: {p.ink}; border: 1px solid {p.ink}; image: url(@CHECK@); }}
QCheckBox:focus {{ color: {p.cyan}; }}

QSlider {{ min-height: {px(22)}px; }}
QSlider::groove:horizontal {{ height: 2px; background: {p.rule}; }}
QSlider::sub-page:horizontal {{ background: {p.ink}; }}
QSlider::handle:horizontal {{ background: {p.ink}; width: {px(10)}px; height: {px(18)}px; margin: -{px(8)}px 0; border-radius: 1px; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {p.cyan}; }}
QSlider:disabled {{ }}

QListWidget, QTableWidget, QTreeWidget {{ background: {p.sheet}; border: 1px solid {p.rule}; outline: 0; }}
QListWidget::item, QTreeWidget::item, QTableWidget::item {{ padding: {px(5)}px 8px; border: none; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{ background: {pick}; color: {p.ink}; }}
QListWidget::item:hover, QTreeWidget::item:hover {{ background: {hover}; }}
QHeaderView::section {{ background: {p.sheet}; color: {p.soft}; border: none; border-bottom: 1px solid {p.rule}; padding: 6px 8px; }}
QTableCornerButton::section {{ background: {p.sheet}; border: none; }}
QProgressBar {{ background: {mix(p.room, p.ink, 0.1).name()}; border: none; height: 6px; max-height: 6px; border-radius: 0; }}
QProgressBar::chunk {{ background: {p.cyan}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 11px; background: transparent; margin: 0; }}
QScrollBar:horizontal {{ height: 11px; background: transparent; margin: 0; }}
QScrollBar::handle {{ background: {mix(p.room, p.ink, 0.28).name()}; border: 3px solid transparent; }}
QScrollBar::handle:vertical {{ min-height: 30px; margin: 2px 3px; }}
QScrollBar::handle:horizontal {{ min-width: 30px; margin: 3px 2px; }}
QScrollBar::handle:hover {{ background: {p.soft}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QStatusBar {{ background: {p.room}; border-top: 1px solid {p.rule}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {p.soft}; font-size: {pt(9)}pt; }}
"""
