"""Colours, type and the stylesheet.

The colours carry meaning everywhere: cyan is the query, magenta the key, yellow the value, violet the thinking layer;
in charts cyan is what the model was taught, magenta what it was never shown. The three parts of the program have a
colour each too: building is cyan, running magenta, learning yellow.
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
    side: str                         # the menu on the left and the picture on the first page: always deep
    sheet: str                        # cards
    field: str                        # what can be typed into or chosen from, on a card
    ink: str
    soft: str                         # secondary text
    rule: str                         # lines
    accent: str                       # buttons, selection
    cyan: str                         # the query; building
    magenta: str                      # the key; running
    yellow: str                       # the value; learning
    green: str
    violet: str
    dark: bool = False


THEMES = {
    "night": Palette(("Gece", "Night"), "#10152B", "#0A0E1F", "#1A2145", "#121835", "#EEF2FF", "#A0ACD6", "#2E3868",
                     "#5B7CFF", "#38C6F4", "#FF6B9D", "#FFC24B", "#3DDC97", "#9A7BFF", True),
    "day": Palette(("Gündüz", "Day"), "#EDF2FF", "#1B2768", "#FFFFFF", "#F4F7FF", "#141C3D", "#55628C", "#D3DCF6",
                   "#3557FF", "#0090CF", "#DE2C6C", "#E58A00", "#0B9A68", "#7446F2"),
    "aurora": Palette(("Kutup ışığı", "Aurora"), "#08201F", "#041514", "#0F3230", "#0A2726", "#E6FAF4", "#8FBDB4", "#1E4F4A",
                      "#17B890", "#4FD1F7", "#FF7FA9", "#FFD166", "#7CF0A5", "#A896FF", True),
    "plum": Palette(("Erik", "Plum"), "#22132F", "#170B22", "#321E46", "#28183A", "#FBF1FF", "#C3A9D8", "#4D3367",
                    "#F0567F", "#63CFFF", "#FF7DB8", "#FFC66B", "#72E0A4", "#B58CFF", True),
    "peach": Palette(("Şeftali", "Peach"), "#FFF1EA", "#5A1F47", "#FFFFFF", "#FFF8F4", "#32142A", "#82606F", "#F3D6CB",
                     "#E4475B", "#1585B8", "#C72B7A", "#DE8500", "#25915F", "#8A45C9"),
    "mint": Palette(("Nane", "Mint"), "#E6F7F0", "#0B4540", "#FFFFFF", "#F2FBF7", "#0C2E2A", "#4A716B", "#C4E5D9",
                    "#068467", "#0A84B5", "#CF3470", "#C97F00", "#1C9A54", "#6A52CF"),
    "graphite": Palette(("Grafit", "Graphite"), "#1C1E25", "#131419", "#282B35", "#20222A", "#F2F3F7", "#A9AEBD", "#3D414F",
                        "#E0793A", "#56C5E8", "#F2739F", "#F2C14E", "#6BD49A", "#A58CF5", True),
    "contrast": Palette(("Yüksek karşıtlık", "High contrast"), "#FFFFFF", "#000000", "#FFFFFF", "#FFFFFF", "#000000", "#2B2B2B", "#5C5C5C",
                        "#0033CC", "#005E80", "#9C0050", "#7A5200", "#005C33", "#4B1FA8"),
}

p: Palette = THEMES["night"]


def hue(i: int) -> str:
    """The colours tokens take in turn, so that neighbours can always be told apart."""
    return (p.cyan, p.magenta, p.yellow, p.green, p.violet)[i % 5]


def tint(i: int) -> QColor:
    return mix(p.sheet, hue(i), 0.42 if p.dark else 0.24)


def use(name: str) -> None:
    global p
    p = THEMES.get(name, THEMES["night"])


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
    hover = mix(p.sheet, p.accent, 0.14).name()
    press = mix(p.sheet, p.accent, 0.26).name()
    pick = mix(p.sheet, p.accent, 0.30 if p.dark else 0.16).name()
    on_accent = on(QColor(p.accent)).name() if p.accent != "#E0793A" else "#1A0E05"
    bright = mix(p.accent, "#FFFFFF" if p.dark else "#000000", 0.16).name()
    off = mix(p.room, p.ink, 0.42).name()
    return f"""
* {{ color: {p.ink}; }}
QWidget {{ background: transparent; }}
QMainWindow, QDialog, QMessageBox, QFileDialog, #room {{ background: {p.room}; }}
QToolTip {{ background: {p.side}; color: #F4F6FF; border: 1px solid {p.rule}; padding: 6px 8px; }}
QMenuBar {{ background: {p.room}; padding: 3px 8px; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {pick}; }}
QMenu {{ background: {p.sheet}; border: 1px solid {p.rule}; padding: 6px; }}
QMenu::item {{ padding: 7px 28px 7px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {pick}; }}
QMenu::item:disabled {{ color: {p.soft}; }}
QMenu::separator {{ height: 1px; background: {p.rule}; margin: 5px 6px; }}

QLabel#title {{ font-family: "Compoz Display"; font-size: {pt(20)}pt; font-weight: 700; }}
QLabel#head {{ font-size: {pt(11.5)}pt; font-weight: 700; }}
QLabel#soft {{ color: {p.soft}; }}
QLabel#small {{ color: {p.soft}; font-size: {pt(9)}pt; }}
QLabel#lead {{ color: {p.soft}; font-size: {pt(10)}pt; }}
QLabel#figure {{ font-family: "Compoz Display"; font-size: {pt(16)}pt; font-weight: 700; }}
QLabel#mono {{ font-family: "Compoz Mono"; font-size: {pt(9.5)}pt; }}
QLabel#bad {{ color: {p.magenta}; }}

#side {{ background: {p.side}; }}
#side QLabel {{ color: #F4F6FF; }}
#side QLabel#group {{ color: #9FAAD0; font-size: {pt(8.5)}pt; padding: 13px 12px 5px 8px; }}
#side QPushButton {{ text-align: left; border: none; border-radius: 8px; padding: {px(7)}px 10px; background: transparent; color: #CDD5F0; }}
#side QPushButton:hover {{ background: rgba(255,255,255,0.07); color: #FFFFFF; }}
#side QPushButton:checked {{ background: {mix(p.side, p.accent, 0.5).name()}; color: #FFFFFF; font-weight: 700; }}
#side QPushButton:focus {{ background: rgba(255,255,255,0.10); }}
#notes {{ background: {p.sheet}; border-left: 1px solid {p.rule}; }}
#sheet {{ background: {p.sheet}; border: 1px solid {p.rule if not p.dark else mix(p.sheet, p.rule, 0.6).name()}; border-radius: 12px; }}
#mine {{ background: {mix(p.sheet, p.accent, 0.24 if p.dark else 0.12).name()}; border-radius: 12px; }}
#notice {{ background: {mix(p.sheet, p.yellow, 0.24).name()}; border: 1px solid {mix(p.sheet, p.yellow, 0.6).name()}; border-radius: 10px; }}
#line {{ background: {p.rule}; max-height: 1px; min-height: 1px; }}

QPushButton {{ background: {p.sheet}; border: 1px solid {p.rule}; border-radius: 8px; padding: {px(6)}px 14px; }}
QPushButton:hover {{ background: {hover}; border-color: {p.accent}; }}
QPushButton:pressed {{ background: {press}; }}
QPushButton:focus {{ border: 1px solid {p.accent}; }}
QPushButton:checked {{ background: {pick}; border-color: {p.accent}; }}
QPushButton:disabled {{ color: {off}; background: transparent; }}
QPushButton#primary {{ background: {p.accent}; color: {on_accent}; border: 1px solid {p.accent}; font-weight: 700; padding: {px(7)}px 18px; }}
QPushButton#primary:hover {{ background: {bright}; border-color: {bright}; }}
QPushButton#primary:focus {{ border: 1px solid {p.ink}; }}
QPushButton#primary:disabled {{ background: {p.rule}; border-color: {p.rule}; color: {p.soft}; }}
QPushButton#link {{ background: transparent; border: none; color: {p.cyan}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover, QPushButton#link:focus {{ text-decoration: underline; }}
#segments {{ background: {p.field}; border: 1px solid {p.rule}; border-radius: 9px; }}
QPushButton#choice {{ border: none; border-radius: 6px; padding: {px(5)}px 10px; background: transparent; color: {p.soft}; }}
QPushButton#choice:hover {{ color: {p.ink}; background: {hover}; }}
QPushButton#choice:checked {{ background: {p.accent}; color: {on_accent}; font-weight: 700; }}
QPushButton#choice:focus {{ color: {p.ink}; }}
QPushButton#tab {{ background: transparent; border: none; border-bottom: 3px solid transparent; border-radius: 0; padding: 5px 2px; margin-right: 14px; color: {p.soft}; }}
QPushButton#tab:hover {{ color: {p.ink}; }}
QPushButton#tab:checked {{ color: {p.ink}; border-bottom: 3px solid {p.accent}; font-weight: 700; }}
QPushButton#swatch {{ border: 2px solid {p.rule}; border-radius: 10px; padding: 0; background: transparent; }}
QPushButton#swatch:checked, QPushButton#swatch:focus {{ border: 2px solid {p.accent}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p.field}; border: 1px solid {p.rule}; border-radius: 8px; padding: {px(5)}px 9px;
    selection-background-color: {p.accent}; selection-color: {on_accent}; }}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover {{ border-color: {mix(p.rule, p.accent, 0.6).name()}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {p.accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {p.soft}; background: transparent; }}
QPlainTextEdit#code {{ border: none; background: {p.field}; padding: 8px; font-family: "Compoz Mono"; font-size: {pt(9)}pt; }}
QPlainTextEdit#log {{ font-family: "Compoz Mono"; font-size: {pt(9)}pt; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url(@DOWN@); width: 10px; height: 10px; }}
QSpinBox::up-button, QSpinBox::down-button {{ border: none; background: transparent; width: 20px; }}
QSpinBox::up-arrow {{ image: url(@UP@); width: 9px; height: 9px; }}
QSpinBox::down-arrow {{ image: url(@DOWN@); width: 9px; height: 9px; }}
QComboBox QAbstractItemView {{ background: {p.sheet}; border: 1px solid {p.rule}; selection-background-color: {pick}; selection-color: {p.ink}; outline: 0; padding: 4px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: {px(16)}px; height: {px(16)}px; border: 1px solid {p.soft}; border-radius: 5px; background: {p.field}; }}
QCheckBox::indicator:hover {{ border-color: {p.accent}; }}
QCheckBox::indicator:checked {{ background: {p.accent}; border: 1px solid {p.accent}; image: url(@CHECK@); }}
QCheckBox:focus {{ color: {p.cyan}; }}

QSlider {{ min-height: {px(22)}px; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {p.rule}; }}
QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {'#FFFFFF' if p.dark else p.accent}; border: 3px solid {p.accent if p.dark else '#FFFFFF'}; width: {px(10)}px; height: {px(10)}px; margin: -{px(6)}px 0; border-radius: {px(5) + 3}px; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ border-color: {p.cyan}; }}
QSlider::sub-page:horizontal:disabled {{ background: {p.soft}; }}

QListWidget, QTableWidget, QTreeWidget {{ background: {p.sheet}; border: 1px solid {p.rule}; border-radius: 10px; outline: 0; padding: 4px; }}
#sheet QListWidget, #sheet QTableWidget, #sheet QTreeWidget {{ background: transparent; border: none; padding: 0; }}
QListWidget::item, QTreeWidget::item, QTableWidget::item {{ padding: {px(5)}px 8px; border: none; }}
QListWidget::item {{ border-radius: 7px; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{ background: {pick}; color: {p.ink}; }}
QListWidget::item:hover:!selected, QTreeWidget::item:hover:!selected {{ background: {hover}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {p.soft}; border: none; border-bottom: 1px solid {p.rule}; padding: 6px 8px; }}
QTableCornerButton::section {{ background: transparent; border: none; }}
QProgressBar {{ background: {p.field}; border: none; height: 8px; max-height: 8px; border-radius: 4px; }}
QProgressBar::chunk {{ background: {p.accent}; border-radius: 4px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ width: 12px; background: transparent; margin: 0; }}
QScrollBar:horizontal {{ height: 12px; background: transparent; margin: 0; }}
QScrollBar::handle {{ background: {mix(p.room, p.soft, 0.45).name()}; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 30px; margin: 2px 3px; }}
QScrollBar::handle:horizontal {{ min-width: 30px; margin: 3px 2px; }}
QScrollBar::handle:hover {{ background: {p.accent}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QAbstractScrollArea::corner {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QStatusBar {{ background: {p.room}; border-top: 1px solid {p.rule}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {p.soft}; font-size: {pt(9)}pt; }}
"""
