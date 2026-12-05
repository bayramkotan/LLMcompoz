"""The look of the window: one palette, one type scale, one stylesheet.

Everything visual lives here so the panels contain layout and behaviour only.
The palette is a dark studio grey with a single warm accent — the accent is
spent on exactly one thing per screen (the step you are on, the number that
just changed), which is what keeps a tool with this many numbers readable.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase

# ---------------------------------------------------------------- palette
BG        = "#0f1115"   # window
SURFACE   = "#161922"   # cards
SURFACE_2 = "#1d2130"   # inputs, hovered rows
LINE      = "#262b3a"   # hairlines
TEXT      = "#e6e9f0"
TEXT_DIM  = "#9aa3b8"
TEXT_FAINT= "#6b7488"
ACCENT    = "#ff8a3d"   # the one warm colour: current step, live values
ACCENT_DIM= "#7a4420"
OK        = "#4ade80"
WARN      = "#fbbf24"
ERR       = "#f87171"
BLUE      = "#60a5fa"   # loss curve
VIOLET    = "#a78bfa"   # validation curve

# Token colours, cycled in the tokenizer view. Muted on purpose: a hundred
# chips on screen at full saturation is unreadable.
TOKEN_COLORS = ["#2b3a52", "#34304d", "#1f4040", "#4a3326", "#3c2b40", "#20394a"]


def mono() -> str:
    """A monospace family that exists on this machine."""
    for name in ("JetBrains Mono", "Cascadia Code", "SF Mono", "DejaVu Sans Mono",
                 "Consolas", "Menlo", "Courier New"):
        if name in QFontDatabase.families():
            return name
    return "monospace"


def ui() -> str:
    for name in ("Inter", "SF Pro Text", "Segoe UI", "Noto Sans", "DejaVu Sans"):
        if name in QFontDatabase.families():
            return name
    return "sans-serif"


def qcolor(hex_string: str, alpha: int = 255) -> QColor:
    c = QColor(hex_string)
    c.setAlpha(alpha)
    return c


def base_font() -> QFont:
    f = QFont(ui())
    f.setPointSizeF(10.0)
    return f


# ---------------------------------------------------------------- stylesheet
def stylesheet() -> str:
    return f"""
* {{ outline: none; }}

QWidget {{
    background: {BG};
    color: {TEXT};
    font-family: "{ui()}";
    font-size: 10pt;
}}

/* ---------- the left rail ---------- */
#Rail {{ background: {SURFACE}; border-right: 1px solid {LINE}; }}

#RailTitle {{
    color: {TEXT};
    font-size: 13pt;
    font-weight: 700;
    padding: 22px 20px 2px 20px;
    letter-spacing: 0.3px;
}}
#RailSub {{
    color: {TEXT_FAINT};
    font-size: 8.5pt;
    padding: 0 20px 18px 20px;
}}

#RailStep {{
    background: transparent;
    border: none;
    border-left: 2px solid transparent;
    color: {TEXT_DIM};
    text-align: left;
    padding: 11px 18px 11px 18px;
    font-size: 10pt;
}}
#RailStep:hover {{ background: {SURFACE_2}; color: {TEXT}; }}
#RailStep:checked {{
    background: {SURFACE_2};
    border-left: 2px solid {ACCENT};
    color: {TEXT};
    font-weight: 600;
}}
#RailNum {{ color: {TEXT_FAINT}; font-family: "{mono()}"; font-size: 8pt; }}

/* ---------- headings ---------- */
#PanelTitle  {{ font-size: 17pt; font-weight: 700; color: {TEXT}; }}
#PanelLead   {{ font-size: 9.5pt; color: {TEXT_DIM}; }}
#SectionHead {{ font-size: 8.5pt; font-weight: 700; color: {TEXT_FAINT};
                letter-spacing: 1.2px; }}

/* ---------- cards ---------- */
#Card {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
}}
#CardFlat {{ background: transparent; border: 1px solid {LINE}; border-radius: 10px; }}

#StatValue {{ font-family: "{mono()}"; font-size: 19pt; font-weight: 700; color: {TEXT}; }}
#StatValueLive {{ font-family: "{mono()}"; font-size: 19pt; font-weight: 700; color: {ACCENT}; }}
#StatLabel {{ font-size: 8pt; color: {TEXT_FAINT}; letter-spacing: 0.8px; }}

/* ---------- the teaching note under each control ---------- */
#Hint {{ color: {TEXT_FAINT}; font-size: 8.5pt; }}
#HintStrong {{ color: {TEXT_DIM}; font-size: 9pt; }}

/* ---------- inputs ---------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE_2};
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 7px 10px;
    selection-background-color: {ACCENT_DIM};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QPlainTextEdit, QTextEdit {{ font-family: "{mono()}"; font-size: 9.5pt; }}

QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE_2};
    border: 1px solid {LINE};
    selection-background-color: {ACCENT_DIM};
    padding: 4px;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 16px; border: none;
    background: {LINE}; }}

/* ---------- buttons ---------- */
QPushButton {{
    background: {SURFACE_2};
    border: 1px solid {LINE};
    border-radius: 7px;
    padding: 8px 16px;
    color: {TEXT};
}}
QPushButton:hover  {{ background: {LINE}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; background: {SURFACE}; }}

#Primary {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: #1a0f06; font-weight: 700; }}
#Primary:hover {{ background: #ffa05f; }}
#Primary:disabled {{ background: {ACCENT_DIM}; border-color: {ACCENT_DIM}; color: {TEXT_FAINT}; }}
#Danger {{ color: {ERR}; border: 1px solid {ERR}; background: transparent; }}
#Danger:hover {{ background: rgba(248,113,113,0.12); }}

/* ---------- sliders ---------- */
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {TEXT}; width: 14px; height: 14px;
    margin: -6px 0; border-radius: 7px;
}}

/* ---------- tables and lists ---------- */
QTableWidget, QListWidget, QTreeWidget {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 8px;
    gridline-color: {LINE};
}}
QHeaderView::section {{
    background: {SURFACE};
    color: {TEXT_FAINT};
    border: none;
    border-bottom: 1px solid {LINE};
    padding: 8px 10px;
    font-size: 8pt;
    letter-spacing: 0.8px;
}}
QTableWidget::item, QListWidget::item {{ padding: 7px 10px; border: none; }}
QTableWidget::item:selected, QListWidget::item:selected {{ background: {SURFACE_2}; }}

/* ---------- progress ---------- */
QProgressBar {{
    background: {SURFACE_2}; border: none; border-radius: 3px;
    height: 6px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

/* ---------- scrollbars ---------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {TEXT_FAINT}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {LINE}; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QScrollArea {{ border: none; background: transparent; }}

/* ---------- misc ---------- */
QSplitter::handle {{ background: {LINE}; }}
QToolTip {{
    background: {SURFACE_2}; color: {TEXT};
    border: 1px solid {LINE}; border-radius: 6px; padding: 6px 8px;
}}
#Sep {{ background: {LINE}; max-height: 1px; min-height: 1px; border: none; }}
#StatusBar {{ background: {SURFACE}; border-top: 1px solid {LINE}; color: {TEXT_DIM}; }}
"""
