"""The program's own line icons, on a grid of 24."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

PATHS = {
    "home": "M4 11.5L12 5l8 6.5M6.5 10v9h11v-9M10 19v-5h4v5",
    "text": "M5 6h14M5 10h14M5 14h9M5 18h11",
    "tokens": "M3.5 8h5v8h-5zM10.5 8h3v8h-3zM15.5 8h5v8h-5z",
    "network": "M5 7a1.8 1.8 0 1 0 .01 0M5 17a1.8 1.8 0 1 0 .01 0M12 4a1.8 1.8 0 1 0 .01 0M12 12a1.8 1.8 0 1 0 .01 0M12 20a1.8 1.8 0 1 0 .01 0M19 12a1.8 1.8 0 1 0 .01 0M6.6 8l3.8-1.4M6.6 9.6l3.8 3M6.6 18l3.8-3.2M6.6 19.6l3.8 1.6M13.6 6.6l4 5.4M13.8 13.8h3.4M13.6 20.8l4-5.4",
    "training": "M4 4v16h16M7 7c2 8 5 9.500 12 10",
    "write": "M5 19l1-4L16.500 4.500l3 3L9 18zM14 7l3 3",
    "tune": "M5 6h7M16 6h3M14 4v4M5 12h3M12 12h7M10 10v4M5 18h9M18 18h1M16 16v4",
    "xray": "M3 12c3-5 6-7 9-7s6 2 9 7c-3 5-6 7-9 7s-6-2-9-7zM12 9a3 3 0 1 0 .01 0",
    "library": "M5 4h4v16H5zM9 4h4v16H9zM14.500 5l3.700-1 3 15.300-3.700.900z",
    "discover": "M10.500 4a6.500 6.500 0 1 0 .01 0M15.500 15.500L20 20",
    "chat": "M4 5h16v11h-9l-4 4v-4H4zM8 9h8M8 12h5",
    "server": "M4 4h16v7H4zM4 13h16v7H4zM7.500 7.500h.01M7.500 16.500h.01M11 7.500h6M11 16.500h6",
    "academy": "M2.500 9.500L12 5l9.500 4.500L12 14zM6.500 11.500V16c3 2.500 8 2.500 11 0v-4.500M21.500 9.500V15",
    "compare": "M4 5h6v14H4zM14 5h6v14h-6zM6 9h2M6 12h2M16 9h2M16 12h2M16 15h2",
    "image": "M4 5h16v14H4zM8.500 8.500a1.500 1.500 0 1 0 .01 0M4 16l5-4 4 3 3-2.500 4 3.500",
    "palette": "M12 4a8 8 0 1 0 0 16c2 0 1.500-1.500 1-2.500s.2-2 1.500-2H17a3 3 0 0 0 3-3C20 7.500 16.500 4 12 4zM8 11h.01M11 8h.01M15 8.500h.01",
}


def paint(g: QPainter, name: str, box: QRectF, color: str, width: float = 1.8) -> None:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[name]}" fill="none" stroke="{color}" '
           f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    QSvgRenderer(QByteArray(svg.encode())).render(g, box)


def icon(name: str, color: str, size: int = 18) -> QIcon:
    pix = QPixmap(size * 3, size * 3)
    pix.fill(Qt.GlobalColor.transparent)
    g = QPainter(pix)
    g.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint(g, name, QRectF(0, 0, size * 3, size * 3), color)
    g.end()
    return QIcon(pix)
