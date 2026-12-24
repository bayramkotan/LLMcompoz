"""Draw the program's icon: four sorts of type in a composing stick, in ink, cyan, magenta and yellow.

    python tools/make_icons.py
"""
import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter

OUT = Path(__file__).parent.parent / "src" / "llmcompoz" / "assets" / "icons"


def draw(size: int) -> QImage:
    im = QImage(size, size, QImage.Format.Format_ARGB32)
    im.fill(Qt.GlobalColor.transparent)
    g = QPainter(im)
    g.setRenderHint(QPainter.RenderHint.Antialiasing)
    g.scale(size / 64, size / 64)
    g.setPen(Qt.PenStyle.NoPen)
    g.setBrush(QColor("#142029"))
    g.drawRoundedRect(QRectF(2, 2, 60, 60), 9, 9)
    # the sorts, each a token; the last one stands out of the line: it is the one being set now
    for x, wide, y, ink in ((9, 11, 24, "#FBFCFC"), (22, 8, 24, "#2FB4DF"), (32, 12, 24, "#E8468F"), (46, 9, 12, "#F2C230")):
        g.setBrush(QColor(ink))
        g.drawRoundedRect(QRectF(x, y, wide, 22), 1.2, 1.2)
        g.setBrush(QColor(20, 32, 41, 110))
        g.drawRect(QRectF(x + wide / 2 - 2, y + 18, 4, 1.6))
    g.setBrush(QColor("#C3CCD0"))
    g.drawRect(QRectF(9, 49, 46, 4))
    g.end()
    return im


def png(im: QImage) -> bytes:
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    im.save(buffer, "PNG")
    return bytes(buffer.data())


if __name__ == "__main__":
    app = QGuiApplication([])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "llmcompoz.png").write_bytes(png(draw(512)))
    sizes = [16, 24, 32, 48, 64, 128, 256]
    pictures = [png(draw(s)) for s in sizes]
    head, at = struct.pack("<HHH", 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for s, p in zip(sizes, pictures):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(p), at)
        at += len(p)
    (OUT / "llmcompoz.ico").write_bytes(head + b"".join(pictures))
    body = b""
    for code, s in ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)):
        p = png(draw(s))
        body += code + struct.pack(">I", len(p) + 8) + p
    (OUT / "llmcompoz.icns").write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)
