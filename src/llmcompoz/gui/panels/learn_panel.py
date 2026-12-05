"""Öğren — the notes behind every control in the other tabs.

Grouped by the stage they explain, so a reader who got stuck on the Model tab
finds the attention note next to the Model heading rather than hunting for it.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel, QScrollArea, QSplitter, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ...learn import content
from .. import theme
from ..widgets import Card, lead, title


class LearnPanel(QWidget):
    def __init__(self, workspace=None):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(28, 24, 28, 24)
        box.setSpacing(16)
        box.addWidget(title("Öğren"))
        box.addWidget(lead(
            "Diğer sekmelerdeki her düğmenin altında bir fikir var. Bunlar o fikirler — "
            "hangi aşamayı açıkladıklarına göre gruplanmış."))

        split = QSplitter(Qt.Orientation.Horizontal)

        left = Card("KONULAR")
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        for stage, topics in content.by_stage().items():
            parent = QTreeWidgetItem([stage])
            parent.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for topic in topics:
                child = QTreeWidgetItem([topic["title"]])
                child.setData(0, Qt.ItemDataRole.UserRole, topic["id"])
                parent.addChild(child)
            self.tree.addTopLevelItem(parent)
            parent.setExpanded(True)
        self.tree.currentItemChanged.connect(self._selected)
        left.add(self.tree)
        split.addWidget(left)

        right = Card("")
        self.heading = QLabel()
        self.heading.setObjectName("PanelTitle")
        self.heading.setWordWrap(True)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setStyleSheet(f"color:{theme.TEXT_DIM}; font-size:10pt; line-height:150%;")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        col = QVBoxLayout(holder)
        col.setContentsMargins(0, 0, 8, 0)
        col.setSpacing(12)
        col.addWidget(self.heading)
        col.addWidget(self.body)
        col.addStretch(1)
        scroll.setWidget(holder)
        right.add(scroll)
        split.addWidget(right)
        split.setSizes([320, 680])
        box.addWidget(split, 1)

        first = content.TOPICS[0]
        self._render(first)

    def _selected(self, item: QTreeWidgetItem | None, _previous=None) -> None:
        if item is None:
            return
        topic_id = item.data(0, Qt.ItemDataRole.UserRole)
        topic = content.find(topic_id) if topic_id else None
        if topic:
            self._render(topic)

    def _render(self, topic: dict) -> None:
        self.heading.setText(topic["title"])
        self.body.setText(topic["body"])
