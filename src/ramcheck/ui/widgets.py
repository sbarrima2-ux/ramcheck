"""Reusable UI cards, headers, and data helpers."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget


class InfoCard(QFrame):
    """Accessible hardware/metric summary card."""

    def __init__(self, title: str, value: str = "-", subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #94A3B8; text-transform: uppercase;")
        self.value_lbl = QLabel(value)
        self.value_lbl.setStyleSheet("font-size: 18px; font-weight: 700;")
        self.value_lbl.setWordWrap(True)
        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setStyleSheet("font-size: 12px; color: #94A3B8;")
        self.sub_lbl.setWordWrap(True)

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.sub_lbl)
        layout.addStretch()

    def set_content(self, value: str, subtitle: str = "") -> None:
        self.value_lbl.setText(value)
        self.sub_lbl.setText(subtitle)


def make_section_title(text: str, subtitle: str = "") -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 6)
    lay.setSpacing(2)
    h = QLabel(text)
    h.setStyleSheet("font-size: 20px; font-weight: 700;")
    lay.addWidget(h)
    if subtitle:
        sub = QLabel(subtitle)
        sub.setStyleSheet("font-size: 12px; color: #94A3B8;")
        sub.setWordWrap(True)
        lay.addWidget(sub)
    return box


def populate_table_row(table: QTableWidget, row: int, values: list[str], colors: dict[int, str] | None = None) -> None:
    for col, val in enumerate(values):
        item = QTableWidgetItem(val)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if colors and col in colors:
            from PySide6.QtGui import QColor

            item.setForeground(QColor(colors[col]))
        table.setItem(row, col, item)
