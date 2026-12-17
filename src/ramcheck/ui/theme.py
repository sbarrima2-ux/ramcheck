"""Light and Dark accessible QSS themes for RAMCheck AI."""

from __future__ import annotations

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
}
QFrame#Sidebar {
    background-color: #111827;
    border-right: 1px solid #1E293B;
}
QFrame#TopBar {
    background-color: #111827;
    border-bottom: 1px solid #1E293B;
}
QFrame#Card {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
}
QFrame#Card QLabel {
    background-color: transparent;
}
QListWidget#NavList {
    background-color: transparent;
    border: none;
    outline: none;
    padding: 6px;
}
QListWidget#NavList::item {
    padding: 10px 12px;
    border-radius: 8px;
    margin-bottom: 3px;
    color: #CBD5E1;
}
QListWidget#NavList::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
QListWidget#NavList::item:hover:!selected {
    background-color: #1E293B;
}
QPushButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1D4ED8;
}
QPushButton:disabled {
    background-color: #334155;
    color: #64748B;
}
QPushButton#SecondaryBtn {
    background-color: #334155;
    color: #E2E8F0;
}
QPushButton#SecondaryBtn:hover {
    background-color: #475569;
}
QPushButton#DangerBtn {
    background-color: #B91C1C;
    color: #FFFFFF;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background-color: #0B1220;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
}
QTableWidget {
    background-color: #0B1220;
    alternate-background-color: #131C2E;
    gridline-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #F8FAFC;
    padding: 7px;
    border: none;
    border-bottom: 1px solid #334155;
    font-weight: 600;
}
QProgressBar {
    background-color: #1E293B;
    border-radius: 6px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #38BDF8;
    border-radius: 6px;
}
"""

LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #F8FAFC;
    color: #0F172A;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
}
QFrame#Sidebar {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
QFrame#TopBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #E2E8F0;
}
QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
}
QFrame#Card QLabel {
    background-color: transparent;
}
QListWidget#NavList {
    background-color: transparent;
    border: none;
    outline: none;
    padding: 6px;
}
QListWidget#NavList::item {
    padding: 10px 12px;
    border-radius: 8px;
    margin-bottom: 3px;
    color: #334155;
}
QListWidget#NavList::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
QListWidget#NavList::item:hover:!selected {
    background-color: #F1F5F9;
}
QPushButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1D4ED8;
}
QPushButton:disabled {
    background-color: #CBD5E1;
    color: #64748B;
}
QPushButton#SecondaryBtn {
    background-color: #E2E8F0;
    color: #0F172A;
}
QPushButton#SecondaryBtn:hover {
    background-color: #CBD5E1;
}
QPushButton#DangerBtn {
    background-color: #DC2626;
    color: #FFFFFF;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 8px;
}
QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F8FAFC;
    gridline-color: #E2E8F0;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
}
QHeaderView::section {
    background-color: #F1F5F9;
    color: #0F172A;
    padding: 7px;
    border: none;
    border-bottom: 1px solid #CBD5E1;
    font-weight: 600;
}
QProgressBar {
    background-color: #E2E8F0;
    border-radius: 6px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 6px;
}
"""


def tier_color_hex(tier: str) -> str:
    return {
        "Excellent": "#10B981",
        "Recommended": "#3B82F6",
        "Compatible with limitations": "#F59E0B",
        "Experimental": "#F97316",
        "Insufficient resources": "#EF4444",
    }.get(tier, "#64748B")
