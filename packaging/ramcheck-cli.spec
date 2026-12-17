# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for portable RAMCheck AI CLI binary."""

from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "src" / "ramcheck" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "ramcheck.hardware.macos",
        "ramcheck.hardware.linux",
        "ramcheck.hardware.windows",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["PySide6", "pyqtgraph"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ramcheck",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
