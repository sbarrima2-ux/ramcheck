# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for RAMCheck AI Desktop Application."""

from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "src" / "ramcheck" / "ui" / "app.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "ramcheck.hardware.macos",
        "ramcheck.hardware.linux",
        "ramcheck.hardware.windows",
        "pyqtgraph",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RAMCheckAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="RAMCheckAI",
)
app = BUNDLE(
    coll,
    name="RAMCheck AI.app",
    bundle_identifier="org.ramcheck.ai",
)
