# Installation & Packaging Guide

## 1. Python Package Installation

### Core + CLI Only (Lightweight)
```bash
pip install -e .
```

### Full Desktop Application + YAAI HTTP API
```bash
pip install -e ".[all]"
```

### Development & Testing
```bash
pip install -e ".[all,dev]"
```

## 2. Launching Without Terminal Commands

- **macOS:** Double-click `Launch RAMCheck AI.command`.
- **Windows:** Double-click `Launch RAMCheck AI.bat`.
- **Linux:** Install the package and copy `packaging/ramcheck-ai.desktop` to `~/.local/share/applications/`.

## 3. Building Standalone Executables (PyInstaller)

```bash
pip install -e ".[ui]" pyinstaller
pyinstaller packaging/ramcheck-desktop.spec --noconfirm
pyinstaller packaging/ramcheck-cli.spec --noconfirm
```

Automated builds for Linux, macOS, and Windows are configured in `.github/workflows/release.yml` when pushing a version tag (`v*`).

## 4. Platform Verification Status

- **macOS (Apple M1, arm64):** Directly verified on live hardware (CLI, hardware detection, security guards, PySide6 GUI, FastAPI server, and unit/integration suites).
- **Linux & Windows:** Hardware adapters (`linux.py`, `windows.py`) are verified via mocked cross-platform test suites; CI workflow `.github/workflows/ci.yml` targets Ubuntu, macOS, and Windows runners.
