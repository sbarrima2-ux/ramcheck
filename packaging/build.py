"""Cross-platform packaging helper for RAMCheck AI (wheel, sdist, and PyInstaller)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from ramcheck.security.subprocess_guard import safe_run

ROOT = Path(__file__).resolve().parent.parent


def build_artifacts(*, target: str = "all") -> int:
    """Build wheel/sdist and/or PyInstaller desktop & CLI bundles when tools are installed."""
    if target in {"all", "python"}:
        res = safe_run([sys.executable, "-m", "build", str(ROOT)], timeout=180.0, cwd=str(ROOT))
        if not res.ok:
            print(f"[python-build] skipped/failed: {res.error or res.stderr}")
            if target == "python":
                return 1

    pyinstaller = shutil.which("pyinstaller")
    if target in {"all", "binaries"}:
        if not pyinstaller:
            print("[pyinstaller] not installed; install with `pip install pyinstaller` to build standalone binaries.")
            return 1 if target == "binaries" else 0
        for spec in ("ramcheck-cli.spec", "ramcheck-desktop.spec"):
            spec_path = ROOT / "packaging" / spec
            res = safe_run([pyinstaller, str(spec_path), "--noconfirm"], timeout=600.0, cwd=str(ROOT))
            if not res.ok:
                print(f"[pyinstaller] {spec} failed: {res.error or res.stderr}")
                return 1
            print(f"[pyinstaller] built {spec} -> {ROOT / 'dist'}")
    return 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    raise SystemExit(build_artifacts(target=arg))
