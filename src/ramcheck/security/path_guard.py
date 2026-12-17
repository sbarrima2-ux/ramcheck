"""Filesystem path validation to prevent traversal and unsafe writes."""

from __future__ import annotations

from pathlib import Path


class SecurityPathError(ValueError):
    """Raised when a path fails safety validation."""


def validate_safe_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve `path` and ensure it has no null bytes and stays within `base_dir` if provided."""
    raw = str(path)
    if "\x00" in raw:
        raise SecurityPathError("Null byte is not allowed in file paths.")

    resolved = Path(raw).expanduser().resolve()
    if base_dir is not None:
        base_resolved = Path(base_dir).expanduser().resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise SecurityPathError(
                f"Path '{resolved}' escapes allowed base directory '{base_resolved}'."
            ) from exc

    return resolved
