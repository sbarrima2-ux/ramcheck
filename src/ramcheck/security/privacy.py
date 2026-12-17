"""Privacy settings and local-first storage defaults."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class PrivacySettings(BaseModel):
    """Local-first privacy configuration. Telemetry is strictly opt-in and disabled by default."""

    telemetry_enabled: bool = Field(default=False, description="Disabled by default; requires explicit opt-in.")
    allow_external_downloads: bool = Field(default=False, description="Downloads are optional and require user action.")
    yaai_http_bind_host: str = Field(default="127.0.0.1", description="Localhost-only binding by default.")
    yaai_http_port: int = Field(default=8765, ge=1024, le=65535)


def get_default_data_dir() -> Path:
    """Return the local user data directory for RAMCheck AI (`~/.ramcheck-ai`)."""
    data_dir = Path.home() / ".ramcheck-ai"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
