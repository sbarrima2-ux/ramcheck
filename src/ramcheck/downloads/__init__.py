"""Model manager, local discovery, and safe resumable downloads."""

from ramcheck.downloads.manager import (
    DownloadResult,
    LocalModelArtifact,
    ModelManager,
    compute_sha256,
)

__all__ = [
    "DownloadResult",
    "LocalModelArtifact",
    "ModelManager",
    "compute_sha256",
]
