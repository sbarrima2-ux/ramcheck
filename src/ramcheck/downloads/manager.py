"""Model Manager: local discovery, disk space check, pause/resume downloads, checksum, and safe deletion."""

from __future__ import annotations

import hashlib
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin

import httpx
from pydantic import BaseModel

from ramcheck.models.catalog import ModelCatalog, import_local_gguf
from ramcheck.models.gguf import verify_gguf_integrity
from ramcheck.models.schemas import ModelConfig
from ramcheck.security.network_guard import validate_download_url
from ramcheck.security.path_guard import SecurityPathError, validate_safe_path
from ramcheck.security.privacy import get_default_data_dir


class LocalModelArtifact(BaseModel):
    """Discovered local model file on disk."""

    name: str
    path: str
    format: str
    size_gb: float
    source_dir: str


class DownloadResult(BaseModel):
    """Outcome of an optional model download operation."""

    success: bool
    paused: bool = False
    cancelled: bool = False
    file_path: str | None = None
    bytes_downloaded: int = 0
    total_bytes: int | None = None
    sha256: str | None = None
    checksum_verified: bool | None = None
    error: str | None = None


def compute_sha256(path: str | Path) -> str:
    """Stream-compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ModelManager:
    """Manages local model discovery, optional downloads, checksums, and GGUF import."""

    def __init__(self, models_dir: str | Path | None = None) -> None:
        self.models_dir = (
            Path(models_dir).expanduser().resolve()
            if models_dir is not None
            else (get_default_data_dir() / "models").resolve()
        )
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def verify_disk_space(self, required_gb: float, safety_margin: float = 1.15) -> tuple[bool, float]:
        """Check whether free disk space covers `required_gb * safety_margin`."""
        du = shutil.disk_usage(self.models_dir)
        free_gb = round(du.free / (1024**3), 2)
        return free_gb >= (required_gb * safety_margin), free_gb

    def discover_local_models(self, extra_dirs: list[Path] | None = None) -> list[LocalModelArtifact]:
        """Discover local `.gguf`, `.onnx`, `.bin`, and `.safetensors` model files safely."""
        search_dirs: list[Path] = [
            self.models_dir,
            Path.home() / ".cache" / "huggingface" / "hub",
            Path.home() / ".ollama" / "models" / "blobs",
        ]
        if extra_dirs:
            search_dirs.extend(extra_dirs)

        artifacts: list[LocalModelArtifact] = []
        seen: set[Path] = set()
        exts = {".gguf", ".onnx", ".safetensors", ".bin"}

        for base in search_dirs:
            if not base.is_dir():
                continue
            try:
                for item in base.rglob("*"):
                    if len(artifacts) >= 250:
                        break
                    if not item.is_file():
                        continue
                    if item.suffix.lower() not in exts and not item.name.startswith("sha256-"):
                        continue
                    resolved = item.resolve()
                    if resolved in seen:
                        continue
                    size = resolved.stat().st_size
                    # Skip tiny config/tokenizer blobs under 5 MB unless explicitly in models_dir
                    if size < 5 * 1024 * 1024 and base != self.models_dir:
                        continue
                    seen.add(resolved)
                    fmt = item.suffix.lstrip(".").upper() or "BLOB"
                    artifacts.append(
                        LocalModelArtifact(
                            name=item.name,
                            path=str(item),
                            format=fmt,
                            size_gb=round(size / (1024**3), 3),
                            source_dir=str(base),
                        )
                    )
            except OSError:
                continue

        artifacts.sort(key=lambda a: a.size_gb, reverse=True)
        return artifacts

    def import_gguf(self, gguf_path: str | Path, *, verify_integrity: bool = False) -> ModelConfig:
        """Inspect and register a local GGUF file in the custom model catalog."""
        if verify_integrity:
            ok, msg = verify_gguf_integrity(gguf_path)
            if not ok:
                raise ValueError(msg)
        return import_local_gguf(gguf_path)

    def delete_local_model(self, file_path: str | Path, *, confirm: bool) -> tuple[bool, str]:
        """Delete a model file inside `models_dir` only with explicit confirmation."""
        if not confirm:
            return False, "Deletion aborted: explicit user confirmation is required."
        try:
            target = validate_safe_path(file_path, base_dir=self.models_dir)
        except SecurityPathError as exc:
            return False, str(exc)

        if not target.is_file():
            return False, f"File not found: {target}"
        target.unlink()
        return True, f"Deleted model artifact: {target.name}"

    def download_file(
        self,
        url: str,
        filename: str,
        *,
        expected_size_gb: float | None = None,
        expected_sha256: str | None = None,
        user_approved: bool = False,
        resume: bool = True,
        pause_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int | None], None] | None = None,
        timeout_seconds: float = 60.0,
    ) -> DownloadResult:
        """Download a model artifact safely with pause/resume, disk check, and SHA-256 verification."""
        if not user_approved:
            return DownloadResult(success=False, error="Downloads are optional and require explicit user approval.")

        ok_url, reason = validate_download_url(url)
        if not ok_url:
            return DownloadResult(success=False, error=f"Blocked download URL: {reason}")

        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            return DownloadResult(success=False, error="Invalid target filename.")

        try:
            dest_path = validate_safe_path(self.models_dir / safe_name, base_dir=self.models_dir)
        except SecurityPathError as exc:
            return DownloadResult(success=False, error=str(exc))

        if expected_size_gb is not None:
            has_space, free_gb = self.verify_disk_space(expected_size_gb)
            if not has_space:
                return DownloadResult(
                    success=False,
                    error=f"Insufficient disk space: {free_gb:.2f} GB free, need ~{expected_size_gb * 1.15:.2f} GB.",
                )

        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        existing_bytes = part_path.stat().st_size if (resume and part_path.is_file()) else 0
        headers: dict[str, str] = {}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        downloaded = existing_bytes
        total_bytes: int | None = None
        current_url = url
        max_redirects = 5
        try:
            with httpx.Client(follow_redirects=False, timeout=timeout_seconds) as client:
                # Manually validate every redirect hop to prevent SSRF / open-redirect bypasses
                for _ in range(max_redirects + 1):
                    with client.stream("GET", current_url, headers=headers) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            loc = resp.headers.get("Location")
                            if not loc:
                                return DownloadResult(success=False, error="Redirect response missing Location header.")
                            next_url = urljoin(current_url, loc)
                            ok_redir, redir_reason = validate_download_url(next_url)
                            if not ok_redir:
                                return DownloadResult(
                                    success=False,
                                    error=f"Blocked unsafe redirect to '{next_url}': {redir_reason}",
                                )
                            current_url = next_url
                            continue

                        if resp.status_code == 416 and part_path.is_file():
                            part_path.replace(dest_path)
                            sha = compute_sha256(dest_path)
                            verified = (sha.lower() == expected_sha256.lower()) if expected_sha256 else None
                            return DownloadResult(
                                success=True if verified is not False else False,
                                file_path=str(dest_path),
                                bytes_downloaded=dest_path.stat().st_size,
                                total_bytes=dest_path.stat().st_size,
                                sha256=sha,
                                checksum_verified=verified,
                                error=None if verified is not False else "SHA-256 checksum mismatch.",
                            )

                        if resp.status_code not in (200, 206):
                            return DownloadResult(
                                success=False,
                                error=f"HTTP {resp.status_code} while downloading {current_url}",
                            )

                        mode = "ab" if (resp.status_code == 206 and existing_bytes > 0) else "wb"
                        if mode == "wb":
                            downloaded = 0

                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            total_bytes = int(cl) + downloaded

                        with part_path.open(mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=65536):
                                if cancel_event is not None and cancel_event.is_set():
                                    if part_path.exists():
                                        part_path.unlink()
                                    return DownloadResult(
                                        success=False,
                                        cancelled=True,
                                        bytes_downloaded=downloaded,
                                        total_bytes=total_bytes,
                                        error="Download cancelled by user.",
                                    )
                                if pause_event is not None and pause_event.is_set():
                                    return DownloadResult(
                                        success=False,
                                        paused=True,
                                        bytes_downloaded=downloaded,
                                        total_bytes=total_bytes,
                                        error="Download paused; partial file preserved for resume.",
                                    )
                                fh.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb is not None:
                                    progress_cb(downloaded, total_bytes)
                        break
                else:
                    return DownloadResult(success=False, error="Exceeded maximum safe redirect limit (5).")

            part_path.replace(dest_path)
            sha = compute_sha256(dest_path)
            verified = (sha.lower() == expected_sha256.lower()) if expected_sha256 else None
            if verified is False:
                return DownloadResult(
                    success=False,
                    file_path=str(dest_path),
                    bytes_downloaded=downloaded,
                    total_bytes=total_bytes,
                    sha256=sha,
                    checksum_verified=False,
                    error="SHA-256 checksum mismatch after download.",
                )

            return DownloadResult(
                success=True,
                file_path=str(dest_path),
                bytes_downloaded=downloaded,
                total_bytes=total_bytes,
                sha256=sha,
                checksum_verified=verified,
            )
        except Exception as exc:
            return DownloadResult(
                success=False,
                bytes_downloaded=downloaded,
                total_bytes=total_bytes,
                error=str(exc),
            )


def get_catalog_helper() -> ModelCatalog:
    """Convenience accessor for the model catalog."""
    return ModelCatalog()
