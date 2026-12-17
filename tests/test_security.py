"""Security and privacy guard tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ramcheck.security import (
    PrivacySettings,
    SecurityPathError,
    run_security_audit,
    safe_run,
    validate_download_url,
    validate_safe_path,
)


def test_subprocess_guard_rejects_empty_and_null_bytes() -> None:
    res_empty = safe_run([])
    assert not res_empty.ok
    assert res_empty.error

    res_null = safe_run(["echo", "bad\x00arg"])
    assert not res_null.ok
    assert "Null byte" in (res_null.error or "")


def test_subprocess_guard_handles_missing_binary() -> None:
    res = safe_run(["nonexistent_binary_xyz_ramcheck_test"])
    assert not res.ok
    assert res.not_found is True


def test_path_guard_blocks_traversal_and_null_bytes(tmp_path: Path) -> None:
    allowed = validate_safe_path(tmp_path / "models" / "test.gguf", base_dir=tmp_path)
    assert allowed.is_relative_to(tmp_path.resolve())

    with pytest.raises(SecurityPathError):
        validate_safe_path(tmp_path / ".." / "escape.gguf", base_dir=tmp_path)

    with pytest.raises(SecurityPathError):
        validate_safe_path("bad\x00path")


def test_network_guard_enforces_https_and_trusted_hosts() -> None:
    ok_hf, _ = validate_download_url("https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF")
    assert ok_hf is True

    bad_http, _ = validate_download_url("http://huggingface.co/file.gguf")
    assert bad_http is False

    bad_host, _ = validate_download_url("https://evil.example.com/model.gguf")
    assert bad_host is False

    ok_local, _ = validate_download_url("http://127.0.0.1:11434/api/tags", allow_localhost_http=True)
    assert ok_local is True


def test_privacy_defaults_are_local_first() -> None:
    settings = PrivacySettings()
    assert settings.telemetry_enabled is False
    assert settings.allow_external_downloads is False
    assert settings.yaai_http_bind_host == "127.0.0.1"


def test_security_audit_passes_all_checks() -> None:
    report = run_security_audit()
    assert report.passed is True
    assert not report.findings
    assert "telemetry_disabled_by_default" in report.checks
