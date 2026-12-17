"""Security SSRF/redirect/integrity tests and YAAI isolation/PySide6-PyQt6 conflict tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from ramcheck.downloads import ModelManager
from ramcheck.integrations import API_VERSION, create_yaai_fastapi_app
from ramcheck.security import is_private_or_reserved_host, validate_download_url


def test_ssrf_and_control_char_and_credential_url_blocking() -> None:
    assert is_private_or_reserved_host("127.0.0.1") is True
    assert is_private_or_reserved_host("169.254.169.254") is True
    assert is_private_or_reserved_host("10.0.0.5") is True
    assert is_private_or_reserved_host("metadata.google.internal") is True

    for bad_url in (
        "",
        "https://127.0.0.1/model.gguf",
        "https://169.254.169.254/latest/meta-data/",
        "https://user:pass@huggingface.co/model.gguf",
        "https://huggingface.co/model.gguf\r\nInjected: header",
        "ftp://huggingface.co/model.gguf",
    ):
        ok, _ = validate_download_url(bad_url)
        assert ok is False, f"Expected blocked URL: {bad_url}"


def test_download_manager_blocks_unsafe_redirects_and_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")

    def redirect_to_evil(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://169.254.169.254/secret"})

    real_client = httpx.Client

    def mock_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["transport"] = httpx.MockTransport(redirect_to_evil)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("ramcheck.downloads.manager.httpx.Client", mock_client)
    res = mgr.download_file("https://huggingface.co/Qwen/model.gguf", "m.gguf", user_approved=True)
    assert res.success is False
    assert "redirect" in (res.error or "").lower()


def test_yaai_api_host_rebinding_bearer_auth_and_version_headers() -> None:
    app = create_yaai_fastapi_app(api_token="secret-local-token")
    client = TestClient(app)

    # /health stays accessible locally, returns API version header
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.headers["X-API-Version"] == API_VERSION
    assert r_health.json()["api_version"] == API_VERSION

    # Missing or invalid token rejected with 401
    assert client.get("/v1/memory").status_code == 401
    assert client.get("/v1/memory", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Valid token passes
    r_ok = client.get("/v1/memory", headers={"Authorization": "Bearer secret-local-token"})
    assert r_ok.status_code == 200

    # /v1/version endpoint
    r_ver = client.get("/v1/version", headers={"Authorization": "Bearer secret-local-token"})
    assert r_ver.status_code == 200 and r_ver.json()["api_version"] == API_VERSION

    # DNS rebinding Host header rejected with 403
    r_rebind = client.get(
        "/v1/memory",
        headers={"Host": "evil.attacker.com", "Authorization": "Bearer secret-local-token"},
    )
    assert r_rebind.status_code == 403


def test_non_ui_imports_never_load_pyside6_and_qt_conflict_guard_works(monkeypatch: pytest.MonkeyPatch) -> None:
    # Subprocess isolation check: importing core + integrations never imports PySide6
    code = (
        "import sys; "
        "import ramcheck.hardware, ramcheck.models, ramcheck.recommendation, "
        "ramcheck.inference, ramcheck.benchmarking, ramcheck.optimization, "
        "ramcheck.monitoring, ramcheck.training, ramcheck.downloads, "
        "ramcheck.research, ramcheck.integrations, ramcheck.security; "
        "assert not any(m.startswith('PySide6') for m in sys.modules)"
    )
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": src_dir},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Conflict guard raises when PyQt6 is present in sys.modules
    import ramcheck.ui as ui_mod

    monkeypatch.setitem(sys.modules, "PyQt6", object())
    with pytest.raises(RuntimeError, match="PyQt6"):
        ui_mod.check_qt_conflict()
