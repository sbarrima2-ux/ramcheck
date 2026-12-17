"""Local-first security and dependency hygiene checks."""

from __future__ import annotations

import importlib.metadata

from pydantic import BaseModel, Field

from ramcheck.security.network_guard import validate_download_url
from ramcheck.security.privacy import PrivacySettings


class SecurityAuditReport(BaseModel):
    """Structured outcome of local security and privacy posture verification."""

    passed: bool
    checks: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    installed_core_packages: dict[str, str] = Field(default_factory=dict)


def run_security_audit() -> SecurityAuditReport:
    """Verify privacy defaults, catalog URLs, and installed dependency metadata."""
    checks: list[str] = []
    findings: list[str] = []
    settings = PrivacySettings()

    if settings.telemetry_enabled:
        findings.append("Telemetry is enabled by default; expected disabled.")
    else:
        checks.append("telemetry_disabled_by_default")

    if settings.allow_external_downloads:
        findings.append("External downloads allowed by default; expected opt-in.")
    else:
        checks.append("downloads_opt_in_only")

    if settings.yaai_http_bind_host not in {"127.0.0.1", "localhost", "::1"}:
        findings.append(f"YAAI HTTP bind host '{settings.yaai_http_bind_host}' is non-local.")
    else:
        checks.append("yaai_localhost_only_binding")

    from ramcheck.models.catalog import ModelCatalog

    cat = ModelCatalog(include_custom=False)
    bad_urls = [m.id for m in cat.models if not validate_download_url(m.download_url)[0]]
    if bad_urls:
        findings.append(f"Untrusted or non-HTTPS download URLs in catalog: {bad_urls[:5]}")
    else:
        checks.append(f"all_{len(cat.models)}_catalog_urls_trusted_https")

    pkgs: dict[str, str] = {}
    for pkg in ("psutil", "pydantic", "typer", "rich", "httpx", "PySide6", "pyqtgraph", "fastapi"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue

    return SecurityAuditReport(
        passed=len(findings) == 0,
        checks=checks,
        findings=findings,
        installed_core_packages=pkgs,
    )
