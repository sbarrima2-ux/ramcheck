"""Network, SSRF, and download URL validation."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

TRUSTED_MODEL_HOSTS = frozenset({
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "ollama.com",
    "registry.ollama.ai",
})


def is_private_or_reserved_host(host: str) -> bool:
    """Return True if host is an IP literal in private, loopback, link-local, or reserved ranges."""
    clean = host.strip("[]")
    try:
        ip = ipaddress.ip_address(clean)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return clean.lower() in {"localhost", "metadata.google.internal"}


def validate_download_url(
    url: str,
    *,
    allow_untrusted_https: bool = False,
    allow_localhost_http: bool = False,
) -> tuple[bool, str]:
    """Validate a URL before downloading or connecting (protects against SSRF & plain HTTP).

    Returns (is_valid, reason).
    """
    if not url or not isinstance(url, str):
        return False, "URL is empty."
    if any(ch in url for ch in ("\r", "\n", "\x00")):
        return False, "URL contains illegal control characters."

    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if not host:
        return False, "URL is missing a hostname."

    if parsed.username or parsed.password:
        return False, "Embedded credentials in URL are not permitted."

    if scheme == "http":
        if allow_localhost_http and host in {"127.0.0.1", "localhost", "::1"}:
            return True, "Localhost HTTP permitted."
        return False, "Plain HTTP is only permitted for explicit localhost connections; use HTTPS."

    if scheme != "https":
        return False, f"Unsupported URL scheme '{scheme}'. Only HTTPS is allowed."

    if is_private_or_reserved_host(host):
        return False, f"SSRF protection: private, loopback, or metadata host '{host}' is blocked."

    if host in TRUSTED_MODEL_HOSTS or any(host.endswith("." + h) for h in TRUSTED_MODEL_HOSTS):
        return True, f"Trusted host: {host}"

    if allow_untrusted_https:
        return True, f"HTTPS host permitted by user override: {host}"

    return False, f"Host '{host}' is not in the trusted model host list."
