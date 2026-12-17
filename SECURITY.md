# Security Policy

## Local-First Guarantees

RAMCheck AI is designed to run locally with zero default network telemetry:
- Subprocess execution uses `ramcheck.security.subprocess_guard.safe_run` (`shell=False`, explicit argument vectors, null-byte rejection, hard timeouts).
- File writes and deletions use `ramcheck.security.path_guard.validate_safe_path` to prevent path traversal.
- Optional model downloads enforce HTTPS and trusted model-host validation via `ramcheck.security.network_guard.validate_download_url`.
- The optional YAAI HTTP server binds strictly to `127.0.0.1` by default.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories on the repository rather than opening a public issue. Include steps to reproduce, affected versions, and potential impact. We aim to acknowledge reports within 72 hours.
