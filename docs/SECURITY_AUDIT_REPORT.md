# Security & Privacy Audit Report (v0.2.0)

**Status:** Passed all automated security checks (`run_security_audit()`, `tests/test_security.py`, `tests/test_security_ssrf_and_yaai_isolation.py`).

| Threat Vector | Control Implemented | Verification |
| :--- | :--- | :--- |
| **Command Injection** | `safe_run` enforces `shell=False`, explicit `Sequence[str]` argv, null-byte rejection, and hard timeouts | `test_subprocess_guard_rejects_empty_and_null_bytes`, `test_linux_arm64_dmi_and_subprocess_timeout` |
| **Path Traversal** | `validate_safe_path` resolves paths and enforces `relative_to(base_dir)` + null-byte rejection | `test_path_guard_blocks_traversal_and_null_bytes` |
| **SSRF & Unsafe Redirects** | `is_private_or_reserved_host` blocks `127.0.0.0/8`, `10.0.0.0/8`, `169.254.169.254`, metadata hosts; `ModelManager.download_file` sets `follow_redirects=False` and validates every redirect hop via `validate_download_url` (max 5 hops) | `test_ssrf_and_control_char_and_credential_url_blocking`, `test_download_manager_blocks_unsafe_redirects_and_cancellation` |
| **Malicious / Corrupted Downloads** | HTTPS + `TRUSTED_MODEL_HOSTS` allowlist, explicit `user_approved=True` requirement, SHA-256 verification | `test_model_manager_discovery_space_delete_and_download_resume`, `test_security_audit_passes_all_checks` |
| **Corrupted GGUF Files** | `parse_gguf_header(..., require_tensors=True)` & `verify_gguf_integrity()` validate magic, version, header size >= 24B, non-zero tensor count, KV bounds, and truncated struct errors | `test_gguf_all_scalar_and_array_types_and_integrity`, `test_gguf_parser_rejects_invalid_file` |
| **Unauthorized Local API / DNS Rebinding** | Localhost-only binding (`127.0.0.1` default, non-localhost rejected by `serve_yaai_api`), `Host` header allowlist middleware (`403` on non-local Host), optional constant-time Bearer token (`401`), `X-API-Version` + `X-Content-Type-Options: nosniff` | `test_yaai_api_host_rebinding_bearer_auth_and_version_headers` |
| **Telemetry / Data Leakage** | `PrivacySettings.telemetry_enabled = False`, `allow_external_downloads = False` by default | `test_privacy_defaults_are_local_first`, `test_security_audit_passes_all_checks` |
| **Qt ABI Conflict (PySide6 vs PyQt6)** | Non-UI modules never import `PySide6`; `ramcheck.ui.check_qt_conflict()` blocks importing `PySide6` if `PyQt6` is loaded | `test_non_ui_imports_never_load_pyside6_and_qt_conflict_guard_works` |
