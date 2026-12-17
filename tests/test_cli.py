"""CLI tests (non-GUI execution)."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from ramcheck.cli.app import app

runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "RAMCheck AI" in result.stdout


def test_cli_scan_json() -> None:
    result = runner.invoke(app, ["scan", "--json", "--processes", "2"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "memory" in payload
    assert "cpu" in payload
    assert "accelerators" in payload
    assert payload["memory"]["total_bytes"] > 0


def test_cli_scan_rich_output() -> None:
    result = runner.invoke(app, ["scan", "--processes", "1"])
    assert result.exit_code == 0
    assert "System Hardware Summary" in result.stdout
