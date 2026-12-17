"""Safe subprocess execution without shell interpolation."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandResult:
    """Structured result from a safe subprocess invocation."""

    argv: tuple[str, ...]
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    not_found: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return not self.timed_out and not self.not_found and self.error is None and self.returncode == 0


def safe_run(
    argv: Sequence[str],
    timeout: float = 10.0,
    cwd: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> CommandResult:
    """Execute a command safely with `shell=False` and an explicit argument vector.

    Rejects empty command lists, resolves the executable if needed, and captures
    stdout/stderr with a hard timeout.
    """
    if not argv or not isinstance(argv, (list, tuple)):
        return CommandResult(
            argv=(),
            returncode=None,
            stdout="",
            stderr="",
            error="Empty or invalid command argument vector.",
        )

    cmd = [str(part) for part in argv]
    exe = cmd[0]
    if "\x00" in "".join(cmd):
        return CommandResult(
            argv=tuple(cmd),
            returncode=None,
            stdout="",
            stderr="",
            error="Null byte detected in command arguments.",
        )

    if not os.path.isabs(exe) and shutil.which(exe) is None:
        return CommandResult(
            argv=tuple(cmd),
            returncode=None,
            stdout="",
            stderr="",
            not_found=True,
            error=f"Executable not found: {exe}",
        )

    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
            errors="replace",
        )
        return CommandResult(
            argv=tuple(cmd),
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            argv=tuple(cmd),
            returncode=None,
            stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            stderr=exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
            timed_out=True,
            error=f"Command timed out after {timeout}s",
        )
    except FileNotFoundError:
        return CommandResult(
            argv=tuple(cmd),
            returncode=None,
            stdout="",
            stderr="",
            not_found=True,
            error=f"Executable not found: {exe}",
        )
    except OSError as exc:
        return CommandResult(
            argv=tuple(cmd),
            returncode=None,
            stdout="",
            stderr="",
            error=str(exc),
        )
