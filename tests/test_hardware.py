"""Tests for hardware detection (real hardware + mocked cross-platform adapters)."""

from __future__ import annotations

import json

import pytest

from ramcheck.hardware import HardwareProfile, detect_hardware
from ramcheck.hardware.linux import detect_linux_gpus_and_accelerators
from ramcheck.hardware.macos import detect_macos_gpus_and_accelerators
from ramcheck.hardware.windows import detect_windows_gpus_and_accelerators
from ramcheck.security.subprocess_guard import CommandResult


@pytest.mark.real_hardware
def test_real_hardware_detection_returns_valid_profile() -> None:
    """Validate real local hardware detection without fabricating unavailable metrics."""
    hw = detect_hardware(storage_path="/", top_process_limit=5)
    assert isinstance(hw, HardwareProfile)
    assert hw.memory.total_bytes > 0
    assert hw.memory.available_bytes > 0
    assert hw.memory.available_bytes <= hw.memory.total_bytes
    assert hw.cpu.logical_cores is None or hw.cpu.logical_cores >= 1
    assert hw.storage.total_bytes > 0
    assert hw.storage.free_bytes <= hw.storage.total_bytes
    assert len(hw.top_processes) <= 5


@pytest.mark.simulated
def test_mocked_linux_nvidia_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated Linux NVIDIA + Vulkan detection."""

    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        if argv[0] == "nvidia-smi" and len(argv) > 1 and "--query-gpu" in argv[1]:
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout="NVIDIA GeForce RTX 4070, 12288, 11800, 555.42, 8.9\n",
                stderr="",
            )
        if argv[0] == "nvidia-smi":
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout="| NVIDIA-SMI 555.42  Driver Version: 555.42  CUDA Version: 12.4 |",
                stderr="",
            )
        if argv[0] == "vulkaninfo":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="Vulkan Instance Version: 1.3.280", stderr="")
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.linux.safe_run", fake_run)
    unavailable: list[str] = []
    gpus, accel = detect_linux_gpus_and_accelerators(unavailable)
    assert accel.cuda_available is True
    assert accel.cuda_version == "12.4"
    assert accel.vulkan_available is True
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 4070"
    assert gpus[0].vram_total_bytes == 12288 * 1024 * 1024


@pytest.mark.simulated
def test_mocked_windows_missing_gpu_reports_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated Windows system without nvidia-smi or CIM GPU records unavailable honestly."""

    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="not available", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.windows.safe_run", fake_run)
    unavailable: list[str] = []
    gpus, accel = detect_windows_gpus_and_accelerators(unavailable)
    assert gpus == []
    assert accel.cuda_available is False
    assert accel.vulkan_available is False


@pytest.mark.simulated
def test_mocked_macos_full_system_profiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated macOS system_profiler JSON parsing."""
    payload = {
        "SPDisplaysDataType": [
            {
                "sppci_model": "Apple M2 Pro",
                "spdisplays_vendor": "sppci_vendor_Apple",
                "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
                "sppci_cores": "19",
            }
        ]
    }

    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        if argv[0] == "system_profiler":
            return CommandResult(argv=tuple(argv), returncode=0, stdout=json.dumps(payload), stderr="")
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.macos.safe_run", fake_run)
    unavailable: list[str] = []
    gpus, accel, is_as = detect_macos_gpus_and_accelerators(16 * 1024**3, "arm64", unavailable)
    assert is_as is True
    assert accel.metal_available is True
    assert accel.apple_silicon_unified is True
    assert len(gpus) == 1
    assert gpus[0].core_count == 19
    assert gpus[0].vram_total_bytes == int(16 * 1024**3 * 0.75)
