"""Simulated cross-platform hardware adapter tests (Linux, Windows, macOS branches)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ramcheck.hardware import detect_hardware
from ramcheck.hardware.linux import (
    detect_linux_cpu_details,
    detect_linux_disk_type,
    detect_linux_gpus_and_accelerators,
    detect_linux_power_thermal,
    detect_linux_virtualization,
)
from ramcheck.hardware.macos import (
    detect_macos_cpu_details,
    detect_macos_disk_type,
    detect_macos_gpus_and_accelerators,
    detect_macos_power_thermal,
    detect_macos_virtualization,
)
from ramcheck.hardware.windows import (
    detect_windows_cpu_details,
    detect_windows_disk_type,
    detect_windows_gpus_and_accelerators,
    detect_windows_power_thermal,
    detect_windows_virtualization,
)
from ramcheck.security.subprocess_guard import CommandResult


@pytest.mark.simulated
def test_linux_full_adapters_rocm_intel_hd530_disk_power_vm(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    # Mock /proc/cpuinfo & /sys/class/dmi
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "vendor_id : GenuineIntel\nmodel name : Intel(R) Core(TM) i7-6700HQ\nflags : fpu avx avx2 fma\n",
        encoding="utf-8",
    )
    orig_path = __import__("pathlib").Path

    class FakePath:
        def __init__(self, p):  # type: ignore[no-untyped-def]
            self._p = str(p)

        def exists(self) -> bool:
            return self._p in {"/proc/cpuinfo", "/sys/class/power_supply"}

        def read_text(self, **kwargs) -> str:  # type: ignore[no-untyped-def]
            if self._p == "/proc/cpuinfo":
                return cpuinfo.read_text()
            return ""

        def glob(self, pattern: str):  # type: ignore[no-untyped-def]
            pfile = tmp_path / "power_now"
            pfile.write_text("15500000\n", encoding="utf-8")
            return [pfile]

    monkeypatch.setattr("ramcheck.hardware.linux.Path", FakePath)
    mfg, model, instr = detect_linux_cpu_details("x86_64")
    assert mfg == "Intel"
    assert "6700HQ" in model
    assert set(instr) >= {"AVX", "AVX2", "FMA"}

    monkeypatch.setattr("ramcheck.hardware.linux.Path", orig_path)

    rocm_json = {
        "card0": {
            "Card Series": "AMD Radeon RX 7900 XTX",
            "VRAM Total Memory (B)": str(24 * 1024**3),
            "VRAM Total Used Memory (B)": str(2 * 1024**3),
        }
    }

    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        if argv[0] == "rocm-smi" and "--json" in argv:
            return CommandResult(argv=tuple(argv), returncode=0, stdout=json.dumps(rocm_json), stderr="")
        if argv[0] == "lspci":
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout="00:02.0 VGA compatible controller: Intel Corporation HD Graphics 530 (rev 06)\n",
                stderr="",
            )
        if argv[0] == "df":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="Filesystem 1024-blocks\n/dev/nvme0n1p1 100 50 50 50% /\n", stderr="")
        if argv[0] == "lsblk":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="nvme 0 ext4\n", stderr="")
        if argv[0] == "systemd-detect-virt":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="kvm\n", stderr="")
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.linux.safe_run", fake_run)
    unavail: list[str] = []
    gpus, accel = detect_linux_gpus_and_accelerators(unavail)
    assert accel.rocm_available is True
    assert accel.intel_igpu_available is True
    assert any("7900 XTX" in g.name for g in gpus)
    assert any("HD Graphics 530" in g.name for g in gpus)

    dtype, fs = detect_linux_disk_type("/")
    assert dtype == "NVMe" and fs == "ext4"

    virt = detect_linux_virtualization()
    assert virt.is_virtual_machine is True
    assert virt.hypervisor == "kvm"

    monkeypatch.setattr(
        "ramcheck.hardware.linux.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=82.0, power_plugged=True, secsleft=3600),
    )
    monkeypatch.setattr(
        "ramcheck.hardware.linux.psutil.sensors_temperatures",
        lambda: {"coretemp": [SimpleNamespace(label="Package id 0", current=54.2)]},
        raising=False,
    )
    pt = detect_linux_power_thermal(unavail)
    assert pt.battery_present is True
    assert pt.temperatures_celsius["Package id 0"] == 54.2


@pytest.mark.simulated
def test_windows_full_adapters_intel_hd530_nvidia_disk_vm(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        cmd_str = " ".join(argv)
        if "Win32_Processor" in cmd_str:
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout=json.dumps({"Name": "Intel(R) Core(TM) i7-6700HQ CPU", "Manufacturer": "GenuineIntel"}),
                stderr="",
            )
        if argv[0] == "nvidia-smi" and len(argv) > 1:
            return CommandResult(argv=tuple(argv), returncode=0, stdout="NVIDIA GeForce RTX 3060, 12288, 11000, 550.0, 8.6\n", stderr="")
        if argv[0] == "nvidia-smi":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="CUDA Version: 12.2", stderr="")
        if "Win32_VideoController" in cmd_str:
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout=json.dumps([
                    {"Name": "Intel(R) HD Graphics 530", "AdapterRAM": 1073741824, "AdapterCompatibility": "Intel Corporation"},
                    {"Name": "AMD Radeon RX 6600", "AdapterRAM": 8589934592, "AdapterCompatibility": "Advanced Micro Devices"},
                ]),
                stderr="",
            )
        if "Get-PhysicalDisk" in cmd_str:
            return CommandResult(argv=tuple(argv), returncode=0, stdout=json.dumps({"MediaType": "SSD", "BusType": "NVMe"}), stderr="")
        if "Win32_ComputerSystem" in cmd_str:
            return CommandResult(argv=tuple(argv), returncode=0, stdout=json.dumps({"Manufacturer": "VMware, Inc.", "Model": "VMware Virtual Platform"}), stderr="")
        if argv[0] == "vulkaninfo":
            return CommandResult(argv=tuple(argv), returncode=0, stdout="Vulkan 1.3", stderr="")
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.windows.safe_run", fake_run)
    mfg, name, instr = detect_windows_cpu_details("AMD64")
    assert mfg == "Intel" and "6700HQ" in name and "x86_64" in instr

    unavail: list[str] = []
    gpus, accel = detect_windows_gpus_and_accelerators(unavail)
    assert accel.cuda_available is True
    assert accel.intel_igpu_available is True
    assert accel.vulkan_available is True
    assert len(gpus) == 3

    dtype, fs = detect_windows_disk_type()
    assert dtype == "NVMe" and fs == "NTFS"

    virt = detect_windows_virtualization()
    assert virt.is_virtual_machine is True and virt.hypervisor == "VMware"

    monkeypatch.setattr(
        "ramcheck.hardware.windows.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=65.0, power_plugged=False, secsleft=5400),
    )
    pt = detect_windows_power_thermal(unavail)
    assert pt.battery_present is True and pt.time_remaining_minutes == 90


@pytest.mark.simulated
def test_macos_intel_and_vm_and_thermal_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        if argv[0] == "sysctl":
            key = argv[2]
            vals = {
                "machdep.cpu.brand_string": "Intel(R) Core(TM) i7-6700HQ CPU @ 2.60GHz",
                "machdep.cpu.features": "SSE4.1 SSE4.2 AVX1.0 FMA",
                "machdep.cpu.leaf7_features": "AVX2",
                "hw.cpufrequency": "2600000000",
                "kern.hv_vmm_present": "1",
                "hw.model": "VirtualMac2,1",
            }
            if key in vals:
                return CommandResult(argv=tuple(argv), returncode=0, stdout=vals[key], stderr="")
        if argv[0] == "system_profiler":
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout=json.dumps({
                    "SPDisplaysDataType": [
                        {
                            "sppci_model": "Intel HD Graphics 530",
                            "spdisplays_vendor": "sppci_vendor_Intel",
                            "spdisplays_vram_shared": "1536 MB",
                            "spdisplays_metal": "Supported",
                        }
                    ]
                }),
                stderr="",
            )
        if argv[0] == "diskutil":
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout="   Protocol: Apple Fabric\n   Solid State: Yes\n   Type (Bundle): apfs\n",
                stderr="",
            )
        if argv[0] == "pmset" and "batt" in argv:
            return CommandResult(
                argv=tuple(argv),
                returncode=0,
                stdout="Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1) 74%; discharging; 3:15 remaining",
                stderr="",
            )
        if argv[0] == "pmset" and "therm" in argv:
            return CommandResult(argv=tuple(argv), returncode=0, stdout="CPU_Speed_Limit = 85\n", stderr="")
        return CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr="", not_found=True)

    monkeypatch.setattr("ramcheck.hardware.macos.safe_run", fake_run)
    mfg, brand, instr, fcur, _ = detect_macos_cpu_details("x86_64")
    assert mfg == "Intel" and "AVX2" in instr and fcur == 2600.0

    unavail: list[str] = []
    gpus, accel, is_as = detect_macos_gpus_and_accelerators(16 * 1024**3, "x86_64", unavail)
    assert is_as is False and accel.intel_igpu_available is True
    assert gpus[0].vram_total_bytes == 1536 * 1024**2

    dtype, fs = detect_macos_disk_type("/")
    assert dtype == "NVMe" and fs == "apfs"

    pt = detect_macos_power_thermal(unavail)
    assert pt.battery_present is True and pt.battery_percent == 74.0 and pt.time_remaining_minutes == 195
    assert "Throttled" in (pt.thermal_pressure or "")

    virt = detect_macos_virtualization()
    assert virt.is_virtual_machine is True and virt.hypervisor == "Apple Virtualization"


@pytest.mark.simulated
def test_detector_cross_platform_dispatch_and_measurement_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ramcheck.hardware.detector.platform.system", lambda: "Plan9")
    hw_unknown = detect_hardware(top_process_limit=0)
    assert "platform_adapter_for_Plan9" in hw_unknown.unavailable_metrics
    assert hw_unknown.measurement_sources["memory"] == "measured"
