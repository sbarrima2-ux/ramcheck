"""macOS hardware detection adapter."""

from __future__ import annotations

import json
import re
from typing import Any

from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    GPUDevice,
    PowerThermalInfo,
    VirtualizationInfo,
)
from ramcheck.security.subprocess_guard import safe_run


def _sysctl_str(key: str) -> str | None:
    res = safe_run(["sysctl", "-n", key], timeout=3.0)
    if res.ok:
        val = res.stdout.strip()
        return val if val else None
    return None


def detect_macos_cpu_details(arch: str) -> tuple[str, str, list[str], float | None, float | None]:
    """Return (manufacturer, model_name, instructions, freq_mhz_current, freq_mhz_max)."""
    brand = _sysctl_str("machdep.cpu.brand_string") or "Unknown"
    manufacturer = "Apple" if "Apple" in brand or arch.lower() in {"arm64", "aarch64"} else "Intel"
    if manufacturer == "Intel" and "AMD" in brand:
        manufacturer = "AMD"

    instructions: list[str] = []
    if arch.lower() in {"arm64", "aarch64"}:
        # ARM64 on macOS always has NEON; check optional features via sysctl
        instructions.append("NEON")
        for key, label in [
            ("hw.optional.arm.FEAT_DotProd", "DOTPROD"),
            ("hw.optional.arm.FEAT_FP16", "FP16"),
            ("hw.optional.arm.FEAT_BF16", "BF16"),
            ("hw.optional.arm.FEAT_I8MM", "I8MM"),
            ("hw.optional.amx_version", "AMX"),
        ]:
            val = _sysctl_str(key)
            if val and val != "0":
                instructions.append(label)
    else:
        feat = _sysctl_str("machdep.cpu.features") or ""
        leaf7 = _sysctl_str("machdep.cpu.leaf7_features") or ""
        combined = f"{feat} {leaf7}".upper().split()
        for flag in ["SSE4.1", "SSE4.2", "AVX1.0", "AVX2", "AVX512F", "FMA"]:
            if flag in combined:
                instructions.append("AVX" if flag == "AVX1.0" else flag)

    freq_hz = _sysctl_str("hw.cpufrequency") or _sysctl_str("hw.cpufrequency_max")
    freq_mhz = round(int(freq_hz) / 1_000_000, 1) if freq_hz and freq_hz.isdigit() else None
    return manufacturer, brand, instructions, freq_mhz, freq_mhz


def detect_macos_gpus_and_accelerators(
    total_ram_bytes: int, arch: str, unavailable: list[str]
) -> tuple[list[GPUDevice], AcceleratorsInfo, bool]:
    """Detect GPUs, Metal, and Apple Silicon unified memory on macOS."""
    gpus: list[GPUDevice] = []
    is_apple_silicon = arch.lower() in {"arm64", "aarch64"}
    metal_available = False
    intel_igpu = False

    res = safe_run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if res.ok and res.stdout.strip():
        try:
            data: dict[str, Any] = json.loads(res.stdout)
            displays = data.get("SPDisplaysDataType", [])
            for item in displays:
                name = item.get("sppci_model") or item.get("_name") or "Unknown GPU"
                vendor_raw = (item.get("spdisplays_vendor") or "").lower()
                if "apple" in vendor_raw or "apple" in name.lower():
                    manufacturer = "Apple"
                elif "amd" in vendor_raw or "radeon" in name.lower():
                    manufacturer = "AMD"
                elif "intel" in vendor_raw or "intel" in name.lower():
                    manufacturer = "Intel"
                    intel_igpu = True
                elif "nvidia" in vendor_raw or "nvidia" in name.lower():
                    manufacturer = "NVIDIA"
                else:
                    manufacturer = item.get("spdisplays_vendor") or "Unknown"

                metal_str = str(item.get("spdisplays_mtlgpufamilysupport") or item.get("spdisplays_metal") or "")
                has_metal = bool(metal_str) and "not supported" not in metal_str.lower()
                if has_metal:
                    metal_available = True

                cores_raw = item.get("sppci_cores")
                core_count = int(cores_raw) if cores_raw and str(cores_raw).isdigit() else None

                vram_total: int | None = None
                vram_shared = False
                vram_str = item.get("spdisplays_vram") or item.get("spdisplays_vram_shared")
                if is_apple_silicon and manufacturer == "Apple":
                    # Apple Silicon shares unified memory; macOS allocates ~75% max for Metal wired memory
                    vram_total = int(total_ram_bytes * 0.75)
                    vram_shared = True
                elif isinstance(vram_str, str):
                    match = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB)", vram_str, re.IGNORECASE)
                    if match:
                        num = float(match.group(1))
                        unit = match.group(2).upper()
                        vram_total = int(num * (1024**3 if unit == "GB" else 1024**2))

                backends = ["Metal"] if has_metal else []
                gpus.append(
                    GPUDevice(
                        name=name,
                        manufacturer=manufacturer,
                        vram_total_bytes=vram_total,
                        vram_available_bytes=None,
                        vram_shared=vram_shared,
                        backend_support=backends,
                        core_count=core_count,
                    )
                )
        except (json.JSONDecodeError, TypeError, ValueError):
            unavailable.append("gpu_system_profiler_parse")
    else:
        unavailable.append("gpu_system_profiler")

    # Fallback when system_profiler only returns a generic display placeholder (e.g. headless/sandbox)
    if is_apple_silicon and (not gpus or all(g.manufacturer == "Unknown" and "spdisplays_display" in g.name for g in gpus)):
        agx = safe_run(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], timeout=3.0)
        brand = _sysctl_str("machdep.cpu.brand_string") or "Apple Silicon"
        if agx.ok and "AGXAccelerator" in agx.stdout:
            metal_available = True
            gpus = [
                GPUDevice(
                    name=f"{brand} Integrated GPU",
                    manufacturer="Apple",
                    vram_total_bytes=int(total_ram_bytes * 0.75),
                    vram_available_bytes=None,
                    vram_shared=True,
                    backend_support=["Metal"],
                    core_count=None,
                )
            ]
            unavailable.append("gpu_core_count")

    vulkan_available = _check_vulkan_macos()

    accel = AcceleratorsInfo(
        cuda_available=False,
        rocm_available=False,
        metal_available=metal_available,
        vulkan_available=vulkan_available,
        intel_igpu_available=intel_igpu,
        apple_silicon_unified=is_apple_silicon,
    )
    return gpus, accel, is_apple_silicon


def _check_vulkan_macos() -> bool:
    res = safe_run(["vulkaninfo", "--summary"], timeout=3.0)
    if res.ok:
        return True
    # Also check MoltenVK library presence
    from pathlib import Path

    for candidate in [
        "/usr/local/lib/libMoltenVK.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
    ]:
        if Path(candidate).exists():
            return True
    return False


def detect_macos_disk_type(path: str = "/") -> tuple[str, str | None]:
    """Return (disk_type, filesystem) using diskutil info, with mount/ioreg fallback."""
    res = safe_run(["diskutil", "info", path], timeout=4.0)
    if res.ok:
        stdout = res.stdout
        disk_type = "Unknown"
        fs: str | None = None
        for line in stdout.splitlines():
            lower = line.lower()
            if "protocol:" in lower:
                if "nvme" in lower or "apple fabric" in lower:
                    disk_type = "NVMe"
                elif "sata" in lower or "usb" in lower:
                    disk_type = "SSD" if "solid state" in stdout.lower() else "Unknown"
            elif "solid state:" in lower and "yes" in lower and disk_type == "Unknown":
                disk_type = "SSD"
            elif "type (bundle):" in lower or "file system personality:" in lower:
                parts = line.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    fs = parts[1].strip()
        return disk_type, fs

    # Fallback: parse `mount` for filesystem and `ioreg` for NVMe controller
    fs = None
    disk_type = "Unknown"
    mnt = safe_run(["mount"], timeout=3.0)
    if mnt.ok:
        for line in mnt.stdout.splitlines():
            # e.g. /dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)
            m = re.search(r" on (\S+) \(([^,)]+)", line)
            if m and m.group(1) == path:
                fs = m.group(2).upper()
                break
        if fs is None and path != "/":
            for line in mnt.stdout.splitlines():
                m = re.search(r" on / \(([^,)]+)", line)
                if m:
                    fs = m.group(1).upper()
                    break

    if path in {"/", "/System/Volumes/Data"} or path.startswith("/Users/"):
        for cls_name in ("IONVMeController", "AppleNVMeController", "AppleANS3NVMeController"):
            nvme = safe_run(["ioreg", "-c", cls_name, "-d", "1"], timeout=3.0)
            if nvme.ok and "NVMeController" in nvme.stdout:
                disk_type = "NVMe"
                break

    return disk_type, fs


def detect_macos_power_thermal(unavailable: list[str]) -> PowerThermalInfo:
    """Detect battery status on macOS via pmset; thermal/power sensors require root on macOS."""
    info = PowerThermalInfo()
    res = safe_run(["pmset", "-g", "batt"], timeout=3.0)
    if res.ok:
        text = res.stdout
        if "InternalBattery" in text:
            info.battery_present = True
            pct_match = re.search(r"(\d+)%", text)
            if pct_match:
                info.battery_percent = float(pct_match.group(1))
            info.power_plugged = "AC Power" in text
            time_match = re.search(r"(\d+):(\d+)\s+remaining", text)
            if time_match:
                info.time_remaining_minutes = int(time_match.group(1)) * 60 + int(time_match.group(2))
        else:
            info.battery_present = False
            info.power_plugged = "AC Power" in text
    else:
        unavailable.append("battery_status")

    # Non-root macOS does not expose CPU die temperature or wattage reliably without powermetrics (sudo)
    therm = safe_run(["pmset", "-g", "therm"], timeout=3.0)
    if therm.ok and therm.stdout.strip():
        speed_m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm.stdout)
        if speed_m:
            pct = int(speed_m.group(1))
            info.thermal_pressure = "Nominal (100%)" if pct >= 100 else f"Throttled ({pct}% CPU limit)"

    unavailable.append("cpu_temperature_requires_elevated_privileges")
    unavailable.append("power_watts_requires_elevated_privileges")
    return info


def detect_macos_virtualization() -> VirtualizationInfo:
    """Detect hypervisor/VM presence on macOS via sysctl kern.hv_vmm_present."""
    hv = _sysctl_str("kern.hv_vmm_present")
    hw_model = _sysctl_str("hw.model") or ""
    if hv == "1":
        hyp = "Apple Virtualization" if "VirtualMac" in hw_model else "Hypervisor"
        return VirtualizationInfo(
            is_virtual_machine=True,
            hypervisor=hyp,
            detection_source="sysctl kern.hv_vmm_present",
        )
    if hv == "0":
        return VirtualizationInfo(
            is_virtual_machine=False,
            hypervisor=None,
            detection_source="sysctl kern.hv_vmm_present",
        )
    return VirtualizationInfo(is_virtual_machine=None, detection_source="unavailable")
