"""Windows hardware detection adapter."""

from __future__ import annotations

import json
import re
from typing import Any

import psutil

from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    GPUDevice,
    PowerThermalInfo,
    VirtualizationInfo,
)
from ramcheck.security.subprocess_guard import safe_run


def detect_windows_cpu_details(arch: str) -> tuple[str, str, list[str]]:
    """Return (manufacturer, model_name, instructions) on Windows."""
    manufacturer = "Unknown"
    model_name = "Unknown"
    instructions: list[str] = []

    res = safe_run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer | ConvertTo-Json",
        ],
        timeout=6.0,
    )
    if res.ok and res.stdout.strip():
        try:
            data: Any = json.loads(res.stdout)
            if isinstance(data, list):
                data = data[0]
            model_name = str(data.get("Name") or "Unknown").strip()
            raw_mfg = str(data.get("Manufacturer") or "").lower()
            if "intel" in raw_mfg:
                manufacturer = "Intel"
            elif "amd" in raw_mfg:
                manufacturer = "AMD"
            elif "qualcomm" in raw_mfg or "arm" in raw_mfg:
                manufacturer = "ARM/Qualcomm"
            elif raw_mfg:
                manufacturer = str(data.get("Manufacturer"))
        except (json.JSONDecodeError, IndexError, TypeError):
            pass

    if arch.lower() in {"arm64", "aarch64"}:
        instructions.append("NEON")
    else:
        # On x86_64 Windows, we avoid ctypes/CPUZ hacks; check via Python/platform or leave conservative
        instructions.append("x86_64")

    return manufacturer, model_name, instructions


def detect_windows_gpus_and_accelerators(unavailable: list[str]) -> tuple[list[GPUDevice], AcceleratorsInfo]:
    gpus: list[GPUDevice] = []
    cuda_available = False
    cuda_version: str | None = None
    intel_igpu = False

    # NVIDIA CUDA check
    nv = safe_run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout=5.0,
    )
    if nv.ok and nv.stdout.strip():
        cuda_available = True
        for line in nv.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                total_mb = int(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else None
                free_mb = int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else None
                gpus.append(
                    GPUDevice(
                        name=parts[0],
                        manufacturer="NVIDIA",
                        vram_total_bytes=total_mb * 1024 * 1024 if total_mb is not None else None,
                        vram_available_bytes=free_mb * 1024 * 1024 if free_mb is not None else None,
                        vram_shared=False,
                        backend_support=["CUDA"],
                        driver_version=parts[3] if len(parts) > 3 else None,
                        cuda_compute_capability=parts[4] if len(parts) > 4 else None,
                    )
                )
        ver_res = safe_run(["nvidia-smi"], timeout=3.0)
        if ver_res.ok:
            m = re.search(r"CUDA Version:\s*([\d.]+)", ver_res.stdout)
            if m:
                cuda_version = m.group(1)

    # CIM Win32_VideoController fallback for AMD/Intel
    cim = safe_run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,AdapterCompatibility | ConvertTo-Json",
        ],
        timeout=6.0,
    )
    if cim.ok and cim.stdout.strip():
        try:
            items = json.loads(cim.stdout)
            if isinstance(items, dict):
                items = [items]
            for item in items:
                name = str(item.get("Name") or "Unknown GPU")
                if any(g.name == name for g in gpus):
                    continue
                compat = str(item.get("AdapterCompatibility") or "").lower()
                if "intel" in compat or "intel" in name.lower():
                    mfg = "Intel"
                    intel_igpu = True
                elif "amd" in compat or "radeon" in name.lower():
                    mfg = "AMD"
                elif "nvidia" in compat:
                    mfg = "NVIDIA"
                else:
                    mfg = "Unknown"
                ram_raw = item.get("AdapterRAM")
                vram = int(ram_raw) if isinstance(ram_raw, (int, float)) and ram_raw > 0 else None
                gpus.append(
                    GPUDevice(
                        name=name,
                        manufacturer=mfg,
                        vram_total_bytes=vram,
                        vram_shared=(mfg == "Intel"),
                        backend_support=["OpenVINO"] if mfg == "Intel" else [],
                    )
                )
        except (json.JSONDecodeError, TypeError):
            unavailable.append("gpu_cim_parse")

    vulkan = safe_run(["vulkaninfo", "--summary"], timeout=4.0)
    vulkan_available = vulkan.ok
    if vulkan_available:
        for g in gpus:
            if "Vulkan" not in g.backend_support:
                g.backend_support.append("Vulkan")

    accel = AcceleratorsInfo(
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        rocm_available=False,
        metal_available=False,
        vulkan_available=vulkan_available,
        intel_igpu_available=intel_igpu,
        apple_silicon_unified=False,
    )
    return gpus, accel


def detect_windows_disk_type() -> tuple[str, str | None]:
    res = safe_run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-PhysicalDisk | Select-Object MediaType,BusType | ConvertTo-Json",
        ],
        timeout=5.0,
    )
    if res.ok and res.stdout.strip():
        try:
            items = json.loads(res.stdout)
            if isinstance(items, dict):
                items = [items]
            for item in items:
                bus = str(item.get("BusType") or "").lower()
                media = str(item.get("MediaType") or "").lower()
                if "nvme" in bus:
                    return "NVMe", "NTFS"
                if "ssd" in media:
                    return "SSD", "NTFS"
                if "hdd" in media:
                    return "HDD", "NTFS"
        except (json.JSONDecodeError, TypeError):
            pass
    return "Unknown", None


def detect_windows_power_thermal(unavailable: list[str]) -> PowerThermalInfo:
    info = PowerThermalInfo()
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            info.battery_present = True
            info.battery_percent = round(float(batt.percent), 1)
            info.power_plugged = bool(batt.power_plugged)
            if batt.secsleft and batt.secsleft > 0:
                info.time_remaining_minutes = int(batt.secsleft // 60)
        else:
            info.battery_present = False
    except Exception:
        unavailable.append("battery_status")

    unavailable.append("temperatures")
    unavailable.append("power_watts")
    return info


def detect_windows_virtualization() -> VirtualizationInfo:
    """Detect hypervisor/VM environment on Windows via CIM Win32_ComputerSystem."""
    res = safe_run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model | ConvertTo-Json",
        ],
        timeout=5.0,
    )
    if res.ok and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            if isinstance(data, list):
                data = data[0]
            combined = f"{data.get('Manufacturer', '')} {data.get('Model', '')}".lower()
            for kw, label in [
                ("vmware", "VMware"),
                ("virtualbox", "VirtualBox"),
                ("qemu", "QEMU"),
                ("virtual machine", "Hyper-V"),
                ("xen", "Xen"),
                ("parallels", "Parallels"),
            ]:
                if kw in combined:
                    return VirtualizationInfo(
                        is_virtual_machine=True,
                        hypervisor=label,
                        detection_source="Win32_ComputerSystem",
                    )
            return VirtualizationInfo(
                is_virtual_machine=False,
                detection_source="Win32_ComputerSystem",
            )
        except (json.JSONDecodeError, IndexError, TypeError):
            pass
    return VirtualizationInfo(is_virtual_machine=None, detection_source="unavailable")
