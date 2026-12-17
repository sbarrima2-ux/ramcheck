"""Linux hardware detection adapter."""

from __future__ import annotations

import json
import re
from pathlib import Path

import psutil

from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    GPUDevice,
    PowerThermalInfo,
    VirtualizationInfo,
)
from ramcheck.security.subprocess_guard import safe_run


def detect_linux_cpu_details(arch: str) -> tuple[str, str, list[str]]:
    """Return (manufacturer, model_name, instructions) from /proc/cpuinfo."""
    manufacturer = "Unknown"
    model_name = "Unknown"
    instructions: list[str] = []

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        flags_set: set[str] = set()
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, val = [p.strip() for p in line.split(":", 1)]
            if key in {"model name", "Processor"} and model_name == "Unknown" and val:
                model_name = val
            elif key == "vendor_id" and manufacturer == "Unknown" and val:
                if "Intel" in val:
                    manufacturer = "Intel"
                elif "AMD" in val:
                    manufacturer = "AMD"
                else:
                    manufacturer = val
            elif key in {"flags", "Features"}:
                flags_set.update(val.lower().split())

        if arch.lower() in {"aarch64", "arm64"}:
            if "asimd" in flags_set or "neon" in flags_set:
                instructions.append("NEON")
            for f, label in [("asimddp", "DOTPROD"), ("fphp", "FP16"), ("bf16", "BF16"), ("i8mm", "I8MM")]:
                if f in flags_set:
                    instructions.append(label)
        else:
            for f, label in [("avx", "AVX"), ("avx2", "AVX2"), ("avx512f", "AVX512F"), ("fma", "FMA")]:
                if f in flags_set:
                    instructions.append(label)

    return manufacturer, model_name, instructions


def detect_linux_gpus_and_accelerators(unavailable: list[str]) -> tuple[list[GPUDevice], AcceleratorsInfo]:
    """Detect NVIDIA CUDA, AMD ROCm, Intel iGPU, and Vulkan on Linux."""
    gpus: list[GPUDevice] = []
    cuda_available = False
    cuda_version: str | None = None
    rocm_available = False
    rocm_version: str | None = None
    intel_igpu = False

    # 1. NVIDIA via nvidia-smi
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
                name = parts[0]
                total_mb = int(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else None
                free_mb = int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else None
                driver = parts[3] if len(parts) > 3 else None
                cc = parts[4] if len(parts) > 4 else None
                gpus.append(
                    GPUDevice(
                        name=name,
                        manufacturer="NVIDIA",
                        vram_total_bytes=total_mb * 1024 * 1024 if total_mb is not None else None,
                        vram_available_bytes=free_mb * 1024 * 1024 if free_mb is not None else None,
                        vram_shared=False,
                        backend_support=["CUDA"],
                        driver_version=driver,
                        cuda_compute_capability=cc,
                    )
                )
        ver_res = safe_run(["nvidia-smi"], timeout=3.0)
        if ver_res.ok:
            m = re.search(r"CUDA Version:\s*([\d.]+)", ver_res.stdout)
            if m:
                cuda_version = m.group(1)

    # 2. AMD ROCm via rocm-smi (JSON first, text fallback)
    rocm_json = safe_run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"], timeout=5.0)
    if rocm_json.ok and rocm_json.stdout.strip():
        try:
            rdata = json.loads(rocm_json.stdout)
            if isinstance(rdata, dict) and rdata:
                rocm_available = True
                for card_key, card_val in rdata.items():
                    if not isinstance(card_val, dict):
                        continue
                    pname = str(card_val.get("Card Series") or card_val.get("Card model") or f"AMD ROCm {card_key}")
                    total_b_raw = card_val.get("VRAM Total Memory (B)")
                    used_b_raw = card_val.get("VRAM Total Used Memory (B)")
                    v_tot = int(str(total_b_raw)) if total_b_raw is not None and str(total_b_raw).isdigit() else None
                    v_avail = (v_tot - int(str(used_b_raw))) if (v_tot is not None and used_b_raw is not None and str(used_b_raw).isdigit()) else None
                    gpus.append(
                        GPUDevice(
                            name=pname,
                            manufacturer="AMD",
                            vram_total_bytes=v_tot,
                            vram_available_bytes=v_avail,
                            vram_shared=False,
                            backend_support=["ROCm"],
                        )
                    )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    if not rocm_available:
        rocm = safe_run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"], timeout=5.0)
        if rocm.ok and rocm.stdout.strip():
            rocm_available = True
            gpus.append(
                GPUDevice(
                    name="AMD ROCm GPU",
                    manufacturer="AMD",
                    vram_shared=False,
                    backend_support=["ROCm"],
                )
            )

    if rocm_available:
        rocm_ver_path = Path("/opt/rocm/.info/version")
        if rocm_ver_path.exists():
            rocm_version = rocm_ver_path.read_text(encoding="utf-8", errors="replace").strip()

    # 3. Fallback lspci for Intel iGPU (e.g. HD 530 / UHD / Iris / Arc) or AMD/undetected GPUs
    lspci = safe_run(["lspci"], timeout=4.0)
    if lspci.ok:
        for line in lspci.stdout.splitlines():
            lower = line.lower()
            if "vga compatible controller" in lower or "3d controller" in lower or "display controller" in lower:
                dev_name = line.split(":", 2)[-1].strip()
                if "intel" in lower:
                    intel_igpu = True
                    if not any(g.manufacturer == "Intel" and g.name == dev_name for g in gpus):
                        gpus.append(
                            GPUDevice(
                                name=dev_name,
                                manufacturer="Intel",
                                vram_shared=True,
                                backend_support=["OpenVINO"],
                            )
                        )
                elif ("amd" in lower or "radeon" in lower) and not any(g.manufacturer == "AMD" for g in gpus):
                    gpus.append(
                        GPUDevice(
                            name=dev_name,
                            manufacturer="AMD",
                            vram_shared=False,
                            backend_support=["Vulkan"],
                        )
                    )
    elif not gpus:
        unavailable.append("gpu_lspci")

    vulkan = safe_run(["vulkaninfo", "--summary"], timeout=4.0)
    vulkan_available = vulkan.ok
    if vulkan_available:
        for g in gpus:
            if "Vulkan" not in g.backend_support:
                g.backend_support.append("Vulkan")

    accel = AcceleratorsInfo(
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        rocm_available=rocm_available,
        rocm_version=rocm_version,
        metal_available=False,
        vulkan_available=vulkan_available,
        intel_igpu_available=intel_igpu,
        apple_silicon_unified=False,
    )
    return gpus, accel


def detect_linux_disk_type(path: str = "/") -> tuple[str, str | None]:
    """Detect NVMe / SSD / HDD via df + lsblk."""
    source_dev = path
    df_res = safe_run(["df", "-P", path], timeout=3.0)
    if df_res.ok:
        lines = df_res.stdout.strip().splitlines()
        if len(lines) >= 2:
            cols = lines[1].split()
            if cols and cols[0].startswith("/dev/"):
                source_dev = cols[0]

    res = safe_run(["lsblk", "-no", "TRAN,ROTA,FSTYPE", source_dev], timeout=3.0)
    if res.ok and res.stdout.strip():
        parts = res.stdout.strip().splitlines()[0].split()
        tran = parts[0].lower() if len(parts) > 0 else ""
        rota = parts[1] if len(parts) > 1 else ""
        fstype = parts[2] if len(parts) > 2 else None
        if "nvme" in tran or "nvme" in source_dev.lower():
            return "NVMe", fstype
        if rota == "0":
            return "SSD", fstype
        if rota == "1":
            return "HDD", fstype
        return "Unknown", fstype
    return "Unknown", None


def detect_linux_power_thermal(unavailable: list[str]) -> PowerThermalInfo:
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

    try:
        temps_fn = getattr(psutil, "sensors_temperatures", None)
        if temps_fn is not None:
            temps = temps_fn()
            for chip, entries in (temps or {}).items():
                for idx, entry in enumerate(entries):
                    label = entry.label or f"{chip}_{idx}"
                    if entry.current is not None:
                        info.temperatures_celsius[label] = round(float(entry.current), 1)
        if not info.temperatures_celsius:
            unavailable.append("temperatures")
    except Exception:
        unavailable.append("temperatures")

    # Read Linux sysfs power_now (microwatts) when exposed
    power_watts: float | None = None
    for pfile in Path("/sys/class/power_supply").glob("*/power_now") if Path("/sys/class/power_supply").exists() else []:
        try:
            uw = int(pfile.read_text(encoding="utf-8").strip())
            if uw > 0:
                power_watts = round(uw / 1_000_000.0, 2)
                break
        except (OSError, ValueError):
            continue
    info.power_watts = power_watts
    if info.power_watts is None:
        unavailable.append("power_watts")
    return info


def detect_linux_virtualization() -> VirtualizationInfo:
    """Detect containers and VMs on Linux without external privilege."""
    is_container = Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()
    sdv = safe_run(["systemd-detect-virt"], timeout=2.0)
    if sdv.ok and sdv.stdout.strip():
        virt = sdv.stdout.strip().lower()
        if virt == "none":
            return VirtualizationInfo(is_virtual_machine=False, is_container=is_container, detection_source="systemd-detect-virt")
        container_types = {"docker", "podman", "lxc", "systemd-nspawn", "container"}
        return VirtualizationInfo(
            is_virtual_machine=virt not in container_types,
            is_container=is_container or virt in container_types,
            hypervisor=virt,
            detection_source="systemd-detect-virt",
        )

    dmi = Path("/sys/class/dmi/id/product_name")
    if dmi.exists():
        prod = dmi.read_text(encoding="utf-8", errors="replace").strip()
        for kw in ("VMware", "VirtualBox", "QEMU", "KVM", "Bochs", "Xen", "Hyper-V", "Virtual Machine"):
            if kw.lower() in prod.lower():
                return VirtualizationInfo(
                    is_virtual_machine=True,
                    is_container=is_container,
                    hypervisor=kw,
                    detection_source="/sys/class/dmi/id/product_name",
                )

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace").lower()
        if "hypervisor" in text:
            return VirtualizationInfo(
                is_virtual_machine=True,
                is_container=is_container,
                hypervisor="Unknown Hypervisor",
                detection_source="/proc/cpuinfo",
            )
        return VirtualizationInfo(
            is_virtual_machine=False,
            is_container=is_container,
            detection_source="/proc/cpuinfo",
        )

    return VirtualizationInfo(is_virtual_machine=None, is_container=is_container, detection_source="unavailable")
