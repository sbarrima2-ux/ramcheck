"""Cross-platform hardware detection orchestrator."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

import psutil

from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    GPUDevice,
    HardwareProfile,
    MeasurementQuality,
    MemoryInfo,
    OSInfo,
    PowerThermalInfo,
    ProcessSample,
    StorageInfo,
    VirtualizationInfo,
)


def _collect_top_processes(limit: int = 8) -> list[ProcessSample]:
    """Collect top memory-consuming processes safely."""
    samples: list[ProcessSample] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
        try:
            info = proc.info
            mem_info = info.get("memory_info")
            rss = int(mem_info.rss) if mem_info is not None else 0
            samples.append(
                ProcessSample(
                    pid=int(info["pid"]),
                    name=str(info.get("name") or "unknown"),
                    memory_rss_bytes=rss,
                    cpu_percent=float(info.get("cpu_percent") or 0.0),
                )
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    samples.sort(key=lambda p: p.memory_rss_bytes, reverse=True)
    return samples[:limit]


def detect_hardware(storage_path: str | Path = "/", top_process_limit: int = 8) -> HardwareProfile:
    """Detect system hardware across macOS, Linux, and Windows.

    Never fabricates unavailable measurements; any metric that cannot be read
    is left as `None` and documented in `unavailable_metrics`.
    """
    unavailable: list[str] = []
    notes: list[str] = []

    system = platform.system()
    machine = platform.machine()
    os_info = OSInfo(
        system=system,
        release=platform.release(),
        version=platform.version(),
        machine=machine,
        platform_str=platform.platform(),
    )

    # Memory
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    memory = MemoryInfo(
        total_bytes=int(vm.total),
        available_bytes=int(vm.available),
        used_bytes=int(vm.used),
        percent_used=float(vm.percent),
        swap_total_bytes=int(swap.total),
        swap_used_bytes=int(swap.used),
        unified_memory=False,
        unified_memory_bytes=None,
    )

    # CPU base
    phys_cores = psutil.cpu_count(logical=False)
    log_cores = psutil.cpu_count(logical=True)
    freq_cur: float | None = None
    freq_max: float | None = None
    freq_min: float | None = None
    try:
        cf = psutil.cpu_freq()
        if cf is not None:
            freq_cur = round(float(cf.current), 1) if cf.current else None
            freq_max = round(float(cf.max), 1) if cf.max else None
            freq_min = round(float(cf.min), 1) if cf.min else None
    except Exception:
        pass

    # Storage base
    target_path = str(Path(storage_path).expanduser().resolve())
    du = shutil.disk_usage(target_path)
    disk_type = "Unknown"
    filesystem: str | None = None

    gpus: list[GPUDevice] = []
    accelerators = AcceleratorsInfo()
    power_thermal = PowerThermalInfo()
    virtualization = VirtualizationInfo()
    manufacturer = "Unknown"
    model_name = platform.processor() or "Unknown"
    instructions: list[str] = []

    if system == "Darwin":
        from ramcheck.hardware.macos import (
            detect_macos_cpu_details,
            detect_macos_disk_type,
            detect_macos_gpus_and_accelerators,
            detect_macos_power_thermal,
            detect_macos_virtualization,
        )

        manufacturer, model_name, instructions, mac_cur, mac_max = detect_macos_cpu_details(machine)
        if freq_cur is None:
            freq_cur = mac_cur
        if freq_max is None:
            freq_max = mac_max

        gpus, accelerators, is_apple_silicon = detect_macos_gpus_and_accelerators(
            memory.total_bytes, machine, unavailable
        )
        if is_apple_silicon:
            memory.unified_memory = True
            memory.unified_memory_bytes = memory.total_bytes
            notes.append(
                "Apple Silicon unified memory detected: CPU and GPU share system RAM "
                "(Metal wired allocation is typically capped near 75% of total RAM)."
            )

        disk_type, filesystem = detect_macos_disk_type(target_path)
        power_thermal = detect_macos_power_thermal(unavailable)
        virtualization = detect_macos_virtualization()

    elif system == "Linux":
        from ramcheck.hardware.linux import (
            detect_linux_cpu_details,
            detect_linux_disk_type,
            detect_linux_gpus_and_accelerators,
            detect_linux_power_thermal,
            detect_linux_virtualization,
        )

        manufacturer, model_name, instructions = detect_linux_cpu_details(machine)
        gpus, accelerators = detect_linux_gpus_and_accelerators(unavailable)
        disk_type, filesystem = detect_linux_disk_type(target_path)
        power_thermal = detect_linux_power_thermal(unavailable)
        virtualization = detect_linux_virtualization()

    elif system == "Windows":
        from ramcheck.hardware.windows import (
            detect_windows_cpu_details,
            detect_windows_disk_type,
            detect_windows_gpus_and_accelerators,
            detect_windows_power_thermal,
            detect_windows_virtualization,
        )

        manufacturer, model_name, instructions = detect_windows_cpu_details(machine)
        gpus, accelerators = detect_windows_gpus_and_accelerators(unavailable)
        disk_type, filesystem = detect_windows_disk_type()
        power_thermal = detect_windows_power_thermal(unavailable)
        virtualization = detect_windows_virtualization()
    else:
        unavailable.append(f"platform_adapter_for_{system}")

    if virtualization.is_virtual_machine:
        notes.append(
            f"Running inside virtualized environment ({virtualization.hypervisor or 'VM'}); "
            "GPU passthrough and bare-metal performance may be restricted."
        )

    if freq_cur is None:
        unavailable.append("cpu_frequency_current")

    sources: dict[str, MeasurementQuality] = {
        "memory": "measured",
        "storage_capacity": "measured",
        "storage_disk_type": "measured" if disk_type != "Unknown" else "unavailable",
        "cpu_cores": "measured" if phys_cores is not None else "unavailable",
        "cpu_frequency": "measured" if freq_cur is not None else "unavailable",
        "gpu_vram": (
            "estimated"
            if accelerators.apple_silicon_unified
            else ("measured" if any(g.vram_total_bytes is not None for g in gpus) else "unavailable")
        ),
        "battery": "measured" if power_thermal.battery_present is not None else "unavailable",
        "temperatures": "measured" if power_thermal.temperatures_celsius else "unavailable",
        "power_watts": "measured" if power_thermal.power_watts is not None else "unavailable",
        "virtualization": "measured" if virtualization.is_virtual_machine is not None else "unavailable",
    }

    cpu = CPUInfo(
        manufacturer=manufacturer,
        model_name=model_name,
        architecture=machine,
        physical_cores=phys_cores,
        logical_cores=log_cores,
        frequency_mhz_current=freq_cur,
        frequency_mhz_max=freq_max,
        frequency_mhz_min=freq_min,
        instructions=instructions,
    )

    storage = StorageInfo(
        path=target_path,
        total_bytes=int(du.total),
        free_bytes=int(du.free),
        used_bytes=int(du.used),
        disk_type=disk_type,  # type: ignore[arg-type]
        filesystem=filesystem,
    )

    top_processes = _collect_top_processes(limit=top_process_limit)

    return HardwareProfile(
        os=os_info,
        cpu=cpu,
        memory=memory,
        gpus=gpus,
        accelerators=accelerators,
        storage=storage,
        power_thermal=power_thermal,
        virtualization=virtualization,
        top_processes=top_processes,
        measurement_sources=sources,
        unavailable_metrics=sorted(set(unavailable)),
        notes=notes,
    )
