"""Typed schemas for hardware detection.

Unavailable measurements are explicitly represented as `None` and recorded in
`unavailable_metrics` rather than fabricated.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class MemoryInfo(BaseModel):
    total_bytes: int
    available_bytes: int
    used_bytes: int
    percent_used: float
    swap_total_bytes: int = 0
    swap_used_bytes: int = 0
    unified_memory: bool = False
    unified_memory_bytes: int | None = None

    @property
    def total_gb(self) -> float:
        return round(self.total_bytes / (1024**3), 2)

    @property
    def available_gb(self) -> float:
        return round(self.available_bytes / (1024**3), 2)

    @property
    def used_gb(self) -> float:
        return round(self.used_bytes / (1024**3), 2)


class CPUInfo(BaseModel):
    manufacturer: str = "Unknown"
    model_name: str = "Unknown"
    architecture: str = "Unknown"
    physical_cores: int | None = None
    logical_cores: int | None = None
    frequency_mhz_current: float | None = None
    frequency_mhz_max: float | None = None
    frequency_mhz_min: float | None = None
    instructions: list[str] = Field(default_factory=list)


class GPUDevice(BaseModel):
    name: str
    manufacturer: str = "Unknown"
    vram_total_bytes: int | None = None
    vram_available_bytes: int | None = None
    vram_shared: bool = False
    backend_support: list[str] = Field(default_factory=list)
    cuda_compute_capability: str | None = None
    driver_version: str | None = None
    core_count: int | None = None

    @property
    def vram_total_gb(self) -> float | None:
        if self.vram_total_bytes is None:
            return None
        return round(self.vram_total_bytes / (1024**3), 2)


class AcceleratorsInfo(BaseModel):
    cuda_available: bool = False
    cuda_version: str | None = None
    rocm_available: bool = False
    rocm_version: str | None = None
    metal_available: bool = False
    vulkan_available: bool = False
    intel_igpu_available: bool = False
    apple_silicon_unified: bool = False


class StorageInfo(BaseModel):
    path: str
    total_bytes: int
    free_bytes: int
    used_bytes: int
    disk_type: Literal["NVMe", "SSD", "HDD", "Unknown"] = "Unknown"
    filesystem: str | None = None

    @property
    def total_gb(self) -> float:
        return round(self.total_bytes / (1024**3), 2)

    @property
    def free_gb(self) -> float:
        return round(self.free_bytes / (1024**3), 2)


class OSInfo(BaseModel):
    system: str
    release: str
    version: str
    machine: str
    platform_str: str


class VirtualizationInfo(BaseModel):
    """Virtual machine / container environment detection."""

    is_virtual_machine: bool | None = None
    is_container: bool = False
    hypervisor: str | None = None
    detection_source: str | None = None


class PowerThermalInfo(BaseModel):
    battery_present: bool | None = None
    battery_percent: float | None = None
    power_plugged: bool | None = None
    time_remaining_minutes: int | None = None
    temperatures_celsius: dict[str, float] = Field(default_factory=dict)
    power_watts: float | None = None
    thermal_pressure: str | None = None


class ProcessSample(BaseModel):
    pid: int
    name: str
    memory_rss_bytes: int
    cpu_percent: float = 0.0

    @property
    def memory_mb(self) -> float:
        return round(self.memory_rss_bytes / (1024**2), 1)


MeasurementQuality = Literal["measured", "estimated", "unavailable"]


class HardwareProfile(BaseModel):
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    os: OSInfo
    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUDevice] = Field(default_factory=list)
    accelerators: AcceleratorsInfo
    storage: StorageInfo
    power_thermal: PowerThermalInfo = Field(default_factory=PowerThermalInfo)
    virtualization: VirtualizationInfo = Field(default_factory=VirtualizationInfo)
    top_processes: list[ProcessSample] = Field(default_factory=list)
    measurement_sources: dict[str, MeasurementQuality] = Field(default_factory=dict)
    unavailable_metrics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
