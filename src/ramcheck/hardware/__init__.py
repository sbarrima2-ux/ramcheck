"""Hardware detection engine for RAMCheck AI."""

from ramcheck.hardware.detector import detect_hardware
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

__all__ = [
    "AcceleratorsInfo",
    "CPUInfo",
    "GPUDevice",
    "HardwareProfile",
    "MeasurementQuality",
    "MemoryInfo",
    "OSInfo",
    "PowerThermalInfo",
    "ProcessSample",
    "StorageInfo",
    "VirtualizationInfo",
    "detect_hardware",
]
