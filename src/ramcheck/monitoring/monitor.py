"""Live resource monitoring service with rolling history and low-memory warnings."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from ramcheck.hardware.schemas import ProcessSample
from ramcheck.security.subprocess_guard import safe_run


class MemoryAlert(BaseModel):
    """Low-memory or high-workload alert."""

    level: Literal["info", "warning", "critical"]
    code: str
    message: str


class ResourceSnapshot(BaseModel):
    """Single point-in-time live system resource sample."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ram_total_gb: float
    ram_available_gb: float
    ram_used_gb: float
    ram_percent_used: float
    swap_used_gb: float
    cpu_percent: float
    gpu_utilization_percent: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    battery_percent: float | None = None
    power_plugged: bool | None = None
    top_processes: list[ProcessSample] = Field(default_factory=list)
    alerts: list[MemoryAlert] = Field(default_factory=list)


class ResourceMonitor:
    """Bounded-history live monitor for CPU, RAM, VRAM, battery, and active workloads."""

    def __init__(
        self,
        *,
        history_size: int = 300,
        warning_ram_percent: float = 85.0,
        critical_ram_percent: float = 93.0,
        min_safe_available_gb: float = 1.5,
    ) -> None:
        self.history: deque[ResourceSnapshot] = deque(maxlen=history_size)
        self.warning_ram_percent = warning_ram_percent
        self.critical_ram_percent = critical_ram_percent
        self.min_safe_available_gb = min_safe_available_gb
        # Prime psutil cpu_percent baseline
        psutil.cpu_percent(interval=None)

    def _sample_nvidia_gpu(self) -> tuple[float | None, float | None, float | None]:
        res = safe_run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=2.0,
        )
        if not res.ok or not res.stdout.strip():
            return None, None, None
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 3:
            return None, None, None
        try:
            util = float(parts[0])
            used_gb = round(float(parts[1]) / 1024.0, 2)
            total_gb = round(float(parts[2]) / 1024.0, 2)
            return util, used_gb, total_gb
        except ValueError:
            return None, None, None

    def _sample_top_processes(self, limit: int = 5) -> list[ProcessSample]:
        procs: list[ProcessSample] = []
        for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
            try:
                info = proc.info
                mi = info.get("memory_info")
                rss = int(mi.rss) if mi is not None else 0
                procs.append(
                    ProcessSample(
                        pid=int(info["pid"]),
                        name=str(info.get("name") or "unknown"),
                        memory_rss_bytes=rss,
                        cpu_percent=float(info.get("cpu_percent") or 0.0),
                    )
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        procs.sort(key=lambda p: p.memory_rss_bytes, reverse=True)
        return procs[:limit]

    def sample(self, *, check_gpu: bool = False, top_processes_limit: int = 5) -> ResourceSnapshot:
        """Capture one real resource sample, evaluate memory alerts, and record to history."""
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_pct = float(psutil.cpu_percent(interval=None))

        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_avail_gb = round(vm.available / (1024**3), 2)
        ram_used_gb = round(vm.used / (1024**3), 2)
        ram_pct = float(vm.percent)
        swap_used_gb = round(swap.used / (1024**3), 2)

        gpu_util: float | None = None
        vram_used: float | None = None
        vram_total: float | None = None
        if check_gpu:
            gpu_util, vram_used, vram_total = self._sample_nvidia_gpu()

        batt_pct: float | None = None
        plugged: bool | None = None
        try:
            batt = psutil.sensors_battery()
            if batt is not None:
                batt_pct = round(float(batt.percent), 1)
                plugged = bool(batt.power_plugged)
        except Exception:
            pass

        top_procs = self._sample_top_processes(limit=top_processes_limit)

        alerts: list[MemoryAlert] = []
        if ram_pct >= self.critical_ram_percent or ram_avail_gb < 0.75:
            alerts.append(
                MemoryAlert(
                    level="critical",
                    code="LOW_MEMORY_CRITICAL",
                    message=(
                        f"Critical memory pressure: {ram_avail_gb:.2f} GB available ({ram_pct:.1f}% used). "
                        "Unload active AI models or reduce context length before running inference."
                    ),
                )
            )
        elif ram_pct >= self.warning_ram_percent or ram_avail_gb < self.min_safe_available_gb:
            alerts.append(
                MemoryAlert(
                    level="warning",
                    code="LOW_MEMORY_WARNING",
                    message=(
                        f"Low memory warning: {ram_avail_gb:.2f} GB available ({ram_pct:.1f}% used). "
                        "Large models may swap to disk."
                    ),
                )
            )

        if swap_used_gb >= 4.0:
            alerts.append(
                MemoryAlert(
                    level="warning",
                    code="HIGH_SWAP_USAGE",
                    message=f"High swap usage ({swap_used_gb:.2f} GB). Model throughput may degrade.",
                )
            )

        snap = ResourceSnapshot(
            ram_total_gb=ram_total_gb,
            ram_available_gb=ram_avail_gb,
            ram_used_gb=ram_used_gb,
            ram_percent_used=ram_pct,
            swap_used_gb=swap_used_gb,
            cpu_percent=cpu_pct,
            gpu_utilization_percent=gpu_util,
            vram_used_gb=vram_used,
            vram_total_gb=vram_total,
            battery_percent=batt_pct,
            power_plugged=plugged,
            top_processes=top_procs,
            alerts=alerts,
        )
        self.history.append(snap)
        return snap
