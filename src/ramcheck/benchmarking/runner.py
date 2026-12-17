"""Real benchmark runner with live resource sampling, cancellation, timeouts, and memory limits."""

from __future__ import annotations

import statistics
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ramcheck.benchmarking.schemas import BenchmarkConfig, BenchmarkReport, WorkloadRunResult
from ramcheck.benchmarking.storage import BenchmarkStore
from ramcheck.benchmarking.workloads import score_workload_output
from ramcheck.hardware.detector import detect_hardware
from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.registry import BackendRegistry
from ramcheck.inference.schemas import InferenceRequest
from ramcheck.monitoring.monitor import ResourceMonitor


class _SamplingGuard:
    """Background sampler measuring peak RAM/VRAM, average CPU/GPU, and enforcing memory limits."""

    def __init__(
        self,
        *,
        check_gpu: bool,
        memory_limit_gb: float | None,
        cancel_event: threading.Event,
    ) -> None:
        self.monitor = ResourceMonitor(history_size=200)
        self.check_gpu = check_gpu
        self.memory_limit_gb = memory_limit_gb
        self.cancel_event = cancel_event
        self.memory_limit_exceeded = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_ram_gb = 0.0
        self.peak_ram_gb = 0.0
        self.peak_vram_gb: float | None = None
        self.cpu_samples: list[float] = []
        self.gpu_samples: list[float] = []

    def __enter__(self) -> _SamplingGuard:
        snap0 = self.monitor.sample(check_gpu=self.check_gpu, top_processes_limit=0)
        self.baseline_ram_gb = snap0.ram_used_gb
        self.peak_ram_gb = snap0.ram_used_gb
        if snap0.vram_used_gb is not None:
            self.peak_vram_gb = snap0.vram_used_gb
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(0.25):
            snap = self.monitor.sample(check_gpu=self.check_gpu, top_processes_limit=0)
            if snap.ram_used_gb > self.peak_ram_gb:
                self.peak_ram_gb = snap.ram_used_gb
            if snap.vram_used_gb is not None:
                if self.peak_vram_gb is None or snap.vram_used_gb > self.peak_vram_gb:
                    self.peak_vram_gb = snap.vram_used_gb
            self.cpu_samples.append(snap.cpu_percent)
            if snap.gpu_utilization_percent is not None:
                self.gpu_samples.append(snap.gpu_utilization_percent)
            if self.memory_limit_gb is not None and snap.ram_available_gb < 0.35:
                # System-wide critically low memory protection
                self.memory_limit_exceeded = True
                self.cancel_event.set()
            elif self.memory_limit_gb is not None:
                delta_gb = max(0.0, snap.ram_used_gb - self.baseline_ram_gb)
                if delta_gb > self.memory_limit_gb:
                    self.memory_limit_exceeded = True
                    self.cancel_event.set()

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


def _mean_or_none(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 3)


def _max_or_none(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return round(max(nums), 3)


def _read_rapl_energy_uj() -> int | None:
    """Read Linux Intel RAPL energy counter in microjoules when exposed without root."""
    rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    if rapl.is_file():
        try:
            return int(rapl.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
    return None


class BenchmarkRunner:
    """Executes real reproducible benchmarks across any installed inference backend."""

    def __init__(
        self,
        *,
        registry: BackendRegistry | None = None,
        store: BenchmarkStore | None = None,
    ) -> None:
        self.registry = registry or BackendRegistry()
        self.store = store or BenchmarkStore()

    def run(
        self,
        config: BenchmarkConfig,
        *,
        hw: HardwareProfile | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        save: bool = True,
    ) -> BenchmarkReport:
        """Run all configured workloads and return a strictly measured BenchmarkReport."""
        profile = hw or detect_hardware(top_process_limit=3)
        cancel = cancel_event or threading.Event()
        run_id = f"bench-{uuid.uuid4().hex[:10]}"
        config_hash = config.compute_hash()
        started_at = datetime.now(timezone.utc).isoformat()

        adapter = self.registry.get(config.backend)
        if adapter is None:
            report = BenchmarkReport(
                run_id=run_id,
                config_hash=config_hash,
                config=config,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc).isoformat(),
                hardware_snapshot=profile.model_dump(mode="json"),
                runs=[
                    WorkloadRunResult(
                        workload_name="preflight",
                        category="throughput",
                        repetition=1,
                        success=False,
                        error=f"Unknown backend '{config.backend}'.",
                    )
                ],
                summary={},
            )
            if save:
                self.store.save_report(report)
            return report

        status = adapter.detect(profile)
        if not status.available_now:
            report = BenchmarkReport(
                run_id=run_id,
                config_hash=config_hash,
                config=config,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc).isoformat(),
                hardware_snapshot=profile.model_dump(mode="json"),
                runs=[
                    WorkloadRunResult(
                        workload_name="preflight",
                        category="throughput",
                        repetition=1,
                        success=False,
                        error=status.notes or f"Backend '{config.backend}' is not currently available.",
                    )
                ],
                summary={},
            )
            if save:
                self.store.save_report(report)
            return report

        # Pre-flight memory limit check against available RAM
        if config.memory_limit_gb is not None and profile.memory.available_gb < 0.4:
            report = BenchmarkReport(
                run_id=run_id,
                config_hash=config_hash,
                config=config,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc).isoformat(),
                cancelled=True,
                hardware_snapshot=profile.model_dump(mode="json"),
                runs=[
                    WorkloadRunResult(
                        workload_name="preflight",
                        category="throughput",
                        repetition=1,
                        success=False,
                        error=f"Insufficient free RAM ({profile.memory.available_gb:.2f} GB) before starting benchmark.",
                    )
                ],
                summary={},
            )
            if save:
                self.store.save_report(report)
            return report

        results: list[WorkloadRunResult] = []
        total_steps = len(config.workloads) * config.repetitions
        step = 0

        for rep in range(1, config.repetitions + 1):
            for wl in config.workloads:
                if cancel.is_set():
                    break
                step += 1
                if progress_cb is not None:
                    progress_cb(step, total_steps, f"{wl.name} (rep {rep}/{config.repetitions})")

                req = InferenceRequest(
                    model_identifier=config.model_identifier,
                    prompt=wl.prompt,
                    max_tokens=wl.max_tokens,
                    context_length=min(config.context_length, wl.context_length),
                    threads=config.threads,
                    gpu_layers=config.gpu_layers,
                    temperature=config.temperature,
                    timeout_seconds=config.timeout_seconds,
                )

                t_wall0 = time.perf_counter()
                e0_uj = _read_rapl_energy_uj()
                with _SamplingGuard(
                    check_gpu=profile.accelerators.cuda_available,
                    memory_limit_gb=config.memory_limit_gb,
                    cancel_event=cancel,
                ) as guard:
                    measurement = adapter.run_inference(req, profile)
                e1_uj = _read_rapl_energy_uj()
                wall_s = round(time.perf_counter() - t_wall0, 4)

                energy_wh: float | None = None
                if e0_uj is not None and e1_uj is not None and e1_uj >= e0_uj:
                    energy_wh = round((e1_uj - e0_uj) / 3_600_000_000.0, 6)

                acc = score_workload_output(wl, measurement.output_text) if measurement.success else None
                inst_acc = acc if wl.category == "instruction_following" else None
                reas_acc = acc if wl.category == "reasoning" else None
                code_acc = acc if wl.category == "coding" else None
                struct_acc = acc if wl.category == "structured_output" else None

                err = measurement.error
                if guard.memory_limit_exceeded:
                    err = (err + " | " if err else "") + f"Aborted: memory limit ({config.memory_limit_gb} GB) exceeded."

                results.append(
                    WorkloadRunResult(
                        workload_name=wl.name,
                        category=wl.category,
                        repetition=rep,
                        success=measurement.success and not guard.memory_limit_exceeded,
                        tokens_per_second=measurement.tokens_per_second,
                        time_to_first_token_seconds=measurement.time_to_first_token_seconds,
                        load_time_seconds=measurement.load_time_seconds,
                        total_latency_seconds=measurement.total_time_seconds or wall_s,
                        context_tokens_per_second=measurement.context_tokens_per_second,
                        peak_ram_gb=round(guard.peak_ram_gb, 2),
                        peak_vram_gb=round(guard.peak_vram_gb, 2) if guard.peak_vram_gb is not None else None,
                        avg_cpu_percent=round(sum(guard.cpu_samples) / len(guard.cpu_samples), 1)
                        if guard.cpu_samples
                        else None,
                        avg_gpu_percent=round(sum(guard.gpu_samples) / len(guard.gpu_samples), 1)
                        if guard.gpu_samples
                        else None,
                        energy_wh=energy_wh,
                        instruction_accuracy=inst_acc,
                        reasoning_accuracy=reas_acc,
                        coding_accuracy=code_acc,
                        structured_output_accuracy=struct_acc,
                        output_excerpt=measurement.output_text[:280],
                        error=err,
                    )
                )
            if cancel.is_set():
                break

        ok_runs = [r for r in results if r.success]
        tps_vals = [r.tokens_per_second for r in ok_runs if r.tokens_per_second is not None]
        ttft_vals = [r.time_to_first_token_seconds for r in ok_runs if r.time_to_first_token_seconds is not None]
        summary: dict[str, float | None] = {
            "completed_runs": float(len(ok_runs)),
            "total_runs": float(len(results)),
            "avg_tokens_per_second": _mean_or_none([r.tokens_per_second for r in ok_runs]),
            "median_tokens_per_second": round(statistics.median(tps_vals), 3) if tps_vals else None,
            "stdev_tokens_per_second": round(statistics.stdev(tps_vals), 3) if len(tps_vals) >= 2 else None,
            "min_tokens_per_second": round(min(tps_vals), 3) if tps_vals else None,
            "max_tokens_per_second": round(max(tps_vals), 3) if tps_vals else None,
            "avg_ttft_seconds": _mean_or_none([r.time_to_first_token_seconds for r in ok_runs]),
            "median_ttft_seconds": round(statistics.median(ttft_vals), 3) if ttft_vals else None,
            "avg_load_time_seconds": _mean_or_none([r.load_time_seconds for r in ok_runs]),
            "avg_context_tokens_per_second": _mean_or_none([r.context_tokens_per_second for r in ok_runs]),
            "peak_ram_gb": _max_or_none([r.peak_ram_gb for r in ok_runs]),
            "peak_vram_gb": _max_or_none([r.peak_vram_gb for r in ok_runs]),
            "instruction_accuracy": _mean_or_none([r.instruction_accuracy for r in ok_runs]),
            "reasoning_accuracy": _mean_or_none([r.reasoning_accuracy for r in ok_runs]),
            "coding_accuracy": _mean_or_none([r.coding_accuracy for r in ok_runs]),
            "structured_output_accuracy": _mean_or_none([r.structured_output_accuracy for r in ok_runs]),
        }

        report = BenchmarkReport(
            run_id=run_id,
            config_hash=config_hash,
            config=config,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            cancelled=cancel.is_set(),
            hardware_snapshot=profile.model_dump(mode="json"),
            runs=results,
            summary=summary,
        )
        if save:
            self.store.save_report(report)
        return report
