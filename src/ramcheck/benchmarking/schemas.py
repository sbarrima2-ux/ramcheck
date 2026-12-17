"""Typed schemas for reproducible AI benchmarking."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

WorkloadCategory = Literal[
    "throughput",
    "instruction_following",
    "reasoning",
    "coding",
    "structured_output",
    "context_processing",
]


class BenchmarkWorkload(BaseModel):
    """Single reproducible benchmark prompt and scoring rule."""

    name: str
    category: WorkloadCategory
    prompt: str
    expected_substrings: list[str] = Field(default_factory=list)
    expected_regex: str | None = None
    max_tokens: int = Field(default=128, ge=8, le=4096)
    context_length: int = Field(default=2048, ge=256, le=131072)


class BenchmarkConfig(BaseModel):
    """Reproducible experiment configuration."""

    backend: str
    model_identifier: str
    model_catalog_id: str | None = None
    workloads: list[BenchmarkWorkload]
    repetitions: int = Field(default=1, ge=1, le=10)
    threads: int | None = Field(default=None, ge=1, le=256)
    gpu_layers: int | None = Field(default=None, ge=0, le=512)
    context_length: int = Field(default=2048, ge=256, le=131072)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=120.0, ge=5.0, le=1800.0)
    memory_limit_gb: float | None = Field(default=None, gt=0.25)

    def compute_hash(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class WorkloadRunResult(BaseModel):
    """Measured telemetry for one workload repetition (never fabricated)."""

    workload_name: str
    category: WorkloadCategory
    repetition: int
    success: bool
    tokens_per_second: float | None = None
    time_to_first_token_seconds: float | None = None
    load_time_seconds: float | None = None
    total_latency_seconds: float | None = None
    context_tokens_per_second: float | None = None
    peak_ram_gb: float | None = None
    peak_vram_gb: float | None = None
    avg_cpu_percent: float | None = None
    avg_gpu_percent: float | None = None
    energy_wh: float | None = None
    instruction_accuracy: float | None = None
    reasoning_accuracy: float | None = None
    coding_accuracy: float | None = None
    structured_output_accuracy: float | None = None
    output_excerpt: str = ""
    error: str | None = None


class BenchmarkReport(BaseModel):
    """Saved benchmark experiment report containing exclusively measured data."""

    run_id: str
    config_hash: str
    config: BenchmarkConfig
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    cancelled: bool = False
    hardware_snapshot: dict[str, Any] = Field(default_factory=dict)
    runs: list[WorkloadRunResult] = Field(default_factory=list)
    summary: dict[str, float | None] = Field(default_factory=dict)
    data_source: Literal["measured"] = "measured"
