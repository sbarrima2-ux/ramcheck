"""Typed schemas for modular AI inference backend adapters."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BackendStatus(BaseModel):
    """Availability and capabilities of a local AI inference backend."""

    name: str
    installed: bool
    available_now: bool
    version: str | None = None
    binary_or_module: str | None = None
    acceleration_modes: list[str] = Field(default_factory=list)
    local_models: list[str] = Field(default_factory=list)
    notes: str | None = None


class InferenceRequest(BaseModel):
    """Parameters for executing a real local inference workload."""

    model_identifier: str
    prompt: str
    max_tokens: int = Field(default=128, ge=1, le=8192)
    context_length: int = Field(default=2048, ge=128, le=131072)
    threads: int | None = Field(default=None, ge=1, le=256)
    gpu_layers: int | None = Field(default=None, ge=0, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=120.0, ge=5.0, le=1800.0)


class InferenceMeasurement(BaseModel):
    """Measured telemetry from a real inference execution (never fabricated)."""

    backend: str
    model_identifier: str
    success: bool
    output_text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    load_time_seconds: float | None = None
    time_to_first_token_seconds: float | None = None
    total_time_seconds: float | None = None
    tokens_per_second: float | None = None
    context_tokens_per_second: float | None = None
    error: str | None = None
