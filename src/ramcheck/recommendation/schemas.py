"""Typed schemas for compatibility calculation and automatic AI configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ramcheck.models.schemas import ModelConfig

CompatibilityTier = Literal[
    "Excellent",
    "Recommended",
    "Compatible with limitations",
    "Experimental",
    "Insufficient resources",
]

PerformanceProfile = Literal[
    "maximum_intelligence",
    "maximum_speed",
    "minimum_ram",
    "battery_saving",
    "coding",
    "math_reasoning",
    "general",
    "offline_research",
    "multilingual",
    "voice",
    "vision",
]

ALL_PROFILES: tuple[PerformanceProfile, ...] = (
    "general",
    "coding",
    "math_reasoning",
    "maximum_intelligence",
    "maximum_speed",
    "minimum_ram",
    "battery_saving",
    "offline_research",
    "multilingual",
    "voice",
    "vision",
)


class MemoryBreakdown(BaseModel):
    """Detailed, evidence-based memory and offloading breakdown."""

    weight_memory_gb: float
    kv_cache_memory_gb: float
    runtime_overhead_gb: float
    os_reserve_gb: float
    concurrent_apps_gb: float
    total_model_footprint_gb: float
    estimated_ram_uncertainty_gb: float = 0.25
    disk_required_gb: float = 0.0
    memory_pressure_label: Literal["normal", "moderate", "high", "critical"] = "normal"
    effective_available_ram_gb: float
    total_ram_gb: float
    effective_vram_gb: float | None = None
    unified_memory: bool = False
    gpu_offload_layers: int = 0
    total_layers: int
    offload_ratio: float = Field(ge=0.0, le=1.0)
    context_length: int
    batch_size: int = 1
    kv_precision: str = "FP16"


class MemoryValidationResult(BaseModel):
    """Comparison of predicted model footprint vs measured peak RAM usage."""

    predicted_footprint_gb: float
    measured_delta_ram_gb: float
    absolute_error_gb: float
    relative_error_percent: float
    within_uncertainty_band: bool


class ModelRecommendation(BaseModel):
    """Compatibility evaluation and configuration for one model."""

    model: ModelConfig
    compatibility: CompatibilityTier
    score: float = Field(ge=0.0, le=100.0)
    memory: MemoryBreakdown
    recommended_backend: str
    recommended_threads: int
    recommended_context: int
    recommended_batch_size: int
    estimated_tokens_per_sec: tuple[float, float] | None = None
    performance_source: Literal["estimated", "measured"] = "estimated"
    explanation: str
    warnings: list[str] = Field(default_factory=list)


class OptimalAutoConfig(BaseModel):
    """Automatic optimal AI configuration for a chosen profile."""

    profile: PerformanceProfile
    primary: ModelRecommendation | None = None
    alternatives: list[ModelRecommendation] = Field(default_factory=list)
    memory_budget_gb: float
    recommended_backend: str
    recommended_threads: int
    rationale: str
