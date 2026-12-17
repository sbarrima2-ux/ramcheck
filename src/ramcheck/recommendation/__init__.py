"""Intelligent compatibility calculator and automatic AI configuration engine."""

from ramcheck.recommendation.engine import (
    build_auto_config,
    compare_models,
    evaluate_model_compatibility,
    recommend_cpu_threads,
    recommend_models,
    select_best_backend,
)
from ramcheck.recommendation.memory_math import (
    calculate_memory_breakdown,
    compute_kv_cache_gb,
    estimate_tokens_per_sec,
    validate_memory_prediction,
)
from ramcheck.recommendation.schemas import (
    ALL_PROFILES,
    CompatibilityTier,
    MemoryBreakdown,
    MemoryValidationResult,
    ModelRecommendation,
    OptimalAutoConfig,
    PerformanceProfile,
)

__all__ = [
    "ALL_PROFILES",
    "CompatibilityTier",
    "MemoryBreakdown",
    "MemoryValidationResult",
    "ModelRecommendation",
    "OptimalAutoConfig",
    "PerformanceProfile",
    "build_auto_config",
    "calculate_memory_breakdown",
    "compare_models",
    "compute_kv_cache_gb",
    "estimate_tokens_per_sec",
    "evaluate_model_compatibility",
    "recommend_cpu_threads",
    "recommend_models",
    "select_best_backend",
    "validate_memory_prediction",
]
