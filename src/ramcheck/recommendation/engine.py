"""Evidence-based compatibility classifier and automatic AI configuration engine."""

from __future__ import annotations

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.models.catalog import ModelCatalog
from ramcheck.models.schemas import ModelConfig
from ramcheck.recommendation.memory_math import calculate_memory_breakdown, estimate_tokens_per_sec
from ramcheck.recommendation.schemas import (
    CompatibilityTier,
    ModelRecommendation,
    OptimalAutoConfig,
    PerformanceProfile,
)


def recommend_cpu_threads(hw: HardwareProfile, battery_saving: bool = False) -> int:
    """Recommend optimal CPU inference thread count (typically physical cores, not HT/SMT)."""
    phys = hw.cpu.physical_cores or hw.cpu.logical_cores or 4
    if battery_saving:
        return max(1, phys // 2)
    if hw.accelerators.apple_silicon_unified:
        # Apple Silicon efficiency cores add little to LLM compute; use performance-core range (~4-8)
        return max(2, min(phys, max(4, phys - 2)))
    return max(1, phys)


def select_best_backend(
    hw: HardwareProfile,
    model: ModelConfig,
    installed_backends: set[str] | None = None,
) -> str:
    """Pick the most suitable inference backend for this hardware + model."""
    supported = model.supported_backends or ["llama.cpp"]
    installed = {b.lower() for b in installed_backends} if installed_backends else set()

    # Priority order by hardware capabilities
    preferred: list[str] = []
    if "audio" in model.modalities:
        preferred = ["whisper.cpp", "HuggingFace"]
    elif "BitNet" in model.supported_backends or model.quantization == "BitNet-1.58":
        preferred = ["BitNet", "llama.cpp", "HuggingFace"]
    elif hw.accelerators.apple_silicon_unified and hw.accelerators.metal_available:
        preferred = ["MLX-LM", "Ollama", "llama.cpp", "HuggingFace", "ONNX Runtime"]
    elif hw.accelerators.cuda_available or hw.accelerators.rocm_available or hw.accelerators.vulkan_available:
        preferred = ["llama.cpp", "Ollama", "HuggingFace", "ONNX Runtime"]
    elif hw.accelerators.intel_igpu_available:
        preferred = ["OpenVINO", "ONNX Runtime", "llama.cpp", "Ollama", "HuggingFace"]
    else:
        preferred = ["llama.cpp", "Ollama", "ONNX Runtime", "OpenVINO", "HuggingFace"]

    # Prefer a backend that is both supported by the model AND installed locally
    for cand in preferred:
        if any(s.lower() == cand.lower() for s in supported) and cand.lower() in installed:
            return cand
    # Otherwise pick the highest-priority supported backend
    for cand in preferred:
        if any(s.lower() == cand.lower() for s in supported):
            return cand
    return supported[0]


def _classify_compatibility(
    hw: HardwareProfile,
    model: ModelConfig,
    footprint_gb: float,
    avail_ram_gb: float,
    total_ram_gb: float,
    offload_ratio: float,
    has_gpu_accel: bool,
) -> tuple[CompatibilityTier, list[str]]:
    """Classify compatibility into one of the 5 tiers and emit clear warnings."""
    warnings: list[str] = []
    headroom_ratio = footprint_gb / max(0.25, avail_ram_gb)
    total_ratio = footprint_gb / max(0.5, total_ram_gb)

    if hw.memory.percent_used >= 85.0:
        warnings.append(
            f"System RAM is currently {hw.memory.percent_used:.0f}% used; closing background apps will improve stability."
        )

    if footprint_gb > total_ram_gb * 0.92 or headroom_ratio > 1.35:
        warnings.append(
            f"Estimated footprint ({footprint_gb:.2f} GB) exceeds safe RAM capacity ({avail_ram_gb:.2f} GB effective available / {total_ram_gb:.2f} GB total)."
        )
        return "Insufficient resources", warnings

    if headroom_ratio > 1.05 or total_ratio > 0.85:
        warnings.append(
            "Tight memory margin: OS may swap to disk, significantly reducing speed. Consider lowering context length or closing apps."
        )
        return "Experimental", warnings

    if headroom_ratio > 0.82 or (has_gpu_accel and offload_ratio < 0.75 and model.parameter_count_b >= 3.0):
        if has_gpu_accel and offload_ratio < 1.0:
            warnings.append(
                f"Partial GPU offload ({int(offload_ratio * 100)}% of layers) — remaining layers will run on CPU."
            )
        return "Compatible with limitations", warnings

    if headroom_ratio <= 0.62 and (not has_gpu_accel or offload_ratio >= 0.95 or model.parameter_count_b < 2.0):
        return "Excellent", warnings

    return "Recommended", warnings


def evaluate_model_compatibility(
    hw: HardwareProfile,
    model: ModelConfig,
    *,
    context_length: int | None = None,
    batch_size: int = 512,
    kv_bytes_per_elem: float = 2.0,
    installed_backends: set[str] | None = None,
    battery_saving: bool = False,
) -> ModelRecommendation:
    """Evaluate a single model configuration against detected hardware."""
    breakdown = calculate_memory_breakdown(
        hw,
        model,
        context_length=context_length,
        batch_size=batch_size,
        kv_bytes_per_elem=kv_bytes_per_elem,
    )
    has_gpu_accel = (
        hw.accelerators.cuda_available
        or hw.accelerators.rocm_available
        or hw.accelerators.metal_available
        or hw.accelerators.vulkan_available
    )
    tier, warnings = _classify_compatibility(
        hw,
        model,
        breakdown.total_model_footprint_gb,
        breakdown.effective_available_ram_gb,
        breakdown.total_ram_gb,
        breakdown.offload_ratio,
        has_gpu_accel,
    )

    if hw.power_thermal.battery_present and hw.power_thermal.power_plugged is False and model.parameter_count_b >= 7.0:
        warnings.append("Running 7B+ models on battery increases power draw significantly.")

    backend = select_best_backend(hw, model, installed_backends=installed_backends)
    threads = recommend_cpu_threads(hw, battery_saving=battery_saving)
    est_tps = estimate_tokens_per_sec(hw, model, breakdown)

    # Score (0-100) for ranking within compatible tiers
    tier_base = {
        "Excellent": 82.0,
        "Recommended": 68.0,
        "Compatible with limitations": 48.0,
        "Experimental": 26.0,
        "Insufficient resources": 5.0,
    }[tier]
    offload_bonus = breakdown.offload_ratio * 10.0
    quant_bonus = 4.0 if "Q4_K_M" in model.quantization or "Q5_K_M" in model.quantization or "4bit" in model.quantization else 2.0
    installed_bonus = 4.0 if (installed_backends and backend.lower() in {b.lower() for b in installed_backends}) else 0.0
    score = round(min(100.0, tier_base + offload_bonus + quant_bonus + installed_bonus), 1)

    offload_desc = (
        f"{breakdown.gpu_offload_layers}/{breakdown.total_layers} layers offloaded to GPU"
        if has_gpu_accel
        else "CPU-only execution"
    )
    tps_desc = (
        f" Estimated speed: {est_tps[0]}–{est_tps[1]} tok/s (heuristic estimate, not measured)."
        if est_tps is not None
        else ""
    )
    explanation = (
        f"{tier}: {model.name} ({model.quantization}) needs ~{breakdown.total_model_footprint_gb:.2f} GB "
        f"({breakdown.weight_memory_gb:.2f} GB weights + {breakdown.kv_cache_memory_gb:.2f} GB KV @ {breakdown.context_length} ctx + "
        f"{breakdown.runtime_overhead_gb:.2f} GB runtime) vs {breakdown.effective_available_ram_gb:.2f} GB effective available RAM "
        f"({breakdown.total_ram_gb:.1f} GB total). {offload_desc} via {backend}.{tps_desc}"
    )

    return ModelRecommendation(
        model=model,
        compatibility=tier,
        score=score,
        memory=breakdown,
        recommended_backend=backend,
        recommended_threads=threads,
        recommended_context=breakdown.context_length,
        recommended_batch_size=512 if not battery_saving else 256,
        estimated_tokens_per_sec=est_tps,
        performance_source="estimated",
        explanation=explanation,
        warnings=warnings,
    )


def _profile_alignment_bonus(model: ModelConfig, rec: ModelRecommendation, profile: PerformanceProfile) -> float:
    """Compute profile-specific preference adjustments."""
    bonus = 0.0
    strengths = set(model.strengths)
    modalities = set(model.modalities)

    if profile == "voice":
        return 45.0 if "audio" in modalities else -60.0
    if profile == "vision":
        return 45.0 if "vision" in modalities else -60.0
    if "audio" in modalities or "embedding" in modalities:
        # Exclude audio/embedding from text chat profiles unless specifically relevant
        if profile == "offline_research" and "embedding" in modalities:
            bonus += 5.0
        else:
            return -50.0

    if profile == "coding":
        if "coding" in strengths or "coder" in model.name.lower():
            bonus += 22.0
    elif profile == "math_reasoning":
        if "math" in strengths or "reasoning" in strengths or "deepseek-r1" in model.name.lower():
            bonus += 22.0
    elif profile == "maximum_intelligence":
        if rec.compatibility in {"Excellent", "Recommended", "Compatible with limitations"}:
            bonus += min(25.0, model.parameter_count_b * 2.2)
    elif profile == "maximum_speed":
        if rec.estimated_tokens_per_sec:
            bonus += min(25.0, rec.estimated_tokens_per_sec[0] * 0.6)
        if model.parameter_count_b <= 2.0:
            bonus += 8.0
    elif profile == "minimum_ram":
        bonus += max(0.0, 25.0 - rec.memory.total_model_footprint_gb * 6.0)
    elif profile == "battery_saving":
        if "battery_saving" in strengths or model.parameter_count_b <= 3.5:
            bonus += 18.0
        if model.parameter_count_b >= 7.0:
            bonus -= 18.0
    elif profile == "offline_research":
        if "offline_research" in strengths or model.max_context_length >= 32768:
            bonus += 16.0
    elif profile == "multilingual":
        if "multilingual" in strengths or model.family in {"Qwen2.5", "Qwen3", "Qwen3.5", "Gemma", "Llama"}:
            bonus += 18.0
    elif profile == "general":
        if "general" in strengths:
            bonus += 12.0
        # Architecture & capability sweet spot: avoid recommending tiny <1B over 1.5B-8B when both fit cleanly
        if 1.4 <= model.parameter_count_b <= 9.0 and rec.compatibility in {"Excellent", "Recommended"}:
            bonus += 6.0

    # GQA KV cache efficiency bonus for long contexts
    if model.kv_cache_mb_per_1k_ctx > 0 and model.kv_cache_mb_per_1k_ctx <= 40.0:
        bonus += 2.0

    return bonus


def recommend_models(
    hw: HardwareProfile,
    *,
    catalog: ModelCatalog | None = None,
    profile: PerformanceProfile = "general",
    installed_backends: set[str] | None = None,
    kv_bytes_per_elem: float = 2.0,
    limit: int = 15,
    include_incompatible: bool = False,
) -> list[ModelRecommendation]:
    """Recommend and rank models from the verified catalog for this hardware and profile."""
    cat = catalog or ModelCatalog()
    battery_mode = profile == "battery_saving"
    ctx_override = 2048 if profile in {"minimum_ram", "battery_saving"} else None

    scored: list[tuple[float, ModelRecommendation]] = []
    for model in cat.models:
        rec = evaluate_model_compatibility(
            hw,
            model,
            context_length=ctx_override,
            kv_bytes_per_elem=kv_bytes_per_elem,
            installed_backends=installed_backends,
            battery_saving=battery_mode,
        )
        if not include_incompatible and rec.compatibility == "Insufficient resources":
            continue
        adj = rec.score + _profile_alignment_bonus(model, rec, profile)
        # Keep display score bounded 0-100
        rec.score = round(max(0.0, min(100.0, adj)), 1)
        scored.append((adj, rec))

    scored.sort(key=lambda pair: (pair[0], -pair[1].memory.total_model_footprint_gb), reverse=True)
    return [pair[1] for pair in scored[:limit]]


def build_auto_config(
    hw: HardwareProfile,
    *,
    profile: PerformanceProfile = "general",
    catalog: ModelCatalog | None = None,
    installed_backends: set[str] | None = None,
) -> OptimalAutoConfig:
    """Produce an automatic optimal AI configuration for a given performance profile."""
    recs = recommend_models(
        hw,
        catalog=catalog,
        profile=profile,
        installed_backends=installed_backends,
        limit=6,
        include_incompatible=False,
    )
    threads = recommend_cpu_threads(hw, battery_saving=(profile == "battery_saving"))
    if not recs:
        return OptimalAutoConfig(
            profile=profile,
            primary=None,
            alternatives=[],
            memory_budget_gb=round(max(0.5, hw.memory.available_gb * 0.7), 2),
            recommended_backend="llama.cpp",
            recommended_threads=threads,
            rationale="No verified model fits safely within currently available memory. Try freeing RAM or selecting minimum_ram.",
        )

    primary = recs[0]
    budget = round(min(hw.memory.total_gb * 0.78, max(primary.memory.total_model_footprint_gb + 0.5, hw.memory.available_gb * 0.85)), 2)
    rationale = (
        f"Selected {primary.model.name} ({primary.model.quantization}) for profile '{profile}' "
        f"using {primary.recommended_backend} with {primary.recommended_context} context, "
        f"{threads} CPU threads, and {primary.memory.gpu_offload_layers}/{primary.memory.total_layers} GPU layers."
    )
    return OptimalAutoConfig(
        profile=profile,
        primary=primary,
        alternatives=recs[1:4],
        memory_budget_gb=budget,
        recommended_backend=primary.recommended_backend,
        recommended_threads=threads,
        rationale=rationale,
    )


def compare_models(
    hw: HardwareProfile,
    model_ids: list[str],
    *,
    catalog: ModelCatalog | None = None,
    context_length: int | None = None,
    installed_backends: set[str] | None = None,
) -> list[ModelRecommendation]:
    """Compare specific models side-by-side on the user's hardware."""
    cat = catalog or ModelCatalog()
    results: list[ModelRecommendation] = []
    for mid in model_ids:
        model = cat.get(mid)
        if model is None:
            continue
        results.append(
            evaluate_model_compatibility(
                hw,
                model,
                context_length=context_length,
                installed_backends=installed_backends,
            )
        )
    return results
