"""Property-based invariant tests for memory math, recommendation, optimization, and training."""

from __future__ import annotations

import random

from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    GPUDevice,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    StorageInfo,
)
from ramcheck.models import ModelCatalog
from ramcheck.optimization import adjust_plan_for_ram_change
from ramcheck.recommendation import (
    calculate_memory_breakdown,
    evaluate_model_compatibility,
    validate_memory_prediction,
)
from ramcheck.training import TrainingConfigRequest, estimate_training_memory


def _rand_hw(rng: random.Random) -> HardwareProfile:
    total_gb = rng.choice([4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
    avail_gb = round(rng.uniform(0.8, total_gb * 0.85), 2)
    unified = rng.choice([True, False])
    cuda = (not unified) and rng.choice([True, False])
    vram_gb = rng.choice([4.0, 8.0, 12.0, 24.0]) if cuda else None

    gpus = []
    if unified:
        gpus.append(GPUDevice(name="Apple GPU", manufacturer="Apple", vram_total_bytes=int(total_gb * 0.75 * 1024**3), vram_shared=True, backend_support=["Metal"]))
    elif cuda and vram_gb is not None:
        gpus.append(GPUDevice(name="NVIDIA GPU", manufacturer="NVIDIA", vram_total_bytes=int(vram_gb * 1024**3), vram_available_bytes=int((vram_gb - 0.3) * 1024**3), vram_shared=False, backend_support=["CUDA"]))

    return HardwareProfile(
        os=OSInfo(system="Darwin" if unified else "Linux", release="1.0", version="1.0", machine="arm64" if unified else "x86_64", platform_str="test"),
        cpu=CPUInfo(manufacturer="Apple" if unified else "AMD", model_name="Test CPU", architecture="arm64", physical_cores=rng.choice([4, 8, 16]), logical_cores=16, instructions=["NEON", "AVX2"]),
        memory=MemoryInfo(
            total_bytes=int(total_gb * 1024**3),
            available_bytes=int(avail_gb * 1024**3),
            used_bytes=int((total_gb - avail_gb) * 1024**3),
            percent_used=round(((total_gb - avail_gb) / total_gb) * 100, 1),
            unified_memory=unified,
        ),
        gpus=gpus,
        accelerators=AcceleratorsInfo(cuda_available=cuda, metal_available=unified, apple_silicon_unified=unified),
        storage=StorageInfo(path="/", total_bytes=512 * 1024**3, free_bytes=120 * 1024**3, used_bytes=392 * 1024**3),
    )


def test_memory_and_recommendation_mathematical_invariants() -> None:
    rng = random.Random(20261215)
    cat = ModelCatalog(include_custom=False)
    text_models = [m for m in cat.models if "text" in m.modalities and m.kv_cache_mb_per_1k_ctx > 0]

    for _ in range(40):
        hw = _rand_hw(rng)
        model = rng.choice(text_models)
        ctx_low = 1024
        ctx_high = min(model.max_context_length, 8192)
        if ctx_high <= ctx_low:
            continue

        bd_low = calculate_memory_breakdown(hw, model, context_length=ctx_low, kv_bytes_per_elem=2.0)
        bd_high = calculate_memory_breakdown(hw, model, context_length=ctx_high, kv_bytes_per_elem=2.0)
        bd_q8 = calculate_memory_breakdown(hw, model, context_length=ctx_high, kv_bytes_per_elem=1.0)
        bd_q4 = calculate_memory_breakdown(hw, model, context_length=ctx_high, kv_bytes_per_elem=0.5)

        # Invariant 1: KV cache scales monotonically with context and precision
        assert bd_high.kv_cache_memory_gb >= bd_low.kv_cache_memory_gb
        assert bd_high.kv_cache_memory_gb >= bd_q8.kv_cache_memory_gb >= bd_q4.kv_cache_memory_gb

        # Invariant 2: Total footprint equals sum of components
        expected_sum = round(bd_high.weight_memory_gb + bd_high.kv_cache_memory_gb + bd_high.runtime_overhead_gb, 3)
        assert abs(bd_high.total_model_footprint_gb - expected_sum) <= 0.002

        # Invariant 3: Offload bounds & recommendation score bounds
        assert 0 <= bd_high.gpu_offload_layers <= bd_high.total_layers
        assert 0.0 <= bd_high.offload_ratio <= 1.0
        rec = evaluate_model_compatibility(hw, model, context_length=ctx_high)
        assert 0.0 <= rec.score <= 100.0


def test_optimizer_adapts_monotonically_when_ram_drops() -> None:
    rng = random.Random(42)
    hw = _rand_hw(rng).model_copy(
        update={"memory": MemoryInfo(total_bytes=16 * 1024**3, available_bytes=12 * 1024**3, used_bytes=4 * 1024**3, percent_used=25.0)}
    )
    cat = ModelCatalog(include_custom=False)
    m = cat.get("qwen2.5-7b-instruct-q4_k_m")
    assert m is not None

    plan_plenty = adjust_plan_for_ram_change(hw, 12.0, target_model=m, requested_context=8192)
    plan_tight = adjust_plan_for_ram_change(hw, 1.0, target_model=m, requested_context=8192)
    assert plan_tight.recommended_context_length <= plan_plenty.recommended_context_length
    assert all(a.reversible and a.requires_user_approval for a in plan_tight.actions)


def test_training_memory_and_prediction_validation_invariants() -> None:
    req_base = TrainingConfigRequest(parameter_count_b=7.0, method="QLoRA", precision="4bit", lora_rank=8)
    req_r64 = req_base.model_copy(update={"lora_rank": 64})
    req_distill = req_base.model_copy(update={"method": "Distillation", "teacher_parameter_count_b": 14.0})
    req_unsloth = req_base.model_copy(update={"method": "Unsloth"})

    m_base = estimate_training_memory(req_base)
    m_r64 = estimate_training_memory(req_r64)
    m_distill = estimate_training_memory(req_distill)
    m_unsloth = estimate_training_memory(req_unsloth)

    assert m_r64.trainable_params_millions > m_base.trainable_params_millions
    assert m_distill.total_estimated_memory_gb > m_base.total_estimated_memory_gb
    assert m_unsloth.activations_gb <= m_base.activations_gb

    val = validate_memory_prediction(predicted_footprint_gb=2.45, measured_peak_ram_gb=6.40, baseline_ram_gb=4.05, uncertainty_gb=0.35)
    assert val.measured_delta_ram_gb == 2.35
    assert val.absolute_error_gb == 0.10
    assert val.within_uncertainty_band is True
