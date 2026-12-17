"""Evidence-based memory, KV cache, GPU offload, and heuristic speed math."""

from __future__ import annotations

import math

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.models.schemas import ModelConfig
from ramcheck.recommendation.schemas import MemoryBreakdown, MemoryValidationResult


def compute_os_reserve_gb(hw: HardwareProfile) -> float:
    """Conservative OS reservation based on platform and total RAM."""
    total_gb = hw.memory.total_gb
    system = hw.os.system.lower()
    if system == "darwin":
        base = 2.0 if total_gb <= 8.5 else 2.6
    elif system == "windows":
        base = 2.2 if total_gb <= 8.5 else 2.8
    else:
        base = 1.1 if total_gb <= 8.5 else 1.5
    return round(min(base, total_gb * 0.35), 2)


def compute_concurrent_apps_gb(hw: HardwareProfile) -> float:
    """Estimate memory occupied by non-OS active user processes from sampled processes."""
    sampled_bytes = sum(p.memory_rss_bytes for p in hw.top_processes)
    # Use whichever is larger between sampled top processes and measured used minus OS reserve, bounded cleanly
    used_gb = hw.memory.used_gb
    os_res = compute_os_reserve_gb(hw)
    inferred_apps = max(0.0, used_gb - os_res)
    sampled_gb = sampled_bytes / (1024**3)
    return round(max(sampled_gb, inferred_apps * 0.5), 2)


def compute_kv_cache_gb(
    model: ModelConfig,
    context_length: int,
    batch_size: int = 1,
    kv_bytes_per_elem: float = 2.0,
) -> float:
    """Calculate KV cache memory in GiB for given context length and batch size."""
    if model.kv_cache_mb_per_1k_ctx <= 0.0:
        return 0.0
    # kv_cache_mb_per_1k_ctx is computed at FP16 (2 bytes per element)
    scale = kv_bytes_per_elem / 2.0
    # Batch size increases prompt eval scratch & concurrent sequence KV proportionally
    seq_factor = max(1.0, 1.0 + (batch_size - 1) * 0.08)
    mb = model.kv_cache_mb_per_1k_ctx * (context_length / 1024.0) * scale * seq_factor
    return round(mb / 1024.0, 3)


def compute_runtime_overhead_gb(model: ModelConfig, context_length: int, batch_size: int) -> float:
    """Compute backend runtime, compute graph, and scratch buffer overhead in GiB."""
    base = 0.22 if model.parameter_count_b < 1.0 else (0.38 if model.parameter_count_b < 5.0 else 0.55)
    if "vision" in model.modalities:
        base += 0.35
    ctx_extra = 0.08 * max(0.0, (context_length / 8192.0) - 0.5)
    batch_extra = 0.06 * max(0, (batch_size // 512))
    return round(base + ctx_extra + batch_extra, 3)


def get_effective_vram_gb(hw: HardwareProfile) -> float | None:
    """Return usable GPU VRAM in GiB (respecting Apple Silicon unified cap and discrete VRAM)."""
    if hw.accelerators.apple_silicon_unified or hw.memory.unified_memory:
        # Metal wired allocation cap (~75% of total RAM) minus current OS/app pressure
        metal_cap = hw.memory.total_gb * 0.75
        avail_plus_reclaimable = hw.memory.available_gb + min(1.5, hw.memory.total_gb * 0.12)
        return round(max(0.5, min(metal_cap, avail_plus_reclaimable)), 2)

    discrete_vram: list[float] = []
    for gpu in hw.gpus:
        if gpu.vram_available_bytes is not None:
            discrete_vram.append(gpu.vram_available_bytes / (1024**3))
        elif gpu.vram_total_bytes is not None and not gpu.vram_shared:
            # Leave ~0.35 GiB display/driver reserve on discrete GPUs when only total is reported
            discrete_vram.append(max(0.0, (gpu.vram_total_bytes / (1024**3)) - 0.35))
    if discrete_vram:
        return round(max(discrete_vram), 2)
    return None


def calculate_memory_breakdown(
    hw: HardwareProfile,
    model: ModelConfig,
    context_length: int | None = None,
    batch_size: int = 512,
    kv_bytes_per_elem: float = 2.0,
) -> MemoryBreakdown:
    """Calculate full runtime memory and GPU layer offloading breakdown."""
    ctx = min(context_length or model.recommended_context_length, model.max_context_length)
    weight_gb = round(model.file_size_gb * 1.02, 3)
    kv_gb = compute_kv_cache_gb(model, ctx, batch_size=1, kv_bytes_per_elem=kv_bytes_per_elem)
    overhead_gb = compute_runtime_overhead_gb(model, ctx, batch_size=batch_size)
    os_reserve = compute_os_reserve_gb(hw)
    concurrent_apps = compute_concurrent_apps_gb(hw)

    total_footprint = round(weight_gb + kv_gb + overhead_gb, 3)
    total_ram = hw.memory.total_gb
    # Effective available RAM allows macOS/Linux file cache reclamation up to (total - os_reserve - 40% active apps)
    reclaimable_headroom = max(hw.memory.available_gb, total_ram - os_reserve - concurrent_apps * 0.6)
    effective_avail_ram = round(min(total_ram - os_reserve * 0.7, max(hw.memory.available_gb, reclaimable_headroom)), 2)

    effective_vram = get_effective_vram_gb(hw)
    has_gpu_accel = (
        hw.accelerators.cuda_available
        or hw.accelerators.rocm_available
        or hw.accelerators.metal_available
        or hw.accelerators.vulkan_available
    )

    offloaded_layers = 0
    if has_gpu_accel and effective_vram is not None and effective_vram > 0.4:
        usable_for_weights = max(0.0, effective_vram - kv_gb - (overhead_gb * 0.7))
        per_layer_gb = weight_gb / max(1, model.num_layers)
        if per_layer_gb > 0:
            offloaded_layers = min(model.num_layers, max(0, math.floor(usable_for_weights / per_layer_gb)))

    offload_ratio = round(offloaded_layers / max(1, model.num_layers), 3)
    kv_prec = "FP16" if kv_bytes_per_elem >= 2.0 else ("Q8_0" if kv_bytes_per_elem >= 1.0 else "Q4_0")
    uncertainty_gb = round(max(0.15, total_footprint * 0.07 + 0.12), 2)
    disk_req_gb = round(model.file_size_gb * 1.15, 2)
    ratio = total_footprint / max(0.25, effective_avail_ram)
    pressure_lbl: str = (
        "critical" if ratio > 1.05 else ("high" if ratio > 0.82 else ("moderate" if ratio > 0.62 else "normal"))
    )

    return MemoryBreakdown(
        weight_memory_gb=weight_gb,
        kv_cache_memory_gb=kv_gb,
        runtime_overhead_gb=overhead_gb,
        os_reserve_gb=os_reserve,
        concurrent_apps_gb=concurrent_apps,
        total_model_footprint_gb=total_footprint,
        estimated_ram_uncertainty_gb=uncertainty_gb,
        disk_required_gb=disk_req_gb,
        memory_pressure_label=pressure_lbl,  # type: ignore[arg-type]
        effective_available_ram_gb=effective_avail_ram,
        total_ram_gb=total_ram,
        effective_vram_gb=effective_vram,
        unified_memory=hw.memory.unified_memory,
        gpu_offload_layers=offloaded_layers,
        total_layers=model.num_layers,
        offload_ratio=offload_ratio,
        context_length=ctx,
        batch_size=batch_size,
        kv_precision=kv_prec,
    )


def validate_memory_prediction(
    predicted_footprint_gb: float,
    measured_peak_ram_gb: float,
    baseline_ram_gb: float,
    uncertainty_gb: float = 0.35,
) -> MemoryValidationResult:
    """Validate predicted model RAM footprint against measured delta RAM from a real run."""
    measured_delta = round(max(0.0, measured_peak_ram_gb - baseline_ram_gb), 3)
    abs_err = round(abs(predicted_footprint_gb - measured_delta), 3)
    denom = max(0.25, measured_delta if measured_delta > 0 else predicted_footprint_gb)
    rel_err = round((abs_err / denom) * 100.0, 2)
    return MemoryValidationResult(
        predicted_footprint_gb=round(predicted_footprint_gb, 3),
        measured_delta_ram_gb=measured_delta,
        absolute_error_gb=abs_err,
        relative_error_percent=rel_err,
        within_uncertainty_band=abs_err <= max(0.25, uncertainty_gb),
    )


def estimate_tokens_per_sec(
    hw: HardwareProfile,
    model: ModelConfig,
    breakdown: MemoryBreakdown,
) -> tuple[float, float] | None:
    """Return a conservative *estimated* tok/s range (never presented as measured).

    Based on memory bandwidth tiers (GPU/Metal/CPU) and model footprint.
    Returns None for non-generative embedding models.
    """
    if "embedding" in model.modalities or "audio" in model.modalities:
        return None

    size_gb = max(0.25, breakdown.weight_memory_gb)
    # Approximate sustainable memory bandwidth in GB/s by hardware tier
    if hw.accelerators.cuda_available and breakdown.offload_ratio >= 0.95:
        bw_gb_s = 320.0
    elif hw.accelerators.rocm_available and breakdown.offload_ratio >= 0.95:
        bw_gb_s = 260.0
    elif hw.accelerators.apple_silicon_unified and hw.accelerators.metal_available and breakdown.offload_ratio >= 0.95:
        cpu_name = hw.cpu.model_name.lower()
        if "ultra" in cpu_name:
            bw_gb_s = 500.0
        elif "max" in cpu_name:
            bw_gb_s = 280.0
        elif "pro" in cpu_name:
            bw_gb_s = 140.0
        else:
            bw_gb_s = 55.0  # M1/M2/M3/M4 base unified memory (~68-100 GB/s theoretical, ~55 GB/s sustained)
    elif breakdown.offload_ratio >= 0.5:
        bw_gb_s = 32.0  # Partial PCIe / hybrid CPU+GPU bottleneck
    else:
        # Pure CPU inference
        bw_gb_s = 24.0 if ("AVX2" in hw.cpu.instructions or "NEON" in hw.cpu.instructions) else 12.0

    # Effective utilization efficiency ~0.65-0.85 depending on footprint vs available RAM
    if breakdown.total_model_footprint_gb > breakdown.effective_available_ram_gb:
        # Swapping penalty
        eff_low, eff_high = 0.08, 0.20
    else:
        eff_low, eff_high = 0.55, 0.80

    low = round(max(0.5, (bw_gb_s / size_gb) * eff_low), 1)
    high = round(max(low + 0.5, (bw_gb_s / size_gb) * eff_high), 1)
    return (low, high)
