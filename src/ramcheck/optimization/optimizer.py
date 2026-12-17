"""Safe, reversible hardware optimization engine."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.registry import BackendRegistry
from ramcheck.models.catalog import ModelCatalog
from ramcheck.models.schemas import ModelConfig
from ramcheck.monitoring.monitor import ResourceMonitor, ResourceSnapshot
from ramcheck.recommendation.engine import (
    evaluate_model_compatibility,
    recommend_cpu_threads,
    recommend_models,
)

OptimizationProfile = Literal["beginner", "balanced", "maximum_performance", "ultra_low_memory"]


class OptimizationAction(BaseModel):
    """A single safe, reversible optimization recommendation."""

    category: Literal[
        "adaptive_context",
        "cpu_threads",
        "gpu_offload",
        "kv_precision",
        "model_selection",
        "model_unload",
        "background_workload",
        "thermal",
        "battery",
        "low_memory",
        "memory_reserve",
    ]
    title: str
    description: str
    suggested_value: str
    impact: Literal["high", "medium", "low"]
    reversible: bool = True
    requires_user_approval: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class OptimizationPlan(BaseModel):
    """Comprehensive hardware optimization report without side effects."""

    profile: OptimizationProfile = "balanced"
    hardware_summary: str
    memory_pressure_level: Literal["normal", "moderate", "high", "critical"]
    recommended_context_length: int
    recommended_threads: int
    recommended_gpu_layers: int | None = None
    recommended_batch_size: int
    recommended_quantization: str = "Q4_K_M"
    recommended_kv_precision: Literal["FP16", "Q8_0", "Q4_0"] = "FP16"
    recommended_backend: str = "llama.cpp"
    recommended_memory_reserve_gb: float = 2.0
    recommended_model_id: str | None = None
    actions: list[OptimizationAction] = Field(default_factory=list)
    background_heavy_processes: list[str] = Field(default_factory=list)


def _classify_memory_pressure(hw: HardwareProfile, snap: ResourceSnapshot) -> Literal["normal", "moderate", "high", "critical"]:
    if snap.ram_percent_used >= 92.0 or snap.ram_available_gb < 0.8:
        return "critical"
    if snap.ram_percent_used >= 82.0 or snap.ram_available_gb < 1.8:
        return "high"
    if snap.ram_percent_used >= 68.0 or hw.memory.swap_used_bytes > 2 * 1024**3:
        return "moderate"
    return "normal"


def generate_optimization_plan(
    hw: HardwareProfile,
    *,
    target_model: ModelConfig | None = None,
    requested_context: int = 8192,
    profile: OptimizationProfile = "balanced",
    monitor: ResourceMonitor | None = None,
    registry: BackendRegistry | None = None,
    catalog: ModelCatalog | None = None,
) -> OptimizationPlan:
    """Analyze hardware, background workloads, power/thermals, and target model to produce safe optimizations.

    Never kills processes, modifies OS settings, or installs software.
    """
    mon = monitor or ResourceMonitor()
    snap = mon.sample(check_gpu=hw.accelerators.cuda_available)
    pressure = _classify_memory_pressure(hw, snap)
    actions: list[OptimizationAction] = []

    on_battery = hw.power_thermal.battery_present is True and hw.power_thermal.power_plugged is False
    rec_threads = recommend_cpu_threads(hw, battery_saving=(on_battery or profile == "ultra_low_memory"))
    rec_batch = 256 if (on_battery or pressure in {"high", "critical"} or profile == "ultra_low_memory") else 512
    if profile == "maximum_performance" and not on_battery:
        rec_batch = 1024

    rec_quant = "Q3_K_M" if profile == "ultra_low_memory" else ("Q5_K_M" if profile == "maximum_performance" and hw.memory.total_gb >= 16.0 else "Q4_K_M")
    kv_precision: Literal["FP16", "Q8_0", "Q4_0"] = "FP16"
    if profile == "ultra_low_memory" or pressure == "critical":
        kv_precision = "Q4_0"
    elif pressure == "high" or (profile == "balanced" and hw.memory.total_gb <= 8.5):
        kv_precision = "Q8_0"

    from ramcheck.recommendation.memory_math import compute_os_reserve_gb

    mem_reserve = compute_os_reserve_gb(hw)
    reg = registry or BackendRegistry()
    installed_names = reg.installed_names(hw)
    rec_backend = (
        "MLX-LM"
        if hw.accelerators.apple_silicon_unified and "MLX-LM" in installed_names
        else ("Ollama" if "Ollama" in installed_names else ("llama.cpp" if "llama.cpp" in installed_names else "llama.cpp"))
    )

    cat = catalog or ModelCatalog()
    rec_profile = {
        "beginner": "general",
        "balanced": "general",
        "maximum_performance": "maximum_intelligence",
        "ultra_low_memory": "minimum_ram",
    }[profile]
    top_recs = recommend_models(hw, catalog=cat, profile=rec_profile, installed_backends=installed_names, limit=1)  # type: ignore[arg-type]
    rec_model_id = top_recs[0].model.id if top_recs else None

    # 1. CPU thread optimization
    actions.append(
        OptimizationAction(
            category="cpu_threads",
            title="Set CPU inference threads to physical/performance cores",
            description=(
                f"Use {rec_threads} threads instead of all {hw.cpu.logical_cores or rec_threads} logical threads "
                "to avoid SMT contention and reduce memory bandwidth thrashing."
            ),
            suggested_value=f"{rec_threads} threads",
            impact="medium",
            metadata={"threads": rec_threads},
        )
    )

    # 2. Adaptive context length & KV cache precision
    adaptive_ctx = requested_context
    if profile == "ultra_low_memory":
        adaptive_ctx = min(requested_context, 2048)
    elif pressure == "critical":
        adaptive_ctx = min(requested_context, 2048)
    elif pressure == "high":
        adaptive_ctx = min(requested_context, 4096)

    if kv_precision != "FP16":
        actions.append(
            OptimizationAction(
                category="kv_precision",
                title=f"Quantize KV cache to {kv_precision} to cut context memory",
                description=(
                    f"Using {kv_precision} KV cache reduces context memory by ~{'75%' if kv_precision == 'Q4_0' else '50%'} "
                    f"while preserving model weights."
                ),
                suggested_value=kv_precision,
                impact="high",
                metadata={"kv_precision": kv_precision},
            )
        )

    actions.append(
        OptimizationAction(
            category="memory_reserve",
            title="Reserve OS & desktop memory headroom",
            description=f"Keep ~{mem_reserve:.2f} GB reserved for {hw.os.system} stability.",
            suggested_value=f"{mem_reserve:.2f} GB reserve",
            impact="medium",
            metadata={"reserve_gb": mem_reserve},
        )
    )

    if target_model is not None:
        adaptive_ctx = min(adaptive_ctx, target_model.max_context_length)
        rec = evaluate_model_compatibility(hw, target_model, context_length=adaptive_ctx, batch_size=rec_batch)
        gpu_layers: int | None = rec.memory.gpu_offload_layers

        if adaptive_ctx < requested_context:
            actions.append(
                OptimizationAction(
                    category="adaptive_context",
                    title="Reduce context window to prevent memory swapping",
                    description=(
                        f"Lowering context from {requested_context} to {adaptive_ctx} tokens keeps KV cache at "
                        f"{rec.memory.kv_cache_memory_gb:.2f} GB under {pressure} memory pressure."
                    ),
                    suggested_value=f"{adaptive_ctx} tokens",
                    impact="high",
                    metadata={"context_length": adaptive_ctx},
                )
            )

        actions.append(
            OptimizationAction(
                category="gpu_offload",
                title="Dynamic GPU layer offloading",
                description=(
                    f"Offload {rec.memory.gpu_offload_layers} of {rec.memory.total_layers} layers "
                    f"({int(rec.memory.offload_ratio * 100)}%) based on current VRAM/unified headroom."
                ),
                suggested_value=f"{rec.memory.gpu_offload_layers}/{rec.memory.total_layers} layers",
                impact="high",
                metadata={"gpu_layers": rec.memory.gpu_offload_layers},
            )
        )

        if rec.compatibility in {"Experimental", "Insufficient resources"}:
            cat = catalog or ModelCatalog()
            smaller = [
                r
                for r in recommend_models(hw, catalog=cat, profile="minimum_ram", limit=3)
                if r.compatibility in {"Excellent", "Recommended"}
            ]
            if smaller:
                alt = smaller[0]
                actions.append(
                    OptimizationAction(
                        category="model_selection",
                        title="Switch to memory-safe model alternative",
                        description=(
                            f"{target_model.name} ({target_model.quantization}) is '{rec.compatibility}' on current RAM. "
                            f"Consider {alt.model.name} ({alt.model.quantization}, ~{alt.memory.total_model_footprint_gb:.2f} GB)."
                        ),
                        suggested_value=alt.model.id,
                        impact="high",
                        metadata={"model_id": alt.model.id},
                    )
                )
    else:
        gpu_layers = None
        if pressure in {"high", "critical"}:
            actions.append(
                OptimizationAction(
                    category="adaptive_context",
                    title="Cap default context window under memory pressure",
                    description=f"Use {adaptive_ctx} tokens until more RAM is available.",
                    suggested_value=f"{adaptive_ctx} tokens",
                    impact="high",
                    metadata={"context_length": adaptive_ctx},
                )
            )

    # 3. Low-memory warnings & background workload detection (read-only advisory)
    heavy_procs = [
        f"{p.name} ({p.memory_mb:.0f} MB)"
        for p in snap.top_processes
        if p.memory_rss_bytes >= 200 * 1024 * 1024
    ]
    if pressure in {"high", "critical"}:
        actions.append(
            OptimizationAction(
                category="low_memory",
                title="Low available memory detected",
                description=(
                    f"Only {snap.ram_available_gb:.2f} GB RAM free ({snap.ram_percent_used:.1f}% used). "
                    "Close unused apps or select a Q4_K_M / sub-3B model."
                ),
                suggested_value="Free >= 2.0 GB RAM before large runs",
                impact="high",
            )
        )
    if heavy_procs and pressure in {"moderate", "high", "critical"}:
        actions.append(
            OptimizationAction(
                category="background_workload",
                title="Heavy background memory consumers detected (user action optional)",
                description=(
                    "High-RAM processes currently running: " + ", ".join(heavy_procs[:5]) + ". "
                    "RAMCheck AI will never terminate processes automatically; close unneeded tabs/apps manually if desired."
                ),
                suggested_value="Review top memory consumers",
                impact="medium",
                metadata={"processes": heavy_procs[:5]},
            )
        )

    # 4. Model unloading recommendation if Ollama is running
    ollama_status = reg.get("Ollama")
    if ollama_status is not None and pressure in {"high", "critical"}:
        st = ollama_status.detect(hw)
        if st.available_now and st.local_models:
            actions.append(
                OptimizationAction(
                    category="model_unload",
                    title="Unload idle Ollama models from memory (requires approval)",
                    description="Ollama daemon is active. Unloading idle models with `keep_alive=0` can reclaim gigabytes of RAM.",
                    suggested_value="Unload idle Ollama models",
                    impact="high",
                    metadata={"backend": "Ollama", "models": st.local_models},
                )
            )

    # 5. Battery-aware recommendations
    if on_battery:
        pct_str = f"{hw.power_thermal.battery_percent:.0f}%" if hw.power_thermal.battery_percent is not None else "battery"
        actions.append(
            OptimizationAction(
                category="battery",
                title="Battery-saving inference profile recommended",
                description=(
                    f"System is running on {pct_str}. Cap CPU threads to {rec_threads}, reduce batch size to {rec_batch}, "
                    "and prefer <=3B quantized models to maximize battery life."
                ),
                suggested_value=f"threads={rec_threads}, batch={rec_batch}",
                impact="medium",
            )
        )

    # 6. Thermal monitoring
    temps = hw.power_thermal.temperatures_celsius
    hot_sensors = {k: v for k, v in temps.items() if v >= 85.0}
    if hot_sensors:
        actions.append(
            OptimizationAction(
                category="thermal",
                title="Elevated temperature detected",
                description=f"Thermal sensors >= 85°C: {hot_sensors}. Reduce batch size or pause heavy benchmarks to avoid throttling.",
                suggested_value="Pause sustained workloads / reduce batch size",
                impact="high",
                metadata={"sensors": hot_sensors},
            )
        )

    return OptimizationPlan(
        profile=profile,
        hardware_summary=f"{hw.cpu.model_name} | {hw.memory.total_gb:.1f} GB RAM ({snap.ram_available_gb:.2f} GB free)",
        memory_pressure_level=pressure,
        recommended_context_length=adaptive_ctx,
        recommended_threads=rec_threads,
        recommended_gpu_layers=gpu_layers,
        recommended_batch_size=rec_batch,
        recommended_quantization=rec_quant,
        recommended_kv_precision=kv_precision,
        recommended_backend=rec_backend,
        recommended_memory_reserve_gb=mem_reserve,
        recommended_model_id=rec_model_id,
        actions=actions,
        background_heavy_processes=heavy_procs,
    )


def adjust_plan_for_ram_change(
    hw: HardwareProfile,
    new_available_gb: float,
    *,
    target_model: ModelConfig | None = None,
    requested_context: int = 8192,
    profile: OptimizationProfile = "balanced",
) -> OptimizationPlan:
    """Recalculate optimization recommendations dynamically when available RAM changes."""
    updated_mem = hw.memory.model_copy(
        update={
            "available_bytes": int(max(0.1, new_available_gb) * (1024**3)),
            "used_bytes": int(max(0.0, hw.memory.total_gb - new_available_gb) * (1024**3)),
            "percent_used": round(min(99.5, max(1.0, ((hw.memory.total_gb - new_available_gb) / max(0.5, hw.memory.total_gb)) * 100.0)), 1),
        }
    )
    updated_hw = hw.model_copy(update={"memory": updated_mem})
    # Pass a monitor whose sample reflects the updated memory profile
    snap = ResourceSnapshot(
        ram_total_gb=updated_hw.memory.total_gb,
        ram_available_gb=round(new_available_gb, 2),
        ram_used_gb=round(max(0.0, updated_hw.memory.total_gb - new_available_gb), 2),
        ram_percent_used=updated_hw.memory.percent_used,
        swap_used_gb=round(updated_hw.memory.swap_used_bytes / (1024**3), 2),
        cpu_percent=0.0,
        top_processes=updated_hw.top_processes,
    )

    class _StaticMonitor(ResourceMonitor):
        def sample(self, *, check_gpu: bool = False, top_processes_limit: int = 5) -> ResourceSnapshot:
            _ = (check_gpu, top_processes_limit)
            return snap

    return generate_optimization_plan(
        updated_hw,
        target_model=target_model,
        requested_context=requested_context,
        profile=profile,
        monitor=_StaticMonitor(),
    )


def execute_approved_unload(backend_name: str, model_identifier: str, *, user_approved: bool) -> tuple[bool, str]:
    """Unload a model ONLY when `user_approved=True`."""
    if not user_approved:
        return False, "Action cancelled: explicit user approval is required before unloading models."
    reg = BackendRegistry()
    adapter = reg.get(backend_name)
    if adapter is None:
        return False, f"Unknown backend: {backend_name}"
    return adapter.unload_model(model_identifier)
