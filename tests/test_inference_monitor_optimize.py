"""Tests for inference backend adapters, resource monitoring, and hardware optimizer."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from ramcheck.cli.app import app
from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    PowerThermalInfo,
    ProcessSample,
    StorageInfo,
)
from ramcheck.inference import BackendRegistry, InferenceRequest
from ramcheck.models import ModelCatalog
from ramcheck.monitoring import ResourceMonitor
from ramcheck.optimization import execute_approved_unload, generate_optimization_plan

runner = CliRunner()


def _sample_hw(*, total_gb: float = 8.0, avail_gb: float = 1.0, on_battery: bool = False) -> HardwareProfile:
    return HardwareProfile(
        os=OSInfo(system="Darwin", release="25.0", version="test", machine="arm64", platform_str="macOS"),
        cpu=CPUInfo(
            manufacturer="Apple",
            model_name="Apple M1",
            architecture="arm64",
            physical_cores=8,
            logical_cores=8,
            instructions=["NEON", "FP16"],
        ),
        memory=MemoryInfo(
            total_bytes=int(total_gb * 1024**3),
            available_bytes=int(avail_gb * 1024**3),
            used_bytes=int((total_gb - avail_gb) * 1024**3),
            percent_used=round(((total_gb - avail_gb) / total_gb) * 100.0, 1),
            unified_memory=True,
            unified_memory_bytes=int(total_gb * 1024**3),
        ),
        accelerators=AcceleratorsInfo(metal_available=True, apple_silicon_unified=True),
        storage=StorageInfo(path="/", total_bytes=256 * 1024**3, free_bytes=50 * 1024**3, used_bytes=206 * 1024**3),
        power_thermal=PowerThermalInfo(
            battery_present=True,
            battery_percent=42.0,
            power_plugged=not on_battery,
            temperatures_celsius={"CPU Die": 88.5} if on_battery else {},
        ),
        top_processes=[
            ProcessSample(pid=101, name="Google Chrome", memory_rss_bytes=900 * 1024 * 1024, cpu_percent=12.0),
        ],
    )


def test_backend_registry_detects_all_8_backends() -> None:
    hw = _sample_hw(avail_gb=4.0)
    reg = BackendRegistry()
    statuses = reg.detect_all(hw)
    names = {s.name for s in statuses}
    assert names == {
        "llama.cpp",
        "Ollama",
        "MLX-LM",
        "HuggingFace",
        "ONNX Runtime",
        "OpenVINO",
        "BitNet",
        "whisper.cpp",
    }


def test_missing_backend_or_missing_file_fails_gracefully() -> None:
    hw = _sample_hw(avail_gb=4.0)
    reg = BackendRegistry()
    llama = reg.get("llama.cpp")
    assert llama is not None
    res = llama.run_inference(InferenceRequest(model_identifier="/nonexistent/model.gguf", prompt="hi"), hw)
    assert res.success is False
    assert res.error


def test_resource_monitor_records_history_and_emits_alerts() -> None:
    mon = ResourceMonitor(history_size=10, warning_ram_percent=1.0, min_safe_available_gb=9999.0)
    snap = mon.sample(check_gpu=False)
    assert snap.ram_total_gb > 0
    assert len(mon.history) == 1
    assert len(snap.alerts) >= 1


def test_optimizer_produces_safe_reversible_actions_without_side_effects() -> None:
    hw = _sample_hw(total_gb=8.0, avail_gb=0.9, on_battery=True)
    cat = ModelCatalog(include_custom=False)
    big_model = cat.get("qwen2.5-14b-instruct-q4_k_m")
    assert big_model is not None

    plan = generate_optimization_plan(hw, target_model=big_model, requested_context=8192, catalog=cat)
    categories = {a.category for a in plan.actions}
    assert "cpu_threads" in categories
    assert "adaptive_context" in categories
    assert "model_selection" in categories
    assert "battery" in categories
    assert "thermal" in categories
    assert all(a.reversible for a in plan.actions)
    assert all(a.requires_user_approval for a in plan.actions)

    ok, msg = execute_approved_unload("Ollama", "qwen2.5:3b", user_approved=False)
    assert ok is False
    assert "approval" in msg.lower()


def test_cli_backends_monitor_optimize() -> None:
    res_b = runner.invoke(app, ["backends", "--json"])
    assert res_b.exit_code == 0
    assert len(json.loads(res_b.stdout)) == 8

    res_m = runner.invoke(app, ["monitor", "--samples", "1", "--json"])
    assert res_m.exit_code == 0
    assert len(json.loads(res_m.stdout)) == 1

    res_o = runner.invoke(app, ["optimize", "--model", "qwen2.5-3b-instruct-q4_k_m", "--json"])
    assert res_o.exit_code == 0
    plan = json.loads(res_o.stdout)
    assert "actions" in plan
