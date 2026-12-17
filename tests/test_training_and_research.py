"""Tests for Training Compatibility Studio and Scientific Research Mode."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from ramcheck.benchmarking.schemas import (
    BenchmarkConfig,
    BenchmarkReport,
    BenchmarkWorkload,
    WorkloadRunResult,
)
from ramcheck.cli.app import app
from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    GPUDevice,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    StorageInfo,
)
from ramcheck.research import (
    export_research_csv,
    export_research_json,
    extract_observations,
    generate_svg_bar_chart,
    generate_technical_report,
)
from ramcheck.training import (
    TrainingConfigRequest,
    estimate_colab_compute_units,
    estimate_training_memory,
    evaluate_training_compatibility,
    export_colab_notebook,
    export_training_config_json,
)

runner = CliRunner()


def _hw(total_gb: float = 8.0, avail_gb: float = 4.5, cuda: bool = False, vram_gb: float = 0.0) -> HardwareProfile:
    gpus = []
    if cuda and vram_gb > 0:
        gpus.append(
            GPUDevice(
                name="NVIDIA RTX 4090",
                manufacturer="NVIDIA",
                vram_total_bytes=int(vram_gb * 1024**3),
                vram_available_bytes=int((vram_gb - 0.5) * 1024**3),
                vram_shared=False,
                backend_support=["CUDA"],
            )
        )
    return HardwareProfile(
        os=OSInfo(system="Linux" if cuda else "Darwin", release="1.0", version="1.0", machine="x86_64" if cuda else "arm64", platform_str="test"),
        cpu=CPUInfo(manufacturer="AMD" if cuda else "Apple", model_name="Test CPU", architecture="arm64", physical_cores=8, logical_cores=8),
        memory=MemoryInfo(
            total_bytes=int(total_gb * 1024**3),
            available_bytes=int(avail_gb * 1024**3),
            used_bytes=int((total_gb - avail_gb) * 1024**3),
            percent_used=45.0,
            unified_memory=not cuda,
        ),
        gpus=gpus,
        accelerators=AcceleratorsInfo(cuda_available=cuda, metal_available=not cuda, apple_silicon_unified=not cuda),
        storage=StorageInfo(path="/", total_bytes=256 * 1024**3, free_bytes=100 * 1024**3, used_bytes=156 * 1024**3),
    )


def test_training_estimator_does_not_rely_on_ram_alone_and_exports_notebook(tmp_path: Path) -> None:
    # Even with 32GB system RAM, SFT of a 14B model on CPU-only/no-CUDA cannot be guaranteed locally
    hw_8gb_mac = _hw(total_gb=8.0, avail_gb=4.0, cuda=False)
    hw_24gb_cuda = _hw(total_gb=64.0, avail_gb=48.0, cuda=True, vram_gb=24.0)

    sft_14b = TrainingConfigRequest(
        model_name="Qwen2.5-14B-Instruct",
        parameter_count_b=14.77,
        method="SFT",
        precision="bf16",
        sequence_length=2048,
        micro_batch_size=1,
    )
    rep_mac = evaluate_training_compatibility(hw_8gb_mac, sft_14b)
    assert rep_mac.recommend_cloud is True
    assert rep_mac.cuda_training_supported is False

    qlora_7b = TrainingConfigRequest(
        model_name="Qwen2.5-7B-Instruct",
        parameter_count_b=7.62,
        method="QLoRA",
        precision="4bit",
        lora_rank=16,
        sequence_length=2048,
        gradient_checkpointing=True,
    )
    mem_ckpt = estimate_training_memory(qlora_7b)
    qlora_no_ckpt = qlora_7b.model_copy(update={"gradient_checkpointing": False})
    mem_no_ckpt = estimate_training_memory(qlora_no_ckpt)
    assert mem_ckpt.activations_gb < mem_no_ckpt.activations_gb

    rep_cuda = evaluate_training_compatibility(hw_24gb_cuda, qlora_7b)
    assert rep_cuda.cuda_training_supported is True
    assert rep_cuda.verdict == "Feasible locally"

    colab = estimate_colab_compute_units(qlora_7b, dataset_examples=2000, epochs=2, gpu_tier="T4 (16 GB)", custom_rate_per_hour=2.5)
    assert colab.rate_units_per_hour == 2.5
    assert colab.estimated_compute_units > 0

    cfg_path = export_training_config_json(qlora_7b, tmp_path / "train_cfg.json")
    assert cfg_path.is_file()
    nb_path = export_colab_notebook(qlora_7b, tmp_path / "train.ipynb")
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert len(nb_data["cells"]) >= 12
    joined = "\n".join("".join(c["source"]) for c in nb_data["cells"])
    for section in ("GPU Detection", "Dataset Preparation", "Baseline Evaluation", "Checkpoint Management", "Adapter Export", "GGUF Conversion"):
        assert section in joined


def test_research_mode_exports_measured_csv_json_svg_and_report(tmp_path: Path) -> None:
    wl = BenchmarkWorkload(name="w1", category="throughput", prompt="hi")
    cfg = BenchmarkConfig(backend="Ollama", model_identifier="qwen2.5:3b", workloads=[wl], context_length=4096)
    rep = BenchmarkReport(
        run_id="bench-test1",
        config_hash=cfg.compute_hash(),
        config=cfg,
        hardware_snapshot={"cpu": {"model_name": "Apple M1"}, "memory": {"total_bytes": 8 * 1024**3}},
        runs=[
            WorkloadRunResult(
                workload_name="w1",
                category="throughput",
                repetition=1,
                success=True,
                tokens_per_second=42.5,
                peak_ram_gb=5.4,
            )
        ],
        summary={
            "avg_tokens_per_second": 42.5,
            "avg_ttft_seconds": 0.15,
            "peak_ram_gb": 5.4,
            "instruction_accuracy": 1.0,
        },
    )

    obs = extract_observations([rep])
    assert len(obs) == 1
    assert obs[0].avg_tokens_per_second == 42.5

    csv_p = export_research_csv([rep], tmp_path / "obs.csv")
    with csv_p.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["run_id"] == "bench-test1"

    json_p = export_research_json([rep], tmp_path / "obs.json")
    jdata = json.loads(json_p.read_text(encoding="utf-8"))
    assert jdata["data_source"] == "measured_only"
    assert jdata["experiment_count"] == 1

    svg = generate_svg_bar_chart(obs)
    assert "<svg" in svg and "42.50" in svg

    md = generate_technical_report([rep])
    assert "Experimental Methodology" in md
    assert "Scientific Limitations" in md
    assert "bench-test1" in md


def test_cli_train_estimate_and_export(tmp_path: Path) -> None:
    nb_out = tmp_path / "cli_train.ipynb"
    res_t = runner.invoke(
        app,
        ["train-estimate", "--params-b", "3.1", "--export-notebook", str(nb_out), "--json"],
    )
    assert res_t.exit_code == 0
    data = json.loads(res_t.stdout)
    assert "training_compatibility" in data
    assert "colab_estimate" in data
    assert nb_out.is_file()

    hw_out = tmp_path / "hw.json"
    res_e = runner.invoke(app, ["export", "--format", "hardware-json", "--output", str(hw_out)])
    assert res_e.exit_code == 0
    assert hw_out.is_file()
