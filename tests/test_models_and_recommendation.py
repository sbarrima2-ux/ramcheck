"""Tests for verified model database, GGUF parser, memory math, and recommendation engine."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from typer.testing import CliRunner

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
from ramcheck.models import ModelCatalog, parse_gguf_header
from ramcheck.recommendation import (
    ALL_PROFILES,
    build_auto_config,
    calculate_memory_breakdown,
    compare_models,
    compute_kv_cache_gb,
    evaluate_model_compatibility,
    recommend_models,
)

runner = CliRunner()


def _make_hw(
    *,
    total_gb: float = 8.0,
    avail_gb: float = 4.5,
    system: str = "Darwin",
    unified: bool = True,
    metal: bool = True,
    cuda: bool = False,
    vram_gb: float | None = None,
) -> HardwareProfile:
    gpus = []
    if unified and metal:
        gpus.append(
            GPUDevice(
                name="Apple M1 Integrated GPU",
                manufacturer="Apple",
                vram_total_bytes=int(total_gb * 0.75 * 1024**3),
                vram_shared=True,
                backend_support=["Metal"],
            )
        )
    elif cuda and vram_gb is not None:
        gpus.append(
            GPUDevice(
                name="NVIDIA RTX 4070",
                manufacturer="NVIDIA",
                vram_total_bytes=int(vram_gb * 1024**3),
                vram_available_bytes=int((vram_gb - 0.3) * 1024**3),
                vram_shared=False,
                backend_support=["CUDA"],
            )
        )

    return HardwareProfile(
        os=OSInfo(system=system, release="1.0", version="1.0", machine="arm64" if unified else "x86_64", platform_str="test"),
        cpu=CPUInfo(
            manufacturer="Apple" if unified else "AMD",
            model_name="Apple M1" if unified else "Ryzen 7",
            architecture="arm64" if unified else "x86_64",
            physical_cores=8,
            logical_cores=8 if unified else 16,
            instructions=["NEON", "FP16"] if unified else ["AVX", "AVX2"],
        ),
        memory=MemoryInfo(
            total_bytes=int(total_gb * 1024**3),
            available_bytes=int(avail_gb * 1024**3),
            used_bytes=int((total_gb - avail_gb) * 1024**3),
            percent_used=round(((total_gb - avail_gb) / total_gb) * 100, 1),
            unified_memory=unified,
            unified_memory_bytes=int(total_gb * 1024**3) if unified else None,
        ),
        gpus=gpus,
        accelerators=AcceleratorsInfo(
            cuda_available=cuda,
            metal_available=metal,
            apple_silicon_unified=unified,
        ),
        storage=StorageInfo(path="/", total_bytes=256 * 1024**3, free_bytes=100 * 1024**3, used_bytes=156 * 1024**3),
    )


def test_catalog_has_at_least_100_verified_models_and_all_families() -> None:
    cat = ModelCatalog(include_custom=False)
    assert len(cat.models) >= 100
    expected_families = {
        "Qwen2.5",
        "Qwen3",
        "Llama",
        "Gemma",
        "Phi",
        "DeepSeek-R1-Distill",
        "Mistral",
        "SmolLM",
        "TinyLlama",
        "Granite",
        "Whisper",
        "Vision-Language",
        "Embedding",
    }
    assert expected_families.issubset(set(cat.families()))
    for m in cat.models:
        assert m.license
        assert m.download_url.startswith("https://")
        assert m.spec_source.startswith("https://")
        assert len(m.supported_backends) >= 1


def test_kv_cache_scales_with_context_and_precision() -> None:
    cat = ModelCatalog(include_custom=False)
    qwen7b = cat.get("qwen2.5-7b-instruct-q4_k_m")
    assert qwen7b is not None
    kv_4k = compute_kv_cache_gb(qwen7b, 4096)
    kv_16k = compute_kv_cache_gb(qwen7b, 16384)
    assert pytest.approx(kv_16k, rel=0.05) == kv_4k * 4.0
    kv_q8 = compute_kv_cache_gb(qwen7b, 8192, kv_bytes_per_elem=1.0)
    kv_fp16 = compute_kv_cache_gb(qwen7b, 8192, kv_bytes_per_elem=2.0)
    assert pytest.approx(kv_fp16, rel=0.05) == kv_q8 * 2.0


def test_compatibility_tiers_across_low_and_high_ram_systems() -> None:
    cat = ModelCatalog(include_custom=False)
    hw_8gb = _make_hw(total_gb=8.0, avail_gb=4.2, unified=True, metal=True)
    hw_64gb = _make_hw(total_gb=64.0, avail_gb=50.0, system="Linux", unified=False, metal=False, cuda=True, vram_gb=24.0)

    tiny = cat.get("smollm2-360m-instruct-q4_k_m")
    huge = cat.get("llama-3.3-70b-instruct-q4_k_m")
    medium = cat.get("qwen2.5-3b-instruct-q4_k_m")
    assert tiny and huge and medium

    rec_tiny_8gb = evaluate_model_compatibility(hw_8gb, tiny)
    rec_huge_8gb = evaluate_model_compatibility(hw_8gb, huge)
    rec_med_8gb = evaluate_model_compatibility(hw_8gb, medium)
    rec_med_64gb = evaluate_model_compatibility(hw_64gb, medium)

    assert rec_tiny_8gb.compatibility == "Excellent"
    assert rec_tiny_8gb.performance_source == "estimated"
    assert rec_huge_8gb.compatibility == "Insufficient resources"
    assert rec_med_8gb.compatibility in {"Excellent", "Recommended", "Compatible with limitations"}
    assert rec_med_64gb.compatibility == "Excellent"
    assert rec_med_64gb.memory.offload_ratio == 1.0


def test_all_10_profiles_produce_relevant_recommendations() -> None:
    cat = ModelCatalog(include_custom=False)
    hw = _make_hw(total_gb=16.0, avail_gb=11.0, unified=True, metal=True)
    for prof in ALL_PROFILES:
        auto = build_auto_config(hw, profile=prof, catalog=cat)
        assert auto.primary is not None, f"Profile {prof} failed to select a primary model"
        if prof == "voice":
            assert "audio" in auto.primary.model.modalities
        elif prof == "vision":
            assert "vision" in auto.primary.model.modalities
        elif prof == "coding":
            assert "coding" in auto.primary.model.strengths or "coder" in auto.primary.model.name.lower()


def test_memory_breakdown_handles_partial_vram_offload() -> None:
    cat = ModelCatalog(include_custom=False)
    hw = _make_hw(total_gb=32.0, avail_gb=24.0, system="Linux", unified=False, metal=False, cuda=True, vram_gb=4.0)
    qwen14b = cat.get("qwen2.5-14b-instruct-q4_k_m")
    assert qwen14b is not None
    bd = calculate_memory_breakdown(hw, qwen14b, context_length=4096)
    assert 0 < bd.gpu_offload_layers < bd.total_layers
    assert 0.0 < bd.offload_ratio < 1.0


def test_gguf_header_parser_reads_synthetic_gguf(tmp_path: Path) -> None:
    gguf_file = tmp_path / "sample.gguf"

    def _pack_str(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    # Header: GGUF, version=3, tensor_count=0, kv_count=3
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 3)
    # KV 1: general.architecture = "llama"
    buf += _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("llama")
    # KV 2: general.file_type = 15 (Q4_K_M)
    buf += _pack_str("general.file_type") + struct.pack("<II", 4, 15)
    # KV 3: llama.block_count = 24
    buf += _pack_str("llama.block_count") + struct.pack("<II", 4, 24)
    gguf_file.write_bytes(bytes(buf))

    meta = parse_gguf_header(gguf_file)
    assert meta.version == 3
    assert meta.architecture == "llama"
    assert meta.quantization == "Q4_K_M"
    assert meta.block_count == 24


def test_gguf_parser_rejects_invalid_file(tmp_path: Path) -> None:
    bad = tmp_path / "not_gguf.bin"
    bad.write_bytes(b"NOPE12345")
    with pytest.raises(ValueError):
        parse_gguf_header(bad)


def test_cli_models_recommend_and_compare() -> None:
    res_models = runner.invoke(app, ["models", "--family", "Qwen2.5", "--json", "--limit", "5"])
    assert res_models.exit_code == 0
    items = json.loads(res_models.stdout)
    assert len(items) == 5

    res_rec = runner.invoke(app, ["recommend", "--profile", "coding", "--limit", "3", "--json"])
    assert res_rec.exit_code == 0
    payload = json.loads(res_rec.stdout)
    assert payload["auto_config"]["profile"] == "coding"
    assert len(payload["recommendations"]) == 3

    res_cmp = runner.invoke(app, ["compare", "qwen2.5-1.5b-instruct-q4_k_m", "llama-3.2-3b-instruct-q4_k_m", "--json"])
    assert res_cmp.exit_code == 0
    cmp_items = json.loads(res_cmp.stdout)
    assert len(cmp_items) == 2

    hw = _make_hw()
    recs = recommend_models(hw, limit=3)
    cmp_res = compare_models(hw, [recs[0].model.id])
    assert len(cmp_res) == 1
