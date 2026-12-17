"""Tests for benchmarking laboratory and model manager (downloads, checksums, discovery)."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from ramcheck.benchmarking import (
    STANDARD_WORKLOADS,
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkStore,
    score_workload_output,
)
from ramcheck.cli.app import app
from ramcheck.downloads import ModelManager, compute_sha256
from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    StorageInfo,
)
from ramcheck.inference.base import BackendAdapter
from ramcheck.inference.registry import BackendRegistry
from ramcheck.inference.schemas import BackendStatus, InferenceMeasurement, InferenceRequest

runner = CliRunner()


def _test_hw() -> HardwareProfile:
    return HardwareProfile(
        os=OSInfo(system="Darwin", release="25.0", version="test", machine="arm64", platform_str="macOS"),
        cpu=CPUInfo(manufacturer="Apple", model_name="Apple M1", architecture="arm64", physical_cores=8, logical_cores=8),
        memory=MemoryInfo(
            total_bytes=8 * 1024**3,
            available_bytes=4 * 1024**3,
            used_bytes=4 * 1024**3,
            percent_used=50.0,
            unified_memory=True,
        ),
        accelerators=AcceleratorsInfo(metal_available=True, apple_silicon_unified=True),
        storage=StorageInfo(path="/", total_bytes=256 * 1024**3, free_bytes=50 * 1024**3, used_bytes=206 * 1024**3),
    )


class _FakeAdapter(BackendAdapter):
    name = "FakeBackend"

    def __init__(self, available: bool = True) -> None:
        self.available = available

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        return BackendStatus(name=self.name, installed=True, available_now=self.available)

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        if "json" in request.prompt.lower():
            out = '{"status": "ok", "count": 3}'
        elif "5.3" in request.prompt or "3.2" in request.prompt:
            out = "3.2 + 1.6 + 0.5 = 5.3 GB"
        else:
            out = "1. Red\n2. Blue\n3. Yellow"
        return InferenceMeasurement(
            backend=self.name,
            model_identifier=request.model_identifier,
            success=True,
            output_text=out,
            prompt_tokens=20,
            completion_tokens=15,
            load_time_seconds=0.45,
            time_to_first_token_seconds=0.12,
            total_time_seconds=0.80,
            tokens_per_second=38.5,
            context_tokens_per_second=190.0,
        )


def test_benchmark_reproducible_hash_and_accuracy_scoring() -> None:
    cfg1 = BenchmarkConfig(backend="Ollama", model_identifier="qwen2.5:3b", workloads=list(STANDARD_WORKLOADS))
    cfg2 = BenchmarkConfig(backend="Ollama", model_identifier="qwen2.5:3b", workloads=list(STANDARD_WORKLOADS))
    assert cfg1.compute_hash() == cfg2.compute_hash()

    json_wl = STANDARD_WORKLOADS[1]
    assert score_workload_output(json_wl, '{"status": "ok", "count": 3}') == 1.0
    assert score_workload_output(json_wl, "invalid") == 0.0


def test_benchmark_runner_persists_measured_results_and_supports_cancellation(tmp_path: Path) -> None:
    reg = BackendRegistry()
    reg._adapters["fakebackend"] = _FakeAdapter(available=True)
    store = BenchmarkStore(db_path=tmp_path / "bench.db")
    bench = BenchmarkRunner(registry=reg, store=store)

    cfg = BenchmarkConfig(
        backend="FakeBackend",
        model_identifier="test-model",
        workloads=list(STANDARD_WORKLOADS[:3]),
        repetitions=1,
    )
    report = bench.run(cfg, hw=_test_hw())
    assert report.data_source == "measured"
    assert len(report.runs) == 3
    assert report.summary["avg_tokens_per_second"] == 38.5
    assert report.summary["instruction_accuracy"] == 1.0

    saved = store.get_report(report.run_id)
    assert saved is not None
    assert saved.config_hash == report.config_hash
    assert len(store.list_reports()) == 1

    # Cancellation before start yields 0 completed runs
    cancel = threading.Event()
    cancel.set()
    cancelled_report = bench.run(cfg, hw=_test_hw(), cancel_event=cancel)
    assert cancelled_report.cancelled is True
    assert len(cancelled_report.runs) == 0


def test_benchmark_runner_never_fabricates_when_backend_unavailable(tmp_path: Path) -> None:
    reg = BackendRegistry()
    reg._adapters["fakebackend"] = _FakeAdapter(available=False)
    store = BenchmarkStore(db_path=tmp_path / "bench2.db")
    bench = BenchmarkRunner(registry=reg, store=store)

    cfg = BenchmarkConfig(backend="FakeBackend", model_identifier="test-model", workloads=[STANDARD_WORKLOADS[0]])
    report = bench.run(cfg, hw=_test_hw())
    assert report.runs[0].success is False
    assert report.summary == {}


def test_model_manager_discovery_space_delete_and_download_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    ok_space, free_gb = mgr.verify_disk_space(0.01)
    assert ok_space is True and free_gb > 0

    sample = mgr.models_dir / "tiny.gguf"
    sample.write_bytes(b"GGUF" + b"\x00" * 1024)
    found = mgr.discover_local_models()
    assert any(a.name == "tiny.gguf" for a in found)

    # Deletion requires confirmation
    ok_no, _ = mgr.delete_local_model(sample, confirm=False)
    assert ok_no is False and sample.exists()
    ok_yes, _ = mgr.delete_local_model(sample, confirm=True)
    assert ok_yes is True and not sample.exists()

    # Download requires user_approved=True and trusted HTTPS URL
    res_unapproved = mgr.download_file("https://huggingface.co/Qwen/model.gguf", "m.gguf", user_approved=False)
    assert res_unapproved.success is False
    res_bad_url = mgr.download_file("https://evil.example.com/model.gguf", "m.gguf", user_approved=True)
    assert res_bad_url.success is False

    # Simulated pause + resume + SHA256 verification via httpx MockTransport
    payload = b"RAMCHECK_MODEL_PAYLOAD_" * 5000
    expected_sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        range_hdr = request.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            start = int(range_hdr.split("=", 1)[1].rstrip("-"))
            return httpx.Response(
                206,
                content=payload[start:],
                headers={"Content-Length": str(len(payload) - start)},
            )
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})

    real_client = httpx.Client

    def mock_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("ramcheck.downloads.manager.httpx.Client", mock_client)

    # Create a partial .part file to test resume
    part = mgr.models_dir / "test_model.gguf.part"
    part.write_bytes(payload[:1024])
    res_ok = mgr.download_file(
        "https://huggingface.co/Qwen/test_model.gguf",
        "test_model.gguf",
        expected_sha256=expected_sha,
        user_approved=True,
        resume=True,
    )
    assert res_ok.success is True
    assert res_ok.checksum_verified is True
    assert compute_sha256(mgr.models_dir / "test_model.gguf") == expected_sha

    # Verify mismatch fails
    res_bad_sha = mgr.download_file(
        "https://huggingface.co/Qwen/test_model.gguf",
        "test_model_bad.gguf",
        expected_sha256="0" * 64,
        user_approved=True,
    )
    assert res_bad_sha.success is False
    assert res_bad_sha.checksum_verified is False


def test_cli_benchmark_history_and_local_models() -> None:
    res_hist = runner.invoke(app, ["benchmark", "--history", "--json"])
    assert res_hist.exit_code == 0
    assert isinstance(json.loads(res_hist.stdout), list)

    res_local = runner.invoke(app, ["local-models", "--json"])
    assert res_local.exit_code == 0
    assert isinstance(json.loads(res_local.stdout), list)
