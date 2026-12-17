"""End-to-end and branch coverage tests across catalog import, adapters, runner, downloads, CLI, and UI."""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from ramcheck.benchmarking import (
    STANDARD_WORKLOADS,
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkStore,
)
from ramcheck.cli.app import app
from ramcheck.downloads import ModelManager
from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    StorageInfo,
)
from ramcheck.inference.adapters import (
    HuggingFaceTransformersAdapter,
    LlamaCppAdapter,
    MLXLMAdapter,
    ONNXRuntimeAdapter,
    OpenVINOAdapter,
)
from ramcheck.inference.base import BackendAdapter
from ramcheck.inference.registry import BackendRegistry
from ramcheck.inference.schemas import BackendStatus, InferenceMeasurement, InferenceRequest
from ramcheck.models import ModelCatalog, import_local_gguf
from ramcheck.monitoring import ResourceMonitor
from ramcheck.security import run_security_audit
from ramcheck.security.subprocess_guard import CommandResult

runner = CliRunner()


def _hw(*, apple: bool = True, cuda: bool = False) -> HardwareProfile:
    return HardwareProfile(
        os=OSInfo(system="Darwin" if apple else "Linux", release="1.0", version="1.0", machine="arm64", platform_str="test"),
        cpu=CPUInfo(manufacturer="Apple", model_name="Apple M1", architecture="arm64", physical_cores=8, logical_cores=8, instructions=["NEON"]),
        memory=MemoryInfo(total_bytes=16 * 1024**3, available_bytes=10 * 1024**3, used_bytes=6 * 1024**3, percent_used=37.5, unified_memory=apple),
        accelerators=AcceleratorsInfo(cuda_available=cuda, metal_available=apple, apple_silicon_unified=apple),
        storage=StorageInfo(path="/", total_bytes=256 * 1024**3, free_bytes=100 * 1024**3, used_bytes=156 * 1024**3),
    )


def _write_valid_gguf(path: Path) -> Path:
    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 2, 4)
    buf += _pstr("general.architecture") + struct.pack("<I", 8) + _pstr("llama")
    buf += _pstr("general.file_type") + struct.pack("<II", 4, 15)
    buf += _pstr("llama.block_count") + struct.pack("<II", 4, 24)
    buf += _pstr("llama.context_length") + struct.pack("<II", 4, 8192)
    path.write_bytes(bytes(buf))
    return path


def test_catalog_custom_gguf_import_and_search_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ramcheck.models.catalog.get_default_data_dir", lambda: tmp_path)
    gguf_file = _write_valid_gguf(tmp_path / "custom_local.gguf")
    imported = import_local_gguf(gguf_file)
    assert imported.is_custom_local is True
    assert imported.quantization == "Q4_K_M"

    cat = ModelCatalog(include_custom=True)
    assert cat.get("local-custom-local") is not None
    assert cat.get("does-not-exist") is None
    assert len(cat.search(query="Qwen", family="Qwen2.5", quantization="Q4_K_M", modality="text", backend="Ollama", max_size_gb=5.0)) >= 1

    # Corrupt custom_models.json degrades safely
    (tmp_path / "custom_models.json").write_text("{bad json", encoding="utf-8")
    assert ModelCatalog(include_custom=True).get("local-custom-local") is None


def test_python_module_backends_via_sys_modules_mocks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gguf = _write_valid_gguf(tmp_path / "m.gguf")
    hw = _hw(apple=True)

    # 1. llama_cpp python module
    monkeypatch.setattr("ramcheck.inference.adapters._first_binary", lambda _: None)
    fake_llama = SimpleNamespace(
        Llama=lambda **kw: (lambda prompt, **gkw: {"usage": {"prompt_tokens": 5, "completion_tokens": 6}, "choices": [{"text": "ok"}]})
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama)
    monkeypatch.setattr("ramcheck.inference.adapters._module_version", lambda m, d=None: (m in sys.modules, "0.3.0" if m in sys.modules else None))
    m1 = LlamaCppAdapter().run_inference(InferenceRequest(model_identifier=str(gguf), prompt="hi"), hw)
    assert m1.success is True and m1.completion_tokens == 6

    # 2. mlx_lm python module
    fake_mlx = SimpleNamespace(
        load=lambda mid: ("mdl", SimpleNamespace(encode=lambda t: [1, 2, 3, 4])),
        generate=lambda mdl, tok, **kw: "mlx output",
    )
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)
    m2 = MLXLMAdapter().run_inference(InferenceRequest(model_identifier="mlx-community/Qwen", prompt="hi"), hw)
    assert m2.success is True and m2.completion_tokens == 4

    # 3. transformers + torch python modules
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        no_grad=contextlib.nullcontext,
    )

    class FakeSeq:
        shape = (1, 5)

        def __getitem__(self, sl):  # type: ignore[no-untyped-def]
            return SimpleNamespace(shape=(2,))

    class FakeModel:
        def to(self, dev: str):  # type: ignore[no-untyped-def]
            return self

        def generate(self, **kw):  # type: ignore[no-untyped-def]
            return [FakeSeq()]

    class FakeTokenizer:
        def __call__(self, p: str, **kw):  # type: ignore[no-untyped-def]
            return SimpleNamespace(to=lambda d: {"input_ids": SimpleNamespace(shape=(1, 3))})

        def decode(self, *a, **k) -> str:  # type: ignore[no-untyped-def]
            return "hf output"

    fake_tf = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    m3 = HuggingFaceTransformersAdapter().run_inference(InferenceRequest(model_identifier="hf-local", prompt="hi"), hw)
    assert m3.success is True and m3.output_text == "hf output"

    # 4. onnxruntime_genai
    fake_og = SimpleNamespace(
        Model=lambda p: SimpleNamespace(generate=lambda params: [[1, 2, 3, 4, 5]]),
        Tokenizer=lambda m: SimpleNamespace(encode=lambda t: [1, 2], decode=lambda ids: "onnx out"),
        GeneratorParams=lambda m: SimpleNamespace(set_search_options=lambda **k: None, input_ids=None),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime_genai", fake_og)
    m4 = ONNXRuntimeAdapter().run_inference(InferenceRequest(model_identifier="onnx-dir", prompt="hi"), hw)
    assert m4.success is True and m4.completion_tokens == 3

    # 5. openvino_genai
    fake_ov = SimpleNamespace(
        LLMPipeline=lambda p, dev: SimpleNamespace(generate=lambda prompt, **k: "ov output")
    )
    monkeypatch.setitem(sys.modules, "openvino_genai", fake_ov)
    m5 = OpenVINOAdapter().run_inference(InferenceRequest(model_identifier="ov-dir", prompt="hi"), hw)
    assert m5.success is True and m5.output_text == "ov output"


def test_benchmark_sampling_loop_memory_limit_and_delete(tmp_path: Path) -> None:
    class _SlowAdapter(BackendAdapter):
        name = "SlowMock"

        def detect(self, hw: HardwareProfile) -> BackendStatus:
            return BackendStatus(name=self.name, installed=True, available_now=True)

        def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
            time.sleep(0.35)
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text="def fib(n): return n",
                tokens_per_second=25.0,
                time_to_first_token_seconds=0.1,
                total_time_seconds=0.35,
            )

    reg = BackendRegistry()
    reg._adapters["slowmock"] = _SlowAdapter()
    store = BenchmarkStore(db_path=tmp_path / "b.db")
    bench = BenchmarkRunner(registry=reg, store=store)

    prog_calls: list[int] = []
    cfg = BenchmarkConfig(
        backend="SlowMock",
        model_identifier="m",
        workloads=[STANDARD_WORKLOADS[3]],  # coding workload
        repetitions=2,
        memory_limit_gb=50.0,
    )
    rep = bench.run(cfg, hw=_hw(), progress_cb=lambda s, t, m: prog_calls.append(s))
    assert len(prog_calls) == 2
    assert rep.summary["coding_accuracy"] == 1.0
    assert rep.summary["median_tokens_per_second"] == 25.0
    assert store.delete_report(rep.run_id) is True
    assert store.delete_report("nonexistent") is False


def test_download_pause_cancel_416_and_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    gguf = _write_valid_gguf(tmp_path / "valid.gguf")
    imported = mgr.import_gguf(gguf, verify_integrity=True)
    assert imported.is_custom_local is True

    # Test 416 already-complete resume
    part = mgr.models_dir / "done.gguf.part"
    part.write_bytes(b"COMPLETE")
    real_client = httpx.Client

    def handle_416(req: httpx.Request) -> httpx.Response:
        return httpx.Response(416)

    monkeypatch.setattr("ramcheck.downloads.manager.httpx.Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handle_416)))
    res_416 = mgr.download_file("https://huggingface.co/Qwen/done.gguf", "done.gguf", user_approved=True, resume=True)
    assert res_416.success is True

    # Test pause event during download
    pause_ev = threading.Event()
    pause_ev.set()

    def handle_200(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"A" * 100000, headers={"Content-Length": "100000"})

    monkeypatch.setattr("ramcheck.downloads.manager.httpx.Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handle_200)))
    res_pause = mgr.download_file("https://huggingface.co/Qwen/p.gguf", "p.gguf", user_approved=True, pause_event=pause_ev)
    assert res_pause.paused is True

    # Test cancel event during download
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = mgr.download_file("https://huggingface.co/Qwen/c.gguf", "c.gguf", user_approved=True, cancel_event=cancel_ev)
    assert res_cancel.cancelled is True


def test_monitor_gpu_mock_and_security_audit_and_cli_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "ramcheck.monitoring.monitor.safe_run",
        lambda argv, timeout=2.0: CommandResult(argv=tuple(argv), returncode=0, stdout="45, 2048, 8192\n", stderr=""),
    )
    mon = ResourceMonitor()
    snap = mon.sample(check_gpu=True)
    assert snap.gpu_utilization_percent == 45.0
    assert snap.vram_used_gb == 2.0

    audit = run_security_audit()
    assert audit.passed is True

    # CLI error branches and local-models --import-gguf
    assert runner.invoke(app, ["recommend", "--profile", "invalid_prof"]).exit_code == 2
    assert runner.invoke(app, ["compare", "nonexistent-id"]).exit_code == 1
    assert runner.invoke(app, ["optimize", "--model", "nonexistent-id"]).exit_code == 1
    assert runner.invoke(app, ["benchmark"]).exit_code == 2
    assert runner.invoke(app, ["export", "--format", "badfmt", "--output", str(tmp_path / "x")]).exit_code == 2

    gguf = _write_valid_gguf(tmp_path / "cli_imp.gguf")
    monkeypatch.setattr("ramcheck.models.catalog.get_default_data_dir", lambda: tmp_path)
    res_imp = runner.invoke(app, ["local-models", "--import-gguf", str(gguf), "--json"])
    assert res_imp.exit_code == 0


def test_gui_interactive_page_workflows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ramcheck.ui import RAMCheckMainWindow

    qapp = QApplication.instance() or QApplication([])
    assert qapp is not None
    win = RAMCheckMainWindow()

    win.page_dashboard.refresh()
    win.page_recommend.kv_combo.setCurrentText("Q8_0")
    win.page_recommend.search_box.setText("Qwen")
    win.page_compare.refresh()
    win.page_monitor._toggle()
    win.page_monitor._toggle()
    win.page_models.refresh_catalog()
    win.page_models.refresh_local()
    win.page_training.method_combo.setCurrentText("Distillation")
    win.page_training.recalculate()
    win.page_optimize.opt_profile_combo.setCurrentText("ultra_low_memory")
    win.page_optimize.refresh()
    win.page_reports.refresh()

    # Exercise BenchmarkWorker finished handling with mocked nonexistent model (safe error, no crash)
    win.page_benchmark.model_input.setText("nonexistent-model")
    win.page_benchmark.ctx_spin.setValue(1024)
    # Use _Fake report directly on _on_finished
    from ramcheck.benchmarking.schemas import BenchmarkReport

    rep = BenchmarkReport(
        run_id="bench-ui-1",
        config_hash="abc123",
        config=BenchmarkConfig(backend="Ollama", model_identifier="qwen2.5:3b", workloads=[STANDARD_WORKLOADS[0]]),
        runs=[],
        summary={"avg_tokens_per_second": 30.0, "peak_ram_gb": 5.0},
    )
    win.page_benchmark._on_progress(1, 1, "done")
    win.page_benchmark._on_finished(rep)
    assert "30.0" in win.page_benchmark.summary_lbl.text()

    # Exercise Training / Reports / ModelManager dialogs with mocked QFileDialog & QMessageBox
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)

    j_out = tmp_path / "ui_train.json"
    nb_out = tmp_path / "ui_train.ipynb"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(j_out), "JSON"))
    win.page_training.export_json()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(nb_out), "Notebook"))
    win.page_training.export_nb()
    assert j_out.is_file() and nb_out.is_file()

    for fmt_ext in ("csv", "json", "md", "svg"):
        r_out = tmp_path / f"ui_rep.{fmt_ext}"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, _p=r_out, **k: (str(_p), ""))
        win.page_reports._export(fmt_ext)
        assert r_out.is_file()

    win.page_optimize.unload_ollama()
    win.close()


def test_runner_preflight_and_cli_benchmark_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = BenchmarkRunner(store=BenchmarkStore(db_path=tmp_path / "b2.db"))
    cfg_unknown = BenchmarkConfig(backend="DoesNotExist", model_identifier="m", workloads=[STANDARD_WORKLOADS[0]])
    r1 = bench.run(cfg_unknown, hw=_hw())
    assert r1.runs[0].success is False

    low_hw = _hw().model_copy(
        update={"memory": MemoryInfo(total_bytes=4 * 1024**3, available_bytes=100 * 1024**2, used_bytes=3 * 1024**3, percent_used=95.0)}
    )
    cfg_mem = BenchmarkConfig(backend="Ollama", model_identifier="m", workloads=[STANDARD_WORKLOADS[0]], memory_limit_gb=1.0)
    monkeypatch.setattr(
        "ramcheck.inference.adapters.OllamaAdapter.detect",
        lambda self, h: BackendStatus(name="Ollama", installed=True, available_now=True),
    )
    r2 = bench.run(cfg_mem, hw=low_hw)
    assert r2.cancelled is True

    # CLI benchmark Rich + JSON end-to-end with mocked OllamaAdapter.run_inference
    monkeypatch.setattr(
        "ramcheck.inference.adapters.OllamaAdapter.run_inference",
        lambda self, req, h: InferenceMeasurement(
            backend="Ollama",
            model_identifier=req.model_identifier,
            success=True,
            output_text='{"status": "ok", "count": 3}',
            tokens_per_second=33.0,
            time_to_first_token_seconds=0.12,
        ),
    )
    cli_mod = sys.modules["ramcheck.cli.app"]
    monkeypatch.setattr(cli_mod, "BenchmarkStore", lambda: BenchmarkStore(db_path=tmp_path / "cli_b.db"))
    res_b_rich = runner.invoke(app, ["benchmark", "--backend", "Ollama", "--model", "qwen2.5:3b"])
    assert res_b_rich.exit_code == 0
    res_b_json = runner.invoke(app, ["benchmark", "--backend", "Ollama", "--model", "qwen2.5:3b", "--json"])
    assert res_b_json.exit_code == 0 and json.loads(res_b_json.stdout)["summary"]["avg_tokens_per_second"] == 33.0


@pytest.mark.simulated
def test_linux_arm64_dmi_and_subprocess_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ramcheck.hardware.linux import (
        detect_linux_cpu_details,
        detect_linux_disk_type,
        detect_linux_virtualization,
    )
    from ramcheck.security.subprocess_guard import safe_run

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("Features : fp asimd asimddp fphp bf16 i8mm\n", encoding="utf-8")
    dmi = tmp_path / "product_name"
    dmi.write_text("QEMU Standard PC\n", encoding="utf-8")
    orig_path = Path

    class FakePath:
        def __init__(self, p):  # type: ignore[no-untyped-def]
            self._p = str(p)

        def exists(self) -> bool:
            return self._p in {"/proc/cpuinfo", "/sys/class/dmi/id/product_name"}

        def read_text(self, **kw) -> str:  # type: ignore[no-untyped-def]
            return cpuinfo.read_text() if self._p == "/proc/cpuinfo" else dmi.read_text()

    monkeypatch.setattr("ramcheck.hardware.linux.Path", FakePath)
    monkeypatch.setattr("ramcheck.hardware.linux.safe_run", lambda *a, **k: CommandResult(argv=(), returncode=1, stdout="", stderr="", not_found=True))
    _, _, instr = detect_linux_cpu_details("aarch64")
    assert set(instr) >= {"NEON", "DOTPROD", "FP16", "BF16", "I8MM"}
    virt = detect_linux_virtualization()
    assert virt.is_virtual_machine is True and virt.hypervisor == "QEMU"

    monkeypatch.setattr("ramcheck.hardware.linux.Path", orig_path)
    monkeypatch.setattr("ramcheck.hardware.linux.safe_run", lambda argv, timeout=3.0: CommandResult(argv=tuple(argv), returncode=0, stdout="sata 1 ext4\n", stderr="") if argv[0] == "lsblk" else CommandResult(argv=tuple(argv), returncode=1, stdout="", stderr=""))
    dtype, _ = detect_linux_disk_type("/")
    assert dtype == "HDD"

    # Real subprocess timeout test
    res_to = safe_run([sys.executable, "-c", "import time; time.sleep(1.5)"], timeout=0.1)
    assert res_to.timed_out is True
