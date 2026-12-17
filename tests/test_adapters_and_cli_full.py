"""Tests for all 8 inference adapters (mocked execution), GGUF edge cases, and CLI Rich outputs."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from ramcheck.cli.app import app
from ramcheck.hardware.schemas import (
    AcceleratorsInfo,
    CPUInfo,
    HardwareProfile,
    MemoryInfo,
    OSInfo,
    StorageInfo,
)
from ramcheck.inference.adapters import (
    BitNetAdapter,
    HuggingFaceTransformersAdapter,
    LlamaCppAdapter,
    MLXLMAdapter,
    OllamaAdapter,
    ONNXRuntimeAdapter,
    OpenVINOAdapter,
    WhisperCppAdapter,
)
from ramcheck.inference.registry import BackendRegistry
from ramcheck.inference.schemas import InferenceRequest
from ramcheck.models import parse_gguf_header, verify_gguf_integrity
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


@pytest.mark.simulated
def test_llama_cpp_adapter_cli_timing_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 32)
    adapter = LlamaCppAdapter()

    monkeypatch.setattr("ramcheck.inference.adapters._first_binary", lambda c: "/usr/local/bin/llama-cli")
    stderr_out = (
        "llama_print_timings:        load time =     420.50 ms\n"
        "llama_print_timings: prompt eval time =     120.00 ms /    24 tokens (   5.00 ms per token,   200.00 tokens per second)\n"
        "llama_print_timings:        eval time =     500.00 ms /    20 tokens (  25.00 ms per token,    40.00 tokens per second)\n"
    )

    def fake_run(argv, timeout=10.0, cwd=None, env_overrides=None):  # type: ignore[no-untyped-def]
        if "--version" in argv:
            return CommandResult(argv=tuple(argv), returncode=0, stdout="version: 4100", stderr="")
        return CommandResult(argv=tuple(argv), returncode=0, stdout="Quantization reduces weights.", stderr=stderr_out)

    monkeypatch.setattr("ramcheck.inference.adapters.safe_run", fake_run)
    st = adapter.detect(_hw())
    assert st.installed is True and st.version == "version: 4100"

    meas = adapter.run_inference(InferenceRequest(model_identifier=str(model_file), prompt="hi", threads=4, gpu_layers=20), _hw())
    assert meas.success is True
    assert meas.tokens_per_second == 40.0
    assert meas.context_tokens_per_second == 200.0
    assert meas.completion_tokens == 20
    assert meas.prompt_tokens == 24
    assert meas.load_time_seconds == pytest.approx(0.4205, abs=0.001)


@pytest.mark.simulated
def test_ollama_adapter_stream_and_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = OllamaAdapter()
    monkeypatch.setattr("ramcheck.inference.adapters.shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr(
        "ramcheck.inference.adapters.safe_run",
        lambda argv, timeout=3.0: CommandResult(argv=tuple(argv), returncode=0, stdout="client version is 0.40.22", stderr=""),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            stream_lines = "\n".join([
                json.dumps({"response": "Hello ", "done": False}),
                json.dumps({
                    "response": "world",
                    "done": True,
                    "load_duration": 500_000_000,
                    "eval_count": 10,
                    "eval_duration": 250_000_000,
                    "prompt_eval_count": 8,
                    "prompt_eval_duration": 100_000_000,
                }),
            ])
            return httpx.Response(200, text=stream_lines)
        return httpx.Response(404)

    real_client = httpx.Client

    def mock_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("ramcheck.inference.adapters.httpx.Client", mock_client)
    st = adapter.detect(_hw())
    assert st.available_now is True and "qwen2.5:3b" in st.local_models and st.version == "0.40.22"

    meas = adapter.run_inference(InferenceRequest(model_identifier="qwen2.5:3b", prompt="hi", threads=4, gpu_layers=10), _hw())
    assert meas.success is True
    assert meas.output_text == "Hello world"
    assert meas.tokens_per_second == 40.0
    assert meas.context_tokens_per_second == 80.0

    ok_u, msg_u = adapter.unload_model("qwen2.5:3b")
    assert ok_u is True and "Unloaded" in msg_u


@pytest.mark.simulated
def test_other_adapters_unavailable_paths_and_bitnet_whisper_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hw = _hw(apple=False, cuda=False)
    for cls in (MLXLMAdapter, HuggingFaceTransformersAdapter, ONNXRuntimeAdapter, OpenVINOAdapter, BitNetAdapter, WhisperCppAdapter):
        ad = cls()
        res = ad.run_inference(InferenceRequest(model_identifier="missing", prompt="hi"), hw)
        assert res.success is False and res.error

    # Mock BitNet and Whisper CLI success
    mfile = tmp_path / "m.bin"
    afile = tmp_path / "a.wav"
    mfile.write_bytes(b"DATA")
    afile.write_bytes(b"RIFF")
    monkeypatch.setattr("ramcheck.inference.adapters._first_binary", lambda c: "/usr/local/bin/mock-bin")
    monkeypatch.setattr(
        "ramcheck.inference.adapters.safe_run",
        lambda argv, timeout=10.0: CommandResult(argv=tuple(argv), returncode=0, stdout="transcribed hello", stderr=""),
    )
    w_res = WhisperCppAdapter().run_inference(InferenceRequest(model_identifier=str(mfile), prompt=str(afile)), _hw())
    assert w_res.success is True and "transcribed" in w_res.output_text

    b_res = BitNetAdapter().run_inference(InferenceRequest(model_identifier=str(mfile), prompt="hi", threads=4), _hw())
    assert b_res.success is True
    assert BackendRegistry().get("nonexistent") is None


def test_gguf_all_scalar_and_array_types_and_integrity(tmp_path: Path) -> None:
    gguf = tmp_path / "all_types-UD-IQ1_S.gguf"

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF")
    # tensor_count = 4, kv_count = 11
    buf += struct.pack("<IQQ", 3, 4, 11)
    buf += _pstr("k.u8") + struct.pack("<IB", 0, 1)
    buf += _pstr("k.i8") + struct.pack("<Ib", 1, -1)
    buf += _pstr("k.u16") + struct.pack("<IH", 2, 2)
    buf += _pstr("k.i16") + struct.pack("<Ih", 3, -2)
    buf += _pstr("k.i32") + struct.pack("<Ii", 5, -3)
    buf += _pstr("k.f32") + struct.pack("<If", 6, 1.5)
    buf += _pstr("k.bool") + struct.pack("<I?", 7, True)
    buf += _pstr("k.u64") + struct.pack("<IQ", 10, 42)
    buf += _pstr("k.i64") + struct.pack("<Iq", 11, -42)
    buf += _pstr("k.f64") + struct.pack("<Id", 12, 3.14)
    # Array of 2 uint32s
    buf += _pstr("k.arr") + struct.pack("<IIQ", 9, 4, 2) + struct.pack("<II", 10, 20)
    gguf.write_bytes(bytes(buf))

    meta = parse_gguf_header(gguf, require_tensors=True)
    assert meta.quantization == "IQ1_S"
    assert meta.tensor_count == 4
    ok_int, _ = verify_gguf_integrity(gguf)
    assert ok_int is True

    # Corrupted truncated GGUF
    bad = tmp_path / "truncated.gguf"
    bad.write_bytes(b"GGUF\x03\x00\x00\x00")
    ok_bad, msg_bad = verify_gguf_integrity(bad)
    assert ok_bad is False and "truncated" in msg_bad.lower()


def test_cli_rich_outputs_and_exports(tmp_path: Path) -> None:
    assert runner.invoke(app, ["models", "--family", "BitNet", "--limit", "5"]).exit_code == 0
    assert runner.invoke(app, ["recommend", "--profile", "multilingual", "--limit", "3"]).exit_code == 0
    assert runner.invoke(app, ["compare", "qwen2.5-1.5b-instruct-q4_k_m", "bitnet-b1.58-2b-4t-bitnet_1.58"]).exit_code == 0
    assert runner.invoke(app, ["backends"]).exit_code == 0
    assert runner.invoke(app, ["monitor", "--samples", "1"]).exit_code == 0
    assert runner.invoke(app, ["optimize", "--profile", "ultra_low_memory"]).exit_code == 0
    assert runner.invoke(app, ["benchmark", "--history"]).exit_code == 0
    assert runner.invoke(app, ["train-estimate", "--method", "Distillation"]).exit_code == 0
    assert runner.invoke(app, ["local-models"]).exit_code == 0

    for fmt, ext in [("csv", "csv"), ("json", "json"), ("markdown", "md"), ("svg", "svg")]:
        out_p = tmp_path / f"out.{ext}"
        res = runner.invoke(app, ["export", "--format", fmt, "--output", str(out_p)])
        assert res.exit_code == 0 and out_p.is_file()
