"""Concrete modular adapters for llama.cpp, Ollama, MLX-LM, Transformers, ONNX Runtime, OpenVINO, and whisper.cpp."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import httpx

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.base import BackendAdapter
from ramcheck.inference.schemas import BackendStatus, InferenceMeasurement, InferenceRequest
from ramcheck.security.network_guard import validate_download_url
from ramcheck.security.subprocess_guard import safe_run


def _module_version(module_name: str, dist_name: str | None = None) -> tuple[bool, str | None]:
    if importlib.util.find_spec(module_name) is None:
        return False, None
    try:
        return True, importlib.metadata.version(dist_name or module_name)
    except importlib.metadata.PackageNotFoundError:
        return True, None


def _first_binary(candidates: tuple[str, ...]) -> str | None:
    extra_dirs = (
        Path.home() / ".unsloth" / "llama.cpp" / "build" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    )
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
        for d in extra_dirs:
            candidate_path = d / cand
            if candidate_path.is_file():
                return str(candidate_path)
    return None


class LlamaCppAdapter(BackendAdapter):
    """Adapter for llama.cpp CLI (`llama-cli` / `llama-bench`) and `llama_cpp` Python bindings."""

    name = "llama.cpp"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        bin_path = _first_binary(("llama-cli", "llama-server", "llama-bench", "main"))
        py_ok, py_ver = _module_version("llama_cpp", "llama-cpp-python")
        installed = bin_path is not None or py_ok

        accels = ["CPU"]
        if hw.accelerators.cuda_available:
            accels.append("CUDA")
        if hw.accelerators.rocm_available:
            accels.append("ROCm")
        if hw.accelerators.metal_available:
            accels.append("Metal")
        if hw.accelerators.vulkan_available:
            accels.append("Vulkan")

        version = py_ver
        if bin_path and version is None:
            res = safe_run([bin_path, "--version"], timeout=3.0)
            if res.ok and res.stdout.strip():
                version = res.stdout.strip().splitlines()[0][:80]

        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed,
            version=version,
            binary_or_module=bin_path or ("llama_cpp" if py_ok else None),
            acceleration_modes=accels,
            notes=None if installed else "Install llama.cpp CLI or llama-cpp-python for GGUF inference.",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        bin_path = _first_binary(("llama-cli", "main"))
        model_path = Path(request.model_identifier).expanduser()
        if not model_path.is_file():
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=f"GGUF model file not found: {model_path}",
            )

        if bin_path:
            argv = [
                bin_path,
                "-m",
                str(model_path),
                "-p",
                request.prompt,
                "-n",
                str(request.max_tokens),
                "-c",
                str(request.context_length),
                "--temp",
                str(request.temperature),
                "--no-display-prompt",
            ]
            if request.threads is not None:
                argv.extend(["-t", str(request.threads)])
            if request.gpu_layers is not None:
                argv.extend(["-ngl", str(request.gpu_layers)])
            elif hw.accelerators.metal_available or hw.accelerators.cuda_available:
                argv.extend(["-ngl", "999"])

            t0 = time.perf_counter()
            res = safe_run(argv, timeout=request.timeout_seconds)
            elapsed = max(1e-6, time.perf_counter() - t0)
            if not res.ok:
                return InferenceMeasurement(
                    backend=self.name,
                    model_identifier=request.model_identifier,
                    success=False,
                    error=res.error or res.stderr.strip() or f"llama.cpp exited with {res.returncode}",
                )

            # Parse llama.cpp timing lines from stderr when present
            comp_toks: int | None = None
            prompt_toks: int | None = None
            load_s: float | None = None
            tps: float | None = None
            ctx_tps: float | None = None
            for line in res.stderr.splitlines():
                lower = line.lower()
                if "load time" in lower:
                    parts = line.split("=")
                    if len(parts) > 1:
                        try:
                            load_s = round(float(parts[1].strip().split()[0]) / 1000.0, 4)
                        except ValueError:
                            pass
                elif "prompt eval time" in lower:
                    try:
                        tokens_part = line.split("/")[1].strip().split()[0]
                        prompt_toks = int(tokens_part)
                        if "tokens per second" in lower:
                            ctx_tps = round(float(line.split(",")[-1].strip().split()[0]), 2)
                    except (IndexError, ValueError):
                        pass
                elif "eval time" in lower and "prompt" not in lower:
                    try:
                        tokens_part = line.split("/")[1].strip().split()[0]
                        comp_toks = int(tokens_part)
                        if "tokens per second" in lower:
                            tps = round(float(line.split(",")[-1].strip().split()[0]), 2)
                    except (IndexError, ValueError):
                        pass

            if tps is None and comp_toks and elapsed > 0:
                tps = round(comp_toks / elapsed, 2)

            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text=res.stdout.strip(),
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                load_time_seconds=load_s,
                total_time_seconds=round(elapsed, 4),
                tokens_per_second=tps,
                context_tokens_per_second=ctx_tps,
            )

        py_ok, _ = _module_version("llama_cpp", "llama-cpp-python")
        if py_ok:
            try:
                from llama_cpp import Llama  # type: ignore[import-not-found]

                t_load0 = time.perf_counter()
                llm = Llama(
                    model_path=str(model_path),
                    n_ctx=request.context_length,
                    n_threads=request.threads,
                    n_gpu_layers=request.gpu_layers if request.gpu_layers is not None else -1,
                    verbose=False,
                )
                load_s = time.perf_counter() - t_load0

                t_gen0 = time.perf_counter()
                out = llm(request.prompt, max_tokens=request.max_tokens, temperature=request.temperature)
                gen_s = max(1e-6, time.perf_counter() - t_gen0)
                usage = out.get("usage", {})
                comp_toks = int(usage.get("completion_tokens", 0))
                prompt_toks = int(usage.get("prompt_tokens", 0))
                text = out["choices"][0]["text"]
                return InferenceMeasurement(
                    backend=self.name,
                    model_identifier=request.model_identifier,
                    success=True,
                    output_text=text.strip(),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    load_time_seconds=round(load_s, 4),
                    total_time_seconds=round(load_s + gen_s, 4),
                    tokens_per_second=round(comp_toks / gen_s, 2) if comp_toks else None,
                )
            except Exception as exc:
                return InferenceMeasurement(
                    backend=self.name,
                    model_identifier=request.model_identifier,
                    success=False,
                    error=str(exc),
                )

        return InferenceMeasurement(
            backend=self.name,
            model_identifier=request.model_identifier,
            success=False,
            error="llama.cpp is not installed.",
        )


class OllamaAdapter(BackendAdapter):
    """Adapter for Ollama CLI and local HTTP API (127.0.0.1:11434)."""

    name = "Ollama"
    base_url = "http://127.0.0.1:11434"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        bin_path = shutil.which("ollama")
        version: str | None = None
        if bin_path:
            ver_res = safe_run([bin_path, "--version"], timeout=3.0)
            combined_ver = f"{ver_res.stdout}\n{ver_res.stderr}".strip()
            m_ver = re.search(r"(\d+\.\d+\.\d+)", combined_ver)
            if m_ver:
                version = m_ver.group(1)
            elif ver_res.ok and ver_res.stdout.strip():
                version = ver_res.stdout.strip().splitlines()[-1][:40]

        local_models: list[str] = []
        daemon_up = False
        ok_url, _ = validate_download_url(f"{self.base_url}/api/tags", allow_localhost_http=True)
        if ok_url:
            try:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(f"{self.base_url}/api/tags")
                    if resp.status_code == 200:
                        daemon_up = True
                        data = resp.json()
                        local_models = [str(m["name"]) for m in data.get("models", []) if "name" in m]
            except Exception:
                daemon_up = False

        accels = ["CPU"]
        if hw.accelerators.metal_available:
            accels.append("Metal")
        if hw.accelerators.cuda_available:
            accels.append("CUDA")
        if hw.accelerators.rocm_available:
            accels.append("ROCm")
        if hw.accelerators.vulkan_available:
            accels.append("Vulkan")

        note = None
        if bin_path and not daemon_up:
            note = "Ollama CLI installed, but local Ollama service is not reachable at 127.0.0.1:11434."
        elif not bin_path and not daemon_up:
            note = "Ollama is not installed."

        return BackendStatus(
            name=self.name,
            installed=bool(bin_path or daemon_up),
            available_now=daemon_up,
            version=version,
            binary_or_module=bin_path,
            acceleration_modes=accels,
            local_models=local_models,
            notes=note,
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        _ = hw
        url = f"{self.base_url}/api/generate"
        ok_url, reason = validate_download_url(url, allow_localhost_http=True)
        if not ok_url:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=reason,
            )

        options: dict[str, Any] = {
            "num_predict": request.max_tokens,
            "num_ctx": request.context_length,
            "temperature": request.temperature,
        }
        if request.threads is not None:
            options["num_thread"] = request.threads
        if request.gpu_layers is not None:
            options["num_gpu"] = request.gpu_layers

        payload = {
            "model": request.model_identifier,
            "prompt": request.prompt,
            "stream": True,
            "options": options,
        }

        t0 = time.perf_counter()
        ttft: float | None = None
        chunks: list[str] = []
        final_meta: dict[str, Any] = {}
        try:
            with httpx.Client(timeout=request.timeout_seconds) as client:
                with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code != 200:
                        return InferenceMeasurement(
                            backend=self.name,
                            model_identifier=request.model_identifier,
                            success=False,
                            error=f"Ollama HTTP {resp.status_code}: {resp.read().decode('utf-8', errors='replace')}",
                        )
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        if obj.get("response") and ttft is None:
                            ttft = time.perf_counter() - t0
                        if obj.get("response"):
                            chunks.append(str(obj["response"]))
                        if obj.get("done"):
                            final_meta = obj
                            break
        except Exception as exc:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=str(exc),
            )

        total_s = max(1e-6, time.perf_counter() - t0)
        load_ns = final_meta.get("load_duration")
        eval_count = final_meta.get("eval_count")
        eval_ns = final_meta.get("eval_duration")
        prompt_count = final_meta.get("prompt_eval_count")
        prompt_ns = final_meta.get("prompt_eval_duration")

        load_s = round(load_ns / 1e9, 4) if isinstance(load_ns, (int, float)) else None
        tps = round(eval_count / (eval_ns / 1e9), 2) if isinstance(eval_count, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0 else None
        ctx_tps = round(prompt_count / (prompt_ns / 1e9), 2) if isinstance(prompt_count, int) and isinstance(prompt_ns, (int, float)) and prompt_ns > 0 else None

        return InferenceMeasurement(
            backend=self.name,
            model_identifier=request.model_identifier,
            success=True,
            output_text="".join(chunks).strip(),
            prompt_tokens=int(prompt_count) if isinstance(prompt_count, int) else None,
            completion_tokens=int(eval_count) if isinstance(eval_count, int) else None,
            load_time_seconds=load_s,
            time_to_first_token_seconds=round(ttft, 4) if ttft is not None else None,
            total_time_seconds=round(total_s, 4),
            tokens_per_second=tps,
            context_tokens_per_second=ctx_tps,
        )

    def unload_model(self, model_identifier: str) -> tuple[bool, str]:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model_identifier, "keep_alive": 0},
                )
                if resp.status_code == 200:
                    return True, f"Unloaded '{model_identifier}' from Ollama memory."
                return False, f"Ollama returned HTTP {resp.status_code} while unloading."
        except Exception as exc:
            return False, f"Could not contact Ollama to unload model: {exc}"


class MLXLMAdapter(BackendAdapter):
    """Adapter for Apple Silicon MLX-LM."""

    name = "MLX-LM"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        py_ok, py_ver = _module_version("mlx_lm", "mlx-lm")
        bin_path = shutil.which("mlx_lm.generate")
        installed = py_ok or bin_path is not None
        supported_hw = hw.accelerators.apple_silicon_unified and hw.accelerators.metal_available
        if not supported_hw:
            mlx_note = "MLX-LM requires Apple Silicon with Metal."
        elif not installed:
            mlx_note = "Optional mlx-lm package not installed."
        else:
            mlx_note = None
        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed and supported_hw,
            version=py_ver,
            binary_or_module=bin_path or ("mlx_lm" if py_ok else None),
            acceleration_modes=["Metal", "Apple Unified"] if supported_hw else [],
            notes=mlx_note,
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        if not (hw.accelerators.apple_silicon_unified and hw.accelerators.metal_available):
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="MLX-LM requires Apple Silicon with Metal.",
            )
        py_ok, _ = _module_version("mlx_lm", "mlx-lm")
        if not py_ok:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="mlx-lm package is not installed.",
            )
        try:
            from mlx_lm import generate, load  # type: ignore[import-not-found]

            t0 = time.perf_counter()
            model, tokenizer = load(request.model_identifier)
            load_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            text = generate(model, tokenizer, prompt=request.prompt, max_tokens=request.max_tokens, verbose=False)
            gen_s = max(1e-6, time.perf_counter() - t1)
            comp_toks = len(tokenizer.encode(text))
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text=str(text).strip(),
                completion_tokens=comp_toks,
                load_time_seconds=round(load_s, 4),
                total_time_seconds=round(load_s + gen_s, 4),
                tokens_per_second=round(comp_toks / gen_s, 2) if comp_toks else None,
            )
        except Exception as exc:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=str(exc),
            )


class HuggingFaceTransformersAdapter(BackendAdapter):
    """Adapter for Hugging Face `transformers` + `torch`."""

    name = "HuggingFace"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        tf_ok, tf_ver = _module_version("transformers")
        torch_ok, _ = _module_version("torch")
        installed = tf_ok and torch_ok
        accels = ["CPU"]
        if hw.accelerators.cuda_available:
            accels.append("CUDA")
        if hw.accelerators.metal_available:
            accels.append("MPS")
        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed,
            version=tf_ver,
            binary_or_module="transformers+torch" if installed else None,
            acceleration_modes=accels,
            notes=None if installed else "Optional heavy dependency (transformers + torch) not installed.",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        _ = hw
        tf_ok, _ = _module_version("transformers")
        torch_ok, _ = _module_version("torch")
        if not (tf_ok and torch_ok):
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="transformers and torch are not installed.",
            )
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(request.model_identifier, local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(request.model_identifier, local_files_only=True).to(device)
            load_s = time.perf_counter() - t0
            inputs = tok(request.prompt, return_tensors="pt").to(device)
            prompt_len = int(inputs["input_ids"].shape[-1])
            t1 = time.perf_counter()
            with torch.no_grad():
                out = mdl.generate(**inputs, max_new_tokens=request.max_tokens, do_sample=request.temperature > 0.0)
            gen_s = max(1e-6, time.perf_counter() - t1)
            new_tokens = out[0][prompt_len:]
            comp_len = int(new_tokens.shape[-1])
            text = tok.decode(new_tokens, skip_special_tokens=True)
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text=text.strip(),
                prompt_tokens=prompt_len,
                completion_tokens=comp_len,
                load_time_seconds=round(load_s, 4),
                total_time_seconds=round(load_s + gen_s, 4),
                tokens_per_second=round(comp_len / gen_s, 2) if comp_len else None,
            )
        except Exception as exc:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=str(exc),
            )


class ONNXRuntimeAdapter(BackendAdapter):
    """Adapter for ONNX Runtime / ONNX Runtime GenAI."""

    name = "ONNX Runtime"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        ort_ok, ort_ver = _module_version("onnxruntime")
        genai_ok, genai_ver = _module_version("onnxruntime_genai", "onnxruntime-genai")
        installed = ort_ok or genai_ok
        accels = ["CPU"]
        if hw.accelerators.cuda_available:
            accels.append("CUDA")
        if hw.accelerators.intel_igpu_available:
            accels.append("DirectML/OpenVINO EP")
        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed,
            version=genai_ver or ort_ver,
            binary_or_module="onnxruntime_genai" if genai_ok else ("onnxruntime" if ort_ok else None),
            acceleration_modes=accels,
            notes=None if installed else "Optional onnxruntime / onnxruntime-genai package not installed.",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        _ = hw
        genai_ok, _ = _module_version("onnxruntime_genai", "onnxruntime-genai")
        if not genai_ok:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="onnxruntime-genai is not installed.",
            )
        try:
            import onnxruntime_genai as og  # type: ignore[import-not-found]

            t0 = time.perf_counter()
            model = og.Model(request.model_identifier)
            tokenizer = og.Tokenizer(model)
            load_s = time.perf_counter() - t0
            tokens = tokenizer.encode(request.prompt)
            params = og.GeneratorParams(model)
            params.set_search_options(max_length=len(tokens) + request.max_tokens)
            params.input_ids = tokens
            t1 = time.perf_counter()
            out_tokens = model.generate(params)[0]
            gen_s = max(1e-6, time.perf_counter() - t1)
            comp_tokens = out_tokens[len(tokens):]
            text = tokenizer.decode(comp_tokens)
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text=str(text).strip(),
                prompt_tokens=len(tokens),
                completion_tokens=len(comp_tokens),
                load_time_seconds=round(load_s, 4),
                total_time_seconds=round(load_s + gen_s, 4),
                tokens_per_second=round(len(comp_tokens) / gen_s, 2) if len(comp_tokens) else None,
            )
        except Exception as exc:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=str(exc),
            )


class OpenVINOAdapter(BackendAdapter):
    """Adapter for Intel OpenVINO / OpenVINO GenAI."""

    name = "OpenVINO"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        ov_ok, ov_ver = _module_version("openvino")
        ov_gen_ok, ov_gen_ver = _module_version("openvino_genai", "openvino-genai")
        installed = ov_ok or ov_gen_ok
        accels = ["CPU"]
        if hw.accelerators.intel_igpu_available:
            accels.append("Intel GPU")
        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed,
            version=ov_gen_ver or ov_ver,
            binary_or_module="openvino_genai" if ov_gen_ok else ("openvino" if ov_ok else None),
            acceleration_modes=accels,
            notes=None if installed else "Optional openvino / openvino-genai package not installed.",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        ov_gen_ok, _ = _module_version("openvino_genai", "openvino-genai")
        if not ov_gen_ok:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="openvino-genai is not installed.",
            )
        try:
            import openvino_genai as ov_genai  # type: ignore[import-not-found]

            device = "GPU" if hw.accelerators.intel_igpu_available else "CPU"
            t0 = time.perf_counter()
            pipe = ov_genai.LLMPipeline(request.model_identifier, device)
            load_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            text = pipe.generate(request.prompt, max_new_tokens=request.max_tokens)
            gen_s = max(1e-6, time.perf_counter() - t1)
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=True,
                output_text=str(text).strip(),
                load_time_seconds=round(load_s, 4),
                total_time_seconds=round(load_s + gen_s, 4),
            )
        except Exception as exc:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=str(exc),
            )


class WhisperCppAdapter(BackendAdapter):
    """Adapter for whisper.cpp local speech transcription."""

    name = "whisper.cpp"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        bin_path = _first_binary(("whisper-cli", "whisper-cpp"))
        accels = ["CPU"]
        if hw.accelerators.metal_available:
            accels.append("Metal")
        if hw.accelerators.cuda_available:
            accels.append("CUDA")
        return BackendStatus(
            name=self.name,
            installed=bin_path is not None,
            available_now=bin_path is not None,
            binary_or_module=bin_path,
            acceleration_modes=accels,
            notes=None if bin_path else "Install whisper.cpp (`whisper-cli`) for local audio transcription.",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        _ = hw
        bin_path = _first_binary(("whisper-cli", "whisper-cpp"))
        if not bin_path:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="whisper-cli is not installed.",
            )
        # request.prompt holds audio file path for whisper.cpp
        audio_path = Path(request.prompt).expanduser()
        model_path = Path(request.model_identifier).expanduser()
        if not model_path.is_file() or not audio_path.is_file():
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="Provide valid local model (.bin) and audio (.wav) paths.",
            )
        t0 = time.perf_counter()
        res = safe_run([bin_path, "-m", str(model_path), "-f", str(audio_path)], timeout=request.timeout_seconds)
        elapsed = max(1e-6, time.perf_counter() - t0)
        if not res.ok:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=res.error or res.stderr.strip(),
            )
        return InferenceMeasurement(
            backend=self.name,
            model_identifier=request.model_identifier,
            success=True,
            output_text=res.stdout.strip(),
            total_time_seconds=round(elapsed, 4),
        )


class BitNetAdapter(BackendAdapter):
    """Adapter for BitNet 1.58-bit inference (`bitnet.cpp` / `run_inference.py`)."""

    name = "BitNet"

    def detect(self, hw: HardwareProfile) -> BackendStatus:
        bin_path = _first_binary(("bitnet-cli", "llama-cli-bitnet"))
        py_ok, py_ver = _module_version("bitnet")
        installed = bin_path is not None or py_ok
        accels = ["CPU"]
        if "AVX2" in hw.cpu.instructions or "NEON" in hw.cpu.instructions:
            accels.append("SIMD-1.58bit")
        return BackendStatus(
            name=self.name,
            installed=installed,
            available_now=installed,
            version=py_ver,
            binary_or_module=bin_path or ("bitnet" if py_ok else None),
            acceleration_modes=accels,
            notes=None if installed else "Optional bitnet.cpp CLI not installed (1.58-bit CPU-optimized models).",
        )

    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        _ = hw
        bin_path = _first_binary(("bitnet-cli", "llama-cli-bitnet"))
        if not bin_path:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error="BitNet runtime (`bitnet-cli`) is not installed.",
            )
        model_path = Path(request.model_identifier).expanduser()
        if not model_path.is_file():
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=f"BitNet model file not found: {model_path}",
            )
        argv = [
            bin_path,
            "-m",
            str(model_path),
            "-p",
            request.prompt,
            "-n",
            str(request.max_tokens),
            "-c",
            str(request.context_length),
        ]
        if request.threads is not None:
            argv.extend(["-t", str(request.threads)])
        t0 = time.perf_counter()
        res = safe_run(argv, timeout=request.timeout_seconds)
        elapsed = max(1e-6, time.perf_counter() - t0)
        if not res.ok:
            return InferenceMeasurement(
                backend=self.name,
                model_identifier=request.model_identifier,
                success=False,
                error=res.error or res.stderr.strip(),
            )
        return InferenceMeasurement(
            backend=self.name,
            model_identifier=request.model_identifier,
            success=True,
            output_text=res.stdout.strip(),
            total_time_seconds=round(elapsed, 4),
        )
