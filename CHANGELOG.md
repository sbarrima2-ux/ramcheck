# Changelog

All notable changes to RAMCheck AI are documented in this file.

## [0.2.0] - 2026-12-15

### Added & Upgraded
- **Hardware Detection:** VM & container detection (`VirtualizationInfo`), measurement provenance (`measured` / `estimated` / `unavailable`), macOS `pmset -g therm` pressure, Linux `rocm-smi --json`, sysfs `power_now`, and Intel HD 530 / iGPU support.
- **Model Catalog & Memory Validation:** Added BitNet (`BitNet-1.58`), `Qwen3.5`, and `multilingual` profile; `FP16`/`Q8_0`/`Q4_0` KV-cache math; `verify_gguf_integrity()`; symlink HF snapshot name preservation; and `validate_memory_prediction()`.
- **Inference & Benchmarking:** Added `BitNetAdapter` (8 backends total), local `~/.unsloth/llama.cpp/build/bin` discovery, coding & structured-output probes, multi-run statistics (`median`, `stdev`, `min`, `max`), and Linux RAPL energy reading.
- **Optimization & Training Studio:** 4 optimization profiles (`beginner`, `balanced`, `maximum_performance`, `ultra_low_memory`), `adjust_plan_for_ram_change()`, Knowledge Distillation / Apple MLX / Unsloth support, and full 8-section executable Colab `.ipynb` export.
- **Security & YAAI:** SSRF private-IP blocking, manual per-hop redirect validation, DNS-rebinding `Host` guard, optional Bearer token auth, `X-API-Version: 0.2.0`, and PySide6/PyQt6 conflict prevention (`check_qt_conflict()`).
- **Testing & Docs:** Expanded suite to 61 passing tests with 91% line coverage and full v0.2.0 engineering/audit reports.

## [0.1.0] - 2026-12-15

### Added
- **Hardware Detection Engine (`ramcheck.hardware`):** Automatic detection of RAM, swap, Apple Silicon unified memory, CPU cores/ISA flags (AVX, AVX2, NEON, FP16, DOTPROD), GPUs, CUDA/ROCm/Metal/Vulkan/Intel iGPU, storage, battery, and active processes with explicit `unavailable_metrics` reporting.
- **Verified Model Catalog (`ramcheck.models`):** 171 verified model configurations across 13 model families (Qwen2.5, Qwen3, Llama, Gemma, Phi, DeepSeek-R1-Distill, Mistral, SmolLM, TinyLlama, Granite, Whisper, Vision-Language, Embedding) plus local GGUF header parsing.
- **Recommendation Engine (`ramcheck.recommendation`):** Evidence-based memory, KV cache, OS reserve, and GPU layer offload calculator with 5 compatibility tiers and 10 automatic performance profiles.
- **Inference Adapters (`ramcheck.inference`):** Modular detection and execution adapters for llama.cpp, Ollama, MLX-LM, Hugging Face Transformers, ONNX Runtime, OpenVINO, and whisper.cpp.
- **Benchmarking Lab (`ramcheck.benchmarking`):** Real reproducible benchmarking with background RAM/VRAM/CPU/GPU sampling, cancellation, timeouts, memory limits, and SQLite persistence.
- **Monitoring & Optimization (`ramcheck.monitoring`, `ramcheck.optimization`):** Live rolling resource monitor, low-memory alerts, and safe reversible optimization plans.
- **Model Manager (`ramcheck.downloads`):** Local model discovery, disk verification, HTTP Range pause/resume downloads, SHA-256 verification, and confirmation-gated deletion.
- **Training Studio & Research Mode (`ramcheck.training`, `ramcheck.research`):** LoRA/QLoRA/SFT memory estimation, Google Colab compute-unit calculator, `.ipynb` export, and empirical CSV/JSON/Markdown/SVG reporting.
- **YAAI Integration & Desktop GUI (`ramcheck.integrations`, `ramcheck.ui`):** Python API, localhost FastAPI service, and 10-page PySide6 + PyQtGraph desktop application with Light/Dark themes and Beginner/Advanced modes.
