# RAMCheck AI Architecture

## Module Layout (`src/ramcheck/`)

| Module | Responsibility |
| :--- | :--- |
| `hardware` | Cross-platform hardware detection (`macos`, `linux`, `windows`) and typed `HardwareProfile` schemas |
| `models` | Verified 171-configuration model catalog across 13 families + dependency-free binary GGUF header parser |
| `recommendation` | Evidence-based memory/KV cache/offload math, 5 compatibility tiers, and 10 automatic profile tuners |
| `inference` | Modular `BackendAdapter` implementations for `llama.cpp`, `Ollama`, `MLX-LM`, `HuggingFace`, `ONNX Runtime`, `OpenVINO`, `whisper.cpp` |
| `monitoring` | Rolling `ResourceMonitor` with CPU, RAM, swap, GPU VRAM, battery, and low-memory alert thresholds |
| `optimization` | Safe, reversible optimization plans and approval-gated model unloading |
| `benchmarking` | Reproducible benchmark runner with live resource sampling, cancellation, memory limits, and SQLite storage |
| `downloads` | Model Manager with local file discovery, disk verification, pause/resume HTTP Range downloads, and SHA-256 verification |
| `training` | LoRA/QLoRA/SFT memory estimator, Google Colab compute-unit calculator, and `.ipynb` exporter |
| `research` | Empirical analysis, CSV/JSON/Markdown technical report generator, and measured-only SVG charts |
| `integrations` | `RAMCheckYAAIAPI` Python interface and optional localhost-only FastAPI HTTP server |
| `security` | `safe_run` (`shell=False`), `validate_safe_path`, `validate_download_url`, `PrivacySettings`, and `run_security_audit` |
| `cli` | Typer + Rich CLI (`ramcheck`) operable completely headless without GUI |
| `ui` | PySide6 + PyQtGraph 10-page desktop application with Light/Dark themes and Beginner/Advanced modes |

## Data Flow

```text
Hardware Adapters ──▶ HardwareProfile ──▶ Compatibility Engine ──▶ Recommendations / Auto-Config
                                   │                                        │
                                   ├──▶ Live Monitor & Optimizer            │
                                   ├──▶ Training Studio                     ▼
                                   └──▶ BenchmarkRunner ──▶ SQLite Store ──▶ Research Mode & YAAI API
```
