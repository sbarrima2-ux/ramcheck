# RAMCheck AI Roadmap

## v0.1.0 (Current Release)
- Cross-platform hardware detection (`macOS`, `Linux`, `Windows`) with explicit unavailable-metric reporting
- 171 verified model configurations across 13 families + binary GGUF header parser
- Evidence-based memory/KV cache/offload compatibility calculator & 10 performance profiles
- Modular backend adapters (`llama.cpp`, `Ollama`, `MLX-LM`, `HuggingFace`, `ONNX Runtime`, `OpenVINO`, `whisper.cpp`)
- Real benchmarking laboratory with SQLite persistence, cancellation, and memory limits
- Live resource monitor & safe reversible optimization recommendations
- Model Manager with local discovery, disk verification, pause/resume HTTP downloads, and SHA-256 verification
- Training Compatibility Studio with Google Colab compute-unit calculator and `.ipynb` export
- Scientific Research Mode (CSV, JSON, Markdown technical reports, SVG charts)
- YAAI Python API and localhost-only FastAPI server
- PySide6 + PyQtGraph 10-page desktop GUI with Light/Dark themes and Beginner/Advanced modes

## Planned Enhancements (v0.2.0+)
- Live AMD ROCm per-GPU VRAM/utilization parsing via JSON `rocm-smi` output across RDNA2/RDNA3 cards
- Multi-GPU tensor-split offloading calculations
- Direct `llama-bench` native binary integration when available on PATH
- Signed macOS `.dmg` notarization and Windows `.msi`/Inno Setup installer automation
- Expanded multimodal & audio benchmark workloads (image VLM latency, Whisper WER/RTF)
