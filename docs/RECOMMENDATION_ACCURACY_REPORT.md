# Model Recommendation Accuracy & Memory Validation Report (v0.2.0)

## 1. Catalog Coverage
- **Total Built-In Configurations:** 180+ verified configurations across 14 families (`Qwen2.5`, `Qwen3`, `Qwen3.5`, `Llama`, `Gemma`, `Phi`, `DeepSeek-R1-Distill`, `Mistral`, `SmolLM`, `TinyLlama`, `Granite`, `BitNet`, `Whisper`, `Vision-Language`, `Embedding`).
- **Quantization Formats:** `BitNet-1.58`, `Q3_K_M`, `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `FP16`, `4bit-MLX`, `ONNX-INT4`, `OpenVINO-INT4`, `Q5_0-Whisper`, `Q8_0-Whisper`, `FP16-Whisper`.
- **KV-Cache Precisions:** `FP16` (2.0 B/elem), `Q8_0` (1.0 B/elem), `Q4_0` (0.5 B/elem).

## 2. Mathematical Verification (`tests/test_models_and_recommendation.py`, `tests/test_property_invariants.py`)
- **KV Cache Scaling:** Verified exact linear scaling across `4096 -> 16384` context (`4x`) and `FP16 -> Q8_0` (`2x`) on `qwen2.5-7b-instruct-q4_k_m`.
- **Property-Based Invariants (40 randomized hardware profiles, 4 GB – 128 GB RAM):**
  - Monotonic KV cache scaling across contexts (`1024 -> 8192`) and KV precisions (`FP16 >= Q8_0 >= Q4_0`).
  - Exact footprint additivity: `total_model_footprint_gb == weight_memory_gb + kv_cache_memory_gb + runtime_overhead_gb` (within `<= 0.002 GB` rounding).
  - Bounded GPU layer offloading (`0 <= gpu_offload_layers <= total_layers`).
- **Real GGUF Header Validation on Local Disk:**
  - Verified `parse_gguf_header` against local `Qwen3.8-27B-UD-IQ1_S.gguf` (`6,192,222,208` bytes = `5.77 GiB`, `version=3`, `tensor_count=851`, `architecture='qwen35'`, `block_count=64`, `head_count_kv=4`, `head_count=24`, `embedding_length=5120`, `context_length=262144`).
- **Real Hardware Profile Selection on Apple M1 (8.00 GB RAM, ~1.3 GB free):**
  - `coding` profile selected `Qwen2.5-Coder-1.5B-Instruct (Q4_K_M)` (`1.67 GB` footprint, `28/28` GPU layers, `Excellent`), while rejecting 70B models as `Insufficient resources`.
  - `ultra_low_memory` optimization selected `Q3_K_M`, `Q4_0` KV cache, `2048` context, `4` threads, and `2.00 GB` OS reserve.

## 3. Memory Prediction Validation & Calibration Status
- `validate_memory_prediction(predicted_footprint_gb, measured_peak_ram_gb, baseline_ram_gb)` is implemented and tested (`tests/test_property_invariants.py`).
- **Observed Blocker for Live Model Footprint Calibration:** On this 8 GB Apple M1 machine (~1.24–1.36 GB free RAM during session), the local Hugging Face GGUF (`Qwen3.8-27B-UD-IQ1_S.gguf`, `5.77 GiB`) exceeds safe available RAM and would trigger heavy swapping; the local Ollama daemon (`127.0.0.1:11434`) is unreachable inside the terminal sandbox.
- **How to Complete Calibration on a Target Machine:**
  ```bash
  ollama serve &
  ollama pull qwen2.5:1.5b
  ramcheck benchmark --backend Ollama --model qwen2.5:1.5b --reps 3 --json
  ```
