# Scientific Research Methodology

RAMCheck AI's Scientific Research Mode is designed for reproducible empirical studies of local AI inference on resource-constrained computers.

## 1. Strict Separation of Estimates vs Measurements

- **Estimated Performance (`recommendation`):** Compatibility memory breakdowns and heuristic token/s bands are labeled `performance_source="estimated"`. They are calculated from model file sizes, architectural KV cache formulas (`2 * L * H_kv * d_head * bytes * ctx`), OS memory reservations, and approximate hardware memory-bandwidth tiers.
- **Measured Performance (`benchmarking` & `research`):** All benchmark outputs carry `data_source="measured"`. Reports record exact `config_hash` (SHA-256 of canonical `BenchmarkConfig`), timestamp, backend version/identifier, hardware snapshot, measured wall-clock latencies, backend-reported token counters, and live `psutil`/`nvidia-smi` peak RAM/VRAM samples.

## 2. Reproducibility Controls

- Deterministic sampling (`temperature=0.0` by default).
- Canonical `BenchmarkConfig.compute_hash()` stored alongside every SQLite run.
- Standard workload suite (`STANDARD_WORKLOADS`) covering throughput, JSON/list instruction adherence, deterministic arithmetic/logical deduction, and context prompt-processing speed.

## 3. Known Limitations

1. **OS Privilege Boundaries:** On non-root macOS and standard Windows accounts, hardware power draw (Watts) and CPU die temperatures are not exposed by OS APIs and are explicitly marked unavailable (`None`).
2. **Background Contention:** Desktop OS background processes and thermal state affect latency across repetitions; multi-repetition averages (`--reps 3`) are recommended for comparative studies.
3. **Probe Scope:** Built-in instruction-following and reasoning workloads are lightweight deterministic sanity probes, not substitutes for full academic benchmark suites.
