# RAMCheck

RAMCheck is a Python hardware checker for people who want to run local models on an everyday computer. It reads the computer's real CPU, memory, graphics, and storage information, then explains which model sizes are likely to fit.

I built it as a high school coding project after wondering why model recommendations often ignore the computer someone actually owns. Most of the project is systems programming, testing, hardware detection, and careful calculations. A small part focuses on local AI model compatibility.

**[▶ Watch RAMCheck in 60 seconds](https://raw.githubusercontent.com/sbarrima2-ux/ramcheck/main/media/overview.mp4)** · [Download MP4](https://github.com/sbarrima2-ux/ramcheck/raw/refs/heads/main/media/overview.mp4)

[![Play the narrated one-minute RAMCheck walkthrough](media/overview.jpg)](https://raw.githubusercontent.com/sbarrima2-ux/ramcheck/main/media/overview.mp4)

## What it does

- Detects CPU, RAM, GPU, storage, battery, and available acceleration
- Works across macOS, Windows, and Linux
- Compares the computer with a catalog of local model configurations
- Estimates memory, storage, context, and GPU offload needs
- Separates measured benchmark results from estimates
- Checks local backends such as Ollama, llama.cpp, and MLX
- Provides a command-line interface and an optional desktop interface
- Keeps telemetry off by default

## Quick start

RAMCheck needs Python 3.10 or newer.

```bash
git clone https://github.com/sbarrima2-ux/ramcheck.git
cd ramcheck

python3 -m venv .venv
source .venv/bin/activate
pip install -e "."

ramcheck scan
ramcheck recommend --profile coding --limit 5
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

To install the desktop interface:

```bash
pip install -e ".[ui]"
ramcheck-ui
```

## Useful commands

```bash
ramcheck scan --json
ramcheck models --family Qwen2.5
ramcheck backends
ramcheck monitor --samples 5 --interval 1.0
ramcheck optimize --model qwen2.5-3b-instruct-q4_k_m
ramcheck benchmark --backend Ollama --model qwen2.5:3b
ramcheck export --format markdown --output report.md
```

## Honest results

RAMCheck does not invent missing sensor values or benchmark numbers. Hardware readings, measured benchmarks, and estimates are labeled separately. A recommendation is a starting point, not a guarantee, because real performance also depends on the backend, model file, operating system, temperature, and other programs using memory.

## Project structure

- `src/ramcheck/hardware`, platform-specific hardware detection
- `src/ramcheck/recommendation`, memory calculations and model matching
- `src/ramcheck/benchmarking`, optional local benchmark runner
- `src/ramcheck/optimization`, safe configuration suggestions
- `src/ramcheck/ui`, optional desktop interface
- `tests`, automated and simulated cross-platform tests

## Documentation

- [Installation guide](docs/INSTALLATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Hardware compatibility](docs/HARDWARE_COMPATIBILITY_MATRIX.md)
- [Recommendation accuracy](docs/RECOMMENDATION_ACCURACY_REPORT.md)
- [Security review](docs/SECURITY_AUDIT_REPORT.md)
- [Scientific methodology](docs/SCIENTIFIC_METHODOLOGY.md)
- [Roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)

## Project status

RAMCheck is an early student project. The core calculations and test suite are useful, but physical Windows and Linux testing is still limited. Issues, corrections, and beginner-friendly contributions are welcome.

Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before contributing.

## License

Apache 2.0, see [LICENSE](LICENSE).
