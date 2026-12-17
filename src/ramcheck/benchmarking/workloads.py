"""Standard reproducible benchmark workloads and deterministic accuracy evaluators."""

from __future__ import annotations

import json
import re

from ramcheck.benchmarking.schemas import BenchmarkWorkload

STANDARD_WORKLOADS: tuple[BenchmarkWorkload, ...] = (
    BenchmarkWorkload(
        name="throughput_concise",
        category="throughput",
        prompt="Explain in three short sentences how quantization reduces model memory usage.",
        max_tokens=120,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="instruction_json_schema",
        category="structured_output",
        prompt=(
            "Return ONLY a single-line JSON object with exact keys \"status\" set to \"ok\" "
            "and \"count\" set to 3. Do not include markdown fences or extra text."
        ),
        expected_substrings=['"status"', '"ok"', '"count"', "3"],
        expected_regex=r'\{\s*"status"\s*:\s*"ok"\s*,\s*"count"\s*:\s*3\s*\}',
        max_tokens=64,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="instruction_numbered_list",
        category="instruction_following",
        prompt="List exactly 3 primary colors numbered 1., 2., 3. on separate lines.",
        expected_substrings=["1.", "2.", "3."],
        max_tokens=64,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="coding_python_function",
        category="coding",
        prompt=(
            "Write a Python function `def fib(n: int) -> int:` that returns the n-th Fibonacci number "
            "(fib(0)=0, fib(1)=1) using iteration. Return valid Python code."
        ),
        expected_substrings=["def fib", "return"],
        max_tokens=160,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="reasoning_memory_math",
        category="reasoning",
        prompt=(
            "A local AI model uses 3.2 GB for weights and 0.8 GB for KV cache per session. "
            "With 2 concurrent sessions and 0.5 GB runtime overhead, how many GB are required in total? "
            "Show brief math and end with the final number."
        ),
        expected_substrings=["5.3"],
        max_tokens=128,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="reasoning_deduction",
        category="reasoning",
        prompt=(
            "Premise 1: All Metal-capable Apple Silicon GPUs support FP16 compute. "
            "Premise 2: The Apple M1 includes a Metal-capable GPU. "
            "Question: Does the Apple M1 support FP16 compute? Answer clearly starting with Yes or No."
        ),
        expected_substrings=["yes"],
        max_tokens=48,
        context_length=2048,
    ),
    BenchmarkWorkload(
        name="context_short_512",
        category="context_processing",
        prompt="Summarize in one sentence: KV cache stores attention keys and values for generated tokens.",
        expected_substrings=["kv", "cache"],
        max_tokens=64,
        context_length=512,
    ),
    BenchmarkWorkload(
        name="context_processing_technical",
        category="context_processing",
        prompt=(
            "Read the following technical summary and state the two main memory components of LLM inference:\n\n"
            + (
                "Local large language model execution allocates memory primarily for static model weights "
                "determined by parameter count and quantization bit-width, alongside the dynamic Key-Value (KV) "
                "cache whose size scales linearly with sequence context length, layer count, and KV attention heads. "
            )
            * 12
            + "\nQuestion: What are the two primary memory components mentioned above?"
        ),
        expected_substrings=["weight", "kv"],
        max_tokens=96,
        context_length=2048,
    ),
)


def score_workload_output(workload: BenchmarkWorkload, output_text: str) -> float | None:
    """Score deterministic instruction, structured-output, coding, or reasoning accuracy in [0.0, 1.0]."""
    if workload.category not in {"instruction_following", "reasoning", "coding", "structured_output"}:
        return None
    text = output_text.strip()
    if not text:
        return 0.0

    if workload.category == "structured_output":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("status") == "ok" and parsed.get("count") == 3:
                return 1.0
        except json.JSONDecodeError:
            pass

    lower = text.lower()
    if workload.expected_regex:
        if re.search(workload.expected_regex, text):
            return 1.0
    if workload.expected_substrings:
        hits = sum(1 for sub in workload.expected_substrings if sub.lower() in lower)
        return round(hits / len(workload.expected_substrings), 3)
    return None
