"""Scientific Research Mode: empirical analysis, CSV/JSON export, SVG plots, and technical reports.

All charts, tables, and statistics are computed exclusively from real measured
`BenchmarkReport` records stored in SQLite. Never generates synthetic measurements.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ramcheck.benchmarking.schemas import BenchmarkReport
from ramcheck.benchmarking.storage import BenchmarkStore


class ResearchObservation(BaseModel):
    """Flattened measured observation row from a real benchmark experiment."""

    run_id: str
    config_hash: str
    started_at: str
    backend: str
    model_identifier: str
    model_catalog_id: str | None
    cpu_model: str
    total_ram_gb: float | None
    context_length: int
    threads: int | None
    avg_tokens_per_second: float | None
    avg_ttft_seconds: float | None
    avg_load_time_seconds: float | None
    avg_context_tokens_per_second: float | None
    peak_ram_gb: float | None
    peak_vram_gb: float | None
    instruction_accuracy: float | None
    reasoning_accuracy: float | None


def extract_observations(reports: list[BenchmarkReport]) -> list[ResearchObservation]:
    """Convert stored BenchmarkReports into clean empirical observation rows."""
    rows: list[ResearchObservation] = []
    for rep in reports:
        hw = rep.hardware_snapshot or {}
        cpu_model = str((hw.get("cpu") or {}).get("model_name") or "Unknown")
        mem_bytes = (hw.get("memory") or {}).get("total_bytes")
        total_ram = round(float(mem_bytes) / (1024**3), 2) if isinstance(mem_bytes, (int, float)) else None
        rows.append(
            ResearchObservation(
                run_id=rep.run_id,
                config_hash=rep.config_hash,
                started_at=rep.started_at,
                backend=rep.config.backend,
                model_identifier=rep.config.model_identifier,
                model_catalog_id=rep.config.model_catalog_id,
                cpu_model=cpu_model,
                total_ram_gb=total_ram,
                context_length=rep.config.context_length,
                threads=rep.config.threads,
                avg_tokens_per_second=rep.summary.get("avg_tokens_per_second"),
                avg_ttft_seconds=rep.summary.get("avg_ttft_seconds"),
                avg_load_time_seconds=rep.summary.get("avg_load_time_seconds"),
                avg_context_tokens_per_second=rep.summary.get("avg_context_tokens_per_second"),
                peak_ram_gb=rep.summary.get("peak_ram_gb"),
                peak_vram_gb=rep.summary.get("peak_vram_gb"),
                instruction_accuracy=rep.summary.get("instruction_accuracy"),
                reasoning_accuracy=rep.summary.get("reasoning_accuracy"),
            )
        )
    return rows


def export_research_csv(reports: list[BenchmarkReport], out_path: str | Path) -> Path:
    """Export measured benchmark observations to CSV."""
    rows = extract_observations(reports)
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ResearchObservation.model_fields.keys())
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump(mode="json"))
    return p


def export_research_json(reports: list[BenchmarkReport], out_path: str | Path) -> Path:
    """Export measured benchmark observations and experiment metadata to JSON."""
    rows = extract_observations(reports)
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "data_source": "measured_only",
        "experiment_count": len(rows),
        "observations": [r.model_dump(mode="json") for r in rows],
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def generate_svg_bar_chart(
    observations: list[ResearchObservation],
    *,
    metric: str = "avg_tokens_per_second",
    title: str = "Measured Tokens/s by Model & Backend",
) -> str:
    """Generate a clean, accessible SVG horizontal bar chart exclusively from measured observations."""
    points = [
        (f"{o.model_identifier} ({o.backend}, ctx={o.context_length})", float(getattr(o, metric)))
        for o in observations
        if getattr(o, metric, None) is not None
    ]
    width = 720
    if not points:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="120">'
            '<rect width="100%" height="100%" fill="#111827" rx="8"/>'
            '<text x="24" y="64" fill="#9CA3AF" font-family="sans-serif" font-size="14">'
            "No measured benchmark runs available for this chart yet."
            "</text></svg>"
        )

    bar_h = 28
    gap = 12
    top_pad = 52
    height = top_pad + len(points) * (bar_h + gap) + 24
    max_val = max(v for _, v in points) or 1.0
    label_x = 16
    bar_x = 260
    max_bar_w = width - bar_x - 80

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#0F172A" rx="8"/>',
        f'<text x="16" y="30" fill="#F8FAFC" font-family="sans-serif" font-size="16" font-weight="bold">{html.escape(title)}</text>',
    ]
    for idx, (label, val) in enumerate(points):
        y = top_pad + idx * (bar_h + gap)
        bw = max(4.0, (val / max_val) * max_bar_w)
        short_lbl = label[:34] + ("..." if len(label) > 34 else "")
        lines.append(
            f'<text x="{label_x}" y="{y + 19}" fill="#CBD5E1" font-family="monospace" font-size="11">{html.escape(short_lbl)}</text>'
        )
        lines.append(
            f'<rect x="{bar_x}" y="{y + 3}" width="{bw:.1f}" height="{bar_h - 6}" fill="#38BDF8" rx="4"/>'
        )
        lines.append(
            f'<text x="{bar_x + bw + 8:.1f}" y="{y + 19}" fill="#E2E8F0" font-family="sans-serif" font-size="12">{val:.2f}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_technical_report(
    reports: list[BenchmarkReport],
    *,
    title: str = "RAMCheck AI Empirical Performance Report",
) -> str:
    """Generate a Markdown technical report grounded strictly in measured benchmark runs."""
    obs = extract_observations(reports)
    lines = [
        f"# {title}",
        "",
        "## Experimental Methodology",
        "- All metrics reported below were measured directly by `ramcheck.benchmarking.BenchmarkRunner`.",
        "- Every experiment records a deterministic `config_hash`, backend identifier, context length, and hardware snapshot.",
        "- Unmeasurable counters (such as hardware energy draw where OS privileges are restricted) remain `N/A` rather than estimated.",
        "",
        f"## Measured Runs ({len(obs)} experiments)",
        "",
    ]
    if not obs:
        lines.append("No measured benchmark runs recorded yet. Run `ramcheck benchmark` to collect real measurements.")
    else:
        lines.extend(
            [
                "| Run ID | Model | Backend | Context | Avg tok/s | Avg TTFT (s) | Peak RAM (GB) | Instr. Acc | Reas. Acc |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for o in obs:
            tps = f"{o.avg_tokens_per_second:.2f}" if o.avg_tokens_per_second is not None else "N/A"
            ttft = f"{o.avg_ttft_seconds:.3f}" if o.avg_ttft_seconds is not None else "N/A"
            ram = f"{o.peak_ram_gb:.2f}" if o.peak_ram_gb is not None else "N/A"
            ia = f"{o.instruction_accuracy * 100:.0f}%" if o.instruction_accuracy is not None else "N/A"
            ra = f"{o.reasoning_accuracy * 100:.0f}%" if o.reasoning_accuracy is not None else "N/A"
            lines.append(
                f"| `{o.run_id}` | {o.model_identifier} | {o.backend} | {o.context_length} | {tps} | {ttft} | {ram} | {ia} | {ra} |"
            )

    lines.extend(
        [
            "",
            "## Scientific Limitations",
            "- Background OS activity and thermal state can introduce run-to-run variance; multiple repetitions are recommended.",
            "- Instruction-following and reasoning accuracy checks are lightweight deterministic sanity probes, not full academic benchmarks (e.g., MMLU/HumanEval).",
            "- Cross-hardware comparisons must account for differences in memory bandwidth, unified vs discrete VRAM, and driver versions.",
        ]
    )
    return "\n".join(lines)


def load_all_research_observations(store: BenchmarkStore | None = None) -> list[ResearchObservation]:
    """Load all persisted benchmark runs from SQLite as research observations."""
    st = store or BenchmarkStore()
    return extract_observations(st.list_reports(limit=200))
