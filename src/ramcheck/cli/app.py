"""Typer + Rich CLI for RAMCheck AI (runs cleanly without launching any GUI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ramcheck import __app_name__, __version__
from ramcheck.benchmarking import (
    STANDARD_WORKLOADS,
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkStore,
)
from ramcheck.downloads import ModelManager
from ramcheck.hardware import HardwareProfile, detect_hardware
from ramcheck.inference import BackendRegistry
from ramcheck.integrations import serve_yaai_api
from ramcheck.models import Modality, ModelCatalog
from ramcheck.monitoring import ResourceMonitor
from ramcheck.optimization import OptimizationProfile, generate_optimization_plan
from ramcheck.recommendation import (
    ALL_PROFILES,
    PerformanceProfile,
    build_auto_config,
    compare_models,
    recommend_models,
)
from ramcheck.research import (
    export_research_csv,
    export_research_json,
    generate_svg_bar_chart,
    generate_technical_report,
)
from ramcheck.training import (
    TrainingConfigRequest,
    TrainingMethod,
    TrainingPrecision,
    estimate_colab_compute_units,
    evaluate_training_compatibility,
    export_colab_notebook,
)

app = typer.Typer(
    name="ramcheck",
    help="RAMCheck AI — Local-first hardware analyzer, AI model recommender, benchmarking lab, and optimizer.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"{__app_name__} {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-v",
            help="Show application version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """RAMCheck AI CLI."""
    _ = version


def _render_hardware_rich(hw: HardwareProfile) -> None:
    """Render hardware profile in an accessible, readable Rich layout."""
    console.print(
        Panel.fit(
            f"[bold cyan]{__app_name__} {__version__}[/bold cyan]\n"
            f"OS: [bold]{hw.os.system} {hw.os.release}[/bold] ({hw.os.machine})\n"
            f"CPU: [bold]{hw.cpu.model_name}[/bold] ({hw.cpu.manufacturer}) — "
            f"{hw.cpu.physical_cores or '?'} physical / {hw.cpu.logical_cores or '?'} logical cores\n"
            f"Instructions: {', '.join(hw.cpu.instructions) if hw.cpu.instructions else 'Unavailable'}\n"
            f"Memory: [bold]{hw.memory.total_gb:.2f} GB[/bold] total | "
            f"[green]{hw.memory.available_gb:.2f} GB[/green] available | "
            f"{hw.memory.used_gb:.2f} GB used ({hw.memory.percent_used:.1f}%)"
            + (" [magenta](Unified Memory)[/magenta]" if hw.memory.unified_memory else ""),
            title="System Hardware Summary",
        )
    )

    gpu_table = Table(title="GPUs & Accelerators", show_header=True, header_style="bold magenta")
    gpu_table.add_column("Device")
    gpu_table.add_column("Vendor")
    gpu_table.add_column("VRAM")
    gpu_table.add_column("Shared")
    gpu_table.add_column("Backends")
    if hw.gpus:
        for gpu in hw.gpus:
            vram_str = f"{gpu.vram_total_gb:.2f} GB" if gpu.vram_total_gb is not None else "Unavailable"
            gpu_table.add_row(
                gpu.name,
                gpu.manufacturer,
                vram_str,
                "Yes" if gpu.vram_shared else "No",
                ", ".join(gpu.backend_support) or "None",
            )
    else:
        gpu_table.add_row("No dedicated/integrated GPU detected", "-", "-", "-", "CPU only")
    console.print(gpu_table)

    accel_flags = [
        ("CUDA", f"Yes ({hw.accelerators.cuda_version or 'detected'})" if hw.accelerators.cuda_available else "No"),
        ("ROCm", f"Yes ({hw.accelerators.rocm_version or 'detected'})" if hw.accelerators.rocm_available else "No"),
        ("Metal", "Yes" if hw.accelerators.metal_available else "No"),
        ("Vulkan", "Yes" if hw.accelerators.vulkan_available else "No"),
        ("Intel iGPU", "Yes" if hw.accelerators.intel_igpu_available else "No"),
        ("Apple Unified", "Yes" if hw.accelerators.apple_silicon_unified else "No"),
    ]
    accel_line = " | ".join(f"[bold]{k}:[/bold] {v}" for k, v in accel_flags)
    console.print(Panel(accel_line, title="Acceleration Support"))

    batt = "Unavailable"
    if hw.power_thermal.battery_present is False:
        batt = "No internal battery (AC Power)" if hw.power_thermal.power_plugged else "No internal battery"
    elif hw.power_thermal.battery_present is True:
        pct = f"{hw.power_thermal.battery_percent:.0f}%" if hw.power_thermal.battery_percent is not None else "?%"
        plug = "Plugged in" if hw.power_thermal.power_plugged else "On battery"
        batt = f"{pct} ({plug})"

    console.print(
        f"[bold]Storage ({hw.storage.path}):[/bold] {hw.storage.free_gb:.2f} GB free / "
        f"{hw.storage.total_gb:.2f} GB total | Type: {hw.storage.disk_type}"
        + (f" ({hw.storage.filesystem})" if hw.storage.filesystem else "")
    )
    console.print(f"[bold]Power:[/bold] {batt}")

    if hw.unavailable_metrics:
        console.print(
            f"[dim]Unavailable measurements (not fabricated): {', '.join(hw.unavailable_metrics)}[/dim]"
        )


@app.command()
def scan(
    path: Annotated[Path, typer.Option("--path", "-p", help="Storage path to inspect.")] = Path("/"),
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
    processes: Annotated[int, typer.Option("--processes", min=0, max=50, help="Number of top processes to sample.")] = 8,
) -> None:
    """Scan local hardware capabilities, memory, accelerators, storage, and power."""
    hw = detect_hardware(storage_path=path, top_process_limit=processes)
    if json_output:
        typer.echo(json.dumps(hw.model_dump(mode="json"), indent=2))
        return
    _render_hardware_rich(hw)


@app.command()
def models(
    query: Annotated[str, typer.Option("--query", "-q", help="Search model name or family.")] = "",
    family: Annotated[str | None, typer.Option("--family", "-f", help="Filter by model family.")] = None,
    quant: Annotated[str | None, typer.Option("--quant", help="Filter by quantization format.")] = None,
    modality: Annotated[Modality | None, typer.Option("--modality", help="Filter by modality (text/vision/audio/embedding).")] = None,
    backend: Annotated[str | None, typer.Option("--backend", help="Filter by supported backend.")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=250)] = 25,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """List and search verified local AI model configurations."""
    cat = ModelCatalog()
    found = cat.search(query=query, family=family, quantization=quant, modality=modality, backend=backend)
    shown = found[:limit]
    if json_output:
        typer.echo(json.dumps([m.model_dump(mode="json") for m in shown], indent=2))
        return

    table = Table(title=f"Verified Model Catalog ({len(shown)} of {len(found)} matching)", show_header=True)
    table.add_column("ID", style="cyan")
    table.add_column("Model")
    table.add_column("Params")
    table.add_column("Quant")
    table.add_column("Size")
    table.add_column("Est. RAM")
    table.add_column("Backends")
    table.add_column("License")
    for m in shown:
        table.add_row(
            m.id,
            m.name,
            f"{m.parameter_count_b:.2f}B",
            m.quantization,
            f"{m.file_size_gb:.2f} GB",
            f"{m.estimated_runtime_ram_gb:.2f} GB",
            ", ".join(m.supported_backends),
            m.license,
        )
    console.print(table)


@app.command()
def recommend(
    profile: Annotated[str, typer.Option("--profile", "-p", help=f"Profile: {', '.join(ALL_PROFILES)}")] = "general",
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=50)] = 10,
    include_incompatible: Annotated[bool, typer.Option("--all", help="Include insufficient-resource models.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Recommend compatible local AI models and optimal settings for this machine."""
    if profile not in ALL_PROFILES:
        typer.echo(f"Invalid profile '{profile}'. Choose from: {', '.join(ALL_PROFILES)}", err=True)
        raise typer.Exit(code=2)

    prof: PerformanceProfile = profile  # type: ignore[assignment]
    hw = detect_hardware()
    auto_cfg = build_auto_config(hw, profile=prof)
    recs = recommend_models(hw, profile=prof, limit=limit, include_incompatible=include_incompatible)

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "auto_config": auto_cfg.model_dump(mode="json"),
                    "recommendations": [r.model_dump(mode="json") for r in recs],
                },
                indent=2,
            )
        )
        return

    console.print(Panel(auto_cfg.rationale, title=f"Optimal Auto-Config ({profile})"))
    table = Table(title="Compatible Model Recommendations", show_header=True)
    table.add_column("ID", style="cyan")
    table.add_column("Compatibility")
    table.add_column("Score")
    table.add_column("Footprint")
    table.add_column("GPU Offload")
    table.add_column("Backend")
    table.add_column("Est. tok/s*")
    for r in recs:
        tps = f"{r.estimated_tokens_per_sec[0]}–{r.estimated_tokens_per_sec[1]}" if r.estimated_tokens_per_sec else "N/A"
        table.add_row(
            r.model.id,
            r.compatibility,
            f"{r.score:.1f}",
            f"{r.memory.total_model_footprint_gb:.2f} GB",
            f"{r.memory.gpu_offload_layers}/{r.memory.total_layers}",
            r.recommended_backend,
            tps,
        )
    console.print(table)
    console.print("[dim]*Est. tok/s are hardware-tier estimates, not measured benchmarks.[/dim]")


@app.command()
def compare(
    model_ids: Annotated[list[str], typer.Argument(help="Two or more model IDs to compare.")],
    context: Annotated[int | None, typer.Option("--context", "-c", help="Override context length.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Compare specific models side-by-side on this machine's hardware."""
    hw = detect_hardware()
    results = compare_models(hw, model_ids, context_length=context)
    if not results:
        typer.echo("No matching model IDs found in catalog.", err=True)
        raise typer.Exit(code=1)

    if json_output:
        typer.echo(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
        return

    table = Table(title="Model Comparison", show_header=True)
    table.add_column("Model ID", style="cyan")
    table.add_column("Compatibility")
    table.add_column("Weights")
    table.add_column("KV Cache")
    table.add_column("Total Footprint")
    table.add_column("Offload")
    table.add_column("Est. tok/s*")
    for r in results:
        tps = f"{r.estimated_tokens_per_sec[0]}–{r.estimated_tokens_per_sec[1]}" if r.estimated_tokens_per_sec else "N/A"
        table.add_row(
            r.model.id,
            r.compatibility,
            f"{r.memory.weight_memory_gb:.2f} GB",
            f"{r.memory.kv_cache_memory_gb:.2f} GB",
            f"{r.memory.total_model_footprint_gb:.2f} GB",
            f"{r.memory.gpu_offload_layers}/{r.memory.total_layers}",
            tps,
        )
    console.print(table)


@app.command()
def backends(
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Detect installed AI inference backends and supported acceleration modes."""
    hw = detect_hardware()
    statuses = BackendRegistry().detect_all(hw)
    if json_output:
        typer.echo(json.dumps([s.model_dump(mode="json") for s in statuses], indent=2))
        return

    table = Table(title="AI Inference Backends", show_header=True)
    table.add_column("Backend", style="cyan")
    table.add_column("Installed")
    table.add_column("Available Now")
    table.add_column("Version")
    table.add_column("Accelerators")
    table.add_column("Notes")
    for s in statuses:
        table.add_row(
            s.name,
            "Yes" if s.installed else "No",
            "Yes" if s.available_now else "No",
            s.version or "-",
            ", ".join(s.acceleration_modes) or "-",
            s.notes or (f"{len(s.local_models)} local models" if s.local_models else "Ready"),
        )
    console.print(table)


@app.command()
def monitor(
    samples: Annotated[int, typer.Option("--samples", "-n", min=1, max=60, help="Number of samples to collect.")] = 1,
    interval: Annotated[float, typer.Option("--interval", "-i", min=0.2, max=10.0, help="Seconds between samples.")] = 1.0,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Monitor live RAM, CPU, swap, and low-memory warnings."""
    import time

    hw = detect_hardware(top_process_limit=3)
    mon = ResourceMonitor()
    collected = []
    for idx in range(samples):
        if idx > 0:
            time.sleep(interval)
        snap = mon.sample(check_gpu=hw.accelerators.cuda_available)
        collected.append(snap)
        if not json_output:
            alert_str = f" | [yellow]{snap.alerts[0].message}[/yellow]" if snap.alerts else ""
            console.print(
                f"[{snap.timestamp}] CPU: [bold]{snap.cpu_percent:.1f}%[/bold] | "
                f"RAM: {snap.ram_used_gb:.2f}/{snap.ram_total_gb:.2f} GB ({snap.ram_percent_used:.1f}% used, "
                f"[green]{snap.ram_available_gb:.2f} GB free[/green]) | Swap: {snap.swap_used_gb:.2f} GB{alert_str}"
            )
    if json_output:
        typer.echo(json.dumps([s.model_dump(mode="json") for s in collected], indent=2))


@app.command()
def optimize(
    model_id: Annotated[str | None, typer.Option("--model", "-m", help="Optional target model ID.")] = None,
    context: Annotated[int, typer.Option("--context", "-c", min=256, max=131072)] = 8192,
    profile: Annotated[OptimizationProfile, typer.Option("--profile", "-p", help="beginner, balanced, maximum_performance, or ultra_low_memory.")] = "balanced",
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Generate safe, reversible hardware optimization recommendations."""
    hw = detect_hardware()
    cat = ModelCatalog()
    target = cat.get(model_id) if model_id else None
    if model_id and target is None:
        typer.echo(f"Model ID '{model_id}' not found in catalog.", err=True)
        raise typer.Exit(code=1)

    plan = generate_optimization_plan(hw, target_model=target, requested_context=context, profile=profile, catalog=cat)
    if json_output:
        typer.echo(json.dumps(plan.model_dump(mode="json"), indent=2))
        return

    console.print(
        Panel(
            f"Profile: {plan.profile} | Pressure: [bold]{plan.memory_pressure_level}[/bold] | "
            f"Quant: {plan.recommended_quantization} | KV: {plan.recommended_kv_precision} | "
            f"Threads: {plan.recommended_threads} | Context: {plan.recommended_context_length} | Batch: {plan.recommended_batch_size}",
            title=f"Optimization Plan — {plan.hardware_summary}",
        )
    )
    for act in plan.actions:
        console.print(f"- [bold cyan]{act.title}[/bold cyan] ({act.impact}): {act.description} [dim][Suggested: {act.suggested_value}][/dim]")


@app.command()
def benchmark(
    backend: Annotated[str, typer.Option("--backend", "-b", help="Backend (Ollama, llama.cpp, MLX-LM, etc.).")] = "Ollama",
    model: Annotated[str, typer.Option("--model", "-m", help="Local model identifier or GGUF file path.")] = "",
    repetitions: Annotated[int, typer.Option("--reps", "-r", min=1, max=10)] = 1,
    context: Annotated[int, typer.Option("--context", "-c", min=256, max=131072)] = 2048,
    threads: Annotated[int | None, typer.Option("--threads", "-t", min=1, max=256)] = None,
    timeout: Annotated[float, typer.Option("--timeout", min=5.0, max=1800.0)] = 120.0,
    memory_limit_gb: Annotated[float | None, typer.Option("--memory-limit", help="Abort if RAM delta exceeds GB.")] = None,
    list_history: Annotated[bool, typer.Option("--history", help="List saved benchmark runs instead of running.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Run a real, reproducible AI benchmark or inspect saved benchmark history."""
    store = BenchmarkStore()
    if list_history:
        reports = store.list_reports(limit=20)
        if json_output:
            typer.echo(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
            return
        table = Table(title="Saved Benchmark History", show_header=True)
        table.add_column("Run ID", style="cyan")
        table.add_column("Backend")
        table.add_column("Model")
        table.add_column("Avg tok/s")
        table.add_column("Peak RAM")
        table.add_column("Started")
        for r in reports:
            tps = r.summary.get("avg_tokens_per_second")
            ram = r.summary.get("peak_ram_gb")
            table.add_row(
                r.run_id,
                r.config.backend,
                r.config.model_identifier,
                f"{tps:.2f}" if tps is not None else "-",
                f"{ram:.2f} GB" if ram is not None else "-",
                r.started_at[:19],
            )
        console.print(table)
        return

    if not model.strip():
        typer.echo("Provide `--model <local_model_or_path>` or `--history`.", err=True)
        raise typer.Exit(code=2)

    cfg = BenchmarkConfig(
        backend=backend,
        model_identifier=model.strip(),
        workloads=list(STANDARD_WORKLOADS),
        repetitions=repetitions,
        threads=threads,
        context_length=context,
        timeout_seconds=timeout,
        memory_limit_gb=memory_limit_gb,
    )
    runner = BenchmarkRunner(store=store)
    report = runner.run(cfg)
    if json_output:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
        return

    console.print(Panel(f"Run ID: {report.run_id} | Config Hash: {report.config_hash}", title="Benchmark Report (Measured)"))
    table = Table(show_header=True)
    table.add_column("Workload")
    table.add_column("Success")
    table.add_column("tok/s")
    table.add_column("TTFT (s)")
    table.add_column("Peak RAM")
    table.add_column("Accuracy / Error")
    for run_res in report.runs:
        acc = run_res.instruction_accuracy if run_res.instruction_accuracy is not None else run_res.reasoning_accuracy
        extra = f"{acc * 100:.0f}%" if acc is not None else (run_res.error or "-")
        table.add_row(
            run_res.workload_name,
            "Yes" if run_res.success else "No",
            f"{run_res.tokens_per_second:.2f}" if run_res.tokens_per_second is not None else "-",
            f"{run_res.time_to_first_token_seconds:.3f}" if run_res.time_to_first_token_seconds is not None else "-",
            f"{run_res.peak_ram_gb:.2f} GB" if run_res.peak_ram_gb is not None else "-",
            extra,
        )
    console.print(table)


@app.command("local-models")
def local_models(
    import_gguf: Annotated[Path | None, typer.Option("--import-gguf", help="Import a local .gguf file.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Discover local model files or import an existing GGUF file."""
    mgr = ModelManager()
    if import_gguf is not None:
        imported = mgr.import_gguf(import_gguf)
        if json_output:
            typer.echo(json.dumps(imported.model_dump(mode="json"), indent=2))
        else:
            console.print(f"Imported GGUF model [bold cyan]{imported.id}[/bold cyan] ({imported.file_size_gb:.2f} GB)")
        return

    found = mgr.discover_local_models()
    if json_output:
        typer.echo(json.dumps([a.model_dump(mode="json") for a in found], indent=2))
        return
    table = Table(title=f"Local Discovered Models ({len(found)})", show_header=True)
    table.add_column("Name", style="cyan")
    table.add_column("Format")
    table.add_column("Size")
    table.add_column("Path")
    for a in found:
        table.add_row(a.name, a.format, f"{a.size_gb:.2f} GB", a.path)
    console.print(table)


@app.command("train-estimate")
def train_estimate(
    model_name: Annotated[str, typer.Option("--model", "-m", help="Model name or catalog ID.")] = "Qwen2.5-3B-Instruct",
    params_b: Annotated[float, typer.Option("--params-b", help="Parameter count in billions.")] = 3.09,
    method: Annotated[TrainingMethod, typer.Option("--method")] = "QLoRA",
    precision: Annotated[TrainingPrecision, typer.Option("--precision")] = "4bit",
    lora_rank: Annotated[int, typer.Option("--rank", min=4, max=256)] = 16,
    seq_len: Annotated[int, typer.Option("--seq-len", min=128, max=32768)] = 2048,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1, max=64)] = 1,
    grad_accum: Annotated[int, typer.Option("--grad-accum", min=1, max=128)] = 8,
    colab_gpu: Annotated[str, typer.Option("--colab-gpu")] = "T4 (16 GB)",
    colab_rate: Annotated[float | None, typer.Option("--colab-rate", help="Custom compute units/hr.")] = None,
    export_notebook: Annotated[Path | None, typer.Option("--export-notebook", help="Write .ipynb Colab template.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Estimate local LoRA/QLoRA/SFT training compatibility and Colab compute units."""
    hw = detect_hardware()
    req = TrainingConfigRequest(
        model_name=model_name,
        parameter_count_b=params_b,
        method=method,
        precision=precision,
        lora_rank=lora_rank,
        sequence_length=seq_len,
        micro_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
    )
    report = evaluate_training_compatibility(hw, req)
    colab = estimate_colab_compute_units(req, gpu_tier=colab_gpu, custom_rate_per_hour=colab_rate)
    nb_path = str(export_colab_notebook(req, export_notebook)) if export_notebook else None

    if json_output:
        typer.echo(
            json.dumps(
                {
                    "training_compatibility": report.model_dump(mode="json"),
                    "colab_estimate": colab.model_dump(mode="json"),
                    "exported_notebook": nb_path,
                },
                indent=2,
            )
        )
        return

    console.print(Panel(report.explanation, title=f"Training Compatibility — {report.verdict}"))
    console.print(f"[bold]Execution Mode:[/bold] {report.recommended_execution_mode}")
    console.print(
        f"[bold]Colab Estimate ({colab.gpu_tier}):[/bold] ~{colab.estimated_hours:.2f} hrs = "
        f"[cyan]{colab.estimated_compute_units:.2f} compute units[/cyan]"
    )
    if nb_path:
        console.print(f"[green]Exported Colab notebook template to {nb_path}[/green]")


@app.command()
def export(
    output: Annotated[Path, typer.Option("--output", "-o", help="Destination file path.")],
    fmt: Annotated[str, typer.Option("--format", "-f", help="Format: json, csv, markdown, svg, or hardware-json.")] = "json",
) -> None:
    """Export hardware profiles or scientific research benchmark reports."""
    fmt_l = fmt.strip().lower()
    if fmt_l == "hardware-json":
        hw = detect_hardware()
        out = output.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hw.model_dump(mode="json"), indent=2), encoding="utf-8")
        console.print(f"Exported hardware profile to {out}")
        return

    reports = BenchmarkStore().list_reports(limit=200)
    if fmt_l == "json":
        p = export_research_json(reports, output)
    elif fmt_l == "csv":
        p = export_research_csv(reports, output)
    elif fmt_l in {"md", "markdown"}:
        p = output.expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(generate_technical_report(reports), encoding="utf-8")
    elif fmt_l == "svg":
        from ramcheck.research import extract_observations

        p = output.expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(generate_svg_bar_chart(extract_observations(reports)), encoding="utf-8")
    else:
        typer.echo(f"Unsupported format '{fmt}'. Use json, csv, markdown, svg, or hardware-json.", err=True)
        raise typer.Exit(code=2)
    console.print(f"Exported {fmt_l} report ({len(reports)} measured runs) to {p}")


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host (defaults to localhost 127.0.0.1).")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1024, max=65535)] = 8765,
) -> None:
    """Start the optional local-only YAAI integration HTTP server."""
    console.print(f"Starting RAMCheck AI YAAI integration server on http://{host}:{port}")
    serve_yaai_api(host=host, port=port)


@app.command()
def ui() -> None:
    """Launch the RAMCheck AI PySide6 desktop application."""
    from ramcheck.ui import main as ui_main

    ui_main()


def main() -> None:
    """CLI entrypoint."""
    app()


if __name__ == "__main__":
    main()
