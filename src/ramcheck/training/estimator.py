"""Training compatibility estimator, Google Colab calculator, and notebook exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ramcheck.hardware.schemas import HardwareProfile

TrainingMethod = Literal["LoRA", "QLoRA", "SFT", "Distillation", "Apple MLX", "Unsloth"]
TrainingPrecision = Literal["4bit", "8bit", "fp16", "bf16", "fp32"]
OptimizerType = Literal["adamw_torch", "adamw_8bit", "paged_adamw_8bit", "sgd", "adafactor"]

# Configurable default Google Colab compute-unit consumption rates (units/hour)
DEFAULT_COLAB_RATES_PER_HOUR: dict[str, float] = {
    "T4 (16 GB)": 1.96,
    "L4 (24 GB)": 4.82,
    "A100 (40 GB)": 11.77,
    "V100 (16 GB)": 5.36,
}


class TrainingConfigRequest(BaseModel):
    """Configuration inputs for training compatibility estimation."""

    model_name: str = "Qwen2.5-3B-Instruct"
    parameter_count_b: float = Field(gt=0.05, le=200.0)
    method: TrainingMethod = "QLoRA"
    precision: TrainingPrecision = "4bit"
    lora_rank: int = Field(default=16, ge=4, le=256)
    sequence_length: int = Field(default=2048, ge=128, le=32768)
    micro_batch_size: int = Field(default=1, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=128)
    optimizer: OptimizerType = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    num_layers: int = Field(default=32, ge=1, le=128)
    hidden_size: int = Field(default=2560, ge=256, le=16384)
    teacher_parameter_count_b: float | None = Field(default=None, gt=0.1, le=200.0)


class TrainingMemoryBreakdown(BaseModel):
    """Detailed breakdown of estimated training memory in GiB."""

    base_weights_gb: float
    trainable_params_millions: float
    lora_adapters_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    framework_overhead_gb: float
    total_estimated_memory_gb: float


class TrainingCompatibilityReport(BaseModel):
    """Assessment of local training feasibility across accelerators (never based on RAM alone)."""

    config: TrainingConfigRequest
    memory: TrainingMemoryBreakdown
    cuda_training_supported: bool
    apple_silicon_training_supported: bool
    cpu_experiment_supported: bool
    recommended_execution_mode: str
    verdict: Literal["Feasible locally", "Experimental / Tight margin", "Insufficient local resources (Cloud recommended)"]
    recommend_cloud: bool
    recommended_cloud_gpu: str
    warnings: list[str] = Field(default_factory=list)
    explanation: str
    estimate_source: Literal["analytical_estimate"] = "analytical_estimate"
    executed_locally: bool = False


class ColabEstimate(BaseModel):
    """Configurable Google Colab compute-unit and cost-time projection."""

    gpu_tier: str
    rate_units_per_hour: float
    estimated_hours: float
    estimated_compute_units: float
    effective_batch_size: int
    notes: str


def estimate_training_memory(req: TrainingConfigRequest) -> TrainingMemoryBreakdown:
    """Estimate memory footprint for LoRA, QLoRA, or full SFT."""
    # Base weight bytes per param
    bytes_per_weight = {
        "4bit": 0.56,
        "8bit": 1.05,
        "fp16": 2.0,
        "bf16": 2.0,
        "fp32": 4.0,
    }[req.precision]
    if req.method in {"QLoRA", "Unsloth"} and req.precision not in {"4bit", "8bit"}:
        bytes_per_weight = 0.56

    base_weights_gb = round((req.parameter_count_b * 1e9 * bytes_per_weight) / (1024**3), 3)
    if req.method == "Distillation":
        teacher_b = req.teacher_parameter_count_b or (req.parameter_count_b * 2.0)
        # Teacher weights typically loaded frozen in 4-bit/8-bit
        base_weights_gb = round(base_weights_gb + (teacher_b * 1e9 * 0.56) / (1024**3), 3)

    if req.method == "SFT":
        trainable_params = req.parameter_count_b * 1e9
    else:
        # LoRA/QLoRA/Unsloth/MLX/Distillation student adapter params across q,k,v,o + mlp projections
        trainable_params = float(req.num_layers * 8 * 2 * req.hidden_size * req.lora_rank)

    trainable_millions = round(trainable_params / 1e6, 2)
    adapter_bytes = 2.0 if req.method != "SFT" else 0.0
    lora_adapters_gb = round((trainable_params * adapter_bytes) / (1024**3), 3)

    grad_bytes = 4.0 if req.precision == "fp32" else 2.0
    gradients_gb = round((trainable_params * grad_bytes) / (1024**3), 3)

    opt_bytes_per_param = {
        "adamw_torch": 8.0,
        "adamw_8bit": 2.0,
        "paged_adamw_8bit": 2.0,
        "adafactor": 4.0,
        "sgd": 4.0,
    }[req.optimizer]
    optimizer_gb = round((trainable_params * opt_bytes_per_param) / (1024**3), 3)

    ckpt_factor = 0.28 if req.gradient_checkpointing else 1.0
    if req.method == "Unsloth":
        ckpt_factor *= 0.65  # Unsloth gradient checkpointing & fused kernels reduce activation footprint
    act_bytes = req.micro_batch_size * req.sequence_length * req.hidden_size * req.num_layers * 10.0 * ckpt_factor
    if req.method == "Distillation":
        act_bytes *= 1.35  # Teacher + student logits KL-divergence buffer
    activations_gb = round(act_bytes / (1024**3), 3)

    overhead_gb = 0.85 if req.parameter_count_b >= 3.0 else 0.55
    total_gb = round(
        base_weights_gb + lora_adapters_gb + gradients_gb + optimizer_gb + activations_gb + overhead_gb,
        2,
    )

    return TrainingMemoryBreakdown(
        base_weights_gb=base_weights_gb,
        trainable_params_millions=trainable_millions,
        lora_adapters_gb=lora_adapters_gb,
        gradients_gb=gradients_gb,
        optimizer_states_gb=optimizer_gb,
        activations_gb=activations_gb,
        framework_overhead_gb=overhead_gb,
        total_estimated_memory_gb=total_gb,
    )


def evaluate_training_compatibility(
    hw: HardwareProfile,
    req: TrainingConfigRequest,
) -> TrainingCompatibilityReport:
    """Assess training feasibility without relying on system RAM alone."""
    mem = estimate_training_memory(req)
    warnings: list[str] = []

    # Determine accelerator-specific capacities (never assume RAM alone suffices)
    cuda_vram_gb = 0.0
    if hw.accelerators.cuda_available:
        for g in hw.gpus:
            if g.manufacturer == "NVIDIA" and g.vram_total_bytes:
                cuda_vram_gb = max(cuda_vram_gb, round((g.vram_available_bytes or g.vram_total_bytes) / (1024**3), 2))

    apple_unified_cap_gb = 0.0
    if hw.accelerators.apple_silicon_unified and hw.accelerators.metal_available:
        # Leave at least 2 GB for macOS even during training
        apple_unified_cap_gb = round(min(hw.memory.total_gb * 0.72, max(0.0, hw.memory.total_gb - 2.2)), 2)

    cuda_ok = hw.accelerators.cuda_available and cuda_vram_gb >= mem.total_estimated_memory_gb
    # QLoRA bitsandbytes 4-bit is CUDA-centric; Apple Silicon uses MLX LoRA in 4-bit/fp16
    apple_ok = (
        hw.accelerators.apple_silicon_unified
        and hw.accelerators.metal_available
        and req.method in {"LoRA", "QLoRA", "Apple MLX"}
        and apple_unified_cap_gb >= mem.total_estimated_memory_gb
    )
    cpu_ok = hw.memory.available_gb >= mem.total_estimated_memory_gb and req.parameter_count_b <= 3.5

    if req.method == "SFT" and req.parameter_count_b >= 3.0 and not cuda_ok:
        warnings.append("Full Supervised Fine-Tuning (SFT) of >=3B models generally requires high-VRAM CUDA GPUs.")
    if req.method == "Unsloth" and not hw.accelerators.cuda_available:
        warnings.append("Unsloth requires an NVIDIA CUDA GPU (Ampere/Turing/Hopper); use Google Colab or Apple MLX locally.")
    if req.method == "Distillation" and not cuda_ok:
        warnings.append("Knowledge distillation holds both teacher and student weights in memory; cloud CUDA GPU recommended.")
    if not hw.accelerators.cuda_available and req.method == "QLoRA":
        warnings.append("bitsandbytes QLoRA requires NVIDIA CUDA; on Apple Silicon use MLX-LM LoRA instead.")
    if hw.power_thermal.battery_present and hw.power_thermal.power_plugged is False:
        warnings.append("Training on battery is discouraged due to high sustained power draw and thermal throttling.")
    if cpu_ok and not cuda_ok and not apple_ok:
        warnings.append("CPU-only training is extremely slow and suitable only for tiny debugging experiments.")

    if cuda_ok:
        mode = f"NVIDIA CUDA ({cuda_vram_gb:.1f} GB VRAM)"
        verdict: Literal["Feasible locally", "Experimental / Tight margin", "Insufficient local resources (Cloud recommended)"] = (
            "Feasible locally"
            if cuda_vram_gb >= mem.total_estimated_memory_gb * 1.15
            else "Experimental / Tight margin"
        )
        recommend_cloud = False
    elif apple_ok:
        mode = f"Apple Silicon MLX LoRA ({apple_unified_cap_gb:.1f} GB Metal budget)"
        verdict = (
            "Feasible locally"
            if apple_unified_cap_gb >= mem.total_estimated_memory_gb * 1.18
            else "Experimental / Tight margin"
        )
        recommend_cloud = False
    elif cpu_ok:
        mode = "CPU Experiment (very slow; tiny dataset only)"
        verdict = "Experimental / Tight margin"
        recommend_cloud = True
    else:
        mode = "Cloud GPU recommended"
        verdict = "Insufficient local resources (Cloud recommended)"
        recommend_cloud = True

    if mem.total_estimated_memory_gb <= 14.0:
        cloud_gpu = "T4 (16 GB)"
    elif mem.total_estimated_memory_gb <= 21.5:
        cloud_gpu = "L4 (24 GB)"
    else:
        cloud_gpu = "A100 (40 GB)"

    explanation = (
        f"{req.method} ({req.precision}, rank={req.lora_rank}, seq={req.sequence_length}, batch={req.micro_batch_size}) "
        f"on {req.model_name} (~{req.parameter_count_b}B) requires ~{mem.total_estimated_memory_gb:.2f} GB "
        f"({mem.base_weights_gb:.2f} GB weights + {mem.optimizer_states_gb:.2f} GB optimizer + "
        f"{mem.activations_gb:.2f} GB activations). Verdict: {verdict}."
    )

    return TrainingCompatibilityReport(
        config=req,
        memory=mem,
        cuda_training_supported=cuda_ok,
        apple_silicon_training_supported=apple_ok,
        cpu_experiment_supported=cpu_ok,
        recommended_execution_mode=mode,
        verdict=verdict,
        recommend_cloud=recommend_cloud,
        recommended_cloud_gpu=cloud_gpu,
        warnings=warnings,
        explanation=explanation,
    )


def estimate_colab_compute_units(
    req: TrainingConfigRequest,
    *,
    dataset_examples: int = 1000,
    epochs: int = 3,
    gpu_tier: str = "T4 (16 GB)",
    custom_rate_per_hour: float | None = None,
) -> ColabEstimate:
    """Calculate projected Google Colab compute units using configurable consumption rates."""
    rate = (
        custom_rate_per_hour
        if custom_rate_per_hour is not None
        else DEFAULT_COLAB_RATES_PER_HOUR.get(gpu_tier, 1.96)
    )
    eff_batch = req.micro_batch_size * req.gradient_accumulation_steps
    total_steps = max(1, (dataset_examples * epochs) // eff_batch)

    # Approximate seconds per optimizer step scaled by model size, seq length, and GPU speed factor
    gpu_speed_factor = {
        "T4 (16 GB)": 1.0,
        "V100 (16 GB)": 0.65,
        "L4 (24 GB)": 0.55,
        "A100 (40 GB)": 0.25,
    }.get(gpu_tier, 1.0)
    sec_per_step = (
        max(0.8, req.parameter_count_b * 1.4)
        * (req.sequence_length / 1024.0)
        * (eff_batch / 8.0)
        * gpu_speed_factor
    )
    if req.gradient_checkpointing:
        sec_per_step *= 1.25

    hours = round(max(0.05, (total_steps * sec_per_step) / 3600.0 + 0.1), 2)
    units = round(hours * rate, 2)
    return ColabEstimate(
        gpu_tier=gpu_tier,
        rate_units_per_hour=rate,
        estimated_hours=hours,
        estimated_compute_units=units,
        effective_batch_size=eff_batch,
        notes=(
            f"Based on {dataset_examples} examples x {epochs} epochs = {total_steps} steps "
            f"(effective batch {eff_batch}) at {rate:.2f} compute units/hr."
        ),
    )


def export_training_config_json(req: TrainingConfigRequest, out_path: str | Path) -> Path:
    """Export training configuration as reproducible JSON."""
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(req.model_dump(mode="json"), indent=2), encoding="utf-8")
    return p


def export_colab_notebook(req: TrainingConfigRequest, out_path: str | Path) -> Path:
    """Generate an executable Jupyter/Colab `.ipynb` template covering GPU check, prep, eval, training, and GGUF export."""
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    def _code_cell(lines: list[str]) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in lines],
        }

    def _md_cell(lines: list[str]) -> dict[str, Any]:
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in lines],
        }

    is_unsloth = req.method == "Unsloth"
    cells: list[dict[str, Any]] = [
        _md_cell([
            f"# RAMCheck AI Executable Training Notebook: {req.model_name}",
            f"- Method: `{req.method}` | Precision: `{req.precision}` | LoRA Rank: `{req.lora_rank}` | Sequence Length: `{req.sequence_length}`",
            "- Notice: This template was analytically sized by RAMCheck AI and has not yet been executed.",
        ]),
        _md_cell(["## 1. GPU Detection & Environment Setup"]),
        _code_cell([
            "import torch",
            "assert torch.cuda.is_available(), 'CUDA GPU required in Colab Runtime -> Change runtime type -> GPU'",
            "gpu_name = torch.cuda.get_device_name(0)",
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)",
            "print(f'Detected GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)')",
            "!pip install -q transformers datasets peft trl accelerate bitsandbytes"
            + (" unsloth" if is_unsloth else ""),
        ]),
        _md_cell(["## 2. Dataset Preparation"]),
        _code_cell([
            "from datasets import load_dataset",
            "# Replace with your own JSONL/HF dataset",
            "raw_ds = load_dataset('tatsu-lab/alpaca', split='train[:200]')",
            "split_ds = raw_ds.train_test_split(test_size=0.1, seed=42)",
            "train_dataset, eval_dataset = split_ds['train'], split_ds['test']",
            "def format_prompt(ex):",
            "    return {'text': f\"### Instruction:\\n{ex['instruction']}\\n\\n### Response:\\n{ex['output']}\"}",
            "train_dataset = train_dataset.map(format_prompt)",
            "eval_dataset = eval_dataset.map(format_prompt)",
            "print(f'Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset)}')",
        ]),
        _md_cell(["## 3. Baseline Evaluation (Pre-Training)"]),
        _code_cell([
            "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig",
            f'MODEL_NAME = "{req.model_name}"',
            "bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)"
            if req.precision == "4bit"
            else "bnb_cfg = None",
            "tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)",
            "if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token",
            "model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_cfg, device_map='auto')",
            "def eval_perplexity(mdl, ds, max_items=10):",
            "    losses = []",
            "    mdl.eval()",
            "    with torch.no_grad():",
            "        for row in ds.select(range(min(max_items, len(ds)))):",
            f"            enc = tokenizer(row['text'], return_tensors='pt', truncation=True, max_length={req.sequence_length}).to(mdl.device)",
            "            out = mdl(**enc, labels=enc['input_ids'])",
            "            losses.append(float(out.loss))",
            "    mean_loss = sum(losses) / max(1, len(losses))",
            "    return round(mean_loss, 4), round(float(torch.exp(torch.tensor(mean_loss))), 2)",
            "base_loss, base_ppl = eval_perplexity(model, eval_dataset)",
            "print(f'Baseline eval loss={base_loss}, perplexity={base_ppl}')",
        ]),
        _md_cell(["## 4 & 5. Training Configuration & Checkpoint Management"]),
        _code_cell([
            "from peft import LoraConfig",
            "from trl import SFTTrainer, SFTConfig",
            f"peft_config = LoraConfig(r={req.lora_rank}, lora_alpha={req.lora_rank * 2}, lora_dropout=0.05, task_type='CAUSAL_LM')",
            "sft_args = SFTConfig(",
            "    output_dir='./ramcheck_checkpoints',",
            f"    per_device_train_batch_size={req.micro_batch_size},",
            f"    gradient_accumulation_steps={req.gradient_accumulation_steps},",
            "    num_train_epochs=1,",
            "    learning_rate=2e-4,",
            f"    optim='{req.optimizer}',",
            f"    gradient_checkpointing={req.gradient_checkpointing},",
            "    save_strategy='steps',",
            "    save_steps=25,",
            "    save_total_limit=2,",
            "    logging_steps=5,",
            f"    max_seq_length={req.sequence_length},",
            ")",
            "trainer = SFTTrainer(model=model, train_dataset=train_dataset, peft_config=peft_config, args=sft_args, dataset_text_field='text')",
            "trainer.train()",
        ]),
        _md_cell(["## 6. Independent Post-Training Evaluation"]),
        _code_cell([
            "post_loss, post_ppl = eval_perplexity(trainer.model, eval_dataset)",
            "print(f'Post-training eval loss={post_loss} (was {base_loss}), perplexity={post_ppl} (was {base_ppl})')",
        ]),
        _md_cell(["## 7. Adapter Export"]),
        _code_cell([
            "ADAPTER_DIR = './ramcheck_lora_adapter'",
            "trainer.model.save_pretrained(ADAPTER_DIR)",
            "tokenizer.save_pretrained(ADAPTER_DIR)",
            "print('Saved LoRA adapter to', ADAPTER_DIR)",
        ]),
        _md_cell(["## 8. Optional GGUF Conversion (llama.cpp)"]),
        _code_cell([
            "# Merge adapter and convert to GGUF for local inference with RAMCheck / llama.cpp / Ollama",
            "# !git clone --depth 1 https://github.com/ggerganov/llama.cpp",
            "# !python llama.cpp/convert_hf_to_gguf.py ./ramcheck_merged_hf --outtype q8_0 --outfile model-q8_0.gguf",
            "print('Follow commented commands above after merging LoRA weights to export GGUF.')",
        ]),
    ]

    notebook: dict[str, Any] = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }
    p.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return p
