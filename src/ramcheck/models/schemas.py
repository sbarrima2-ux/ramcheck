"""Typed schemas for verified AI model configurations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["text", "vision", "audio", "embedding"]


def _default_modalities() -> list[Modality]:
    return ["text"]


class ModelConfig(BaseModel):
    """A single verified AI model + quantization configuration."""

    id: str
    name: str
    version: str
    family: str
    parameter_count_b: float = Field(gt=0.0, description="Parameter count in billions.")
    quantization: str
    bits_per_weight: float = Field(gt=0.0, le=32.0)
    file_size_gb: float = Field(gt=0.0, description="Approximate artifact size in GiB.")
    estimated_runtime_ram_gb: float = Field(gt=0.0, description="Baseline runtime memory at recommended context.")
    kv_cache_mb_per_1k_ctx: float = Field(ge=0.0, description="KV cache memory in MiB per 1,024 context tokens (FP16 KV).")
    num_layers: int = Field(ge=1)
    num_kv_heads: int = Field(ge=0)
    head_dim: int = Field(ge=0)
    max_context_length: int = Field(ge=1)
    recommended_context_length: int = Field(ge=1)
    supported_backends: list[str] = Field(default_factory=list)
    modalities: list[Modality] = Field(default_factory=_default_modalities)
    strengths: list[str] = Field(default_factory=list)
    license: str
    download_url: str
    spec_source: str
    verification_date: str
    sha256: str | None = None
    is_custom_local: bool = False
    local_path: str | None = None
