"""Verified AI model database and GGUF metadata utilities."""

from ramcheck.models.catalog import (
    ModelCatalog,
    build_builtin_catalog,
    import_local_gguf,
    load_custom_models,
)
from ramcheck.models.gguf import GGUFMetadata, parse_gguf_header, verify_gguf_integrity
from ramcheck.models.schemas import Modality, ModelConfig

__all__ = [
    "GGUFMetadata",
    "Modality",
    "ModelCatalog",
    "ModelConfig",
    "build_builtin_catalog",
    "import_local_gguf",
    "load_custom_models",
    "parse_gguf_header",
    "verify_gguf_integrity",
]
