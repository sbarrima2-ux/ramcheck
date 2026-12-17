"""Minimal, dependency-free GGUF binary header parser for local model inspection."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"

# GGUF value type codes
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

# Common llama.cpp file_type enum values
_FILE_TYPE_MAP: dict[int, tuple[str, float]] = {
    0: ("F32", 32.0),
    1: ("F16", 16.0),
    2: ("Q4_0", 4.5),
    3: ("Q4_1", 5.0),
    7: ("Q8_0", 8.5),
    8: ("Q5_0", 5.5),
    9: ("Q5_1", 6.0),
    10: ("Q2_K", 3.35),
    11: ("Q3_K_S", 3.5),
    12: ("Q3_K_M", 3.9),
    13: ("Q3_K_L", 4.3),
    14: ("Q4_K_S", 4.58),
    15: ("Q4_K_M", 4.85),
    16: ("Q5_K_S", 5.54),
    17: ("Q5_K_M", 5.69),
    18: ("Q6_K", 6.56),
    19: ("IQ2_XXS", 2.06),
    20: ("IQ2_XS", 2.31),
    21: ("IQ3_XXS", 3.06),
    22: ("IQ1_S", 1.56),
    23: ("IQ4_NL", 4.5),
    24: ("IQ3_S", 3.44),
    25: ("IQ2_S", 2.5),
    26: ("IQ4_XS", 4.25),
}


@dataclass(frozen=True)
class GGUFMetadata:
    """Extracted metadata from a local GGUF file header."""

    path: str
    display_name: str
    version: int
    tensor_count: int
    kv_count: int
    file_size_bytes: int
    architecture: str | None
    name: str | None
    context_length: int | None
    block_count: int | None
    head_count_kv: int | None
    embedding_length: int | None
    head_count: int | None
    quantization: str
    bits_per_weight: float


def _read_string(fh: Any) -> str:
    (length,) = struct.unpack("<Q", fh.read(8))
    if length > 16_777_216:
        raise ValueError("GGUF string length exceeds safety limit.")
    raw = bytes(fh.read(length))
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_value(fh: Any, val_type: int, *, read_val: bool = True) -> Any:
    if val_type == _GGUF_TYPE_UINT8:
        v = struct.unpack("<B", fh.read(1))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_INT8:
        v = struct.unpack("<b", fh.read(1))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_UINT16:
        v = struct.unpack("<H", fh.read(2))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_INT16:
        v = struct.unpack("<h", fh.read(2))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_UINT32:
        v = struct.unpack("<I", fh.read(4))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_INT32:
        v = struct.unpack("<i", fh.read(4))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_FLOAT32:
        v = struct.unpack("<f", fh.read(4))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_BOOL:
        v = bool(struct.unpack("<?", fh.read(1))[0])
        return v if read_val else None
    if val_type == _GGUF_TYPE_STRING:
        s = _read_string(fh)
        return s if read_val else None
    if val_type == _GGUF_TYPE_UINT64:
        v = struct.unpack("<Q", fh.read(8))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_INT64:
        v = struct.unpack("<q", fh.read(8))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_FLOAT64:
        v = struct.unpack("<d", fh.read(8))[0]
        return v if read_val else None
    if val_type == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        if count > 2_000_000:
            raise ValueError("GGUF array length exceeds safety limit.")
        for _ in range(count):
            _skip_or_read_value(fh, elem_type, read_val=False)
        return None
    raise ValueError(f"Unsupported GGUF value type: {val_type}")


def parse_gguf_header(path: str | Path, *, require_tensors: bool = False) -> GGUFMetadata:
    """Parse a GGUF file header safely without loading model tensor weights."""
    raw_path = Path(path).expanduser()
    display_name = raw_path.name
    file_path = raw_path.resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")

    size_bytes = file_path.stat().st_size
    if size_bytes < 24:
        raise ValueError(f"GGUF file is truncated ({size_bytes} bytes < 24-byte header).")

    with file_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}).")
        (version,) = struct.unpack("<I", fh.read(4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        tensor_count, kv_count = struct.unpack("<QQ", fh.read(16))
        if require_tensors and tensor_count == 0:
            raise ValueError("Corrupted or empty GGUF model: tensor_count is 0.")
        if kv_count > 50_000:
            raise ValueError("GGUF metadata KV count exceeds safety limit.")

        wanted_suffixes = {
            "general.architecture",
            "general.name",
            "general.file_type",
            ".context_length",
            ".block_count",
            ".attention.head_count_kv",
            ".attention.head_count",
            ".embedding_length",
        }
        kv: dict[str, Any] = {}
        try:
            for _ in range(kv_count):
                key = _read_string(fh)
                (vtype,) = struct.unpack("<I", fh.read(4))
                keep = key in wanted_suffixes or any(key.endswith(s) for s in wanted_suffixes)
                val = _skip_or_read_value(fh, vtype, read_val=keep)
                if keep and val is not None:
                    kv[key] = val
        except struct.error as exc:
            raise ValueError("Truncated or corrupted GGUF metadata header.") from exc

    arch = str(kv.get("general.architecture")) if "general.architecture" in kv else None
    name = str(kv.get("general.name")) if "general.name" in kv else raw_path.stem
    file_type = kv.get("general.file_type")
    quant_name, bpw = (
        _FILE_TYPE_MAP.get(int(file_type), ("Unknown", 4.85))
        if isinstance(file_type, int)
        else ("Unknown", 4.85)
    )
    if "IQ1_S" in display_name.upper():
        quant_name, bpw = ("IQ1_S", 1.56)

    def _arch_int(suffix: str) -> int | None:
        if arch and f"{arch}.{suffix}" in kv:
            val = kv[f"{arch}.{suffix}"]
            return int(val) if isinstance(val, int) else None
        for k, val in kv.items():
            if k.endswith(f".{suffix}") and isinstance(val, int):
                return int(val)
        return None

    return GGUFMetadata(
        path=str(file_path),
        display_name=display_name,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        file_size_bytes=size_bytes,
        architecture=arch,
        name=name,
        context_length=_arch_int("context_length"),
        block_count=_arch_int("block_count"),
        head_count_kv=_arch_int("attention.head_count_kv"),
        embedding_length=_arch_int("embedding_length"),
        head_count=_arch_int("attention.head_count"),
        quantization=quant_name,
        bits_per_weight=bpw,
    )


def verify_gguf_integrity(path: str | Path) -> tuple[bool, str]:
    """Validate that a GGUF file has a valid header, non-zero tensors, and uncorrupted KV metadata."""
    try:
        meta = parse_gguf_header(path, require_tensors=True)
        return True, f"Valid GGUF v{meta.version} ({meta.tensor_count} tensors, arch={meta.architecture or 'unknown'})."
    except (OSError, ValueError) as exc:
        return False, str(exc)
