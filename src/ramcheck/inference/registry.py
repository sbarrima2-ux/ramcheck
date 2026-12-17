"""Registry and detection orchestrator for all supported AI backends."""

from __future__ import annotations

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.adapters import (
    BitNetAdapter,
    HuggingFaceTransformersAdapter,
    LlamaCppAdapter,
    MLXLMAdapter,
    OllamaAdapter,
    ONNXRuntimeAdapter,
    OpenVINOAdapter,
    WhisperCppAdapter,
)
from ramcheck.inference.base import BackendAdapter
from ramcheck.inference.schemas import BackendStatus


class BackendRegistry:
    """Central registry of modular AI backend adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, BackendAdapter] = {
            adapter.name.lower(): adapter
            for adapter in (
                LlamaCppAdapter(),
                OllamaAdapter(),
                MLXLMAdapter(),
                HuggingFaceTransformersAdapter(),
                ONNXRuntimeAdapter(),
                OpenVINOAdapter(),
                BitNetAdapter(),
                WhisperCppAdapter(),
            )
        }

    def list_adapters(self) -> list[BackendAdapter]:
        return list(self._adapters.values())

    def get(self, name: str) -> BackendAdapter | None:
        return self._adapters.get(name.strip().lower())

    def detect_all(self, hw: HardwareProfile) -> list[BackendStatus]:
        return [adapter.detect(hw) for adapter in self._adapters.values()]

    def installed_names(self, hw: HardwareProfile) -> set[str]:
        return {status.name for status in self.detect_all(hw) if status.installed}
