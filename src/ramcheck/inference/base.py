"""Abstract base class for AI inference backend adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.schemas import BackendStatus, InferenceMeasurement, InferenceRequest


class BackendAdapter(ABC):
    """Modular adapter contract for local AI runtimes."""

    name: str

    @abstractmethod
    def detect(self, hw: HardwareProfile) -> BackendStatus:
        """Detect installation, version, acceleration modes, and local models."""

    @abstractmethod
    def run_inference(self, request: InferenceRequest, hw: HardwareProfile) -> InferenceMeasurement:
        """Run a real local inference prompt and return measured timings."""

    def unload_model(self, model_identifier: str) -> tuple[bool, str]:
        """Unload a loaded model from memory where supported by the backend."""
        return False, f"Explicit unload is not supported by {self.name} (process exits after run)."
