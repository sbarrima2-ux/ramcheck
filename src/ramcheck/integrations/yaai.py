"""YAAI integration: documented Python API and optional localhost-only FastAPI interface."""

import os
import secrets
from typing import Annotated, Any

from pydantic import BaseModel

from ramcheck import __app_name__, __version__
from ramcheck.benchmarking.schemas import BenchmarkReport
from ramcheck.benchmarking.storage import BenchmarkStore
from ramcheck.hardware.detector import detect_hardware
from ramcheck.hardware.schemas import HardwareProfile
from ramcheck.inference.registry import BackendRegistry
from ramcheck.models.catalog import ModelCatalog
from ramcheck.monitoring.monitor import MemoryAlert, ResourceMonitor, ResourceSnapshot
from ramcheck.recommendation.engine import build_auto_config, recommend_models
from ramcheck.recommendation.schemas import (
    ModelRecommendation,
    OptimalAutoConfig,
    PerformanceProfile,
)
from ramcheck.security.privacy import PrivacySettings
from ramcheck.training.estimator import (
    TrainingCompatibilityReport,
    TrainingConfigRequest,
    evaluate_training_compatibility,
)

API_VERSION = "0.2.0"
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver", "testclient"})


class AvailableMemorySummary(BaseModel):
    """Focused memory availability snapshot for external tools such as YAAI."""

    total_gb: float
    available_gb: float
    used_gb: float
    percent_used: float
    unified_memory: bool
    effective_vram_gb: float | None = None


class RAMCheckYAAIAPI:
    """Thread-safe Python integration API for YAAI and independent consumers."""

    def __init__(
        self,
        *,
        catalog: ModelCatalog | None = None,
        store: BenchmarkStore | None = None,
        monitor: ResourceMonitor | None = None,
        registry: BackendRegistry | None = None,
    ) -> None:
        self.catalog = catalog or ModelCatalog()
        self.store = store or BenchmarkStore()
        self.monitor = monitor or ResourceMonitor()
        self.registry = registry or BackendRegistry()

    def get_hardware_info(self) -> HardwareProfile:
        return detect_hardware()

    def get_available_memory(self) -> AvailableMemorySummary:
        hw = detect_hardware(top_process_limit=0)
        from ramcheck.recommendation.memory_math import get_effective_vram_gb

        return AvailableMemorySummary(
            total_gb=hw.memory.total_gb,
            available_gb=hw.memory.available_gb,
            used_gb=hw.memory.used_gb,
            percent_used=hw.memory.percent_used,
            unified_memory=hw.memory.unified_memory,
            effective_vram_gb=get_effective_vram_gb(hw),
        )

    def get_compatible_models(
        self,
        *,
        profile: PerformanceProfile = "general",
        limit: int = 15,
    ) -> list[ModelRecommendation]:
        hw = detect_hardware(top_process_limit=5)
        installed = self.registry.installed_names(hw)
        return recommend_models(
            hw,
            catalog=self.catalog,
            profile=profile,
            installed_backends=installed,
            limit=limit,
            include_incompatible=False,
        )

    def get_recommended_config(self, *, profile: PerformanceProfile = "general") -> OptimalAutoConfig:
        hw = detect_hardware(top_process_limit=5)
        installed = self.registry.installed_names(hw)
        return build_auto_config(hw, profile=profile, catalog=self.catalog, installed_backends=installed)

    def get_training_compatibility(self, request: TrainingConfigRequest) -> TrainingCompatibilityReport:
        hw = detect_hardware(top_process_limit=3)
        return evaluate_training_compatibility(hw, request)

    def get_benchmark_results(self, *, limit: int = 20) -> list[BenchmarkReport]:
        return self.store.list_reports(limit=limit)

    def get_resource_snapshot(self) -> ResourceSnapshot:
        hw = detect_hardware(top_process_limit=0)
        return self.monitor.sample(check_gpu=hw.accelerators.cuda_available)

    def get_low_memory_warnings(self) -> list[MemoryAlert]:
        snap = self.get_resource_snapshot()
        return snap.alerts


def create_yaai_fastapi_app(
    api: RAMCheckYAAIAPI | None = None,
    *,
    api_token: str | None = None,
) -> Any:
    """Create the optional FastAPI localhost integration app (requires `[api]` extra).

    Enforces localhost Host-header validation (DNS-rebinding defense),
    API versioning headers, bounded inputs, and optional Bearer token authentication.
    """
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import JSONResponse

    svc = api or RAMCheckYAAIAPI()
    expected_token = api_token if api_token is not None else os.environ.get("RAMCHECK_API_TOKEN")

    app = FastAPI(
        title=f"{__app_name__} YAAI Integration API",
        version=API_VERSION,
        description="Local-first hardware, recommendation, benchmark, and monitoring API for YAAI.",
    )

    @app.middleware("http")
    async def _local_security_middleware(request: Request, call_next: Any) -> Any:
        host_hdr = (request.headers.get("host") or "").split(":", 1)[0].strip().lower()
        if host_hdr and host_hdr not in _ALLOWED_LOCAL_HOSTS:
            return JSONResponse(status_code=403, content={"detail": f"Forbidden non-local Host header: {host_hdr}"})

        if expected_token and request.url.path != "/health":
            auth = request.headers.get("authorization") or ""
            prefix = "Bearer "
            supplied = auth[len(prefix) :] if auth.startswith(prefix) else ""
            if not supplied or not secrets.compare_digest(supplied, expected_token):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized: invalid or missing Bearer token."})

        response = await call_next(request)
        response.headers["X-API-Version"] = API_VERSION
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": __app_name__, "version": __version__, "api_version": API_VERSION}

    @app.get("/v1/version")
    def version_info() -> dict[str, str]:
        return {"service": __app_name__, "app_version": __version__, "api_version": API_VERSION}

    @app.get("/v1/hardware")
    def hardware() -> dict[str, Any]:
        return svc.get_hardware_info().model_dump(mode="json")

    @app.get("/v1/memory")
    def memory() -> dict[str, Any]:
        return svc.get_available_memory().model_dump(mode="json")

    @app.get("/v1/models/compatible")
    def compatible_models(
        profile: Annotated[PerformanceProfile, Query()] = "general",
        limit: Annotated[int, Query(ge=1, le=50)] = 15,
    ) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in svc.get_compatible_models(profile=profile, limit=limit)]

    @app.get("/v1/config/recommended")
    def recommended_config(profile: Annotated[PerformanceProfile, Query()] = "general") -> dict[str, Any]:
        return svc.get_recommended_config(profile=profile).model_dump(mode="json")

    @app.post("/v1/training/compatibility")
    def training_compatibility(request: TrainingConfigRequest) -> dict[str, Any]:
        if len(request.model_name) > 160:
            raise HTTPException(status_code=400, detail="model_name exceeds maximum length (160).")
        return svc.get_training_compatibility(request).model_dump(mode="json")

    @app.get("/v1/benchmarks")
    def benchmarks(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[dict[str, Any]]:
        return [b.model_dump(mode="json") for b in svc.get_benchmark_results(limit=limit)]

    @app.get("/v1/monitor/snapshot")
    def monitor_snapshot() -> dict[str, Any]:
        return svc.get_resource_snapshot().model_dump(mode="json")

    @app.get("/v1/monitor/warnings")
    def monitor_warnings() -> list[dict[str, Any]]:
        return [w.model_dump(mode="json") for w in svc.get_low_memory_warnings()]

    return app


def serve_yaai_api(host: str | None = None, port: int | None = None) -> None:
    """Serve the optional YAAI integration HTTP server bound strictly to localhost by default."""
    import uvicorn

    settings = PrivacySettings()
    bind_host = host or settings.yaai_http_bind_host
    if bind_host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"Refusing to bind YAAI HTTP server to non-localhost address '{bind_host}'.")
    bind_port = port or settings.yaai_http_port
    app = create_yaai_fastapi_app()
    uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")
