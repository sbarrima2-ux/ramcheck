"""Tests for YAAI Python/FastAPI integration and PySide6 desktop GUI smoke tests."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient

from ramcheck.integrations import RAMCheckYAAIAPI, create_yaai_fastapi_app
from ramcheck.training import TrainingConfigRequest


def test_yaai_python_api() -> None:
    api = RAMCheckYAAIAPI()
    hw = api.get_hardware_info()
    assert hw.memory.total_bytes > 0

    mem = api.get_available_memory()
    assert mem.total_gb > 0

    compat = api.get_compatible_models(profile="general", limit=5)
    assert len(compat) <= 5

    cfg = api.get_recommended_config(profile="coding")
    assert cfg.profile == "coding"

    train_rep = api.get_training_compatibility(TrainingConfigRequest(parameter_count_b=3.09))
    assert train_rep.memory.total_estimated_memory_gb > 0

    snap = api.get_resource_snapshot()
    assert snap.ram_total_gb > 0

    warnings = api.get_low_memory_warnings()
    assert isinstance(warnings, list)

    benches = api.get_benchmark_results(limit=5)
    assert isinstance(benches, list)


def test_yaai_fastapi_endpoints() -> None:
    app = create_yaai_fastapi_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    assert client.get("/v1/hardware").status_code == 200
    assert client.get("/v1/memory").status_code == 200
    assert client.get("/v1/models/compatible?profile=general&limit=3").status_code == 200
    assert client.get("/v1/config/recommended?profile=general").status_code == 200
    assert client.get("/v1/benchmarks").status_code == 200
    assert client.get("/v1/monitor/snapshot").status_code == 200
    assert client.get("/v1/monitor/warnings").status_code == 200

    r_train = client.post(
        "/v1/training/compatibility",
        json={"model_name": "Qwen2.5-3B-Instruct", "parameter_count_b": 3.09, "method": "QLoRA"},
    )
    assert r_train.status_code == 200
    assert "verdict" in r_train.json()


def test_gui_smoke_all_10_pages_themes_and_modes() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from ramcheck.ui import RAMCheckMainWindow

    qapp = QApplication.instance() or QApplication([])
    assert qapp is not None
    win = RAMCheckMainWindow()
    assert win.nav_list.count() == 10
    assert win.stack.count() == 10

    for idx in range(10):
        win.nav_list.setCurrentRow(idx)
        assert win.stack.currentIndex() == idx

    win.set_dark_theme(False)
    assert win.dark_theme is False
    win.set_dark_theme(True)
    assert win.dark_theme is True

    win.set_advanced_mode(True)
    assert win.advanced_mode is True
    win.set_advanced_mode(False)
    assert win.advanced_mode is False

    win.close()
