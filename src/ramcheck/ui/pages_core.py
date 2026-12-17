"""Pages 1-5: Dashboard, Recommendations, Comparison, Live Monitor, and Benchmark Lab."""

from __future__ import annotations

import threading

import pyqtgraph as pg
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ramcheck.benchmarking import (
    STANDARD_WORKLOADS,
    BenchmarkConfig,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkStore,
)
from ramcheck.hardware import HardwareProfile, detect_hardware
from ramcheck.inference import BackendRegistry
from ramcheck.models import ModelCatalog
from ramcheck.monitoring import ResourceMonitor
from ramcheck.recommendation import (
    ALL_PROFILES,
    ModelRecommendation,
    PerformanceProfile,
    build_auto_config,
    compare_models,
    recommend_models,
)
from ramcheck.ui.theme import tier_color_hex
from ramcheck.ui.widgets import InfoCard, make_section_title, populate_table_row


class HardwareDashboardPage(QWidget):
    """Page 1: Hardware Dashboard."""

    def __init__(self, hw: HardwareProfile, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.advanced_mode = False
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        top_row = QHBoxLayout()
        top_row.addWidget(make_section_title("Hardware Dashboard", "Verified local system specifications and acceleration status."))
        top_row.addStretch()
        self.refresh_btn = QPushButton("Re-scan Hardware")
        self.refresh_btn.clicked.connect(self.refresh)
        top_row.addWidget(self.refresh_btn)
        layout.addLayout(top_row)

        grid = QGridLayout()
        grid.setSpacing(10)
        self.cpu_card = InfoCard("Processor")
        self.ram_card = InfoCard("Memory (RAM)")
        self.gpu_card = InfoCard("GPU & VRAM")
        self.accel_card = InfoCard("Accelerators")
        self.storage_card = InfoCard("Storage")
        self.power_card = InfoCard("Power & Battery")

        grid.addWidget(self.cpu_card, 0, 0)
        grid.addWidget(self.ram_card, 0, 1)
        grid.addWidget(self.gpu_card, 0, 2)
        grid.addWidget(self.accel_card, 1, 0)
        grid.addWidget(self.storage_card, 1, 1)
        grid.addWidget(self.power_card, 1, 2)
        layout.addLayout(grid)

        self.notes_lbl = QLabel()
        self.notes_lbl.setWordWrap(True)
        self.notes_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        layout.addWidget(self.notes_lbl)

        self.proc_table = QTableWidget(0, 3)
        self.proc_table.setHorizontalHeaderLabels(["Process", "PID", "Memory (MB)"])
        self.proc_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.proc_table.setAlternatingRowColors(True)
        layout.addWidget(self.proc_table, stretch=1)

        self._render()

    def set_advanced_mode(self, enabled: bool) -> None:
        self.advanced_mode = enabled
        self._render()

    def refresh(self) -> None:
        self.hw = detect_hardware()
        self._render()

    def _render(self) -> None:
        hw = self.hw
        instr = ", ".join(hw.cpu.instructions) if hw.cpu.instructions else "None reported"
        cpu_sub = f"{hw.cpu.manufacturer} | {hw.cpu.physical_cores or '?'}P / {hw.cpu.logical_cores or '?'}L cores"
        if self.advanced_mode:
            cpu_sub += f"\nArch: {hw.cpu.architecture} | ISA: {instr}"
        self.cpu_card.set_content(hw.cpu.model_name, cpu_sub)

        mem_sub = f"{hw.memory.available_gb:.2f} GB free ({hw.memory.percent_used:.1f}% used)"
        if hw.memory.unified_memory:
            mem_sub += "\nApple Silicon Unified Memory"
        if self.advanced_mode:
            mem_sub += f"\nSwap used: {hw.memory.swap_used_bytes / (1024**3):.2f} GB"
        self.ram_card.set_content(f"{hw.memory.total_gb:.2f} GB", mem_sub)

        if hw.gpus:
            g0 = hw.gpus[0]
            vram = f"{g0.vram_total_gb:.2f} GB" if g0.vram_total_gb is not None else "VRAM unavailable"
            g_sub = f"{g0.manufacturer} | {vram} ({'Shared' if g0.vram_shared else 'Dedicated'})"
            if self.advanced_mode and g0.driver_version:
                g_sub += f"\nDriver: {g0.driver_version}"
            self.gpu_card.set_content(g0.name, g_sub)
        else:
            self.gpu_card.set_content("No GPU detected", "CPU-only execution")

        active_accels = []
        if hw.accelerators.metal_available:
            active_accels.append("Metal")
        if hw.accelerators.cuda_available:
            active_accels.append(f"CUDA {hw.accelerators.cuda_version or ''}".strip())
        if hw.accelerators.rocm_available:
            active_accels.append(f"ROCm {hw.accelerators.rocm_version or ''}".strip())
        if hw.accelerators.vulkan_available:
            active_accels.append("Vulkan")
        if hw.accelerators.intel_igpu_available:
            active_accels.append("Intel iGPU")
        self.accel_card.set_content(
            ", ".join(active_accels) if active_accels else "CPU Only",
            f"OS: {hw.os.system} {hw.os.release} ({hw.os.machine})",
        )

        self.storage_card.set_content(
            f"{hw.storage.free_gb:.1f} GB free",
            f"of {hw.storage.total_gb:.1f} GB | {hw.storage.disk_type} ({hw.storage.filesystem or 'Unknown FS'})",
        )

        if hw.power_thermal.battery_present is True:
            pct = f"{hw.power_thermal.battery_percent:.0f}%" if hw.power_thermal.battery_percent is not None else "?"
            st = "AC Power" if hw.power_thermal.power_plugged else "On Battery"
            self.power_card.set_content(pct, st)
        elif hw.power_thermal.battery_present is False:
            self.power_card.set_content("AC / Desktop", "No internal battery")
        else:
            self.power_card.set_content("Unavailable", "Battery sensor unreadable")

        vm_note = (
            f" | Environment: VM ({hw.virtualization.hypervisor or 'Virtual Machine'})"
            if hw.virtualization.is_virtual_machine
            else (" | Environment: Container" if hw.virtualization.is_container else " | Environment: Bare-metal")
        )
        unavail = ", ".join(hw.unavailable_metrics) if hw.unavailable_metrics else "All core metrics detected."
        self.notes_lbl.setText(f"Unavailable measurements (not fabricated): {unavail}{vm_note}")

        self.proc_table.setRowCount(len(hw.top_processes))
        for r, proc in enumerate(hw.top_processes):
            populate_table_row(self.proc_table, r, [proc.name, str(proc.pid), f"{proc.memory_mb:.1f}"])


class RecommendationsPage(QWidget):
    """Page 2: AI Model Recommendations."""

    def __init__(self, hw: HardwareProfile, catalog: ModelCatalog, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.catalog = catalog
        self.advanced_mode = False
        self._current_recs: list[ModelRecommendation] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("AI Model Recommendations", "Evidence-based compatibility and automatic profile tuning."))

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(list(ALL_PROFILES))
        self.profile_combo.currentTextChanged.connect(self.refresh)
        ctrl.addWidget(self.profile_combo)

        ctrl.addWidget(QLabel("KV Cache:"))
        self.kv_combo = QComboBox()
        self.kv_combo.addItems(["FP16", "Q8_0", "Q4_0"])
        self.kv_combo.currentTextChanged.connect(self.refresh)
        ctrl.addWidget(self.kv_combo)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Filter by model name or family...")
        self.search_box.textChanged.connect(self.refresh)
        ctrl.addWidget(self.search_box, stretch=1)

        self.refresh_btn = QPushButton("Recalculate")
        self.refresh_btn.clicked.connect(self.refresh)
        ctrl.addWidget(self.refresh_btn)
        layout.addLayout(ctrl)

        self.auto_banner = QLabel()
        self.auto_banner.setWordWrap(True)
        self.auto_banner.setStyleSheet("padding: 10px; border-radius: 8px; background-color: #1E3A8A; color: #EFF6FF;")
        layout.addWidget(self.auto_banner)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Model", "Quant", "Compatibility", "Score", "Footprint", "GPU Offload", "Est. tok/s*"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_select)
        layout.addWidget(self.table, stretch=1)

        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        self.detail_box.setMaximumHeight(130)
        layout.addWidget(self.detail_box)

        self.refresh()

    def set_advanced_mode(self, enabled: bool) -> None:
        self.advanced_mode = enabled
        self._on_select()

    def refresh(self) -> None:
        prof: PerformanceProfile = self.profile_combo.currentText()  # type: ignore[assignment]
        kv_bytes = {"FP16": 2.0, "Q8_0": 1.0, "Q4_0": 0.5}.get(self.kv_combo.currentText(), 2.0)
        installed = BackendRegistry().installed_names(self.hw)
        auto = build_auto_config(self.hw, profile=prof, catalog=self.catalog, installed_backends=installed)
        self.auto_banner.setText(f"Recommended Auto-Config: {auto.rationale} (*Speed estimates are hardware-tier heuristics, not measured benchmarks.)")

        recs = recommend_models(
            self.hw,
            catalog=self.catalog,
            profile=prof,
            installed_backends=installed,
            kv_bytes_per_elem=kv_bytes,
            limit=30,
            include_incompatible=True,
        )
        q = self.search_box.text().strip().lower()
        if q:
            recs = [r for r in recs if q in r.model.name.lower() or q in r.model.family.lower() or q in r.model.id.lower()]
        self._current_recs = recs

        self.table.setRowCount(len(recs))
        for row, rec in enumerate(recs):
            tps = f"{rec.estimated_tokens_per_sec[0]}–{rec.estimated_tokens_per_sec[1]}" if rec.estimated_tokens_per_sec else "N/A"
            populate_table_row(
                self.table,
                row,
                [
                    rec.model.name,
                    rec.model.quantization,
                    rec.compatibility,
                    f"{rec.score:.1f}",
                    f"{rec.memory.total_model_footprint_gb:.2f} GB",
                    f"{rec.memory.gpu_offload_layers}/{rec.memory.total_layers}",
                    tps,
                ],
                colors={2: tier_color_hex(rec.compatibility)},
            )
        if recs:
            self.table.selectRow(0)

    def _on_select(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if idx < 0 or idx >= len(self._current_recs):
            return
        rec = self._current_recs[idx]
        lines = [rec.explanation]
        if rec.warnings:
            lines.append("Warnings: " + " | ".join(rec.warnings))
        if self.advanced_mode:
            m = rec.memory
            lines.append(
                f"Advanced Breakdown: Weights={m.weight_memory_gb:.2f} GB | KV={m.kv_cache_memory_gb:.2f} GB ({m.kv_precision}) | "
                f"Runtime={m.runtime_overhead_gb:.2f} GB | OS Reserve={m.os_reserve_gb:.2f} GB | "
                f"Threads={rec.recommended_threads} | Batch={rec.recommended_batch_size} | License={rec.model.license}"
            )
        self.detail_box.setPlainText("\n".join(lines))


class ModelComparisonPage(QWidget):
    """Page 3: Model Comparison with PyQtGraph memory breakdown chart."""

    def __init__(self, hw: HardwareProfile, catalog: ModelCatalog, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.catalog = catalog
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Model Comparison", "Compare memory footprint, KV cache, and compatibility side-by-side."))

        pick_row = QHBoxLayout()
        all_ids = [m.id for m in self.catalog.models]
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        self.combo_c = QComboBox()
        for c in (self.combo_a, self.combo_b, self.combo_c):
            c.addItems(all_ids)
        if len(all_ids) > 10:
            self.combo_b.setCurrentIndex(4)
            self.combo_c.setCurrentIndex(12)

        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(512, 32768)
        self.ctx_spin.setSingleStep(1024)
        self.ctx_spin.setValue(4096)

        cmp_btn = QPushButton("Compare")
        cmp_btn.clicked.connect(self.refresh)

        pick_row.addWidget(QLabel("A:"))
        pick_row.addWidget(self.combo_a, stretch=1)
        pick_row.addWidget(QLabel("B:"))
        pick_row.addWidget(self.combo_b, stretch=1)
        pick_row.addWidget(QLabel("C:"))
        pick_row.addWidget(self.combo_c, stretch=1)
        pick_row.addWidget(QLabel("Ctx:"))
        pick_row.addWidget(self.ctx_spin)
        pick_row.addWidget(cmp_btn)
        layout.addLayout(pick_row)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Model ID", "Compatibility", "Weights", "KV Cache", "Total Footprint", "Offload", "Backend"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        self.plot = pg.PlotWidget(title="Estimated Footprint Breakdown (GB)")
        self.plot.setBackground("#0B1220")
        self.plot.setLabel("left", "Memory (GB)")
        layout.addWidget(self.plot, stretch=1)

        self.refresh()

    def refresh(self) -> None:
        ids = [self.combo_a.currentText(), self.combo_b.currentText(), self.combo_c.currentText()]
        recs = compare_models(self.hw, ids, catalog=self.catalog, context_length=self.ctx_spin.value())
        self.table.setRowCount(len(recs))
        self.plot.clear()

        xs = list(range(len(recs)))
        weights = []
        totals = []
        ticks = []
        for idx, r in enumerate(recs):
            populate_table_row(
                self.table,
                idx,
                [
                    r.model.id,
                    r.compatibility,
                    f"{r.memory.weight_memory_gb:.2f} GB",
                    f"{r.memory.kv_cache_memory_gb:.2f} GB",
                    f"{r.memory.total_model_footprint_gb:.2f} GB",
                    f"{r.memory.gpu_offload_layers}/{r.memory.total_layers}",
                    r.recommended_backend,
                ],
                colors={1: tier_color_hex(r.compatibility)},
            )
            weights.append(r.memory.weight_memory_gb)
            totals.append(r.memory.total_model_footprint_gb)
            ticks.append((idx, r.model.name[:22]))

        if xs:
            bar_w = pg.BarGraphItem(x=[x - 0.18 for x in xs], height=weights, width=0.32, brush="#38BDF8", name="Weights")
            bar_t = pg.BarGraphItem(x=[x + 0.18 for x in xs], height=totals, width=0.32, brush="#818CF8", name="Total Footprint")
            self.plot.addItem(bar_w)
            self.plot.addItem(bar_t)
            self.plot.getAxis("bottom").setTicks([ticks])


class LiveMonitorPage(QWidget):
    """Page 4: Live Resource Monitor with real-time PyQtGraph charts."""

    def __init__(self, hw: HardwareProfile, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.monitor = ResourceMonitor(history_size=120)
        self._active = True

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(make_section_title("Live Resource Monitor", "Low-overhead system RAM, CPU, and low-memory alert monitoring."))
        top.addStretch()
        self.toggle_btn = QPushButton("Pause Monitoring")
        self.toggle_btn.setObjectName("SecondaryBtn")
        self.toggle_btn.clicked.connect(self._toggle)
        top.addWidget(self.toggle_btn)
        layout.addLayout(top)

        self.status_lbl = QLabel("Sampling...")
        self.status_lbl.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(self.status_lbl)

        self.alert_lbl = QLabel()
        self.alert_lbl.setWordWrap(True)
        layout.addWidget(self.alert_lbl)

        self.plot = pg.PlotWidget(title="CPU % and RAM % Over Time")
        self.plot.setBackground("#0B1220")
        self.plot.setYRange(0, 100)
        self.plot.addLegend()
        self.ram_curve = self.plot.plot(pen=pg.mkPen("#38BDF8", width=2), name="RAM %")
        self.cpu_curve = self.plot.plot(pen=pg.mkPen("#10B981", width=2), name="CPU %")
        layout.addWidget(self.plot, stretch=1)

        self.proc_table = QTableWidget(0, 3)
        self.proc_table.setHorizontalHeaderLabels(["Top Process", "PID", "RSS (MB)"])
        self.proc_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.proc_table.setMaximumHeight(190)
        layout.addWidget(self.proc_table)

        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.sample_once)
        self.sample_once()
        self.timer.start()

    def _toggle(self) -> None:
        self._active = not self._active
        if self._active:
            self.timer.start()
            self.toggle_btn.setText("Pause Monitoring")
        else:
            self.timer.stop()
            self.toggle_btn.setText("Resume Monitoring")

    def sample_once(self) -> None:
        snap = self.monitor.sample(check_gpu=self.hw.accelerators.cuda_available, top_processes_limit=5)
        self.status_lbl.setText(
            f"RAM: {snap.ram_used_gb:.2f} / {snap.ram_total_gb:.2f} GB ({snap.ram_percent_used:.1f}%, "
            f"{snap.ram_available_gb:.2f} GB free) | CPU: {snap.cpu_percent:.1f}% | Swap: {snap.swap_used_gb:.2f} GB"
        )
        if snap.alerts:
            self.alert_lbl.setText("ALERTS: " + " | ".join(a.message for a in snap.alerts))
            self.alert_lbl.setStyleSheet("color: #F59E0B; font-weight: 600;")
        else:
            self.alert_lbl.setText("Memory headroom normal.")
            self.alert_lbl.setStyleSheet("color: #10B981;")

        ram_series = [s.ram_percent_used for s in self.monitor.history]
        cpu_series = [s.cpu_percent for s in self.monitor.history]
        xs = list(range(len(ram_series)))
        self.ram_curve.setData(xs, ram_series)
        self.cpu_curve.setData(xs, cpu_series)

        self.proc_table.setRowCount(len(snap.top_processes))
        for r, p in enumerate(snap.top_processes):
            populate_table_row(self.proc_table, r, [p.name, str(p.pid), f"{p.memory_mb:.1f}"])


class _BenchmarkWorker(QThread):
    progress = Signal(int, int, str)
    finished_report = Signal(object)

    def __init__(self, cfg: BenchmarkConfig, hw: HardwareProfile) -> None:
        super().__init__()
        self.cfg = cfg
        self.hw = hw
        self.cancel_event = threading.Event()

    def run(self) -> None:
        runner = BenchmarkRunner()
        report = runner.run(
            self.cfg,
            hw=self.hw,
            cancel_event=self.cancel_event,
            progress_cb=lambda s, t, m: self.progress.emit(s, t, m),
            save=True,
        )
        self.finished_report.emit(report)


class BenchmarkLabPage(QWidget):
    """Page 5: Real AI Benchmarking Laboratory."""

    def __init__(self, hw: HardwareProfile, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.advanced_mode = False
        self._worker: _BenchmarkWorker | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Benchmark Laboratory", "Run reproducible real benchmarks (measured tok/s, TTFT, RAM, accuracy). Never fabricated."))

        form = QHBoxLayout()
        self.backend_combo = QComboBox()
        statuses = BackendRegistry().detect_all(self.hw)
        for s in statuses:
            label = f"{s.name} ({'Ready' if s.available_now else 'Not ready'})"
            self.backend_combo.addItem(label, userData=s.name)

        self.model_input = QLineEdit()
        self.model_input.setPlaceholderText("Local model name (e.g. qwen2.5:3b) or .gguf path...")

        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(256, 32768)
        self.ctx_spin.setValue(2048)

        self.run_btn = QPushButton("Run Standard Suite")
        self.run_btn.clicked.connect(self.start_benchmark)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_benchmark)

        form.addWidget(QLabel("Backend:"))
        form.addWidget(self.backend_combo)
        form.addWidget(QLabel("Local Model:"))
        form.addWidget(self.model_input, stretch=1)
        form.addWidget(QLabel("Ctx:"))
        form.addWidget(self.ctx_spin)
        form.addWidget(self.run_btn)
        form.addWidget(self.cancel_btn)
        layout.addLayout(form)

        self.progress_bar = QProgressBar()
        self.progress_lbl = QLabel("Idle — select an installed backend and local model to measure.")
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.progress_lbl)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Workload", "Success", "tok/s", "TTFT (s)", "Peak RAM", "Accuracy / Error"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)

        self.summary_lbl = QLabel()
        self.summary_lbl.setWordWrap(True)
        layout.addWidget(self.summary_lbl)

    def set_advanced_mode(self, enabled: bool) -> None:
        self.advanced_mode = enabled

    def start_benchmark(self) -> None:
        model_id = self.model_input.text().strip()
        if not model_id:
            QMessageBox.warning(self, "Model Required", "Enter a local Ollama model name or local GGUF file path.")
            return
        backend_name = str(self.backend_combo.currentData())
        cfg = BenchmarkConfig(
            backend=backend_name,
            model_identifier=model_id,
            workloads=list(STANDARD_WORKLOADS),
            context_length=self.ctx_spin.value(),
        )
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self._worker = _BenchmarkWorker(cfg, self.hw)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_report.connect(self._on_finished)
        self._worker.start()

    def cancel_benchmark(self) -> None:
        if self._worker is not None:
            self._worker.cancel_event.set()
            self.progress_lbl.setText("Cancelling benchmark...")

    def _on_progress(self, step: int, total: int, msg: str) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(step)
        self.progress_lbl.setText(f"Running {step}/{total}: {msg}")

    def _on_finished(self, report: BenchmarkReport) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.progress_lbl.setText(f"Finished Run {report.run_id} (Hash: {report.config_hash})")

        self.table.setRowCount(len(report.runs))
        for idx, r in enumerate(report.runs):
            acc = r.instruction_accuracy if r.instruction_accuracy is not None else r.reasoning_accuracy
            extra = f"{acc * 100:.0f}%" if acc is not None else (r.error or "OK")
            populate_table_row(
                self.table,
                idx,
                [
                    r.workload_name,
                    "Yes" if r.success else "No",
                    f"{r.tokens_per_second:.2f}" if r.tokens_per_second is not None else "-",
                    f"{r.time_to_first_token_seconds:.3f}" if r.time_to_first_token_seconds is not None else "-",
                    f"{r.peak_ram_gb:.2f} GB" if r.peak_ram_gb is not None else "-",
                    extra,
                ],
            )
        tps = report.summary.get("avg_tokens_per_second")
        ram = report.summary.get("peak_ram_gb")
        self.summary_lbl.setText(
            f"Summary (Measured): Avg tok/s = {tps if tps is not None else 'N/A'} | "
            f"Peak RAM = {f'{ram:.2f} GB' if ram is not None else 'N/A'} | Saved to local history."
        )
        _ = BenchmarkStore()
