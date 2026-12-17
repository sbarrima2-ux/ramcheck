"""Pages 6-10: Model Manager, Training Studio, Hardware Optimization, Reports, and Settings/YAAI."""

from __future__ import annotations

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ramcheck.benchmarking import BenchmarkStore
from ramcheck.downloads import ModelManager
from ramcheck.hardware import HardwareProfile
from ramcheck.models import ModelCatalog
from ramcheck.optimization import (
    OptimizationProfile,
    execute_approved_unload,
    generate_optimization_plan,
)
from ramcheck.recommendation import evaluate_model_compatibility
from ramcheck.research import (
    export_research_csv,
    export_research_json,
    extract_observations,
    generate_svg_bar_chart,
    generate_technical_report,
)
from ramcheck.security import PrivacySettings
from ramcheck.training import (
    DEFAULT_COLAB_RATES_PER_HOUR,
    TrainingConfigRequest,
    estimate_colab_compute_units,
    evaluate_training_compatibility,
    export_colab_notebook,
    export_training_config_json,
)
from ramcheck.ui.theme import tier_color_hex
from ramcheck.ui.widgets import InfoCard, make_section_title, populate_table_row


class ModelManagerPage(QWidget):
    """Page 6: Searchable Model Library, Local Discovery, and GGUF Import."""

    def __init__(self, hw: HardwareProfile, catalog: ModelCatalog, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.catalog = catalog
        self.manager = ModelManager()

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Model Manager", "Search verified models, check disk space, discover local files, and import GGUF models."))

        ctrl = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search catalog...")
        self.search_input.textChanged.connect(self.refresh_catalog)
        self.family_combo = QComboBox()
        self.family_combo.addItem("All Families")
        self.family_combo.addItems(self.catalog.families())
        self.family_combo.currentTextChanged.connect(self.refresh_catalog)

        import_btn = QPushButton("Import Local GGUF...")
        import_btn.clicked.connect(self.import_gguf_dialog)
        discover_btn = QPushButton("Scan Local Models")
        discover_btn.setObjectName("SecondaryBtn")
        discover_btn.clicked.connect(self.refresh_local)

        ctrl.addWidget(self.search_input, stretch=1)
        ctrl.addWidget(self.family_combo)
        ctrl.addWidget(import_btn)
        ctrl.addWidget(discover_btn)
        layout.addLayout(ctrl)

        self.disk_lbl = QLabel()
        layout.addWidget(self.disk_lbl)

        self.cat_table = QTableWidget(0, 6)
        self.cat_table.setHorizontalHeaderLabels(["ID", "Family", "Size", "Compatibility", "License", "Official Source"])
        self.cat_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.cat_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.cat_table, stretch=1)

        layout.addWidget(QLabel("Discovered Local Model Files:"))
        self.local_table = QTableWidget(0, 4)
        self.local_table.setHorizontalHeaderLabels(["Name", "Format", "Size", "Path"])
        self.local_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.local_table.setMaximumHeight(160)
        layout.addWidget(self.local_table)

        del_row = QHBoxLayout()
        del_row.addStretch()
        self.del_btn = QPushButton("Delete Selected Local Model...")
        self.del_btn.setObjectName("DangerBtn")
        self.del_btn.clicked.connect(self.delete_selected)
        del_row.addWidget(self.del_btn)
        layout.addLayout(del_row)

        self.refresh_catalog()
        self.refresh_local()

    def refresh_catalog(self) -> None:
        _, free_gb = self.manager.verify_disk_space(0.0)
        self.disk_lbl.setText(f"Models storage directory: {self.manager.models_dir} ({free_gb:.1f} GB free). Downloads are strictly optional.")
        fam = self.family_combo.currentText()
        items = self.catalog.search(
            query=self.search_input.text(),
            family=None if fam == "All Families" else fam,
        )[:45]
        self.cat_table.setRowCount(len(items))
        for row, m in enumerate(items):
            rec = evaluate_model_compatibility(self.hw, m)
            populate_table_row(
                self.cat_table,
                row,
                [m.id, m.family, f"{m.file_size_gb:.2f} GB", rec.compatibility, m.license, m.download_url],
                colors={3: tier_color_hex(rec.compatibility)},
            )

    def refresh_local(self) -> None:
        found = self.manager.discover_local_models()
        self.local_table.setRowCount(len(found))
        for row, a in enumerate(found):
            populate_table_row(self.local_table, row, [a.name, a.format, f"{a.size_gb:.2f} GB", a.path])

    def import_gguf_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Import GGUF Model", str(Path.home()), "GGUF Models (*.gguf)")
        if not file_path:
            return
        try:
            imported = self.manager.import_gguf(file_path)
            self.catalog = ModelCatalog()
            self.refresh_catalog()
            QMessageBox.information(self, "GGUF Imported", f"Registered '{imported.name}' ({imported.quantization}, {imported.file_size_gb:.2f} GB).")
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))

    def delete_selected(self) -> None:
        rows = self.local_table.selectionModel().selectedRows()
        if not rows:
            return
        path_item = self.local_table.item(rows[0].row(), 3)
        if not path_item:
            return
        target = path_item.text()
        ans = QMessageBox.question(self, "Confirm Deletion", f"Delete local model file?\n{target}")
        if ans != QMessageBox.StandardButton.Yes:
            return
        ok, msg = self.manager.delete_local_model(target, confirm=True)
        if ok:
            self.refresh_local()
            QMessageBox.information(self, "Deleted", msg)
        else:
            QMessageBox.warning(self, "Cannot Delete", msg)


class TrainingStudioPage(QWidget):
    """Page 7: Training Compatibility Studio + Google Colab Calculator."""

    def __init__(self, hw: HardwareProfile, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Training Compatibility Studio", "Estimate LoRA, QLoRA, and SFT memory + Google Colab compute units."))

        form_row = QHBoxLayout()
        left_form = QFormLayout()
        self.model_edit = QLineEdit("Qwen2.5-3B-Instruct")
        self.params_spin = QDoubleSpinBox()
        self.params_spin.setRange(0.1, 100.0)
        self.params_spin.setValue(3.09)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["QLoRA", "LoRA", "SFT", "Distillation", "Apple MLX", "Unsloth"])
        self.prec_combo = QComboBox()
        self.prec_combo.addItems(["4bit", "8bit", "bf16", "fp16", "fp32"])
        self.rank_spin = QSpinBox()
        self.rank_spin.setRange(4, 256)
        self.rank_spin.setValue(16)
        self.seq_spin = QSpinBox()
        self.seq_spin.setRange(128, 32768)
        self.seq_spin.setValue(2048)

        left_form.addRow("Model Name:", self.model_edit)
        left_form.addRow("Parameters (B):", self.params_spin)
        left_form.addRow("Method:", self.method_combo)
        left_form.addRow("Precision:", self.prec_combo)
        left_form.addRow("LoRA Rank:", self.rank_spin)
        left_form.addRow("Sequence Length:", self.seq_spin)

        right_form = QFormLayout()
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.batch_spin.setValue(1)
        self.accum_spin = QSpinBox()
        self.accum_spin.setRange(1, 128)
        self.accum_spin.setValue(8)
        self.opt_combo = QComboBox()
        self.opt_combo.addItems(["paged_adamw_8bit", "adamw_8bit", "adamw_torch", "adafactor", "sgd"])
        self.ckpt_chk = QCheckBox("Enable Gradient Checkpointing")
        self.ckpt_chk.setChecked(True)
        self.colab_gpu_combo = QComboBox()
        self.colab_gpu_combo.addItems(list(DEFAULT_COLAB_RATES_PER_HOUR.keys()))
        self.colab_rate_spin = QDoubleSpinBox()
        self.colab_rate_spin.setRange(0.1, 50.0)
        self.colab_rate_spin.setValue(1.96)
        self.colab_gpu_combo.currentTextChanged.connect(
            lambda t: self.colab_rate_spin.setValue(DEFAULT_COLAB_RATES_PER_HOUR.get(t, 1.96))
        )

        right_form.addRow("Micro Batch Size:", self.batch_spin)
        right_form.addRow("Grad Accumulation:", self.accum_spin)
        right_form.addRow("Optimizer:", self.opt_combo)
        right_form.addRow("", self.ckpt_chk)
        right_form.addRow("Colab GPU Tier:", self.colab_gpu_combo)
        right_form.addRow("Colab Units / Hour:", self.colab_rate_spin)

        form_row.addLayout(left_form)
        form_row.addLayout(right_form)
        layout.addLayout(form_row)

        btn_row = QHBoxLayout()
        est_btn = QPushButton("Estimate Training Requirements")
        est_btn.clicked.connect(self.recalculate)
        exp_json_btn = QPushButton("Export Config JSON...")
        exp_json_btn.setObjectName("SecondaryBtn")
        exp_json_btn.clicked.connect(self.export_json)
        exp_nb_btn = QPushButton("Export Colab Notebook (.ipynb)...")
        exp_nb_btn.setObjectName("SecondaryBtn")
        exp_nb_btn.clicked.connect(self.export_nb)
        btn_row.addWidget(est_btn)
        btn_row.addWidget(exp_json_btn)
        btn_row.addWidget(exp_nb_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        cards = QHBoxLayout()
        self.verdict_card = InfoCard("Training Verdict")
        self.mem_card = InfoCard("Estimated Total Memory")
        self.colab_card = InfoCard("Colab Projection (1k rows x 3 ep)")
        cards.addWidget(self.verdict_card)
        cards.addWidget(self.mem_card)
        cards.addWidget(self.colab_card)
        layout.addLayout(cards)

        self.details_box = QTextEdit()
        self.details_box.setReadOnly(True)
        layout.addWidget(self.details_box, stretch=1)

        self.recalculate()

    def _build_req(self) -> TrainingConfigRequest:
        return TrainingConfigRequest(
            model_name=self.model_edit.text().strip() or "Model",
            parameter_count_b=self.params_spin.value(),
            method=self.method_combo.currentText(),  # type: ignore[arg-type]
            precision=self.prec_combo.currentText(),  # type: ignore[arg-type]
            lora_rank=self.rank_spin.value(),
            sequence_length=self.seq_spin.value(),
            micro_batch_size=self.batch_spin.value(),
            gradient_accumulation_steps=self.accum_spin.value(),
            optimizer=self.opt_combo.currentText(),  # type: ignore[arg-type]
            gradient_checkpointing=self.ckpt_chk.isChecked(),
        )

    def recalculate(self) -> None:
        req = self._build_req()
        rep = evaluate_training_compatibility(self.hw, req)
        colab = estimate_colab_compute_units(
            req,
            gpu_tier=self.colab_gpu_combo.currentText(),
            custom_rate_per_hour=self.colab_rate_spin.value(),
        )
        self.verdict_card.set_content(rep.verdict, rep.recommended_execution_mode)
        self.mem_card.set_content(
            f"{rep.memory.total_estimated_memory_gb:.2f} GB",
            f"Weights: {rep.memory.base_weights_gb:.2f} | Opt: {rep.memory.optimizer_states_gb:.2f} | Act: {rep.memory.activations_gb:.2f}",
        )
        self.colab_card.set_content(
            f"{colab.estimated_compute_units:.2f} units",
            f"~{colab.estimated_hours:.2f} hrs on {colab.gpu_tier} (Cloud GPU rec: {rep.recommended_cloud_gpu})",
        )
        lines = [
            rep.explanation,
            f"CUDA supported: {rep.cuda_training_supported} | Apple Silicon supported: {rep.apple_silicon_training_supported} | CPU experiment: {rep.cpu_experiment_supported}",
            colab.notes,
        ]
        if rep.warnings:
            lines.append("Warnings: " + " | ".join(rep.warnings))
        self.details_box.setPlainText("\n\n".join(lines))

    def export_json(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save Training Config", "training_config.json", "JSON (*.json)")
        if p:
            export_training_config_json(self._build_req(), p)
            QMessageBox.information(self, "Exported", f"Saved training configuration to {p}")

    def export_nb(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save Colab Notebook", "ramcheck_training.ipynb", "Notebook (*.ipynb)")
        if p:
            export_colab_notebook(self._build_req(), p)
            QMessageBox.information(self, "Exported", f"Saved Colab notebook template to {p}")


class OptimizationPage(QWidget):
    """Page 8: Safe, Reversible Hardware Optimization."""

    def __init__(self, hw: HardwareProfile, catalog: ModelCatalog, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hw = hw
        self.catalog = catalog
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Hardware Optimization", "Safe, reversible AI tuning recommendations. Never alters OS settings or terminates processes automatically."))

        top = QHBoxLayout()
        self.opt_profile_combo = QComboBox()
        self.opt_profile_combo.addItems(["balanced", "beginner", "maximum_performance", "ultra_low_memory"])
        self.opt_profile_combo.currentTextChanged.connect(self.refresh)
        self.model_combo = QComboBox()
        self.model_combo.addItem("None (System-wide)", userData=None)
        for m in self.catalog.models[:60]:
            self.model_combo.addItem(f"{m.name} ({m.quantization})", userData=m.id)
        run_btn = QPushButton("Analyze Optimizations")
        run_btn.clicked.connect(self.refresh)
        unload_btn = QPushButton("Unload Ollama Model (Requires Approval)")
        unload_btn.setObjectName("SecondaryBtn")
        unload_btn.clicked.connect(self.unload_ollama)
        top.addWidget(QLabel("Profile:"))
        top.addWidget(self.opt_profile_combo)
        top.addWidget(QLabel("Target Model:"))
        top.addWidget(self.model_combo, stretch=1)
        top.addWidget(run_btn)
        top.addWidget(unload_btn)
        layout.addLayout(top)

        self.summary_lbl = QLabel()
        self.summary_lbl.setWordWrap(True)
        layout.addWidget(self.summary_lbl)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Category", "Recommendation", "Suggested Value", "Impact"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)
        self.refresh()

    def refresh(self) -> None:
        mid = self.model_combo.currentData()
        target = self.catalog.get(str(mid)) if mid else None
        opt_prof: OptimizationProfile = self.opt_profile_combo.currentText()  # type: ignore[assignment]
        plan = generate_optimization_plan(self.hw, target_model=target, profile=opt_prof, catalog=self.catalog)
        self.summary_lbl.setText(
            f"Profile: {plan.profile} | Pressure: {plan.memory_pressure_level.upper()} | Quant: {plan.recommended_quantization} | "
            f"KV Cache: {plan.recommended_kv_precision} | Backend: {plan.recommended_backend} | "
            f"Threads: {plan.recommended_threads} | Context: {plan.recommended_context_length} | "
            f"Batch: {plan.recommended_batch_size} | Reserve: {plan.recommended_memory_reserve_gb:.2f} GB"
        )
        self.table.setRowCount(len(plan.actions))
        for idx, act in enumerate(plan.actions):
            populate_table_row(self.table, idx, [act.category, f"{act.title}: {act.description}", act.suggested_value, act.impact])

    def unload_ollama(self) -> None:
        ans = QMessageBox.question(self, "Confirm Model Unload", "Send keep_alive=0 to local Ollama if running?")
        if ans != QMessageBox.StandardButton.Yes:
            return
        ok, msg = execute_approved_unload("Ollama", "qwen2.5:3b", user_approved=True)
        QMessageBox.information(self, "Unload Result", msg if ok else f"Note: {msg}")


class ReportsResearchPage(QWidget):
    """Page 9: Reports, Experiment History, and Scientific Research Mode."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = BenchmarkStore()
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_section_title("Reports & Experiment History", "Measured benchmark archive and Scientific Research Mode exports."))

        btns = QHBoxLayout()
        ref_btn = QPushButton("Refresh History")
        ref_btn.clicked.connect(self.refresh)
        csv_btn = QPushButton("Export CSV...")
        csv_btn.setObjectName("SecondaryBtn")
        csv_btn.clicked.connect(lambda: self._export("csv"))
        json_btn = QPushButton("Export JSON...")
        json_btn.setObjectName("SecondaryBtn")
        json_btn.clicked.connect(lambda: self._export("json"))
        md_btn = QPushButton("Export Report (.md)...")
        md_btn.setObjectName("SecondaryBtn")
        md_btn.clicked.connect(lambda: self._export("md"))
        svg_btn = QPushButton("Export SVG Chart...")
        svg_btn.setObjectName("SecondaryBtn")
        svg_btn.clicked.connect(lambda: self._export("svg"))
        btns.addWidget(ref_btn)
        btns.addWidget(csv_btn)
        btns.addWidget(json_btn)
        btns.addWidget(md_btn)
        btns.addWidget(svg_btn)
        btns.addStretch()
        layout.addLayout(btns)

        self.plot = pg.PlotWidget(title="Measured Average Tokens/s Across Saved Runs")
        self.plot.setBackground("#0B1220")
        self.plot.setMaximumHeight(220)
        layout.addWidget(self.plot)

        self.report_view = QTextEdit()
        self.report_view.setReadOnly(True)
        layout.addWidget(self.report_view, stretch=1)
        self.refresh()

    def refresh(self) -> None:
        reports = self.store.list_reports(limit=100)
        obs = extract_observations(reports)
        self.report_view.setPlainText(generate_technical_report(reports))
        self.plot.clear()
        pts = [(i, o.avg_tokens_per_second) for i, o in enumerate(obs) if o.avg_tokens_per_second is not None]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            self.plot.addItem(pg.BarGraphItem(x=xs, height=ys, width=0.5, brush="#38BDF8"))

    def _export(self, fmt: str) -> None:
        reports = self.store.list_reports(limit=200)
        p, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", f"ramcheck_report.{fmt}", f"*.{fmt}")
        if not p:
            return
        if fmt == "csv":
            export_research_csv(reports, p)
        elif fmt == "json":
            export_research_json(reports, p)
        elif fmt == "md":
            Path(p).write_text(generate_technical_report(reports), encoding="utf-8")
        elif fmt == "svg":
            Path(p).write_text(generate_svg_bar_chart(extract_observations(reports)), encoding="utf-8")
        QMessageBox.information(self, "Exported", f"Exported {fmt.upper()} report to {p}")


class SettingsYAAIPage(QWidget):
    """Page 10: Settings, Accessibility, Privacy, and YAAI Integration."""

    def __init__(self, on_theme_change, on_mode_change, parent: QWidget | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(parent)
        self.privacy = PrivacySettings()
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(make_section_title("Settings & YAAI Integration", "Local-first privacy defaults, accessibility modes, and YAAI API reference."))

        opts = QHBoxLayout()
        self.dark_chk = QCheckBox("Dark Theme")
        self.dark_chk.setChecked(True)
        self.dark_chk.toggled.connect(on_theme_change)
        self.adv_chk = QCheckBox("Advanced Mode (show detailed KV/thread/offload metrics)")
        self.adv_chk.setChecked(False)
        self.adv_chk.toggled.connect(on_mode_change)
        opts.addWidget(self.dark_chk)
        opts.addWidget(self.adv_chk)
        opts.addStretch()
        layout.addLayout(opts)

        priv_card = InfoCard(
            "Local-First Privacy Status",
            "Telemetry: Disabled by default",
            f"External downloads: Optional (require explicit action)\nYAAI HTTP bind host: {self.privacy.yaai_http_bind_host}:{self.privacy.yaai_http_port} (localhost only)",
        )
        layout.addWidget(priv_card)

        api_doc = QTextEdit()
        api_doc.setReadOnly(True)
        api_doc.setPlainText(
            "YAAI Python Integration API:\n"
            "  from ramcheck.integrations import RAMCheckYAAIAPI\n"
            "  api = RAMCheckYAAIAPI()\n"
            "  hw = api.get_hardware_info()\n"
            "  mem = api.get_available_memory()\n"
            "  cfg = api.get_recommended_config(profile='coding')\n"
            "  warnings = api.get_low_memory_warnings()\n\n"
            "Optional Localhost HTTP Server (`ramcheck serve`):\n"
            "  GET  http://127.0.0.1:8765/health\n"
            "  GET  http://127.0.0.1:8765/v1/hardware\n"
            "  GET  http://127.0.0.1:8765/v1/memory\n"
            "  GET  http://127.0.0.1:8765/v1/models/compatible?profile=general\n"
            "  GET  http://127.0.0.1:8765/v1/config/recommended?profile=coding\n"
            "  POST http://127.0.0.1:8765/v1/training/compatibility\n"
            "  GET  http://127.0.0.1:8765/v1/benchmarks\n"
            "  GET  http://127.0.0.1:8765/v1/monitor/snapshot\n"
            "  GET  http://127.0.0.1:8765/v1/monitor/warnings\n"
        )
        layout.addWidget(api_doc, stretch=1)
