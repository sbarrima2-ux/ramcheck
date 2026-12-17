"""Main desktop window with 10-page sidebar navigation, Light/Dark themes, and Beginner/Advanced modes."""

from __future__ import annotations

from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ramcheck import __app_name__, __version__
from ramcheck.hardware import detect_hardware
from ramcheck.models import ModelCatalog
from ramcheck.ui.pages_core import (
    BenchmarkLabPage,
    HardwareDashboardPage,
    LiveMonitorPage,
    ModelComparisonPage,
    RecommendationsPage,
)
from ramcheck.ui.pages_studio import (
    ModelManagerPage,
    OptimizationPage,
    ReportsResearchPage,
    SettingsYAAIPage,
    TrainingStudioPage,
)
from ramcheck.ui.theme import DARK_QSS, LIGHT_QSS


class RAMCheckMainWindow(QMainWindow):
    """Responsive PySide6 main window for RAMCheck AI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} {__version__}")
        self.resize(1240, 800)
        self.setMinimumSize(960, 640)

        self.dark_theme = True
        self.advanced_mode = False
        self.hw = detect_hardware()
        self.catalog = ModelCatalog()

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top Bar
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        top_lay = QHBoxLayout(topbar)
        top_lay.setContentsMargins(16, 10, 16, 10)
        brand = QLabel(f"{__app_name__}  v{__version__}")
        brand.setStyleSheet("font-size: 16px; font-weight: 700;")
        self.hw_pill = QLabel(f"{self.hw.cpu.model_name} | {self.hw.memory.total_gb:.1f} GB RAM ({self.hw.memory.available_gb:.1f} GB free)")
        self.hw_pill.setStyleSheet("color: #94A3B8; font-size: 12px;")

        self.mode_btn = QPushButton("Mode: Beginner")
        self.mode_btn.setObjectName("SecondaryBtn")
        self.mode_btn.clicked.connect(self._toggle_mode_btn)

        self.theme_btn = QPushButton("Theme: Dark")
        self.theme_btn.setObjectName("SecondaryBtn")
        self.theme_btn.clicked.connect(self._toggle_theme_btn)

        top_lay.addWidget(brand)
        top_lay.addSpacing(16)
        top_lay.addWidget(self.hw_pill)
        top_lay.addStretch()
        top_lay.addWidget(self.mode_btn)
        top_lay.addWidget(self.theme_btn)
        outer.addWidget(topbar)

        # Body: Sidebar + Stacked Pages
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(230)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(8, 12, 8, 12)

        self.nav_list = QListWidget()
        self.nav_list.setObjectName("NavList")
        self.nav_list.addItems(
            [
                "1. Hardware Dashboard",
                "2. AI Recommendations",
                "3. Model Comparison",
                "4. Live Resource Monitor",
                "5. Benchmark Laboratory",
                "6. Model Manager",
                "7. Training Studio",
                "8. Hardware Optimization",
                "9. Reports & Research",
                "10. Settings & YAAI",
            ]
        )
        side_lay.addWidget(self.nav_list)
        body.addWidget(sidebar)

        self.stack = QStackedWidget()
        page_container = QWidget()
        pc_lay = QVBoxLayout(page_container)
        pc_lay.setContentsMargins(18, 16, 18, 16)
        pc_lay.addWidget(self.stack)

        self.page_dashboard = HardwareDashboardPage(self.hw)
        self.page_recommend = RecommendationsPage(self.hw, self.catalog)
        self.page_compare = ModelComparisonPage(self.hw, self.catalog)
        self.page_monitor = LiveMonitorPage(self.hw)
        self.page_benchmark = BenchmarkLabPage(self.hw)
        self.page_models = ModelManagerPage(self.hw, self.catalog)
        self.page_training = TrainingStudioPage(self.hw)
        self.page_optimize = OptimizationPage(self.hw, self.catalog)
        self.page_reports = ReportsResearchPage()
        self.page_settings = SettingsYAAIPage(self.set_dark_theme, self.set_advanced_mode)

        for p in (
            self.page_dashboard,
            self.page_recommend,
            self.page_compare,
            self.page_monitor,
            self.page_benchmark,
            self.page_models,
            self.page_training,
            self.page_optimize,
            self.page_reports,
            self.page_settings,
        ):
            self.stack.addWidget(p)

        body.addWidget(page_container, stretch=1)
        outer.addLayout(body, stretch=1)

        self.nav_list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav_list.setCurrentRow(0)

        # Keyboard shortcuts Ctrl+1 .. Ctrl+9, Ctrl+0 for page 10
        for idx in range(10):
            key_num = (idx + 1) % 10
            sc = QShortcut(QKeySequence(f"Ctrl+{key_num}"), self)
            sc.activated.connect(lambda i=idx: self.nav_list.setCurrentRow(i))

        self.set_dark_theme(True)

    def _toggle_theme_btn(self) -> None:
        self.set_dark_theme(not self.dark_theme)

    def _toggle_mode_btn(self) -> None:
        self.set_advanced_mode(not self.advanced_mode)

    def set_dark_theme(self, dark: bool) -> None:
        self.dark_theme = dark
        self.setStyleSheet(DARK_QSS if dark else LIGHT_QSS)
        self.theme_btn.setText("Theme: Dark" if dark else "Theme: Light")
        if self.page_settings.dark_chk.isChecked() != dark:
            self.page_settings.dark_chk.setChecked(dark)

    def set_advanced_mode(self, advanced: bool) -> None:
        self.advanced_mode = advanced
        self.mode_btn.setText("Mode: Advanced" if advanced else "Mode: Beginner")
        self.page_dashboard.set_advanced_mode(advanced)
        self.page_recommend.set_advanced_mode(advanced)
        self.page_benchmark.set_advanced_mode(advanced)
        if self.page_settings.adv_chk.isChecked() != advanced:
            self.page_settings.adv_chk.setChecked(advanced)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self.page_monitor.timer.stop()
        super().closeEvent(event)
