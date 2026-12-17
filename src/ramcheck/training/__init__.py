"""Training compatibility studio, Colab compute-unit calculator, and notebook exporter."""

from ramcheck.training.estimator import (
    DEFAULT_COLAB_RATES_PER_HOUR,
    ColabEstimate,
    TrainingCompatibilityReport,
    TrainingConfigRequest,
    TrainingMemoryBreakdown,
    TrainingMethod,
    TrainingPrecision,
    estimate_colab_compute_units,
    estimate_training_memory,
    evaluate_training_compatibility,
    export_colab_notebook,
    export_training_config_json,
)

__all__ = [
    "ColabEstimate",
    "DEFAULT_COLAB_RATES_PER_HOUR",
    "TrainingCompatibilityReport",
    "TrainingConfigRequest",
    "TrainingMemoryBreakdown",
    "TrainingMethod",
    "TrainingPrecision",
    "estimate_colab_compute_units",
    "estimate_training_memory",
    "evaluate_training_compatibility",
    "export_colab_notebook",
    "export_training_config_json",
]
