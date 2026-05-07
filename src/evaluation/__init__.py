"""Evaluation and visualization modules."""

from .metrics import evaluate_model, evaluate_all_models, compute_classification_report
from .visualize import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_client_comparison,
    plot_data_distribution,
)
from .summary import (
    generate_data_summary,
    generate_training_summary,
    save_summary_to_csv,
)

__all__ = [
    "evaluate_model",
    "evaluate_all_models",
    "compute_classification_report",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_client_comparison",
    "plot_data_distribution",
    "generate_data_summary",
    "generate_training_summary",
    "save_summary_to_csv",
]
