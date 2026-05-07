"""Model evaluation metrics computation."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate a single model and return metrics.

    Returns:
        Dictionary containing accuracy, precision, recall, f1, roc_auc,
        confusion_matrix, and predictions.
    """
    y_pred = model.predict(X_test)

    # Get probabilities if available
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
    else:
        y_prob = None

    metrics: dict[str, Any] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }

    # Compute ROC-AUC if probabilities are available
    if y_prob is not None:
        try:
            if len(np.unique(y_test)) > 2:
                metrics["roc_auc"] = roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="macro"
                )
            else:
                metrics["roc_auc"] = roc_auc_score(y_test, y_prob[:, 1])
        except ValueError:
            metrics["roc_auc"] = np.nan
    else:
        metrics["roc_auc"] = np.nan

    return metrics


def evaluate_all_models(
    trained_results: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Evaluate all trained models.

    Args:
        trained_results: Dictionary containing 'models', 'X_test', 'y_test'

    Returns:
        Dictionary mapping model_name to evaluation metrics
    """
    models = trained_results["models"]
    X_test = trained_results["X_test"]
    y_test = trained_results["y_test"]

    evaluation_results: dict[str, dict[str, Any]] = {}

    for model_name, model in models.items():
        evaluation_results[model_name] = evaluate_model(model, X_test, y_test)

    return evaluation_results


def compute_classification_report(
    y_test: pd.Series,
    y_pred: np.ndarray,
    label_encoder: Any,
) -> str:
    """Generate a detailed classification report."""
    target_names = label_encoder.classes_
    return classification_report(y_test, y_pred, target_names=target_names)


def create_metrics_dataframe(
    evaluation_results: dict[str, dict[str, Any]],
    source: str = "",
) -> pd.DataFrame:
    """
    Create a DataFrame from evaluation results for easy comparison.

    Args:
        evaluation_results: Dictionary mapping model_name to metrics
        source: Optional source identifier (e.g., "Client 1", "Centralized")

    Returns:
        DataFrame with one row per model
    """
    rows = []
    for model_name, metrics in evaluation_results.items():
        row = {
            "Source": source,
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Precision (Macro)": metrics["precision_macro"],
            "Recall (Macro)": metrics["recall_macro"],
            "F1 (Macro)": metrics["f1_macro"],
            "ROC-AUC": metrics["roc_auc"],
        }
        rows.append(row)

    return pd.DataFrame(rows)
