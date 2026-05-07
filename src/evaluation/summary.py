"""Summary generation functions for data and training results."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .reporting import write_json_report


def generate_data_summary(
    original_data: pd.DataFrame,
    client_data: dict[int, pd.DataFrame],
    client_train: dict[int, pd.DataFrame],
    client_test: dict[int, pd.DataFrame],
    client_train_smote: dict[int, pd.DataFrame],
    target_col: str,
) -> dict[str, Any]:
    """
    Generate a comprehensive summary of data processing steps.

    Returns:
        Dictionary containing all summary information
    """
    summary: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "original_dataset": {
            "total_samples": len(original_data),
            "class_distribution": original_data[target_col].value_counts().to_dict(),
        },
        "num_clients": len(client_data),
        "client_splits": {},
        "train_test_splits": {},
        "smote_augmentation": {},
    }

    # Client splits info
    for client_id in client_data:
        summary["client_splits"][f"client_{client_id}"] = {
            "total": len(client_data[client_id]),
            "class_distribution": client_data[client_id][target_col]
            .value_counts()
            .to_dict(),
        }

    # Train/test splits info
    for client_id in client_train:
        summary["train_test_splits"][f"client_{client_id}"] = {
            "train_samples": len(client_train[client_id]),
            "test_samples": len(client_test[client_id]),
            "train_class_distribution": client_train[client_id][target_col]
            .value_counts()
            .to_dict(),
            "test_class_distribution": client_test[client_id][target_col]
            .value_counts()
            .to_dict(),
        }

    # SMOTE augmentation info
    for client_id in client_train_smote:
        original_train = client_train[client_id]
        smote_train = client_train_smote[client_id]

        summary["smote_augmentation"][f"client_{client_id}"] = {
            "before_smote": len(original_train),
            "after_smote": len(smote_train),
            "synthetic_samples": len(smote_train) - len(original_train),
            "class_distribution": smote_train[target_col].value_counts().to_dict(),
        }

    return summary


def generate_training_summary(
    client_results: dict[int, dict[str, dict[str, Any]]],
    centralized_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Generate a summary of training results.

    Args:
        client_results: Dict mapping client_id to evaluation results per model
        centralized_results: Evaluation results for centralized training

    Returns:
        Dictionary containing training summary
    """
    summary: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "centralized": {},
        "clients": {},
    }

    # Centralized results
    for model_name, metrics in centralized_results.items():
        summary["centralized"][model_name] = {
            "accuracy": float(metrics["accuracy"]),
            "precision_macro": float(metrics["precision_macro"]),
            "recall_macro": float(metrics["recall_macro"]),
            "f1_macro": float(metrics["f1_macro"]),
            "roc_auc": (
                float(metrics["roc_auc"]) if not pd.isna(metrics["roc_auc"]) else None
            ),
        }

    # Client results
    for client_id, model_results in client_results.items():
        summary["clients"][f"client_{client_id}"] = {}
        for model_name, metrics in model_results.items():
            summary["clients"][f"client_{client_id}"][model_name] = {
                "accuracy": float(metrics["accuracy"]),
                "precision_macro": float(metrics["precision_macro"]),
                "recall_macro": float(metrics["recall_macro"]),
                "f1_macro": float(metrics["f1_macro"]),
                "roc_auc": (
                    float(metrics["roc_auc"])
                    if not pd.isna(metrics["roc_auc"])
                    else None
                ),
            }

    return summary


def save_summary_to_csv(
    all_metrics: list[pd.DataFrame],
    output_path: Path,
) -> None:
    """Save combined metrics to CSV."""
    combined = pd.concat(all_metrics, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)


def save_summary_to_json(summary: dict[str, Any], output_path: Path) -> None:
    """Save summary dictionary to JSON file."""
    write_json_report(summary, output_path)


def print_training_summary(summary: dict[str, Any]) -> None:
    """Print a formatted training summary to console."""
    print("\n" + "=" * 80)
    print("TRAINING RESULTS SUMMARY")
    print("=" * 80)

    # Centralized results
    print("\nCENTRALIZED BASELINE:")
    print("-" * 60)
    print(f"{'Model':<25} {'Accuracy':<12} {'F1 (Macro)':<12} {'ROC-AUC':<12}")
    print("-" * 60)

    for model_name, metrics in summary["centralized"].items():
        acc = f"{metrics['accuracy']:.4f}"
        f1 = f"{metrics['f1_macro']:.4f}"
        roc = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
        print(f"{model_name:<25} {acc:<12} {f1:<12} {roc:<12}")

    # Client results
    print("\nCLIENT LOCAL BASELINES:")
    for client_key, client_metrics in summary["clients"].items():
        client_id = client_key.replace("client_", "Client ")
        print(f"\n{client_id}:")
        print("-" * 60)

        for model_name, metrics in client_metrics.items():
            acc = f"{metrics['accuracy']:.4f}"
            f1 = f"{metrics['f1_macro']:.4f}"
            roc = (
                f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
            )
            print(f"  {model_name:<23} {acc:<12} {f1:<12} {roc:<12}")

    print("\n" + "=" * 80)
