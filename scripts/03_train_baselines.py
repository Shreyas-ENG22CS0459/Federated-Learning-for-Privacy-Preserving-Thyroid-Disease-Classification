"""
Script 03: Train baseline models (LR, RF, SVM).

This script trains:
1. Local baselines for each client (using SMOTE-balanced training data)
2. Centralized baseline (combined data for comparison)

Usage:
    python scripts/03_train_baselines.py [--partition iid|noniid]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config
from src.models.trainer import train_all_clients, train_centralized, save_models
from src.evaluation.metrics import evaluate_all_models, create_metrics_dataframe
from src.evaluation.summary import (
    generate_training_summary,
    save_summary_to_csv,
    save_summary_to_json,
    print_training_summary,
)
from src.evaluation.visualize import (
    plot_model_comparison,
    plot_client_comparison,
    plot_all_confusion_matrices,
)


def resolve_partition(config, args: argparse.Namespace) -> str:
    """Resolve partition mode from CLI/config."""
    strategy = config.data.partitioning.strategy.lower()
    default_partition = (
        "noniid" if strategy in {"dirichlet", "noniid", "non_iid"} else "iid"
    )
    return args.partition or default_partition


def get_splits_root(config, partition: str) -> Path:
    """Return split root while preserving legacy IID paths."""
    if partition == "iid":
        return config.data.splits_dir
    return config.data.splits_dir / "non_iid"


def get_output_dirs(config, partition: str) -> tuple[Path, Path, Path]:
    """Return (figures_dir, summaries_dir, models_dir) for partition."""
    if partition == "iid":
        return (
            config.output.figures_dir,
            config.output.summaries_dir,
            config.output.models_dir,
        )

    return (
        config.output.figures_dir / "non_iid",
        config.output.summaries_dir / "non_iid",
        config.output.models_dir / "non_iid",
    )


def main() -> None:
    """Train baseline models."""
    parser = argparse.ArgumentParser(description="Train baseline models")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode to train on",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("TRAIN BASELINE MODELS")
    print("=" * 60)

    # Load configuration
    config = load_config()
    config.ensure_directories()

    partition = resolve_partition(config, args)
    splits_root = get_splits_root(config, partition)
    figures_dir, summaries_dir, models_dir = get_output_dirs(config, partition)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Partition mode: {partition}")
    print(f"Splits root: {splits_root}")

    # Load client training data (SMOTE-balanced) and test data
    print("\n--- Loading client data ---")
    smote_dir = splits_root / "train_smote"
    test_dir = splits_root / "test"

    client_train_smote: dict[int, pd.DataFrame] = {}
    client_test: dict[int, pd.DataFrame] = {}

    for client_id in range(1, config.data.num_clients + 1):
        client_train_smote[client_id] = pd.read_csv(
            smote_dir / f"client_{client_id}_train.csv"
        )
        client_test[client_id] = pd.read_csv(test_dir / f"client_{client_id}_test.csv")
        print(
            f"  Client {client_id}: {len(client_train_smote[client_id])} train (SMOTE), "
            f"{len(client_test[client_id])} test"
        )

    # Load centralized data
    centralized_dir = splits_root / "centralized"
    centralized_train = pd.read_csv(centralized_dir / "train_smote.csv")
    centralized_test = pd.read_csv(centralized_dir / "test.csv")
    print(
        f"  Centralized: {len(centralized_train)} train (SMOTE), "
        f"{len(centralized_test)} test"
    )

    # Train client models
    print("\n--- Training Client Local Baselines ---")
    client_trained = train_all_clients(
        client_train_data=client_train_smote,
        client_test_data=client_test,
        config=config,
    )

    # Train centralized model
    centralized_trained = train_centralized(
        train_df=centralized_train,
        test_df=centralized_test,
        config=config,
    )

    # Evaluate all models
    print("\n--- Evaluating Models ---")
    client_evaluations: dict[int, dict] = {}
    client_metrics_dfs: list[pd.DataFrame] = []

    for client_id, trained_result in client_trained.items():
        print(f"  Evaluating Client {client_id}...")
        eval_results = evaluate_all_models(trained_result)
        client_evaluations[client_id] = eval_results

        metrics_df = create_metrics_dataframe(
            eval_results, source=f"Client {client_id}"
        )
        client_metrics_dfs.append(metrics_df)

        # Save confusion matrices
        cm_dir = figures_dir / f"client_{client_id}"
        labels = list(trained_result["label_encoder"].classes_)
        plot_all_confusion_matrices(
            eval_results,
            labels=labels,
            title_prefix=f"Client {client_id}",
            output_dir=cm_dir,
        )

    print("  Evaluating Centralized...")
    centralized_evaluation = evaluate_all_models(centralized_trained)
    centralized_metrics_df = create_metrics_dataframe(
        centralized_evaluation, source="Centralized"
    )

    # Save centralized confusion matrices
    cm_dir = figures_dir / "centralized"
    labels = list(centralized_trained["label_encoder"].classes_)
    plot_all_confusion_matrices(
        centralized_evaluation,
        labels=labels,
        title_prefix="Centralized",
        output_dir=cm_dir,
    )

    # Combine all metrics
    all_metrics_dfs = client_metrics_dfs + [centralized_metrics_df]
    combined_metrics = pd.concat(all_metrics_dfs, ignore_index=True)

    # Save metrics to CSV
    metrics_path = summaries_dir / "baseline_metrics.csv"
    save_summary_to_csv(all_metrics_dfs, metrics_path)
    print(f"\nSaved metrics to: {metrics_path}")

    # Generate and save training summary
    training_summary = generate_training_summary(
        client_results=client_evaluations,
        centralized_results=centralized_evaluation,
    )
    summary_path = summaries_dir / "training_summary.json"
    save_summary_to_json(training_summary, summary_path)
    print(f"Saved training summary to: {summary_path}")

    # Generate visualizations
    print("\n--- Generating Visualizations ---")

    # Model comparison chart
    plot_model_comparison(
        metrics_df=combined_metrics,
        title="Baseline Model Comparison",
        output_path=figures_dir / "model_comparison.png",
    )
    print("  Saved: model_comparison.png")

    # Client comparison chart
    client_metrics_dict = {
        client_id: create_metrics_dataframe(eval_results, source=f"Client {client_id}")
        for client_id, eval_results in client_evaluations.items()
    }
    plot_client_comparison(
        client_metrics=client_metrics_dict,
        metric="F1 (Macro)",
        output_path=figures_dir / "client_comparison_f1.png",
    )
    print("  Saved: client_comparison_f1.png")

    # Save trained models
    print("\n--- Saving Models ---")
    for client_id, trained_result in client_trained.items():
        model_dir = models_dir / f"client_{client_id}"
        save_models(trained_result, model_dir)
    save_models(centralized_trained, models_dir / "centralized")
    print(f"  Saved models to: {models_dir}")

    # Print summary
    print_training_summary(training_summary)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
