"""
Script 05: Federated Learning Training

This script implements the complete federated learning loop:
1. Load client data (SMOTE-balanced train + test)
2. Initialize federated server and clients
3. Run FL training loop with configurable aggregation
4. Evaluate and save results
"""

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import load_config
from src.data.preprocessing import FeaturePreprocessor
from src.evaluation.reporting import write_json_report
from src.evaluation.visualize import setup_plot_style
from src.federated.client import FederatedClient
from src.federated.server import FederatedServer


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


def get_output_roots(config, partition: str) -> tuple[Path, Path, Path]:
    """Return (reports_root, figures_root, models_root) for partition."""
    if partition == "iid":
        return (
            config.output.reports_dir,
            config.output.figures_dir,
            config.output.models_dir,
        )

    return (
        config.output.reports_dir / "non_iid",
        config.output.figures_dir / "non_iid",
        config.output.models_dir / "non_iid",
    )


def load_client_data(
    config,
    splits_root: Path,
    client_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train (SMOTE) and test data for a client."""
    # Client files are named client_1, client_2, etc. (1-indexed)
    train_path = splits_root / "train_smote" / f"client_{client_id}_train.csv"
    test_path = splits_root / "test" / f"client_{client_id}_test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    return train_df, test_df


def to_tensor_data(X: pd.DataFrame, y: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert features and labels to torch tensors."""
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.long)
    return X_tensor, y_tensor


def plot_training_history(history: dict, save_path: Path) -> None:
    """Plot and save training history."""
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    rounds = history["round"]

    # Plot 1: Training Loss
    ax1 = axes[0, 0]
    ax1.plot(rounds, history["client_train_losses"], "b-", marker="o", markersize=3)
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Loss")
    ax1.set_title("Average Client Training Loss")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Training Accuracy
    ax2 = axes[0, 1]
    ax2.plot(rounds, history["client_train_accuracies"], "g-", marker="o", markersize=3)
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Average Client Training Accuracy")
    ax2.set_ylim([0, 1])
    ax2.grid(True, alpha=0.3)

    # Plot 3: Test Accuracy (Global vs Client Average)
    ax3 = axes[1, 0]
    # Filter out None values
    valid_rounds = [
        r for r, v in zip(rounds, history["global_test_accuracy"]) if v is not None
    ]
    valid_global_acc = [v for v in history["global_test_accuracy"] if v is not None]
    valid_client_acc = [v for v in history["client_test_accuracies"] if v is not None]

    if valid_global_acc:
        ax3.plot(
            valid_rounds,
            valid_global_acc,
            "r-",
            marker="s",
            markersize=4,
            label="Global Test",
        )
    if valid_client_acc:
        ax3.plot(
            valid_rounds,
            valid_client_acc,
            "b--",
            marker="o",
            markersize=4,
            label="Avg Client Test",
        )
    ax3.set_xlabel("Round")
    ax3.set_ylabel("Accuracy")
    ax3.set_title("Test Accuracy Over Rounds")
    ax3.set_ylim([0, 1])
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Global Test Loss
    ax4 = axes[1, 1]
    valid_losses = [v for v in history["global_test_loss"] if v is not None]
    if valid_losses:
        ax4.plot(valid_rounds, valid_losses, "m-", marker="o", markersize=3)
    ax4.set_xlabel("Round")
    ax4.set_ylabel("Loss")
    ax4.set_title("Global Test Loss")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training history plot saved to: {save_path}")


def main():
    """Main federated learning training function."""
    parser = argparse.ArgumentParser(description="Train federated model")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode to train on",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("FEDERATED LEARNING - THYROID CLASSIFICATION")
    print("=" * 70)

    # Load configuration
    config = load_config()
    fed_config = config.federated
    partition = resolve_partition(config, args)
    splits_root = get_splits_root(config, partition)
    reports_root, figures_root, models_root = get_output_roots(config, partition)

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Partition mode: {partition}")
    print(f"Splits root: {splits_root}")

    # Set random seeds for reproducibility
    torch.manual_seed(config.data.random_seed)
    np.random.seed(config.data.random_seed)

    # Load and prepare all client data
    print("\nLoading client data...")

    # First, collect all data to fit the scaler and encoder
    # Client IDs are 1-indexed (client_1, client_2, etc.)
    all_train_dfs = []
    all_test_dfs = []
    for client_id in range(1, config.data.num_clients + 1):
        train_df, test_df = load_client_data(config, splits_root, client_id)
        all_train_dfs.append(train_df)
        all_test_dfs.append(test_df)
        print(f"  Client {client_id}: Train={len(train_df)}, Test={len(test_df)}")

    # Combine all data for fitting scaler and encoder
    combined_train = pd.concat(all_train_dfs, ignore_index=True)
    combined_test = pd.concat(all_test_dfs, ignore_index=True)

    target_col = config.data.target_column

    print("\nPreparing preprocessors...")
    preprocessor = FeaturePreprocessor(
        target_col=target_col,
        categorical_features=config.features.categorical,
        scale=True,
    )
    preprocessor.fit(combined_train)
    X_test_all, y_test_all = preprocessor.transform(combined_test)

    input_dim = len(preprocessor.feature_columns)
    num_classes = len(preprocessor.label_encoder.classes_)

    print(f"\n  Total samples: Train={len(combined_train)}, Test={len(combined_test)}")
    print(f"  Features: {input_dim}")
    print(f"  Classes: {list(preprocessor.label_encoder.classes_)}")

    # Prepare centralized test data for global evaluation
    print("\nPreparing centralized test data...")
    test_data_global = to_tensor_data(X_test_all, y_test_all)
    print(f"  Centralized test samples: {len(y_test_all)}")

    # Initialize federated server
    print("\nInitializing federated server...")
    hidden_dims = fed_config.hidden_dims
    server = FederatedServer(
        input_dim=input_dim,
        hidden_dim1=hidden_dims[0],
        hidden_dim2=hidden_dims[1] if len(hidden_dims) > 1 else hidden_dims[0] // 2,
        output_dim=num_classes,
        dropout=fed_config.dropout_rate,
        device=device,
        aggregation_method=(
            "weighted_fedavg" if fed_config.aggregation == "weighted" else "fedavg"
        ),
    )

    print(f"  Architecture: {input_dim} -> {hidden_dims} -> {num_classes}")
    print(f"  Aggregation: {fed_config.aggregation}")

    # Create and register clients
    print("\nCreating federated clients...")
    for idx, client_id in enumerate(range(1, config.data.num_clients + 1)):
        X_train, y_train = preprocessor.transform(all_train_dfs[idx])
        X_test, y_test = preprocessor.transform(all_test_dfs[idx])
        train_data = to_tensor_data(X_train, y_train)
        test_data = to_tensor_data(X_test, y_test)

        # Create client
        client = FederatedClient(
            client_id=client_id,
            model=server.global_model,
            train_data=train_data,
            test_data=test_data,
            learning_rate=fed_config.learning_rate,
            weight_decay=fed_config.weight_decay,
            batch_size=fed_config.batch_size,
            device=device,
        )
        server.register_client(client)
        print(
            f"  Registered Client {client_id} with {client.n_samples} training samples"
        )

    # Run federated learning
    print("\n" + "=" * 70)
    print("STARTING FEDERATED TRAINING...")
    print("=" * 70)

    history = server.fit(
        num_rounds=fed_config.num_rounds,
        local_epochs=fed_config.local_epochs,
        client_fraction=fed_config.client_fraction,
        test_data=test_data_global,
        verbose=True,
        eval_every=fed_config.eval_interval,
    )

    # Save results
    print("\n" + "=" * 70)
    print("SAVING RESULTS...")
    print("=" * 70)

    # Create output directories
    output_dir = reports_root / "federated"
    figures_dir = figures_root
    models_dir = models_root

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save training history
    history_path = output_dir / "training_history.json"
    # Convert numpy arrays to lists for JSON serialization
    history_json = {
        k: [float(v) if v is not None else None for v in vals]
        for k, vals in history.items()
    }
    write_json_report(history_json, history_path)
    print(f"  Training history saved to: {history_path}")

    # Save model
    model_path = models_dir / "federated_global_model.pt"
    torch.save(server.global_model.state_dict(), model_path)
    print(f"  Global model saved to: {model_path}")

    preprocessor_path = models_dir / "federated_preprocessor.pkl"
    with open(preprocessor_path, "wb") as f:
        pickle.dump(preprocessor, f)
    print(f"  Preprocessor saved to: {preprocessor_path}")

    # Plot training history
    plot_path = figures_dir / "federated_training_history.png"
    plot_training_history(history, plot_path)

    # Final evaluation and report
    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)

    final_eval = server.evaluate_global(test_data_global)

    # Compute additional metrics (precision, recall, F1, ROC-AUC)
    y_true = final_eval["labels"]
    y_pred = final_eval["predictions"]

    # Get prediction probabilities for ROC-AUC
    server.global_model.eval()
    X_test_tensor, _ = test_data_global
    X_test_tensor = X_test_tensor.to(device)
    with torch.no_grad():
        outputs = server.global_model(X_test_tensor)
        y_prob = F.softmax(outputs, dim=1).cpu().numpy()

    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # ROC-AUC for multi-class
    try:
        roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        roc_auc = float("nan")

    print(f"\nGlobal Model Performance on Centralized Test Set:")
    print(f"  Test Loss: {final_eval['test_loss']:.4f}")
    print(
        f"  Test Accuracy: {final_eval['test_accuracy']:.4f} ({final_eval['test_accuracy']*100:.2f}%)"
    )
    print(f"  Precision (Macro): {precision_macro:.4f} ({precision_macro*100:.2f}%)")
    print(f"  Recall (Macro): {recall_macro:.4f} ({recall_macro*100:.2f}%)")
    print(f"  F1-Score (Macro): {f1_macro:.4f} ({f1_macro*100:.2f}%)")
    print(f"  ROC-AUC (OvR): {roc_auc:.4f}")

    # Per-client evaluation
    client_eval = server.evaluate_clients()
    print(f"\nPer-Client Performance:")
    for i, metrics in enumerate(client_eval["client_metrics"]):
        print(f"  Client {i + 1}: Accuracy = {metrics['test_accuracy']:.4f}")

    print(f"\nAverage Client Accuracy: {client_eval['avg_client_accuracy']:.4f}")

    # Save summary report
    summary = {
        "configuration": {
            "num_clients": config.data.num_clients,
            "num_rounds": fed_config.num_rounds,
            "local_epochs": fed_config.local_epochs,
            "client_fraction": fed_config.client_fraction,
            "learning_rate": fed_config.learning_rate,
            "batch_size": fed_config.batch_size,
            "hidden_dims": fed_config.hidden_dims,
            "dropout_rate": fed_config.dropout_rate,
            "aggregation": fed_config.aggregation,
        },
        "results": {
            "final_global_test_accuracy": final_eval["test_accuracy"],
            "final_global_test_loss": final_eval["test_loss"],
            "final_global_precision_macro": precision_macro,
            "final_global_recall_macro": recall_macro,
            "final_global_f1_macro": f1_macro,
            "final_global_roc_auc": roc_auc,
            "average_client_accuracy": client_eval["avg_client_accuracy"],
            "per_client_accuracy": [
                m["test_accuracy"] for m in client_eval["client_metrics"]
            ],
        },
    }

    summary_path = output_dir / "fl_summary.json"
    write_json_report(summary, summary_path)
    print(f"\n  Summary saved to: {summary_path}")

    print("\n" + "=" * 70)
    print("FEDERATED LEARNING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
