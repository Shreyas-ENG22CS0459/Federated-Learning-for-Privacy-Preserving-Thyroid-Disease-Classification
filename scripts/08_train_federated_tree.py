"""Train a federated tree ensemble for thyroid classification."""

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import load_config
from src.federated.tree_federated import FederatedTreeClient, FederatedTreeServer
from src.evaluation.reporting import write_json_report
from src.evaluation.visualize import setup_plot_style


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
    splits_root: Path,
    client_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train (SMOTE) and test data for a client."""
    train_path = splits_root / "train_smote" / f"client_{client_id}_train.csv"
    test_path = splits_root / "test" / f"client_{client_id}_test.csv"
    return pd.read_csv(train_path), pd.read_csv(test_path)


def encode_features(
    df: pd.DataFrame,
    target_col: str,
    categorical_features: list[str],
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """One-hot encode tabular features and align them to a shared feature space."""
    X = df.drop(columns=[target_col]).copy()
    categorical_in_df = [c for c in categorical_features if c in X.columns]
    X = pd.get_dummies(X, columns=categorical_in_df, drop_first=True)

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)

    return X


def plot_training_history(history: dict[str, list], save_path: Path) -> None:
    """Plot federated tree training history."""
    setup_plot_style()
    rounds = history["round"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax1 = axes[0, 0]
    ax1.plot(rounds, history["avg_client_train_accuracy"], "b-", marker="o")
    ax1.set_title("Average Client Train Accuracy")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)

    valid_rounds = [
        r for r, v in zip(rounds, history["global_test_accuracy"]) if v is not None
    ]
    valid_global_acc = [v for v in history["global_test_accuracy"] if v is not None]
    valid_client_acc = [v for v in history["avg_client_test_accuracy"] if v is not None]

    ax2 = axes[0, 1]
    if valid_global_acc:
        ax2.plot(valid_rounds, valid_global_acc, "r-", marker="s", label="Global Test")
    if valid_client_acc:
        ax2.plot(
            valid_rounds, valid_client_acc, "g--", marker="o", label="Avg Client Test"
        )
    ax2.set_title("Global vs Client Test Accuracy")
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    valid_f1 = [v for v in history["global_test_f1_macro"] if v is not None]
    ax3 = axes[1, 0]
    if valid_f1:
        ax3.plot(valid_rounds, valid_f1, "m-", marker="o")
    ax3.set_title("Global Test F1 (Macro)")
    ax3.set_xlabel("Round")
    ax3.set_ylabel("F1")
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)

    valid_auc = [v for v in history["global_test_roc_auc"] if v is not None]
    ax4 = axes[1, 1]
    if valid_auc:
        ax4.plot(valid_rounds, valid_auc, "c-", marker="o")
    ax4.set_title("Global Test ROC-AUC")
    ax4.set_xlabel("Round")
    ax4.set_ylabel("ROC-AUC")
    ax4.set_ylim(0, 1)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Run federated tree training."""
    parser = argparse.ArgumentParser(description="Train federated tree ensemble")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode to train on",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("FEDERATED TREE - THYROID CLASSIFICATION")
    print("=" * 70)

    config = load_config()
    tree_config = config.federated_tree

    partition = resolve_partition(config, args)
    splits_root = get_splits_root(config, partition)
    reports_root, figures_root, models_root = get_output_roots(config, partition)

    print(f"Partition mode: {partition}")
    print(f"Splits root: {splits_root}")

    np.random.seed(config.data.random_seed)

    all_train_dfs: list[pd.DataFrame] = []
    all_test_dfs: list[pd.DataFrame] = []

    print("\n[1/4] Loading client data...")
    for client_id in range(1, config.data.num_clients + 1):
        train_df, test_df = load_client_data(splits_root, client_id)
        all_train_dfs.append(train_df)
        all_test_dfs.append(test_df)
        print(f"  Client {client_id}: Train={len(train_df)}, Test={len(test_df)}")

    combined_train = pd.concat(all_train_dfs, ignore_index=True)
    combined_test = pd.concat(all_test_dfs, ignore_index=True)

    target_col = config.data.target_column

    print("\n[2/4] Preparing feature space and labels...")
    X_combined_train = encode_features(
        combined_train,
        target_col=target_col,
        categorical_features=config.features.categorical,
    )
    feature_columns = X_combined_train.columns.tolist()

    label_encoder = LabelEncoder()
    label_encoder.fit(combined_train[target_col])
    num_classes = len(label_encoder.classes_)

    y_global_encoded = np.asarray(
        label_encoder.transform(combined_test[target_col]),
        dtype=int,
    )

    X_global_test = encode_features(
        combined_test,
        target_col=target_col,
        categorical_features=config.features.categorical,
        feature_columns=feature_columns,
    )
    y_global_test = pd.Series(y_global_encoded, name=target_col)

    print(f"  Features: {len(feature_columns)}")
    print(f"  Classes: {list(label_encoder.classes_)}")

    print("\n[3/4] Initializing federated tree server and clients...")
    server = FederatedTreeServer(
        num_classes=num_classes,
        random_seed=config.data.random_seed,
        aggregation=tree_config.aggregation,
        max_models=tree_config.max_models,
    )

    for idx, client_id in enumerate(range(1, config.data.num_clients + 1)):
        train_df = all_train_dfs[idx]
        test_df = all_test_dfs[idx]

        X_train = encode_features(
            train_df,
            target_col=target_col,
            categorical_features=config.features.categorical,
            feature_columns=feature_columns,
        )
        y_train_encoded = np.asarray(
            label_encoder.transform(train_df[target_col]), dtype=int
        )
        y_train = pd.Series(y_train_encoded, name=target_col)

        X_test = encode_features(
            test_df,
            target_col=target_col,
            categorical_features=config.features.categorical,
            feature_columns=feature_columns,
        )
        y_test_encoded = np.asarray(
            label_encoder.transform(test_df[target_col]), dtype=int
        )
        y_test = pd.Series(y_test_encoded, name=target_col)

        client = FederatedTreeClient(
            client_id=client_id,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        server.register_client(client)
        print(f"  Registered Client {client_id} with {client.n_samples} train samples")

    print("\n[4/4] Training federated tree ensemble...")
    history = server.fit(
        num_rounds=tree_config.num_rounds,
        local_n_estimators=tree_config.local_n_estimators,
        max_depth=tree_config.max_depth,
        min_samples_split=tree_config.min_samples_split,
        min_samples_leaf=tree_config.min_samples_leaf,
        max_features=tree_config.max_features,
        class_weight=tree_config.class_weight,
        client_fraction=tree_config.client_fraction,
        eval_data=(X_global_test, y_global_test),
        eval_every=tree_config.eval_interval,
        verbose=True,
    )

    print("\n" + "=" * 70)
    print("SAVING FEDERATED TREE RESULTS")
    print("=" * 70)

    output_dir = reports_root / "federated_tree"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "tree_training_history.json"
    history_json = {
        k: [float(v) if v is not None else None for v in vals]
        for k, vals in history.items()
    }
    write_json_report(history_json, history_path)
    print(f"  Training history saved to: {history_path}")

    final_eval = server.evaluate_global(X_global_test, y_global_test)
    client_eval = server.evaluate_clients()

    model_path = models_root / "federated_tree_ensemble.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "ensemble_models": server.ensemble_models,
                "ensemble_weights": server.ensemble_weights,
                "feature_columns": feature_columns,
                "label_classes": label_encoder.classes_.tolist(),
                "num_classes": num_classes,
            },
            f,
        )
    print(f"  Federated tree ensemble saved to: {model_path}")

    plot_path = figures_root / "federated_tree_training_history.png"
    plot_training_history(history, plot_path)
    print(f"  Training history plot saved to: {plot_path}")

    summary = {
        "configuration": {
            "num_clients": config.data.num_clients,
            "num_rounds": tree_config.num_rounds,
            "client_fraction": tree_config.client_fraction,
            "local_n_estimators": tree_config.local_n_estimators,
            "max_depth": tree_config.max_depth,
            "min_samples_split": tree_config.min_samples_split,
            "min_samples_leaf": tree_config.min_samples_leaf,
            "max_features": tree_config.max_features,
            "class_weight": tree_config.class_weight,
            "aggregation": tree_config.aggregation,
            "max_models": tree_config.max_models,
        },
        "results": {
            "final_global_test_accuracy": float(final_eval["test_accuracy"]),
            "final_global_precision_macro": float(final_eval["precision_macro"]),
            "final_global_recall_macro": float(final_eval["recall_macro"]),
            "final_global_f1_macro": float(final_eval["f1_macro"]),
            "final_global_roc_auc": float(final_eval["roc_auc"]),
            "average_client_accuracy": float(client_eval["avg_client_accuracy"]),
            "per_client_accuracy": [
                float(m["test_accuracy"])
                for m in sorted(
                    client_eval["client_metrics"], key=lambda x: x["client_id"]
                )
            ],
        },
    }

    summary_path = output_dir / "tree_summary.json"
    write_json_report(summary, summary_path)
    print(f"  Summary saved to: {summary_path}")

    print("\nFINAL FEDERATED TREE PERFORMANCE")
    print(f"  Test Accuracy: {summary['results']['final_global_test_accuracy']:.4f}")
    print(
        f"  Precision (Macro): {summary['results']['final_global_precision_macro']:.4f}"
    )
    print(f"  Recall (Macro): {summary['results']['final_global_recall_macro']:.4f}")
    print(f"  F1 (Macro): {summary['results']['final_global_f1_macro']:.4f}")
    print(f"  ROC-AUC: {summary['results']['final_global_roc_auc']:.4f}")
    print(f"  Avg Client Accuracy: {summary['results']['average_client_accuracy']:.4f}")


if __name__ == "__main__":
    main()
