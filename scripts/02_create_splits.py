"""
Script 02: Create client splits with train/test and apply SMOTE-NC.

This script:
1. Loads the cleaned dataset
2. Creates IID or non-IID (Dirichlet) splits for N clients
3. Splits each client's data into train/test
4. Applies SMOTE-NC only to training data

Usage:
    python scripts/02_create_splits.py [--partition iid|noniid] [--alpha 0.5]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config
from src.data.splitting import (
    create_client_splits,
    create_non_iid_client_splits_dirichlet,
    create_train_test_split,
    save_client_splits,
)
from src.data.smote import apply_smote_to_clients, save_smote_data
from src.evaluation.summary import generate_data_summary, save_summary_to_json


def resolve_partition_and_alpha(config, args: argparse.Namespace) -> tuple[str, float]:
    """Resolve partition mode and Dirichlet alpha from CLI/config."""
    strategy = config.data.partitioning.strategy.lower()
    default_partition = (
        "noniid" if strategy in {"dirichlet", "noniid", "non_iid"} else "iid"
    )

    partition = args.partition or default_partition
    alpha = (
        args.alpha
        if args.alpha is not None
        else config.data.partitioning.dirichlet_alpha
    )
    return partition, alpha


def get_splits_root(config, partition: str) -> Path:
    """Return split output root while keeping legacy IID path unchanged."""
    if partition == "iid":
        return config.data.splits_dir
    return config.data.splits_dir / "non_iid"


def get_summaries_dir(config, partition: str) -> Path:
    """Return summaries output dir for partition."""
    if partition == "iid":
        return config.output.summaries_dir
    return config.output.summaries_dir / "non_iid"


def get_thyroid_class_counts(df: pd.DataFrame, target_col: str) -> tuple[int, int, int]:
    """Return class counts ordered as Normal, Hypo, Hyper."""
    counts = df[target_col].value_counts(dropna=False).sort_index()

    def _sum_matching_classes(prefixes: tuple[str, ...]) -> int:
        total = 0
        for label, count in counts.items():
            label_text = str(label).strip().lower()
            if any(label_text.startswith(prefix) for prefix in prefixes):
                total += int(count)
        return total

    normal = _sum_matching_classes(("normal",))
    hypo = _sum_matching_classes(("hypo",))
    hyper = _sum_matching_classes(("hyper",))
    return normal, hypo, hyper


def main() -> None:
    """Create data splits and apply SMOTE."""
    parser = argparse.ArgumentParser(description="Create IID or non-IID client splits")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition strategy: iid or noniid (Dirichlet)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Dirichlet alpha for non-IID splitting",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("DATA SPLITTING")
    print("=" * 60)

    # Load configuration
    config = load_config()
    config.ensure_directories()

    # Load cleaned data
    print(f"\nLoading cleaned data from: {config.data.processed_path}")
    data = pd.read_csv(config.data.processed_path)
    print(f"Total samples: {len(data)}")

    partition, alpha = resolve_partition_and_alpha(config, args)
    splits_root = get_splits_root(config, partition)
    summaries_dir = get_summaries_dir(config, partition)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    print(f"Partition mode: {partition}")
    if partition == "noniid":
        print(f"Dirichlet alpha: {alpha}")

    print(f"Splits output root: {splits_root}")

    # Step 1: Create client splits
    if partition == "iid":
        print(f"\n--- Creating IID splits for {config.data.num_clients} clients ---")
        client_data = create_client_splits(
            df=data,
            num_clients=config.data.num_clients,
            target_col=config.data.target_column,
            random_seed=config.data.random_seed,
        )
    else:
        print(
            f"\n--- Creating non-IID Dirichlet splits for {config.data.num_clients} clients ---"
        )
        client_data = create_non_iid_client_splits_dirichlet(
            df=data,
            num_clients=config.data.num_clients,
            target_col=config.data.target_column,
            alpha=alpha,
            random_seed=config.data.random_seed,
            min_samples_per_client=config.data.partitioning.min_samples_per_client,
            min_classes_per_client=config.data.partitioning.min_classes_per_client,
            max_retries=config.data.partitioning.max_split_retries,
        )

    # Save raw client splits
    raw_splits_dir = splits_root / "raw"
    save_client_splits(client_data, raw_splits_dir)
    print(f"Saved raw client splits to: {raw_splits_dir}")

    # Step 2: Create train/test splits for each client
    print("\n--- Creating train/test splits ---")
    client_train: dict[int, pd.DataFrame] = {}
    client_test: dict[int, pd.DataFrame] = {}

    for client_id, df in client_data.items():
        train_df, test_df = create_train_test_split(
            df=df,
            target_col=config.data.target_column,
            test_size=config.data.test_size,
            random_seed=config.data.random_seed + client_id,
        )
        client_train[client_id] = train_df
        client_test[client_id] = test_df
        print(f"  Client {client_id}: {len(train_df)} train, {len(test_df)} test")

    # Save train/test splits
    train_dir = splits_root / "train"
    test_dir = splits_root / "test"
    save_client_splits(client_train, train_dir, suffix="_train")
    save_client_splits(client_test, test_dir, suffix="_test")
    print(f"Saved train splits to: {train_dir}")
    print(f"Saved test splits to: {test_dir}")

    # Step 3: Apply SMOTE-NC to training data only
    print("\n--- Applying SMOTE-NC to training data ---")
    client_train_smote = apply_smote_to_clients(
        client_train_data=client_train,
        target_col=config.data.target_column,
        categorical_features=config.features.categorical,
        base_random_seed=config.data.random_seed,
        k_neighbors=config.smote.k_neighbors,
        sampling_strategy=config.smote.sampling_strategy,
    )

    # Save SMOTE-augmented training data
    smote_dir = splits_root / "train_smote"
    save_smote_data(client_train_smote, smote_dir)
    print(f"Saved SMOTE training data to: {smote_dir}")

    # Also prepare centralized data for comparison
    print("\n--- Preparing centralized data ---")
    all_train = pd.concat(client_train.values(), ignore_index=True)
    all_test = pd.concat(client_test.values(), ignore_index=True)

    centralized_dir = splits_root / "centralized"
    centralized_dir.mkdir(parents=True, exist_ok=True)
    all_train.to_csv(centralized_dir / "train.csv", index=False)
    all_test.to_csv(centralized_dir / "test.csv", index=False)

    # Apply SMOTE to centralized training data
    from src.data.smote import apply_smote_nc

    all_train_smote = apply_smote_nc(
        df=all_train,
        target_col=config.data.target_column,
        categorical_features=config.features.categorical,
        random_state=config.data.random_seed,
        k_neighbors=config.smote.k_neighbors,
        sampling_strategy=config.smote.sampling_strategy,
    )
    all_train_smote.to_csv(centralized_dir / "train_smote.csv", index=False)
    print(f"Saved centralized data to: {centralized_dir}")

    # Print summary
    summary_width = 70
    print("\n" + "=" * summary_width)
    print("DATA SPLITS SUMMARY")
    print("=" * summary_width)

    print(
        f"\n{'Client':<12} {'Raw':<10} {'Train':<10} {'Test':<10} {'SMOTE Train':<12}"
    )
    print("-" * summary_width)
    for client_id in client_data:
        raw = len(client_data[client_id])
        train = len(client_train[client_id])
        test = len(client_test[client_id])
        smote = len(client_train_smote[client_id])
        print(f"Client {client_id:<5} {raw:<10} {train:<10} {test:<10} {smote:<12}")

    print("-" * summary_width)
    total_raw = sum(len(d) for d in client_data.values())
    total_train = sum(len(d) for d in client_train.values())
    total_test = sum(len(d) for d in client_test.values())
    total_smote = sum(len(d) for d in client_train_smote.values())
    print(
        f"{'Total':<12} {total_raw:<10} {total_train:<10} {total_test:<10} {total_smote:<12}"
    )

    # Print class distribution table for raw client splits
    class_table_width = 46
    print("\n" + "=" * class_table_width)
    print("CLASS DISTRIBUTION BY CLIENT (RAW)")
    print("=" * class_table_width)
    print(f"\n{'Client':<12} {'Normal':<10} {'Hypo':<10} {'Hyper':<10}")
    print("-" * class_table_width)

    total_normal = 0
    total_hypo = 0
    total_hyper = 0
    for client_id in client_data:
        normal, hypo, hyper = get_thyroid_class_counts(
            client_data[client_id], config.data.target_column
        )
        total_normal += normal
        total_hypo += hypo
        total_hyper += hyper
        print(f"Client {client_id:<5} {normal:<10} {hypo:<10} {hyper:<10}")

    print("-" * class_table_width)
    print(f"{'Total':<12} {total_normal:<10} {total_hypo:<10} {total_hyper:<10}")

    # Print class distribution table for SMOTE client training splits
    print("\n" + "=" * class_table_width)
    print("CLASS DISTRIBUTION BY CLIENT (SMOTE TRAIN)")
    print("=" * class_table_width)
    print(f"\n{'Client':<12} {'Normal':<10} {'Hypo':<10} {'Hyper':<10}")
    print("-" * class_table_width)

    total_smote_normal = 0
    total_smote_hypo = 0
    total_smote_hyper = 0
    for client_id in client_train_smote:
        normal, hypo, hyper = get_thyroid_class_counts(
            client_train_smote[client_id], config.data.target_column
        )
        total_smote_normal += normal
        total_smote_hypo += hypo
        total_smote_hyper += hyper
        print(f"Client {client_id:<5} {normal:<10} {hypo:<10} {hyper:<10}")

    print("-" * class_table_width)
    print(
        f"{'Total':<12} {total_smote_normal:<10} {total_smote_hypo:<10} {total_smote_hyper:<10}"
    )

    print(
        f"\nCentralized: {len(all_train)} train, {len(all_test)} test, {len(all_train_smote)} SMOTE train"
    )

    data_summary = generate_data_summary(
        original_data=data,
        client_data=client_data,
        client_train=client_train,
        client_test=client_test,
        client_train_smote=client_train_smote,
        target_col=config.data.target_column,
    )
    summary_path = summaries_dir / "data_summary.json"
    save_summary_to_json(data_summary, summary_path)
    print(f"\nSaved data summary to: {summary_path}")

    print("\nData splitting complete.")


if __name__ == "__main__":
    main()
