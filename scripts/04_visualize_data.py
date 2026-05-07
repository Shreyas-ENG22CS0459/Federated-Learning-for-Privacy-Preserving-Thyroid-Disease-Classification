"""
Script 04: Generate visualizations for data exploration.

This script generates:
1. Class distribution plots
2. Feature distribution plots
3. Data split summaries

Usage:
    python scripts/04_visualize_data.py [--partition iid|noniid]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config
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


def get_figures_dir(config, partition: str) -> Path:
    """Return figures output dir for partition."""
    if partition == "iid":
        return config.output.figures_dir
    return config.output.figures_dir / "non_iid"


def plot_class_distribution(
    data: pd.DataFrame, target_col: str, output_dir: Path
) -> None:
    """Plot class distribution pie chart."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    target_counts = data[target_col].value_counts()
    colors = ["#90EE90", "#FFB6C1", "#87CEEB"]

    *_, autotexts = ax.pie(
        target_counts,
        labels=[f"{label.title()}" for label in target_counts.index],
        autopct=lambda pct: f"{pct:.1f}%\n({int(pct / 100 * sum(target_counts)):,})",
        explode=(0.03,) * len(target_counts),
        colors=colors[: len(target_counts)],
        startangle=90,
        textprops={"fontsize": 12},
    )

    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight("bold")

    ax.set_title(
        "Class Distribution in Cleaned Dataset", fontsize=16, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_hormone_levels(data: pd.DataFrame, target_col: str, output_dir: Path) -> None:
    """Plot hormone level distributions by class."""
    setup_plot_style()
    hormone_cols = ["TSH", "T3", "TT4", "T4U", "FTI"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 12))
    axes = axes.flatten()

    colors = {"normal": "#90EE90", "hypothyroid": "#FFB6C1", "hyperthyroid": "#87CEEB"}
    conditions = ["normal", "hypothyroid", "hyperthyroid"]

    for idx, col in enumerate(hormone_cols):
        ax = axes[idx]
        box_data = [data[data[target_col] == cond][col].dropna() for cond in conditions]

        bp = ax.boxplot(
            box_data,
            patch_artist=True,
            tick_labels=["Normal", "Hypothyroid", "Hyperthyroid"],
        )

        for patch, cond in zip(bp["boxes"], conditions):
            patch.set_facecolor(colors[cond])
            patch.set_alpha(0.7)

        ax.set_title(f"{col} Levels", fontsize=12, fontweight="bold")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)

    axes[5].axis("off")

    fig.suptitle(
        "Hormone Levels by Thyroid Condition", fontsize=16, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(output_dir / "hormone_levels.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_age_distribution(
    data: pd.DataFrame, target_col: str, output_dir: Path
) -> None:
    """Plot age distribution by class."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Overall age distribution
    ax1 = axes[0]
    ax1.hist(
        data["age"].dropna(), bins=30, color="steelblue", edgecolor="black", alpha=0.7
    )
    ax1.axvline(
        data["age"].mean(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f'Mean: {data["age"].mean():.1f}',
    )
    ax1.axvline(
        data["age"].median(),
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f'Median: {data["age"].median():.1f}',
    )
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Overall Age Distribution", fontweight="bold")
    ax1.legend()

    # Age by condition
    ax2 = axes[1]
    colors = {"normal": "#90EE90", "hypothyroid": "#FFB6C1", "hyperthyroid": "#87CEEB"}
    for condition in data[target_col].unique():
        subset = data[data[target_col] == condition]["age"].dropna()
        ax2.hist(
            subset,
            bins=30,
            alpha=0.5,
            label=f"{condition.title()} (n={len(subset)})",
            color=colors.get(condition, "gray"),
        )

    ax2.set_xlabel("Age (years)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Age Distribution by Condition", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "age_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_client_splits_summary(config, splits_root: Path, output_dir: Path) -> None:
    """Plot summary of client data splits."""
    setup_plot_style()

    # Load split data
    splits_dir = splits_root

    train_counts = []
    test_counts = []
    smote_counts = []
    client_ids = []

    for client_id in range(1, config.data.num_clients + 1):
        client_ids.append(client_id)

        train_df = pd.read_csv(splits_dir / "train" / f"client_{client_id}_train.csv")
        test_df = pd.read_csv(splits_dir / "test" / f"client_{client_id}_test.csv")
        smote_df = pd.read_csv(
            splits_dir / "train_smote" / f"client_{client_id}_train.csv"
        )

        train_counts.append(len(train_df))
        test_counts.append(len(test_df))
        smote_counts.append(len(smote_df))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Train/Test splits
    ax1 = axes[0]
    x = np.arange(len(client_ids))
    width = 0.35

    ax1.bar(
        x - width / 2, train_counts, width, label="Train (Original)", color="#87CEEB"
    )
    ax1.bar(x + width / 2, test_counts, width, label="Test", color="#FFB6C1")

    ax1.set_xlabel("Client")
    ax1.set_ylabel("Sample Count")
    ax1.set_title("Train/Test Split by Client", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Client {c}" for c in client_ids])
    ax1.legend()

    for i, (tr, te) in enumerate(zip(train_counts, test_counts)):
        ax1.text(i - width / 2, tr + 10, str(tr), ha="center", fontsize=9)
        ax1.text(i + width / 2, te + 10, str(te), ha="center", fontsize=9)

    # Plot 2: Before/After SMOTE
    ax2 = axes[1]
    ax2.bar(x - width / 2, train_counts, width, label="Before SMOTE", color="#FFD700")
    ax2.bar(x + width / 2, smote_counts, width, label="After SMOTE", color="#90EE90")

    ax2.set_xlabel("Client")
    ax2.set_ylabel("Sample Count")
    ax2.set_title("Training Data Before/After SMOTE", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Client {c}" for c in client_ids])
    ax2.legend()

    for i, (before, after) in enumerate(zip(train_counts, smote_counts)):
        ax2.text(i - width / 2, before + 10, str(before), ha="center", fontsize=9)
        ax2.text(i + width / 2, after + 10, str(after), ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "client_splits_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_smote_class_balance(config, splits_root: Path, output_dir: Path) -> None:
    """Plot class distribution before and after SMOTE for each client."""
    setup_plot_style()

    num_clients = config.data.num_clients
    fig, axes = plt.subplots(2, num_clients, figsize=(4 * num_clients, 8))

    colors = ["#90EE90", "#FFB6C1", "#87CEEB"]

    for client_id in range(1, num_clients + 1):
        # Load data
        train_df = pd.read_csv(splits_root / "train" / f"client_{client_id}_train.csv")
        smote_df = pd.read_csv(
            splits_root / "train_smote" / f"client_{client_id}_train.csv"
        )

        # Before SMOTE
        ax1 = axes[0, client_id - 1]
        counts_before = train_df[config.data.target_column].value_counts()
        ax1.bar(range(len(counts_before)), counts_before.values, color=colors)
        ax1.set_xticks(range(len(counts_before)))
        ax1.set_xticklabels([c.title() for c in counts_before.index], rotation=45)
        ax1.set_title(f"Client {client_id}\nBefore SMOTE", fontweight="bold")
        ax1.set_ylabel("Count" if client_id == 1 else "")

        # After SMOTE
        ax2 = axes[1, client_id - 1]
        counts_after = smote_df[config.data.target_column].value_counts()
        ax2.bar(range(len(counts_after)), counts_after.values, color=colors)
        ax2.set_xticks(range(len(counts_after)))
        ax2.set_xticklabels([c.title() for c in counts_after.index], rotation=45)
        ax2.set_title(f"After SMOTE", fontweight="bold")
        ax2.set_ylabel("Count" if client_id == 1 else "")

    fig.suptitle(
        "Class Distribution Before/After SMOTE by Client",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "smote_class_balance.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Generate all data visualizations."""
    parser = argparse.ArgumentParser(description="Generate data visualizations")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode to visualize",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("DATA VISUALIZATIONS")
    print("=" * 60)

    # Load configuration
    config = load_config()
    config.ensure_directories()
    partition = resolve_partition(config, args)
    splits_root = get_splits_root(config, partition)

    # Load cleaned data
    print(f"\nLoading cleaned data from: {config.data.processed_path}")
    data = pd.read_csv(config.data.processed_path)

    output_dir = get_figures_dir(config, partition)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Partition mode: {partition}")
    print(f"Using splits root: {splits_root}")

    # Generate visualizations
    print("\nGenerating visualizations...")

    print("  - Class distribution...")
    plot_class_distribution(data, config.data.target_column, output_dir)

    print("  - Hormone levels...")
    plot_hormone_levels(data, config.data.target_column, output_dir)

    print("  - Age distribution...")
    plot_age_distribution(data, config.data.target_column, output_dir)

    print("  - Client splits summary...")
    plot_client_splits_summary(config, splits_root, output_dir)

    print("  - SMOTE class balance...")
    plot_smote_class_balance(config, splits_root, output_dir)

    print(f"\nVisualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
