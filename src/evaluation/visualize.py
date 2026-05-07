"""Visualization functions for data exploration and model evaluation."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_plot_style() -> None:
    """Set up a consistent style for all plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_palette("husl")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path | None = None,
) -> None:
    """Plot a confusion matrix heatmap."""
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold")

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
) -> None:
    """Plot a bar chart comparing model performances."""
    setup_plot_style()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    metrics_to_plot = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1 (Macro)"]
    colors = sns.color_palette("husl", n_colors=len(metrics_df["Model"].unique()))

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        data = metrics_df.pivot(index="Model", columns="Source", values=metric)
        data.plot(kind="bar", ax=ax, color=colors, edgecolor="black", linewidth=0.5)

        ax.set_title(metric, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.legend(title="Source", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=45)

        # Add value labels on bars
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, rotation=90, padding=3)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()


def plot_client_comparison(
    client_metrics: dict[int, pd.DataFrame],
    metric: str = "F1 (Macro)",
    output_path: Path | None = None,
) -> None:
    """Plot a comparison of client performances for each model."""
    setup_plot_style()

    # Combine all client metrics
    all_metrics = []
    for client_id, df in client_metrics.items():
        df = df.copy()
        df["Client"] = f"Client {client_id}"
        all_metrics.append(df)

    combined_df = pd.concat(all_metrics, ignore_index=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=combined_df,
        x="Client",
        y=metric,
        hue="Model",
        ax=ax,
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_title(f"Client Comparison - {metric}", fontsize=16, fontweight="bold")
    ax.set_xlabel("Client")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()


def plot_data_distribution(
    data: pd.DataFrame,
    target_col: str,
    title: str,
    output_path: Path | None = None,
) -> None:
    """Plot class distribution as a pie chart."""
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 8))

    target_counts = data[target_col].value_counts()
    colors = ["#90EE90", "#FFB6C1", "#87CEEB"]
    explode = (0.03,) * len(target_counts)

    *_, autotexts = ax.pie(
        target_counts,
        labels=[f"{label.title()}" for label in target_counts.index],
        autopct=lambda pct: f"{pct:.1f}%\n({int(pct / 100 * sum(target_counts)):,})",
        explode=explode[: len(target_counts)],
        colors=colors[: len(target_counts)],
        startangle=90,
        textprops={"fontsize": 12},
    )

    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight("bold")

    ax.set_title(title, fontsize=16, fontweight="bold")

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()


def plot_splits_summary(
    splits_info: dict[str, Any],
    output_path: Path | None = None,
) -> None:
    """Plot a summary of data splits across clients."""
    setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Sample counts by client
    ax1 = axes[0]
    clients = list(splits_info["train_counts"].keys())
    train_counts = [splits_info["train_counts"][c] for c in clients]
    test_counts = [splits_info["test_counts"][c] for c in clients]

    x = np.arange(len(clients))
    width = 0.35

    ax1.bar(x - width / 2, train_counts, width, label="Train", color="#87CEEB")
    ax1.bar(x + width / 2, test_counts, width, label="Test", color="#FFB6C1")

    ax1.set_xlabel("Client")
    ax1.set_ylabel("Sample Count")
    ax1.set_title("Train/Test Split by Client", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Client {c}" for c in clients])
    ax1.legend()

    # Add value labels
    for i, (tr, te) in enumerate(zip(train_counts, test_counts)):
        ax1.text(i - width / 2, tr + 10, str(tr), ha="center", fontsize=9)
        ax1.text(i + width / 2, te + 10, str(te), ha="center", fontsize=9)

    # Plot 2: Class distribution after SMOTE
    ax2 = axes[1]
    smote_counts = splits_info.get("smote_class_counts", {})
    if smote_counts:
        classes = list(next(iter(smote_counts.values())).keys())
        client_ids = list(smote_counts.keys())

        x = np.arange(len(client_ids))
        width = 0.25
        colors = ["#90EE90", "#FFB6C1", "#87CEEB"]

        for i, cls in enumerate(classes):
            counts = [smote_counts[c].get(cls, 0) for c in client_ids]
            ax2.bar(x + i * width, counts, width, label=cls.title(), color=colors[i])

        ax2.set_xlabel("Client")
        ax2.set_ylabel("Sample Count")
        ax2.set_title("Class Distribution After SMOTE", fontweight="bold")
        ax2.set_xticks(x + width)
        ax2.set_xticklabels([f"Client {c}" for c in client_ids])
        ax2.legend()

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()


def plot_all_confusion_matrices(
    evaluation_results: dict[str, dict[str, Any]],
    labels: list[str],
    title_prefix: str,
    output_dir: Path,
) -> None:
    """Plot confusion matrices for all models."""
    for model_name, metrics in evaluation_results.items():
        cm = metrics["confusion_matrix"]
        safe_name = model_name.lower().replace(" ", "_")
        output_path = output_dir / f"cm_{safe_name}.png"
        plot_confusion_matrix(
            cm=cm,
            labels=labels,
            title=f"{title_prefix} - {model_name}",
            output_path=output_path,
        )
