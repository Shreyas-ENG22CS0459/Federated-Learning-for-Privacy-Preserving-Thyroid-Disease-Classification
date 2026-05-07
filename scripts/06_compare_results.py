"""
Script 06: Compare FL with Baseline Models

This script compares Federated Learning results with traditional baseline models
and generates comprehensive comparison visualizations.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import load_config
from src.evaluation.visualize import setup_plot_style


def resolve_partition(config, args: argparse.Namespace) -> str:
    """Resolve partition mode from CLI/config."""
    strategy = config.data.partitioning.strategy.lower()
    default_partition = (
        "noniid" if strategy in {"dirichlet", "noniid", "non_iid"} else "iid"
    )
    return args.partition or default_partition


def get_output_dirs(config, partition: str) -> tuple[Path, Path, Path]:
    """Return (reports_dir, figures_dir, summaries_dir) for partition."""
    if partition == "iid":
        return (
            config.output.reports_dir,
            config.output.figures_dir,
            config.output.summaries_dir,
        )

    return (
        config.output.reports_dir / "non_iid",
        config.output.figures_dir / "non_iid",
        config.output.summaries_dir / "non_iid",
    )


def load_baseline_results(summary_path: Path) -> dict:
    """Load baseline model results from summary CSV."""
    if not summary_path.exists():
        return {}

    df = pd.read_csv(summary_path)
    results = {}

    for _, row in df.iterrows():
        key = f"{row['Source']}_{row['Model']}"
        results[key] = {
            "accuracy": row["Accuracy"],
            "precision": row["Precision (Macro)"],
            "recall": row["Recall (Macro)"],
            "f1_score": row["F1 (Macro)"],
            "scope": row["Source"],
            "model": row["Model"],
        }

    return results


def load_fl_results(fl_summary_path: Path) -> dict:
    """Load federated learning results from summary JSON."""
    if not fl_summary_path.exists():
        return {}

    with open(fl_summary_path) as f:
        data = json.load(f)

    return {
        "accuracy": data["results"]["final_global_test_accuracy"],
        "avg_client_accuracy": data["results"]["average_client_accuracy"],
        "per_client_accuracy": data["results"]["per_client_accuracy"],
        "config": data["configuration"],
    }


def load_tree_results(tree_summary_path: Path) -> dict:
    """Load federated tree results from summary JSON."""
    if not tree_summary_path.exists():
        return {}

    with open(tree_summary_path) as f:
        data = json.load(f)

    return {
        "accuracy": data["results"]["final_global_test_accuracy"],
        "avg_client_accuracy": data["results"]["average_client_accuracy"],
        "per_client_accuracy": data["results"]["per_client_accuracy"],
        "config": data["configuration"],
    }


def load_data_summary(summary_path: Path) -> dict:
    """Load data processing summary if available."""
    if not summary_path.exists():
        return {}

    with open(summary_path) as f:
        return json.load(f)


def generate_overview_markdown(
    partition: str,
    data_summary: dict,
    baseline_results: dict,
    fl_results: dict,
    tree_results: dict,
    reports_dir: Path,
    figures_dir: Path,
    summaries_dir: Path,
    save_path: Path,
) -> None:
    """Generate a markdown overview for quick project review."""
    lines: list[str] = []
    lines.append("# Federated Thyroid Classification - Run Summary")
    lines.append("")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append(f"Partition: {partition}")
    lines.append("")

    if data_summary:
        original = data_summary.get("original_dataset", {})
        class_dist = original.get("class_distribution", {})
        lines.append("## Data")
        lines.append(f"- Total samples: {original.get('total_samples', 'N/A')}")
        if class_dist:
            class_text = ", ".join(
                f"{k}: {v}" for k, v in sorted(class_dist.items(), key=lambda x: x[0])
            )
            lines.append(f"- Class distribution: {class_text}")

        split_info = data_summary.get("train_test_splits", {})
        if split_info:
            train_sizes = [v.get("train_samples", 0) for v in split_info.values()]
            test_sizes = [v.get("test_samples", 0) for v in split_info.values()]
            avg_train = sum(train_sizes) / len(train_sizes)
            avg_test = sum(test_sizes) / len(test_sizes)
            lines.append(f"- Clients: {data_summary.get('num_clients', 'N/A')}")
            lines.append(f"- Avg train samples/client: {avg_train:.1f}")
            lines.append(f"- Avg test samples/client: {avg_test:.1f}")
        lines.append("")

    if baseline_results:
        lines.append("## Baselines")
        centralized = [
            v for v in baseline_results.values() if v.get("scope") == "Centralized"
        ]
        if centralized:
            lines.append("Centralized models:")
            lines.append("")
            lines.append("| Model | Accuracy | F1 (Macro) |")
            lines.append("| --- | --- | --- |")
            for item in sorted(centralized, key=lambda x: x["accuracy"], reverse=True):
                lines.append(
                    f"| {item['model']} | {item['accuracy']:.4f} | {item['f1_score']:.4f} |"
                )
            lines.append("")

        local_models: dict[str, list[float]] = {}
        for data in baseline_results.values():
            if str(data.get("scope", "")).startswith("Client"):
                local_models.setdefault(data["model"], []).append(data["accuracy"])

        if local_models:
            lines.append("Local model averages:")
            lines.append("")
            lines.append("| Model | Avg Accuracy | Std |")
            lines.append("| --- | --- | --- |")
            for model_name, accs in sorted(local_models.items()):
                avg_acc = float(np.mean(accs))
                std_acc = float(np.std(accs))
                lines.append(f"| {model_name} | {avg_acc:.4f} | {std_acc:.4f} |")
            lines.append("")

    if fl_results:
        lines.append("## Federated MLP")
        lines.append(f"- Global accuracy: {fl_results['accuracy']:.4f}")
        lines.append(
            f"- Average client accuracy: {fl_results['avg_client_accuracy']:.4f}"
        )
        lines.append("")

    if tree_results:
        lines.append("## Federated Tree")
        lines.append(f"- Global accuracy: {tree_results['accuracy']:.4f}")
        lines.append(
            f"- Average client accuracy: {tree_results['avg_client_accuracy']:.4f}"
        )
        lines.append("")

    lines.append("## Key Artifacts")
    lines.append(
        f"- Baseline metrics: {(summaries_dir / 'baseline_metrics.csv').as_posix()}"
    )
    lines.append(
        f"- Training summary: {(summaries_dir / 'training_summary.json').as_posix()}"
    )
    lines.append(
        f"- FL summary: {(reports_dir / 'federated' / 'fl_summary.json').as_posix()}"
    )
    if tree_results:
        lines.append(
            "- Federated tree summary: "
            f"{(reports_dir / 'federated_tree' / 'tree_summary.json').as_posix()}"
        )

    expected_figures = [
        "model_comparison.png",
        "client_comparison_f1.png",
        "fl_vs_baseline_accuracy.png",
        "fl_convergence.png",
        "fl_client_performance.png",
        "federated_training_history.png",
        "federated_tree_training_history.png",
        "class_distribution.png",
        "hormone_levels.png",
        "age_distribution.png",
        "client_splits_summary.png",
        "smote_class_balance.png",
    ]

    available = [
        (figures_dir / name).as_posix()
        for name in expected_figures
        if (figures_dir / name).exists()
    ]
    if available:
        lines.append("")
        lines.append("Figures:")
        for path in available:
            lines.append(f"- {path}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def plot_accuracy_comparison(
    baseline_results: dict,
    fl_results: dict,
    tree_results: dict,
    save_path: Path,
) -> None:
    """Create a comparison bar chart of model accuracies."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    # Prepare data
    models = []
    accuracies = []
    colors = []
    has_centralized = False

    # Add centralized baselines
    for key, data in baseline_results.items():
        if data["scope"] == "Centralized":
            models.append(f"Centralized\n{data['model']}")
            accuracies.append(data["accuracy"])
            colors.append("#2ecc71")  # Green for centralized
            has_centralized = True

    # Add FL result
    agg_label = fl_results.get("config", {}).get("aggregation", "fedavg")
    models.append(f"Federated\nMLP ({agg_label})")
    accuracies.append(fl_results["accuracy"])
    colors.append("#e74c3c")  # Red for FL

    # Add federated tree result if available
    if tree_results:
        models.append("Federated\nTree Ensemble")
        accuracies.append(tree_results["accuracy"])
        colors.append("#f39c12")  # Orange for tree FL

    # Add average local baselines
    local_models = {}
    for key, data in baseline_results.items():
        if data["scope"].startswith("Client"):
            if data["model"] not in local_models:
                local_models[data["model"]] = []
            local_models[data["model"]].append(data["accuracy"])

    for model_name, accs in local_models.items():
        models.append(f"Local Avg\n{model_name}")
        accuracies.append(np.mean(accs))
        colors.append("#3498db")  # Blue for local

    # Create bar chart
    x = np.arange(len(models))
    bars = ax.bar(x, accuracies, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc:.2%}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Test Accuracy", fontsize=11)
    ax.set_title(
        "Model Accuracy Comparison: Centralized vs Federated vs Local", fontsize=12
    )
    y_min = max(0.0, min(accuracies) - 0.03)
    y_max = min(1.01, max(accuracies) + 0.02)
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch

    legend_elements = []
    if has_centralized:
        legend_elements.append(
            Patch(facecolor="#2ecc71", edgecolor="black", label="Centralized Training")
        )
    legend_elements.append(
        Patch(facecolor="#e74c3c", edgecolor="black", label="Federated Learning")
    )
    if tree_results:
        legend_elements.append(
            Patch(facecolor="#f39c12", edgecolor="black", label="Federated Tree")
        )
    if local_models:
        legend_elements.append(
            Patch(facecolor="#3498db", edgecolor="black", label="Local Training (Avg)")
        )
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot saved to: {save_path}")


def plot_fl_convergence_comparison(fl_history_path: Path, save_path: Path) -> None:
    """Plot FL convergence showing train and test accuracy over rounds."""
    if not fl_history_path.exists():
        print(f"FL history not found at {fl_history_path}")
        return

    setup_plot_style()

    with open(fl_history_path) as f:
        history = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    rounds = history["round"]

    # Plot 1: Loss
    ax1.plot(
        rounds,
        history["client_train_losses"],
        "b-",
        marker="o",
        markersize=4,
        label="Training Loss",
    )
    valid_rounds = [
        r for r, v in zip(rounds, history["global_test_loss"]) if v is not None
    ]
    valid_losses = [v for v in history["global_test_loss"] if v is not None]
    if valid_losses:
        ax1.plot(
            valid_rounds,
            valid_losses,
            "r--",
            marker="s",
            markersize=4,
            label="Test Loss",
        )
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Loss")
    ax1.set_title("FL Training: Loss Convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Accuracy
    ax2.plot(
        rounds,
        history["client_train_accuracies"],
        "b-",
        marker="o",
        markersize=4,
        label="Training Accuracy",
    )
    valid_accs = [v for v in history["global_test_accuracy"] if v is not None]
    if valid_accs:
        ax2.plot(
            valid_rounds,
            valid_accs,
            "r--",
            marker="s",
            markersize=4,
            label="Test Accuracy",
        )
    ax2.set_xlabel("Communication Round")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("FL Training: Accuracy Convergence")
    ax2.set_ylim(0.7, 1.0)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Convergence plot saved to: {save_path}")


def plot_client_performance(fl_results: dict, save_path: Path) -> None:
    """Plot per-client accuracy distribution."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    client_accs = fl_results["per_client_accuracy"]
    clients = [f"Client {i+1}" for i in range(len(client_accs))]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(clients)))

    bars = ax.bar(clients, client_accs, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels
    for bar, acc in zip(bars, client_accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{acc:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Add global accuracy line
    global_acc = fl_results["accuracy"]
    ax.axhline(
        global_acc,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Global Model: {global_acc:.2%}",
    )

    ax.set_ylabel("Test Accuracy")
    ax.set_title("Per-Client Model Performance After Federated Learning")
    y_min = max(0.0, min(client_accs + [global_acc]) - 0.05)
    y_max = min(1.01, max(client_accs + [global_acc]) + 0.02)
    ax.set_ylim(y_min, y_max)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Client performance plot saved to: {save_path}")


def generate_comparison_report(
    baseline_results: dict,
    fl_results: dict,
    tree_results: dict,
    save_path: Path,
) -> None:
    """Generate a text summary comparing all approaches."""
    report_width = 70
    section_width = 40

    lines: list[str] = []
    lines.append("=" * report_width)
    lines.append("FEDERATED LEARNING VS BASELINE MODELS - COMPARISON REPORT")
    lines.append("=" * report_width)
    lines.append("")

    # Federated tree results
    if tree_results:
        lines.append("FEDERATED TREE RESULTS")
        lines.append("-" * section_width)
        lines.append(
            f"  Global Test Accuracy: {tree_results['accuracy']:.4f} ({tree_results['accuracy']*100:.2f}%)"
        )
        lines.append(
            f"  Average Client Accuracy: {tree_results['avg_client_accuracy']:.4f}"
        )
        lines.append("")

    # FL Configuration
    lines.append("FEDERATED LEARNING CONFIGURATION")
    lines.append("-" * section_width)
    config = fl_results["config"]
    lines.append(f"  Clients: {config['num_clients']}")
    lines.append(f"  Communication Rounds: {config['num_rounds']}")
    lines.append(f"  Local Epochs per Round: {config['local_epochs']}")
    lines.append(f"  Neural Network: {config['hidden_dims']}")
    lines.append(f"  Learning Rate: {config['learning_rate']}")
    lines.append(f"  Aggregation: {config['aggregation']}")
    lines.append("")

    # FL Results
    lines.append("FEDERATED LEARNING RESULTS")
    lines.append("-" * section_width)
    lines.append(
        f"  Global Test Accuracy: {fl_results['accuracy']:.4f} ({fl_results['accuracy']*100:.2f}%)"
    )
    lines.append(f"  Average Client Accuracy: {fl_results['avg_client_accuracy']:.4f}")
    lines.append("  Per-Client Accuracies:")
    for i, acc in enumerate(fl_results["per_client_accuracy"]):
        lines.append(f"    Client {i+1}: {acc:.4f}")
    lines.append("")

    # Centralized Baselines
    lines.append("CENTRALIZED BASELINE RESULTS")
    lines.append("-" * section_width)
    for key, data in baseline_results.items():
        if data["scope"] == "Centralized":
            lines.append(
                f"  {data['model']}: {data['accuracy']:.4f} ({data['accuracy']*100:.2f}%)"
            )
    lines.append("")

    # Local Baselines (Average)
    lines.append("LOCAL BASELINE RESULTS (AVERAGE ACROSS CLIENTS)")
    lines.append("-" * section_width)
    local_models = {}
    for key, data in baseline_results.items():
        if data["scope"].startswith("Client"):
            if data["model"] not in local_models:
                local_models[data["model"]] = []
            local_models[data["model"]].append(data["accuracy"])

    for model_name, accs in local_models.items():
        avg_acc = np.mean(accs)
        std_acc = np.std(accs)
        lines.append(f"  {model_name}: {avg_acc:.4f} ± {std_acc:.4f}")
    lines.append("")

    # Summary
    lines.append("SUMMARY")
    lines.append("-" * section_width)
    best_centralized = max(
        [
            data["accuracy"]
            for data in baseline_results.values()
            if data["scope"] == "Centralized"
        ],
        default=0,
    )
    best_local_avg = max(
        [
            np.mean(
                [
                    d["accuracy"]
                    for k, d in baseline_results.items()
                    if d["scope"].startswith("Client") and d["model"] == m
                ]
            )
            for m in local_models.keys()
        ],
        default=0,
    )
    fl_acc = fl_results["accuracy"]

    lines.append(f"  Best Centralized: {best_centralized:.4f}")
    lines.append(f"  Best Local (Avg): {best_local_avg:.4f}")
    lines.append(f"  Federated Learning: {fl_acc:.4f}")
    if tree_results:
        lines.append(f"  Federated Tree: {tree_results['accuracy']:.4f}")
    lines.append("")

    fl_vs_local = (fl_acc - best_local_avg) * 100
    fl_status = "OUTPERFORM" if fl_vs_local >= 0 else "UNDERPERFORM"
    lines.append(
        f"  FL vs Best Local Avg: {fl_status} ({fl_vs_local:+.2f} percentage points)"
    )

    gap = (best_centralized - fl_acc) * 100
    lines.append(f"  Gap to Best Centralized: {gap:.2f} percentage points")
    if tree_results:
        tree_gap = (best_centralized - tree_results["accuracy"]) * 100
        lines.append(
            f"  Tree Gap to Best Centralized: {tree_gap:.2f} percentage points"
        )

        tree_vs_local = (tree_results["accuracy"] - best_local_avg) * 100
        tree_status = "OUTPERFORM" if tree_vs_local >= 0 else "UNDERPERFORM"
        lines.append(
            f"  Tree vs Best Local Avg: {tree_status} ({tree_vs_local:+.2f} percentage points)"
        )
    lines.append("")
    lines.append("=" * report_width)

    report = "\n".join(lines)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report)
        f.write("\n")

    print(report)
    print(f"\nReport saved to: {save_path}")


def main():
    """Main function to generate comparison visualizations."""
    parser = argparse.ArgumentParser(description="Compare FL and baselines")
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode to read results from",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("GENERATING FL VS BASELINE COMPARISON")
    print("=" * 70)

    config = load_config()
    partition = resolve_partition(config, args)
    reports_dir, figures_dir, summaries_dir = get_output_dirs(config, partition)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    print(f"Partition mode: {partition}")

    # Load results
    baseline_summary_path = summaries_dir / "baseline_metrics.csv"
    data_summary_path = summaries_dir / "data_summary.json"
    fl_summary_path = reports_dir / "federated" / "fl_summary.json"
    fl_history_path = reports_dir / "federated" / "training_history.json"
    tree_summary_path = reports_dir / "federated_tree" / "tree_summary.json"

    print(f"\nLoading baseline results from: {baseline_summary_path}")
    baseline_results = load_baseline_results(baseline_summary_path)

    data_summary = load_data_summary(data_summary_path)

    print(f"Loading FL results from: {fl_summary_path}")
    fl_results = load_fl_results(fl_summary_path)

    tree_results = load_tree_results(tree_summary_path)
    if tree_results:
        print(f"Loading federated tree results from: {tree_summary_path}")

    if not baseline_results:
        print("Warning: No baseline results found. Run 03_train_baselines.py first.")

    if not fl_results:
        print("Error: No FL results found. Run 05_train_federated.py first.")
        return

    # Generate visualizations
    print("\nGenerating comparison visualizations...")

    if baseline_results:
        plot_accuracy_comparison(
            baseline_results,
            fl_results,
            tree_results,
            figures_dir / "fl_vs_baseline_accuracy.png",
        )

    plot_fl_convergence_comparison(fl_history_path, figures_dir / "fl_convergence.png")
    plot_client_performance(fl_results, figures_dir / "fl_client_performance.png")

    if baseline_results:
        generate_comparison_report(
            baseline_results,
            fl_results,
            tree_results,
            summaries_dir / "fl_comparison_report.txt",
        )

    overview_path = summaries_dir / "overview.md"
    generate_overview_markdown(
        partition=partition,
        data_summary=data_summary,
        baseline_results=baseline_results,
        fl_results=fl_results,
        tree_results=tree_results,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        summaries_dir=summaries_dir,
        save_path=overview_path,
    )
    print(f"\nOverview report saved to: {overview_path}")

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
