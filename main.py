"""
Federated Learning Thyroid Classification - Main Pipeline

This script runs the complete pipeline:
1. Data cleaning (optional, skip if already done)
2. Create client splits with train/test and SMOTE
3. Train baseline and federated models
4. Compare results
5. Generate visualizations

Usage:
    python main.py [--skip-clean] [--skip-splits] [--skip-baselines] [--skip-fl] [--run-tree-fl]
"""

import argparse
import subprocess
import sys
from pathlib import Path

from config import load_config


def run_script(script_path: Path, script_args: list[str] | None = None) -> bool:
    """Run a Python script and return success status."""
    print(f"\n{'=' * 60}")
    print(f"Running: {script_path.name}")
    print("=" * 60)

    command = [sys.executable, str(script_path)]
    if script_args:
        command.extend(script_args)

    result = subprocess.run(
        command,
        cwd=script_path.parent.parent,
    )

    return result.returncode == 0


def main() -> None:
    """Run the complete pipeline."""
    parser = argparse.ArgumentParser(
        description="Federated Learning Thyroid Classification Pipeline"
    )
    parser.add_argument(
        "--skip-clean",
        action="store_true",
        help="Skip data cleaning step (use existing cleaned data)",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Skip data splitting step (use existing splits)",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip baseline model training",
    )
    parser.add_argument(
        "--skip-fl",
        action="store_true",
        help="Skip federated learning training",
    )
    parser.add_argument(
        "--run-tree-fl",
        action="store_true",
        help="Run federated tree training script",
    )
    parser.add_argument(
        "--partition",
        choices=["iid", "noniid"],
        default=None,
        help="Partition mode for split/training scripts",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Dirichlet alpha for non-IID splitting",
    )
    args = parser.parse_args()

    config = load_config()
    strategy = config.data.partitioning.strategy.lower()
    default_partition = (
        "noniid" if strategy in {"dirichlet", "noniid", "non_iid"} else "iid"
    )
    effective_partition = args.partition or default_partition

    scripts_dir = Path(__file__).parent / "scripts"

    print("=" * 60)
    print("FEDERATED LEARNING THYROID CLASSIFICATION PIPELINE")
    print("=" * 60)

    partition_args: list[str] = ["--partition", effective_partition]

    split_args = partition_args.copy()
    if args.alpha is not None:
        split_args.extend(["--alpha", str(args.alpha)])

    # Step 1: Clean data
    if not args.skip_clean:
        if not run_script(scripts_dir / "01_clean_data.py"):
            print("Data cleaning failed.")
            sys.exit(1)
    else:
        print("\nSkipping data cleaning (using existing cleaned data)")

    # Step 2: Create splits
    if not args.skip_splits:
        if not run_script(scripts_dir / "02_create_splits.py", split_args):
            print("Data splitting failed.")
            sys.exit(1)
    else:
        print("\nSkipping data splitting (using existing splits)")

    # Step 3: Train baselines
    if not args.skip_baselines:
        if not run_script(scripts_dir / "03_train_baselines.py", partition_args):
            print("Baseline training failed.")
            sys.exit(1)
    else:
        print("\nSkipping baseline training")

    # Step 4: Train federated learning
    if not args.skip_fl:
        if not run_script(scripts_dir / "05_train_federated.py", partition_args):
            print("Federated learning training failed.")
            sys.exit(1)
    else:
        print("\nSkipping federated learning training")

    # Optional: Train federated tree model
    if args.run_tree_fl:
        if not run_script(scripts_dir / "08_train_federated_tree.py", partition_args):
            print("Federated tree training failed (non-critical)")

    # Compare results
    if not args.skip_fl:
        if not run_script(scripts_dir / "06_compare_results.py", partition_args):
            print("Comparison report generation failed (non-critical)")

    # Generate visualizations
    if not run_script(scripts_dir / "04_visualize_data.py", partition_args):
        print("Visualization generation failed.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nPartition mode: {effective_partition}")
    if effective_partition == "noniid":
        splits_root = "data/splits/non_iid"
        models_root = "models/non_iid"
        summaries_root = "reports/summaries/non_iid"
        figures_root = "reports/figures/non_iid"
        fl_root = "reports/non_iid/federated"
        tree_root = "reports/non_iid/federated_tree"
    else:
        splits_root = "data/splits"
        models_root = "models"
        summaries_root = "reports/summaries"
        figures_root = "reports/figures"
        fl_root = "reports/federated"
        tree_root = "reports/federated_tree"

    print("\nOutputs:")
    print(f"  - Data splits: {splits_root}/")
    print(f"  - Trained models: {models_root}/")
    print(f"  - Reports: {summaries_root}/")
    print(f"  - Overview report: {summaries_root}/overview.md")
    print(f"  - Figures: {figures_root}/")
    print(f"  - FL Results: {fl_root}/")
    if args.run_tree_fl:
        print(f"  - Federated Tree Results: {tree_root}/")


if __name__ == "__main__":
    main()
