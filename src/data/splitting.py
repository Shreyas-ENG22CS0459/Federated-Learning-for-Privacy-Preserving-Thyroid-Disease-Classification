"""Dataset splitting module for IID and non-IID client partitioning."""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_class_into_folds(
    class_df: pd.DataFrame, num_folds: int
) -> list[pd.DataFrame]:
    """Split a single class DataFrame into equal folds."""
    n = len(class_df)
    fold_size = n // num_folds
    remainder = n % num_folds

    folds = []
    start = 0
    for i in range(num_folds):
        extra = 1 if i < remainder else 0
        end = start + fold_size + extra
        folds.append(class_df.iloc[start:end])
        start = end

    return folds


def create_client_splits(
    df: pd.DataFrame,
    num_clients: int,
    target_col: str,
    random_seed: int,
) -> dict[int, pd.DataFrame]:
    """
    Create IID splits by distributing equal folds of each class to each client.

    Returns a dictionary mapping client index (1-based) to their DataFrame.
    """
    # Shuffle the entire dataset once
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    classes = df[target_col].unique()
    client_folds: dict[int, list[pd.DataFrame]] = {i: [] for i in range(num_clients)}

    for cls in classes:
        class_df = df[df[target_col] == cls].reset_index(drop=True)
        folds = split_class_into_folds(class_df, num_clients)

        for i, fold in enumerate(folds):
            client_folds[i].append(fold)

    # Combine folds and shuffle each client's data
    client_data: dict[int, pd.DataFrame] = {}
    for i in range(num_clients):
        combined = pd.concat(client_folds[i], ignore_index=True)
        client_data[i + 1] = combined.sample(
            frac=1, random_state=random_seed + i
        ).reset_index(drop=True)

    return client_data


def create_non_iid_client_splits_dirichlet(
    df: pd.DataFrame,
    num_clients: int,
    target_col: str,
    alpha: float,
    random_seed: int,
    min_samples_per_client: int = 25,
    min_classes_per_client: int = 2,
    max_retries: int = 200,
) -> dict[int, pd.DataFrame]:
    """
    Create non-IID client splits using class-wise Dirichlet allocation.

    The function retries sampling to satisfy minimum constraints. If exact
    constraints are not satisfied, the best attempt is returned with a warning.
    """
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be > 0.")

    rng = np.random.default_rng(random_seed)
    classes = df[target_col].unique().tolist()

    class_dfs: dict[str, pd.DataFrame] = {}
    for cls in classes:
        class_dfs[str(cls)] = (
            df[df[target_col] == cls]
            .sample(frac=1, random_state=random_seed)
            .reset_index(drop=True)
        )

    best_split: dict[int, pd.DataFrame] | None = None
    best_score = (-1, -1)

    for attempt in range(max_retries):
        client_chunks: dict[int, list[pd.DataFrame]] = {
            i: [] for i in range(num_clients)
        }

        for cls in classes:
            cls_key = str(cls)
            class_df = (
                class_dfs[cls_key]
                .sample(frac=1, random_state=random_seed + attempt)
                .reset_index(drop=True)
            )

            proportions = rng.dirichlet(np.ones(num_clients) * alpha)
            counts = rng.multinomial(len(class_df), proportions)

            start = 0
            for i, count in enumerate(counts):
                if count == 0:
                    continue
                end = start + count
                client_chunks[i].append(class_df.iloc[start:end])
                start = end

        client_data: dict[int, pd.DataFrame] = {}
        min_samples = float("inf")
        min_classes = float("inf")

        for i in range(num_clients):
            if client_chunks[i]:
                combined = pd.concat(client_chunks[i], ignore_index=True)
                combined = combined.sample(
                    frac=1, random_state=random_seed + attempt + i
                ).reset_index(drop=True)
            else:
                combined = df.iloc[0:0].copy().reset_index(drop=True)

            client_data[i + 1] = combined
            min_samples = min(min_samples, len(combined))
            min_classes = min(min_classes, combined[target_col].nunique())

        score = (int(min_classes), int(min_samples))
        if score > best_score:
            best_score = score
            best_split = client_data

        if (
            min_samples >= min_samples_per_client
            and min_classes >= min_classes_per_client
        ):
            return client_data

    if best_split is None:
        raise RuntimeError("Failed to generate non-IID client splits.")

    warnings.warn(
        "Could not satisfy all non-IID split constraints after retries. "
        f"Using best effort split (min classes={best_score[0]}, min samples={best_score[1]}). "
        "Consider increasing Dirichlet alpha or lowering constraints.",
        RuntimeWarning,
    )
    return best_split


def create_train_test_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/test split.

    Returns (train_df, test_df).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    class_counts = y.value_counts()
    n_classes = y.nunique()
    n_samples = len(df)
    n_test = max(1, int(round(n_samples * test_size)))
    n_train = n_samples - n_test

    can_stratify = (
        n_classes > 1
        and class_counts.min() >= 2
        and n_test >= n_classes
        and n_train >= n_classes
    )

    if not can_stratify:
        warnings.warn(
            "Falling back to non-stratified train/test split for a client because "
            "class counts are too small for stratification.",
            RuntimeWarning,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y if can_stratify else None,
    )

    train_df = X_train.copy()
    train_df[target_col] = y_train

    test_df = X_test.copy()
    test_df[target_col] = y_test

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_client_splits(
    client_data: dict[int, pd.DataFrame],
    output_dir: Path,
    suffix: str = "",
) -> None:
    """Save each client's data to a separate CSV file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for client_id, data in client_data.items():
        filename = f"client_{client_id}{suffix}.csv"
        output_path = output_dir / filename
        data.to_csv(output_path, index=False)


def load_client_data(
    input_dir: Path, num_clients: int, suffix: str = ""
) -> dict[int, pd.DataFrame]:
    """Load client data from CSV files."""
    client_data = {}
    for client_id in range(1, num_clients + 1):
        filename = f"client_{client_id}{suffix}.csv"
        filepath = input_dir / filename
        client_data[client_id] = pd.read_csv(filepath)
    return client_data
