"""SMOTE-NC application module for handling class imbalance."""

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import LabelEncoder


def get_categorical_indices(
    columns: list[str], categorical_features: list[str]
) -> list[int]:
    """Get indices of categorical features in the column list."""
    return [columns.index(feat) for feat in categorical_features if feat in columns]


def apply_smote_nc(
    df: pd.DataFrame,
    target_col: str,
    categorical_features: list[str],
    random_state: int,
    k_neighbors: int = 5,
    sampling_strategy: str = "auto",
) -> pd.DataFrame:
    """
    Apply SMOTE-NC to balance classes in the dataset.

    Args:
        df: Input DataFrame
        target_col: Name of the target column
        categorical_features: List of categorical feature names
        random_state: Random seed for reproducibility
        k_neighbors: Number of nearest neighbors for SMOTE
        sampling_strategy: Sampling strategy for SMOTE

    Returns:
        Balanced DataFrame with synthetic samples
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # SMOTE requires at least two classes and at least 2 samples in the
    # minority class. For extreme non-IID clients, skip safely.
    if y.nunique() < 2:
        return df.copy().reset_index(drop=True)

    # Get feature columns (excluding target)
    feature_columns = [col for col in df.columns if col != target_col]
    categorical_indices = get_categorical_indices(feature_columns, categorical_features)

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Determine k_neighbors based on smallest class
    min_class_count = df[target_col].value_counts().min()
    effective_k = min(k_neighbors, min_class_count - 1)
    if min_class_count < 2:
        return df.copy().reset_index(drop=True)

    if effective_k < 1:
        return df.copy().reset_index(drop=True)

    # Apply SMOTE-NC
    smote_nc = SMOTENC(
        categorical_features=categorical_indices,
        random_state=random_state,
        k_neighbors=effective_k,
        sampling_strategy=sampling_strategy,
    )

    features_resampled, target_resampled = smote_nc.fit_resample(  # type: ignore[misc]
        X, y_encoded
    )

    # Decode target labels back
    target_decoded = label_encoder.inverse_transform(target_resampled)

    # Reconstruct DataFrame
    result_df = pd.DataFrame(features_resampled, columns=X.columns)
    result_df[target_col] = target_decoded

    return result_df


def apply_smote_to_clients(
    client_train_data: dict[int, pd.DataFrame],
    target_col: str,
    categorical_features: list[str],
    base_random_seed: int,
    k_neighbors: int = 5,
    sampling_strategy: str = "auto",
) -> dict[int, pd.DataFrame]:
    """
    Apply SMOTE-NC to each client's training data.

    Args:
        client_train_data: Dictionary mapping client_id to training DataFrame
        target_col: Name of the target column
        categorical_features: List of categorical feature names
        base_random_seed: Base random seed (client-specific seed = base + client_id)
        k_neighbors: Number of nearest neighbors for SMOTE
        sampling_strategy: Sampling strategy for SMOTE

    Returns:
        Dictionary mapping client_id to balanced training DataFrame
    """
    balanced_data: dict[int, pd.DataFrame] = {}

    for client_id, train_df in client_train_data.items():
        print(f"  Applying SMOTE-NC to Client {client_id}...", end=" ")

        random_state = base_random_seed + client_id
        balanced_df = apply_smote_nc(
            df=train_df,
            target_col=target_col,
            categorical_features=categorical_features,
            random_state=random_state,
            k_neighbors=k_neighbors,
            sampling_strategy=sampling_strategy,
        )

        # Shuffle the balanced dataset
        balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(
            drop=True
        )

        balanced_data[client_id] = balanced_df
        print(f"Done ({len(train_df)} -> {len(balanced_df)} samples)")

    return balanced_data


def save_smote_data(
    client_data: dict[int, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Save SMOTE-balanced client data to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for client_id, data in client_data.items():
        output_path = output_dir / f"client_{client_id}_train.csv"
        data.to_csv(output_path, index=False)
