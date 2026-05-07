"""Model training functions."""

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import Config
from src.data.preprocessing import FeaturePreprocessor
from src.models.classifiers import create_models


def prepare_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    categorical_features: list[str],
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    LabelEncoder,
    StandardScaler,
]:
    """
    Prepare features for training: encode categoricals and scale numerics.

    Returns:
        X_train, y_train, X_test, y_test, label_encoder, scaler
    """
    preprocessor = FeaturePreprocessor(
        target_col=target_col,
        categorical_features=categorical_features,
        scale=True,
    )

    X_train, y_train = preprocessor.fit_transform(train_df)
    X_test, y_test = preprocessor.transform(test_df)

    return (
        X_train,
        y_train,
        X_test,
        y_test,
        preprocessor.label_encoder,
        preprocessor.scaler,
    )


def train_model(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> BaseEstimator:
    """Train a single model."""
    model.fit(X_train, y_train)
    return model


def train_all_clients(
    client_train_data: dict[int, pd.DataFrame],
    client_test_data: dict[int, pd.DataFrame],
    config: Config,
) -> dict[int, dict[str, Any]]:
    """
    Train all baseline models for each client.

    Returns:
        Dictionary mapping client_id to dict containing:
        - models: dict of trained models
        - X_train, y_train, X_test, y_test: prepared data
        - label_encoder, scaler: fitted transformers
    """
    results: dict[int, dict[str, Any]] = {}

    for client_id in client_train_data:
        print(f"\n--- Training Client {client_id} ---")
        train_df = client_train_data[client_id]
        test_df = client_test_data[client_id]

        # Prepare features
        X_train, y_train, X_test, y_test, label_encoder, scaler = prepare_features(
            train_df=train_df,
            test_df=test_df,
            target_col=config.data.target_column,
            categorical_features=config.features.categorical,
        )

        # Create and train models
        models = create_models(config)
        trained_models: dict[str, BaseEstimator] = {}

        for model_name, model in models.items():
            print(f"  Training {model_name}...", end=" ")
            trained_model = train_model(clone(model), X_train, y_train)
            trained_models[model_name] = trained_model
            print("Done")

        results[client_id] = {
            "models": trained_models,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "label_encoder": label_encoder,
            "scaler": scaler,
        }

    return results


def train_centralized(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Config,
) -> dict[str, Any]:
    """
    Train all baseline models on centralized (combined) data.

    Returns:
        Dictionary containing:
        - models: dict of trained models
        - X_train, y_train, X_test, y_test: prepared data
        - label_encoder, scaler: fitted transformers
    """
    print("\n--- Training Centralized Baseline ---")

    # Prepare features
    X_train, y_train, X_test, y_test, label_encoder, scaler = prepare_features(
        train_df=train_df,
        test_df=test_df,
        target_col=config.data.target_column,
        categorical_features=config.features.categorical,
    )

    # Create and train models
    models = create_models(config)
    trained_models: dict[str, BaseEstimator] = {}

    for model_name, model in models.items():
        print(f"  Training {model_name}...", end=" ")
        trained_model = train_model(clone(model), X_train, y_train)
        trained_models[model_name] = trained_model
        print("Done")

    return {
        "models": trained_models,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "label_encoder": label_encoder,
        "scaler": scaler,
    }


def save_models(
    results: dict[str, Any],
    output_dir: Path,
    prefix: str = "",
) -> None:
    """Save trained models to pickle files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in results["models"].items():
        safe_name = model_name.lower().replace(" ", "_")
        filename = f"{prefix}{safe_name}.pkl" if prefix else f"{safe_name}.pkl"
        filepath = output_dir / filename

        with open(filepath, "wb") as f:
            pickle.dump(model, f)

    # Save scaler and label encoder
    with open(output_dir / f"{prefix}scaler.pkl", "wb") as f:
        pickle.dump(results["scaler"], f)

    with open(output_dir / f"{prefix}label_encoder.pkl", "wb") as f:
        pickle.dump(results["label_encoder"], f)
