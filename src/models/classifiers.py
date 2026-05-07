"""Classifier definitions and factory functions."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from config import Config


def create_logistic_regression(config: Config) -> LogisticRegression:
    """Create a Logistic Regression classifier with configured parameters."""
    params = config.models.logistic_regression
    return LogisticRegression(
        max_iter=params.max_iter,
        random_state=params.random_state,
        class_weight=params.class_weight,
        solver="lbfgs",
    )


def create_random_forest(config: Config) -> RandomForestClassifier:
    """Create a Random Forest classifier with configured parameters."""
    params = config.models.random_forest
    return RandomForestClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        random_state=params.random_state,
        class_weight=params.class_weight,
        n_jobs=params.n_jobs,
    )


def create_svm(config: Config) -> SVC:
    """Create an SVM classifier with configured parameters."""
    params = config.models.svm
    return SVC(
        kernel=params.kernel,
        C=params.C,
        random_state=params.random_state,
        class_weight=params.class_weight,
        probability=params.probability,
    )


def create_models(config: Config) -> dict[str, Any]:
    """Create all baseline models."""
    return {
        "Logistic Regression": create_logistic_regression(config),
        "Random Forest": create_random_forest(config),
        "SVM": create_svm(config),
    }


def get_model_params(config: Config) -> dict[str, dict[str, Any]]:
    """Get model parameters as dictionaries for logging."""
    lr = config.models.logistic_regression
    rf = config.models.random_forest
    svm = config.models.svm

    return {
        "Logistic Regression": {
            "max_iter": lr.max_iter,
            "class_weight": lr.class_weight,
        },
        "Random Forest": {
            "n_estimators": rf.n_estimators,
            "max_depth": rf.max_depth,
            "class_weight": rf.class_weight,
        },
        "SVM": {
            "kernel": svm.kernel,
            "C": svm.C,
            "class_weight": svm.class_weight,
        },
    }
