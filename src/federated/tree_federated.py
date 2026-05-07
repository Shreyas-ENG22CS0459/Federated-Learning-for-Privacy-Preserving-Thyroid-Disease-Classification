"""Federated tree-based learning components for tabular data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class FederatedTreeClient:
    """Container for client-side tabular data used by federated tree training."""

    client_id: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    @property
    def n_samples(self) -> int:
        """Number of local training samples."""
        return len(self.y_train)


class FederatedTreeServer:
    """Server coordinating federated tree training and soft-vote aggregation."""

    def __init__(
        self,
        num_classes: int,
        random_seed: int = 42,
        aggregation: str = "weighted_soft_vote",
        max_models: int = 40,
    ) -> None:
        self.num_classes = num_classes
        self.aggregation = aggregation
        self.max_models = max_models
        self.rng = np.random.default_rng(random_seed)

        self.clients: dict[int, FederatedTreeClient] = {}
        self.ensemble_models: list[RandomForestClassifier] = []
        self.ensemble_weights: list[float] = []

        self.history: dict[str, list] = {
            "round": [],
            "avg_client_train_accuracy": [],
            "avg_client_test_accuracy": [],
            "global_test_accuracy": [],
            "global_test_f1_macro": [],
            "global_test_roc_auc": [],
        }

    def register_client(self, client: FederatedTreeClient) -> None:
        """Register a client for federated rounds."""
        self.clients[client.client_id] = client

    def _sample_clients(self, client_fraction: float) -> list[FederatedTreeClient]:
        if not self.clients:
            raise ValueError("No clients registered for federated tree training")

        num_clients = max(1, int(round(len(self.clients) * client_fraction)))
        selected_ids = self.rng.choice(
            list(self.clients.keys()), size=num_clients, replace=False
        ).tolist()
        return [self.clients[cid] for cid in selected_ids]

    def _append_models(
        self,
        models: list[RandomForestClassifier],
        sample_counts: list[int],
    ) -> None:
        if not models:
            return

        if self.aggregation == "weighted_soft_vote":
            total = float(sum(sample_counts))
            round_weights = [count / total for count in sample_counts]
        else:
            round_weights = [1.0 for _ in models]

        self.ensemble_models.extend(models)
        self.ensemble_weights.extend(round_weights)

        if len(self.ensemble_models) > self.max_models:
            keep_start = len(self.ensemble_models) - self.max_models
            self.ensemble_models = self.ensemble_models[keep_start:]
            self.ensemble_weights = self.ensemble_weights[keep_start:]

        weight_sum = sum(self.ensemble_weights)
        if weight_sum > 0:
            self.ensemble_weights = [w / weight_sum for w in self.ensemble_weights]

    def _predict_proba_single_model(
        self,
        model: RandomForestClassifier,
        X: pd.DataFrame,
    ) -> np.ndarray:
        model_proba = model.predict_proba(X)
        aligned = np.zeros((len(X), self.num_classes), dtype=float)
        model_classes = np.asarray(model.classes_, dtype=int)

        for idx, cls in enumerate(model_classes):
            if 0 <= cls < self.num_classes:
                aligned[:, cls] = model_proba[:, idx]

        return aligned

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities using weighted soft-voting over ensemble models."""
        if not self.ensemble_models:
            raise ValueError(
                "Ensemble is empty. Train at least one federated round first."
            )

        weighted_sum = np.zeros((len(X), self.num_classes), dtype=float)
        for model, weight in zip(self.ensemble_models, self.ensemble_weights):
            weighted_sum += self._predict_proba_single_model(model, X) * float(weight)

        return weighted_sum

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict hard labels from aggregated probabilities."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def train_round(
        self,
        local_n_estimators: int,
        max_depth: int | None,
        min_samples_split: int,
        min_samples_leaf: int,
        max_features: Any,
        class_weight: Any,
        client_fraction: float,
        round_num: int,
    ) -> dict[str, Any]:
        """Train one federated round by fitting local forests on selected clients."""
        selected_clients = self._sample_clients(client_fraction)

        round_models: list[RandomForestClassifier] = []
        round_sample_counts: list[int] = []
        train_accuracies: list[float] = []

        for client in selected_clients:
            model_seed = int((round_num * 1000) + client.client_id)
            model = RandomForestClassifier(
                n_estimators=local_n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                class_weight=class_weight,
                random_state=model_seed,
                n_jobs=-1,
            )
            model.fit(client.X_train, client.y_train)

            train_pred = model.predict(client.X_train)
            train_acc = accuracy_score(client.y_train, train_pred)

            round_models.append(model)
            round_sample_counts.append(client.n_samples)
            train_accuracies.append(float(train_acc))

        self._append_models(round_models, round_sample_counts)

        return {
            "selected_client_ids": [c.client_id for c in selected_clients],
            "avg_client_train_accuracy": (
                float(np.mean(train_accuracies)) if train_accuracies else 0.0
            ),
        }

    def evaluate_global(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, Any]:
        """Evaluate aggregated global tree ensemble on centralized test data."""
        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)

        metrics: dict[str, Any] = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "recall_macro": recall_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "predictions": y_pred,
            "labels": y_test.to_numpy(),
            "y_prob": y_prob,
        }

        try:
            metrics["roc_auc"] = roc_auc_score(
                y_test,
                y_prob,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            metrics["roc_auc"] = float("nan")

        return metrics

    def evaluate_clients(self) -> dict[str, Any]:
        """Evaluate global tree ensemble separately on each client test set."""
        client_metrics: list[dict[str, Any]] = []

        for client in self.clients.values():
            y_pred = self.predict(client.X_test)
            acc = accuracy_score(client.y_test, y_pred)
            client_metrics.append(
                {
                    "client_id": client.client_id,
                    "test_accuracy": float(acc),
                    "n_test": len(client.y_test),
                }
            )

        avg_acc = float(np.mean([m["test_accuracy"] for m in client_metrics]))
        return {
            "client_metrics": client_metrics,
            "avg_client_accuracy": avg_acc,
        }

    def fit(
        self,
        num_rounds: int,
        local_n_estimators: int,
        max_depth: int | None,
        min_samples_split: int,
        min_samples_leaf: int,
        max_features: Any,
        class_weight: Any,
        client_fraction: float,
        eval_data: tuple[pd.DataFrame, pd.Series],
        eval_every: int = 1,
        verbose: bool = True,
    ) -> dict[str, list]:
        """Run full federated tree training and periodic evaluation."""
        X_eval, y_eval = eval_data

        if verbose:
            print("=" * 70)
            print("FEDERATED TREE TRAINING")
            print("=" * 70)
            print(f"Clients: {len(self.clients)}")
            print(f"Rounds: {num_rounds}")
            print(f"Local trees/client/round: {local_n_estimators}")
            print(f"Aggregation: {self.aggregation}")
            print(f"Max ensemble models: {self.max_models}")
            print("=" * 70)

        for round_num in range(1, num_rounds + 1):
            round_metrics = self.train_round(
                local_n_estimators=local_n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                class_weight=class_weight,
                client_fraction=client_fraction,
                round_num=round_num,
            )

            self.history["round"].append(round_num)
            self.history["avg_client_train_accuracy"].append(
                round_metrics["avg_client_train_accuracy"]
            )

            should_eval = (round_num % eval_every == 0) or (round_num == num_rounds)
            if should_eval:
                global_eval = self.evaluate_global(X_eval, y_eval)
                client_eval = self.evaluate_clients()

                self.history["global_test_accuracy"].append(
                    global_eval["test_accuracy"]
                )
                self.history["global_test_f1_macro"].append(global_eval["f1_macro"])
                self.history["global_test_roc_auc"].append(global_eval["roc_auc"])
                self.history["avg_client_test_accuracy"].append(
                    client_eval["avg_client_accuracy"]
                )

                if verbose:
                    print(
                        f"Round {round_num:3d}/{num_rounds}: "
                        f"Train Acc={round_metrics['avg_client_train_accuracy']:.4f}, "
                        f"Global Test Acc={global_eval['test_accuracy']:.4f}, "
                        f"Global F1={global_eval['f1_macro']:.4f}, "
                        f"Avg Client Test Acc={client_eval['avg_client_accuracy']:.4f}"
                    )
            else:
                self.history["global_test_accuracy"].append(None)
                self.history["global_test_f1_macro"].append(None)
                self.history["global_test_roc_auc"].append(None)
                self.history["avg_client_test_accuracy"].append(None)

        return self.history
