"""Federated Learning Server."""

from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .aggregation import fedavg, weighted_fedavg
from .client import FederatedClient
from .nn_model import ThyroidMLP, create_model


class FederatedServer:
    """
    Federated Learning Server.

    Coordinates the federated learning process:
    - Initializes and maintains the global model
    - Broadcasts weights to clients
    - Aggregates client updates
    - Tracks training progress
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        output_dim: int = 3,
        dropout: float = 0.3,
        device: str = "cpu",
        aggregation_method: str = "fedavg",
    ):
        """
        Initialize the federated server.

        Args:
            input_dim: Input feature dimension
            hidden_dim1: First hidden layer dimension
            hidden_dim2: Second hidden layer dimension
            output_dim: Number of output classes
            dropout: Dropout rate
            device: Device to use ('cpu' or 'cuda')
            aggregation_method: Method for aggregating weights ('fedavg' or 'weighted_fedavg')
        """
        self.device = torch.device(device)
        self.aggregation_method = aggregation_method

        # Initialize global model
        self.global_model = create_model(
            input_dim=input_dim,
            hidden_dim1=hidden_dim1,
            hidden_dim2=hidden_dim2,
            output_dim=output_dim,
            dropout=dropout,
        ).to(self.device)

        # Store clients
        self.clients: dict[int, FederatedClient] = {}

        # Training history
        self.history: dict[str, list] = {
            "round": [],
            "global_test_loss": [],
            "global_test_accuracy": [],
            "client_train_losses": [],
            "client_train_accuracies": [],
            "client_test_accuracies": [],
        }

    def register_client(self, client: FederatedClient) -> None:
        """Register a client with the server."""
        self.clients[client.client_id] = client

    def get_global_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Get current global model weights."""
        return OrderedDict(
            (k, v.cpu()) for k, v in self.global_model.get_weights().items()
        )

    def set_global_weights(self, weights: OrderedDict[str, torch.Tensor]) -> None:
        """Set global model weights."""
        weights_on_device = OrderedDict(
            (k, v.to(self.device)) for k, v in weights.items()
        )
        self.global_model.set_weights(weights_on_device)

    def broadcast_weights(self) -> None:
        """Broadcast global model weights to all clients."""
        global_weights = self.get_global_weights()
        for client in self.clients.values():
            client.set_weights(global_weights)

    def aggregate_weights(
        self,
        client_weights: list[OrderedDict[str, torch.Tensor]],
        sample_counts: list[int],
    ) -> OrderedDict[str, torch.Tensor]:
        """Aggregate client weights using the configured method."""
        if self.aggregation_method == "weighted_fedavg":
            return weighted_fedavg(client_weights, sample_counts)
        else:
            return fedavg(client_weights)

    def train_round(
        self,
        local_epochs: int = 1,
        client_fraction: float = 1.0,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Execute one round of federated training.

        Args:
            local_epochs: Number of epochs for local training
            client_fraction: Fraction of clients to select (1.0 = all clients)
            verbose: Whether to print training progress

        Returns:
            Dictionary containing round metrics
        """
        # Step 1: Select clients for this round
        num_clients = max(1, int(len(self.clients) * client_fraction))
        selected_ids = np.random.choice(
            list(self.clients.keys()), size=num_clients, replace=False
        )
        selected_clients = [self.clients[cid] for cid in selected_ids]

        # Step 2: Broadcast global weights
        self.broadcast_weights()

        # Step 3: Local training on each selected client
        client_weights = []
        sample_counts = []
        train_metrics = []

        for client in selected_clients:
            metrics = client.train(epochs=local_epochs, verbose=verbose)
            train_metrics.append(metrics)

            # Collect weights and sample counts
            client_weights.append(client.get_weights())
            sample_counts.append(client.n_samples)

        # Step 4: Aggregate weights
        aggregated_weights = self.aggregate_weights(client_weights, sample_counts)

        # Step 5: Update global model
        self.set_global_weights(aggregated_weights)

        # Compute average training metrics
        avg_train_loss = np.mean([m["train_loss"] for m in train_metrics])
        avg_train_acc = np.mean([m["train_accuracy"] for m in train_metrics])

        return {
            "selected_clients": selected_ids.tolist(),
            "avg_train_loss": avg_train_loss,
            "avg_train_accuracy": avg_train_acc,
            "client_metrics": train_metrics,
        }

    def evaluate_clients(self) -> dict[str, Any]:
        """
        Evaluate all clients using the current global model.

        Returns:
            Dictionary containing evaluation metrics for all clients
        """
        # Broadcast current global weights
        self.broadcast_weights()

        client_metrics = []
        for client in self.clients.values():
            metrics = client.evaluate()
            client_metrics.append(metrics)

        # Compute aggregate metrics
        total_correct = sum(
            (m["predictions"] == m["labels"]).sum() for m in client_metrics
        )
        total_samples = sum(len(m["labels"]) for m in client_metrics)

        return {
            "global_test_accuracy": total_correct / total_samples,
            "client_metrics": client_metrics,
            "avg_client_accuracy": np.mean(
                [m["test_accuracy"] for m in client_metrics]
            ),
        }

    def evaluate_global(
        self,
        test_data: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, Any]:
        """
        Evaluate the global model on a centralized test set.

        Args:
            test_data: Tuple of (X_test, y_test) tensors

        Returns:
            Dictionary containing evaluation metrics
        """
        self.global_model.eval()

        X_test, y_test = test_data
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)

        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                outputs = self.global_model(batch_X)
                loss = criterion(outputs, batch_y)

                total_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                total_correct += (predicted == batch_y).sum().item()
                total_samples += batch_X.size(0)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())

        return {
            "test_loss": total_loss / total_samples,
            "test_accuracy": total_correct / total_samples,
            "predictions": np.array(all_preds),
            "labels": np.array(all_labels),
        }

    def fit(
        self,
        num_rounds: int,
        local_epochs: int = 1,
        client_fraction: float = 1.0,
        test_data: tuple[torch.Tensor, torch.Tensor] | None = None,
        verbose: bool = True,
        eval_every: int = 1,
    ) -> dict[str, list]:
        """
        Run the complete federated learning training loop.

        Args:
            num_rounds: Number of communication rounds
            local_epochs: Number of local epochs per round
            client_fraction: Fraction of clients to select each round
            test_data: Optional centralized test data for evaluation
            verbose: Whether to print progress
            eval_every: Evaluate every N rounds

        Returns:
            Training history dictionary
        """
        if verbose:
            print("=" * 70)
            print("FEDERATED LEARNING TRAINING")
            print("=" * 70)
            print(f"Clients: {len(self.clients)}")
            print(f"Rounds: {num_rounds}")
            print(f"Local epochs per round: {local_epochs}")
            print(f"Client fraction: {client_fraction}")
            print(f"Aggregation: {self.aggregation_method}")
            print("=" * 70)

        for round_num in range(1, num_rounds + 1):
            # Train round
            round_metrics = self.train_round(
                local_epochs=local_epochs,
                client_fraction=client_fraction,
                verbose=False,
            )

            # Record training metrics
            self.history["round"].append(round_num)
            self.history["client_train_losses"].append(round_metrics["avg_train_loss"])
            self.history["client_train_accuracies"].append(
                round_metrics["avg_train_accuracy"]
            )

            # Evaluate
            if round_num % eval_every == 0 or round_num == num_rounds:
                # Evaluate on all clients
                eval_metrics = self.evaluate_clients()
                self.history["client_test_accuracies"].append(
                    eval_metrics["avg_client_accuracy"]
                )

                # Evaluate on centralized test data if provided
                if test_data is not None:
                    global_eval = self.evaluate_global(test_data)
                    self.history["global_test_loss"].append(global_eval["test_loss"])
                    self.history["global_test_accuracy"].append(
                        global_eval["test_accuracy"]
                    )

                    if verbose:
                        print(
                            f"Round {round_num:3d}/{num_rounds}: "
                            f"Train Loss={round_metrics['avg_train_loss']:.4f}, "
                            f"Train Acc={round_metrics['avg_train_accuracy']:.4f}, "
                            f"Global Test Acc={global_eval['test_accuracy']:.4f}, "
                            f"Avg Client Test Acc={eval_metrics['avg_client_accuracy']:.4f}"
                        )
                else:
                    self.history["global_test_loss"].append(None)
                    self.history["global_test_accuracy"].append(None)

                    if verbose:
                        print(
                            f"Round {round_num:3d}/{num_rounds}: "
                            f"Train Loss={round_metrics['avg_train_loss']:.4f}, "
                            f"Train Acc={round_metrics['avg_train_accuracy']:.4f}, "
                            f"Avg Client Test Acc={eval_metrics['avg_client_accuracy']:.4f}"
                        )
            else:
                # Fill in None for rounds without evaluation
                self.history["client_test_accuracies"].append(None)
                self.history["global_test_loss"].append(None)
                self.history["global_test_accuracy"].append(None)

        if verbose:
            print("=" * 70)
            print("Training complete!")
            if test_data is not None:
                final_acc = self.history["global_test_accuracy"][-1]
                print(f"Final Global Test Accuracy: {final_acc:.4f}")

        return self.history
