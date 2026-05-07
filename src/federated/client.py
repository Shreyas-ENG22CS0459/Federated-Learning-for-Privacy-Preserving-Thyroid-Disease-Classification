"""Federated Learning Client."""

from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .nn_model import ThyroidMLP


class FederatedClient:
    """
    Federated Learning Client.

    Handles local training on client data and weight updates.
    """

    def __init__(
        self,
        client_id: int,
        model: ThyroidMLP,
        train_data: tuple[torch.Tensor, torch.Tensor],
        test_data: tuple[torch.Tensor, torch.Tensor],
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
        batch_size: int = 32,
        device: str = "cpu",
    ):
        """
        Initialize a federated client.

        Args:
            client_id: Unique identifier for this client
            model: Neural network model (will be copied)
            train_data: Tuple of (X_train, y_train) tensors
            test_data: Tuple of (X_test, y_test) tensors
            learning_rate: Learning rate for local training
            weight_decay: L2 regularization strength
            batch_size: Batch size for training
            device: Device to use for training ('cpu' or 'cuda')
        """
        self.client_id = client_id
        self.device = torch.device(device)

        # Create a copy of the model for this client
        self.model = ThyroidMLP(
            input_dim=model.input_dim,
            hidden_dim1=model.fc1.out_features,
            hidden_dim2=model.fc2.out_features,
            output_dim=model.fc3.out_features,
        ).to(self.device)

        # Load initial weights
        self.model.load_state_dict(model.state_dict())

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size

        # Prepare data loaders
        X_train, y_train = train_data
        X_test, y_test = test_data

        self.train_dataset = TensorDataset(
            X_train.to(self.device), y_train.to(self.device)
        )
        self.test_dataset = TensorDataset(
            X_test.to(self.device), y_test.to(self.device)
        )

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False
        )

        self.n_samples = len(self.train_dataset)

    def set_weights(self, weights: OrderedDict[str, torch.Tensor]) -> None:
        """Update model weights from server."""
        # Move weights to client's device
        weights_on_device = OrderedDict(
            (k, v.to(self.device)) for k, v in weights.items()
        )
        self.model.set_weights(weights_on_device)

    def get_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Get current model weights."""
        # Move weights to CPU for aggregation
        return OrderedDict((k, v.cpu()) for k, v in self.model.get_weights().items())

    def train(
        self,
        epochs: int = 1,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Perform local training for the specified number of epochs.

        Args:
            epochs: Number of local training epochs
            verbose: Whether to print training progress

        Returns:
            Dictionary containing training metrics
        """
        self.model.train()

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            for batch_X, batch_y in self.train_loader:
                optimizer.zero_grad()

                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                epoch_correct += (predicted == batch_y).sum().item()
                epoch_samples += batch_X.size(0)

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

            if verbose:
                avg_loss = epoch_loss / epoch_samples
                accuracy = epoch_correct / epoch_samples
                print(
                    f"  Client {self.client_id} - Epoch {epoch + 1}/{epochs}: "
                    f"Loss={avg_loss:.4f}, Acc={accuracy:.4f}"
                )

        return {
            "client_id": self.client_id,
            "train_loss": total_loss / total_samples,
            "train_accuracy": total_correct / total_samples,
            "n_samples": self.n_samples,
        }

    def evaluate(self) -> dict[str, Any]:
        """
        Evaluate the model on test data.

        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)

                total_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                total_correct += (predicted == batch_y).sum().item()
                total_samples += batch_X.size(0)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())

        return {
            "client_id": self.client_id,
            "test_loss": total_loss / total_samples,
            "test_accuracy": total_correct / total_samples,
            "predictions": np.array(all_preds),
            "labels": np.array(all_labels),
        }
