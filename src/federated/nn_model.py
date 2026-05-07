"""Neural network model for Federated Learning."""

from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThyroidMLP(nn.Module):
    """
    Multi-Layer Perceptron for thyroid classification.

    Architecture:
        Input -> Hidden1 (128) -> ReLU -> Dropout ->
        Hidden2 (64) -> ReLU -> Dropout ->
        Output (3 classes)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        output_dim: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

    def get_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Get model weights as an OrderedDict."""
        return OrderedDict(
            (name, param.clone().detach()) for name, param in self.state_dict().items()
        )

    def set_weights(self, weights: OrderedDict[str, torch.Tensor]) -> None:
        """Set model weights from an OrderedDict."""
        self.load_state_dict(weights)

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Make predictions."""
        self.eval()
        with torch.no_grad():
            outputs = self(x)
            _, predicted = torch.max(outputs, 1)
        return predicted.numpy()

    def predict_proba(self, x: torch.Tensor) -> np.ndarray:
        """Get prediction probabilities."""
        self.eval()
        with torch.no_grad():
            outputs = self(x)
            proba = F.softmax(outputs, dim=1)
        return proba.numpy()


def create_model(
    input_dim: int,
    hidden_dim1: int = 128,
    hidden_dim2: int = 64,
    output_dim: int = 3,
    dropout: float = 0.3,
) -> ThyroidMLP:
    """Factory function to create a ThyroidMLP model."""
    return ThyroidMLP(
        input_dim=input_dim,
        hidden_dim1=hidden_dim1,
        hidden_dim2=hidden_dim2,
        output_dim=output_dim,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
