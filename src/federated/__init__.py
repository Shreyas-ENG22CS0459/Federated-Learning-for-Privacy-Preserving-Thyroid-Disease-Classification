"""Federated Learning modules."""

from .server import FederatedServer
from .client import FederatedClient
from .aggregation import fedavg, weighted_fedavg
from .nn_model import ThyroidMLP, create_model
from .tree_federated import FederatedTreeClient, FederatedTreeServer

__all__ = [
    "FederatedServer",
    "FederatedClient",
    "fedavg",
    "weighted_fedavg",
    "ThyroidMLP",
    "create_model",
    "FederatedTreeClient",
    "FederatedTreeServer",
]
