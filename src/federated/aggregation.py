"""Aggregation methods for Federated Learning."""

from collections import OrderedDict
from typing import Any

import torch


def fedavg(
    client_weights: list[OrderedDict[str, torch.Tensor]],
) -> OrderedDict[str, torch.Tensor]:
    """
    Federated Averaging (FedAvg) algorithm.

    Averages model weights from all clients with equal weights.

    Args:
        client_weights: List of OrderedDicts containing model weights from each client

    Returns:
        Aggregated model weights
    """
    if not client_weights:
        raise ValueError("No client weights provided for aggregation")

    num_clients = len(client_weights)

    # Initialize aggregated weights with zeros
    aggregated_weights: OrderedDict[str, torch.Tensor] = OrderedDict()

    # Get the structure from the first client
    for key in client_weights[0].keys():
        aggregated_weights[key] = torch.zeros_like(client_weights[0][key])

    # Sum all client weights
    for weights in client_weights:
        for key in aggregated_weights.keys():
            aggregated_weights[key] += weights[key]

    # Average the weights
    for key in aggregated_weights.keys():
        aggregated_weights[key] = aggregated_weights[key] / num_clients

    return aggregated_weights


def weighted_fedavg(
    client_weights: list[OrderedDict[str, torch.Tensor]],
    sample_counts: list[int],
) -> OrderedDict[str, torch.Tensor]:
    """
    Weighted Federated Averaging algorithm.

    Averages model weights weighted by the number of samples each client has.

    Args:
        client_weights: List of OrderedDicts containing model weights from each client
        sample_counts: List of sample counts for each client

    Returns:
        Aggregated model weights
    """
    if not client_weights:
        raise ValueError("No client weights provided for aggregation")

    if len(client_weights) != len(sample_counts):
        raise ValueError("Number of client weights must match number of sample counts")

    total_samples = sum(sample_counts)

    # Initialize aggregated weights with zeros
    aggregated_weights: OrderedDict[str, torch.Tensor] = OrderedDict()

    for key in client_weights[0].keys():
        aggregated_weights[key] = torch.zeros_like(client_weights[0][key])

    # Weighted sum of client weights
    for weights, n_samples in zip(client_weights, sample_counts):
        weight_factor = n_samples / total_samples
        for key in aggregated_weights.keys():
            aggregated_weights[key] += weights[key] * weight_factor

    return aggregated_weights


def fedprox_regularization(
    local_weights: OrderedDict[str, torch.Tensor],
    global_weights: OrderedDict[str, torch.Tensor],
    mu: float = 0.01,
) -> torch.Tensor:
    """
    Compute FedProx proximal term for regularization.

    Args:
        local_weights: Current local model weights
        global_weights: Global model weights from server
        mu: Proximal term coefficient

    Returns:
        Proximal regularization term
    """
    prox_term = torch.tensor(0.0)

    for key in local_weights.keys():
        prox_term += torch.sum((local_weights[key] - global_weights[key]) ** 2)

    return (mu / 2) * prox_term
