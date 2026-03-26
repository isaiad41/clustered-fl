"""
Evaluation metrics for federated learning experiments.

Computes accuracy, loss, and fairness metrics used in paper tables and figures.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional


def compute_metrics(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Compute accuracy and loss on a dataloader.

    Returns:
        dict with keys: accuracy, loss, num_samples
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    correct = 0
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, targets).item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    if total == 0:
        return {"accuracy": 0.0, "loss": float("inf"), "num_samples": 0}

    return {
        "accuracy": correct / total,
        "loss": total_loss / total,
        "num_samples": total,
    }


def compute_fairness_metrics(
    per_client_accuracies: List[float],
) -> Dict[str, float]:
    """
    Compute fairness metrics across clients.

    Returns:
        dict with keys: mean, std, min, max, range, cv (coefficient of variation)
    """
    accs = np.array(per_client_accuracies)
    mean = float(np.mean(accs))
    std = float(np.std(accs))
    return {
        "mean": mean,
        "std": std,
        "min": float(np.min(accs)),
        "max": float(np.max(accs)),
        "range": float(np.max(accs) - np.min(accs)),
        "cv": std / mean if mean > 0 else 0.0,
    }
