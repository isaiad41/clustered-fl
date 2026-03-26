"""
Flower client implementation for BCAFL experiments.

Supports:
  - Standard local training (FedAvg-compatible)
  - Proximal term for FedProx
  - Bias extraction for BCAFL clustering
  - Attack behaviors (inverse gradient, DDoS)
  - Detailed per-round logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional

import flwr as fl
from flwr.common import (
    NDArrays, Scalar, FitRes, EvaluateRes,
    ndarrays_to_parameters, parameters_to_ndarrays,
)

from .models.convnet2 import ConvNet2, create_model
from .utils.metrics import compute_metrics


class BCAFLClient(fl.client.NumPyClient):
    """
    Flower NumPy client for BCAFL experiments.

    Each client:
    1. Receives global model parameters
    2. Trains locally for `local_epochs`
    3. Returns updated parameters with metadata (bias, sample count, etc.)
    """

    def __init__(
        self,
        cid: int,
        model: ConvNet2,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        device: torch.device,
        local_epochs: int = 1,
        local_lr: float = 0.1,
        local_momentum: float = 0.9,
        local_weight_decay: float = 1e-3,
        lr_decay: float = 1.0,            # per-round LR decay factor
        proximal_mu: float = 0.0,         # 0 = no proximal term (FedAvg)
        attack_fn=None,                   # callable attack function
    ):
        self.cid = cid
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.local_epochs = local_epochs
        self.local_lr = local_lr
        self.local_momentum = local_momentum
        self.local_weight_decay = local_weight_decay
        self.lr_decay = lr_decay
        self.proximal_mu = proximal_mu
        self.attack_fn = attack_fn

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        """Return model parameters as numpy arrays."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: NDArrays) -> None:
        """Set model parameters from numpy arrays."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        )
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Train the model on local data.

        Returns:
            (updated_parameters, num_samples, metrics_dict)
        """
        self.set_parameters(parameters)
        self.model.to(self.device)

        # Save pre-training bias for BCAFL clustering
        prev_bias = self.model.get_bias().cpu()

        # Save global model for proximal term
        if self.proximal_mu > 0:
            global_params = [p.clone().detach() for p in self.model.parameters()]

        # Compute decayed LR based on current round
        current_round = int(config.get("current_round", 0))
        effective_lr = self.local_lr * (self.lr_decay ** current_round)

        # Train
        self.model.train()
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=effective_lr,
            momentum=self.local_momentum,
            weight_decay=self.local_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0

        for epoch in range(self.local_epochs):
            for inputs, targets in self.train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

                # Add proximal term for FedProx
                if self.proximal_mu > 0:
                    prox_loss = 0.0
                    for local_p, global_p in zip(
                        self.model.parameters(), global_params
                    ):
                        prox_loss += ((local_p - global_p.to(self.device)) ** 2).sum()
                    loss += (self.proximal_mu / 2.0) * prox_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * targets.size(0)
                total_samples += targets.size(0)

        # Post-training bias update
        bias_update = self.model.get_bias_update(prev_bias).cpu().numpy()

        # Apply attack if configured
        updated_params = self.get_parameters({})
        if self.attack_fn is not None:
            updated_params = self.attack_fn(updated_params, parameters)

        # Metrics to send back to server
        metrics = {
            "cid": self.cid,
            "train_loss": total_loss / max(total_samples, 1),
            "num_samples": total_samples,
            "effective_lr": effective_lr,
        }

        # Embed bias update in metrics (as flat list for Flower serialization)
        for i, val in enumerate(bias_update.tolist()):
            metrics[f"bias_{i}"] = float(val)
        metrics["bias_dim"] = len(bias_update)

        return updated_params, total_samples, metrics

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """Evaluate the model on local validation data."""
        self.set_parameters(parameters)
        self.model.to(self.device)

        loader = self.val_loader if self.val_loader is not None else self.train_loader
        result = compute_metrics(self.model, loader, self.device)

        return (
            result["loss"],
            result["num_samples"],
            {"accuracy": result["accuracy"], "cid": self.cid},
        )


def create_client_fn(
    client_loaders: List[Tuple],
    model_fn,
    device: torch.device,
    local_epochs: int = 1,
    local_lr: float = 0.1,
    local_momentum: float = 0.9,
    local_weight_decay: float = 1e-3,
    lr_decay: float = 1.0,
    proximal_mu: float = 0.0,
    attack_fn_factory=None,
    attack_client_ids: Optional[List[int]] = None,
):
    """
    Create a client_fn for Flower simulation.

    Args:
        client_loaders: List of (train_loader, val_loader) per client
        model_fn: Callable that returns a fresh model instance
        device: torch device
        local_epochs: Number of local epochs
        local_lr: Base learning rate
        lr_decay: Per-round LR decay factor (lr_t = lr * decay^round)
        proximal_mu: FedProx proximal term (0 for FedAvg)
        attack_fn_factory: Callable(cid) -> attack_fn or None
        attack_client_ids: Set of client IDs that are malicious

    Returns:
        client_fn compatible with flwr.simulation
    """
    attack_ids = set(attack_client_ids or [])

    def client_fn(cid: str) -> fl.client.NumPyClient:
        cid_int = int(cid)
        train_loader, val_loader = client_loaders[cid_int]
        model = model_fn()

        attack_fn = None
        if cid_int in attack_ids and attack_fn_factory is not None:
            attack_fn = attack_fn_factory(cid_int)

        return BCAFLClient(
            cid=cid_int,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            local_epochs=local_epochs,
            local_lr=local_lr,
            local_momentum=local_momentum,
            local_weight_decay=local_weight_decay,
            lr_decay=lr_decay,
            proximal_mu=proximal_mu,
            attack_fn=attack_fn,
        )

    return client_fn
