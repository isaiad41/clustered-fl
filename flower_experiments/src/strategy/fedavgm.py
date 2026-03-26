"""
FedAvgM strategy — FedAvg with Server-side Momentum.

From: Hsu et al., "Measuring the Effects of Non-Identical Data Distribution
for Federated Visual Classification" (2019).

Key idea: After standard FedAvg aggregation, apply momentum on the server
to smooth out oscillations caused by non-IID client data.

    pseudo_gradient = θ_aggregated - θ_old   (direction of update)
    v = β * v + pseudo_gradient              (accumulate momentum)
    θ_new = θ_old + v                        (apply update with momentum)

Where β is the server momentum coefficient (default 0.9).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from logging import WARNING

import flwr as fl
from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg


class FedAvgMStrategy(FedAvg):
    """
    FedAvg with Server Momentum (FedAvgM).

    Same as FedAvg on the client side. On the server side, instead of
    directly replacing the global model with the aggregated result,
    we apply momentum to the update direction.
    """

    def __init__(self, server_momentum: float = 0.9, **kwargs):
        super().__init__(**kwargs)
        self.server_momentum = server_momentum
        self.momentum_vector = None  # List[np.ndarray]
        self._global_params = None   # Current global model params
        self.round_metrics = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """FedAvg aggregation + server-side momentum."""
        if not results:
            return None, {}

        # Log per-client metrics
        client_metrics = []
        for _, fit_res in results:
            client_metrics.append({
                "cid": fit_res.metrics.get("cid", -1),
                "num_samples": fit_res.num_examples,
                "train_loss": fit_res.metrics.get("train_loss", 0.0),
            })

        # Step 1: Standard FedAvg weighted averaging
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_params is None:
            return None, metrics

        # Step 2: Apply server momentum
        aggregated_ndarrays = parameters_to_ndarrays(aggregated_params)

        if self.momentum_vector is None:
            # First round: initialize momentum to zero, use aggregated as-is
            self.momentum_vector = [np.zeros_like(p) for p in aggregated_ndarrays]
            self._global_params = [p.copy() for p in aggregated_ndarrays]
            result_params = ndarrays_to_parameters(aggregated_ndarrays)
        else:
            # pseudo_gradient = θ_aggregated - θ_old (the update direction)
            pseudo_gradient = [
                agg - old
                for old, agg in zip(self._global_params, aggregated_ndarrays)
            ]

            # Update momentum: v = β * v + (1 - β) * pseudo_gradient
            # Using the "dampened" form for stability
            self.momentum_vector = [
                self.server_momentum * v + (1.0 - self.server_momentum) * pg
                for v, pg in zip(self.momentum_vector, pseudo_gradient)
            ]

            # Apply momentum: θ_new = θ_old + v
            new_params = [
                old + v
                for old, v in zip(self._global_params, self.momentum_vector)
            ]

            # Save new global params for next round
            self._global_params = [p.copy() for p in new_params]
            result_params = ndarrays_to_parameters(new_params)

        metrics["strategy"] = "FedAvgM"
        metrics["num_clients"] = len(results)
        metrics["server_momentum"] = self.server_momentum

        self.round_metrics.append({
            "round": server_round,
            "client_metrics": client_metrics,
            "aggregation_metrics": dict(metrics),
        })

        return result_params, metrics
