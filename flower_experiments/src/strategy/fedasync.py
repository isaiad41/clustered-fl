"""
FedAsync strategy — asynchronous federated averaging.

Xie et al., "Asynchronous Federated Optimization", 2019.

In simulation, we model asynchrony by applying staleness-based weighting:
  weight_i = α^(τ_i)
where τ_i is the staleness (rounds since client last participated) and
α ∈ (0, 1) is a decay factor.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from .fedavg import FedAvgStrategy


class FedAsyncStrategy(FedAvgStrategy):
    """
    FedAsync: asynchronous averaging with staleness decay.

    Simulates async behavior by tracking per-client participation
    history and applying staleness-based weighting.
    """

    def __init__(self, staleness_decay: float = 0.9, **kwargs):
        super().__init__(**kwargs)
        self.staleness_decay = staleness_decay
        self.client_last_round: Dict[int, int] = {}

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        # Convert results to numpy arrays
        weights_results = []
        for client_proxy, fit_res in results:
            cid = int(fit_res.metrics.get("cid", 0))
            params = parameters_to_ndarrays(fit_res.parameters)
            num_examples = fit_res.num_examples

            # Compute staleness
            staleness = server_round - self.client_last_round.get(cid, server_round)
            staleness_weight = self.staleness_decay ** staleness

            # Update last seen round
            self.client_last_round[cid] = server_round

            weights_results.append((params, num_examples * staleness_weight))

        # Weighted average
        total_weight = sum(w for _, w in weights_results)
        if total_weight == 0:
            total_weight = 1.0

        aggregated = [
            np.zeros_like(params[0]) for params in [weights_results[0][0]]
        ]
        aggregated = [np.zeros_like(p) for p in weights_results[0][0]]
        for params, weight in weights_results:
            for i, p in enumerate(params):
                aggregated[i] += p * (weight / total_weight)

        parameters = ndarrays_to_parameters(aggregated)

        metrics = {
            "strategy": "FedAsync",
            "num_clients": len(results),
        }

        self.round_metrics.append({
            "round": server_round,
            "aggregation_metrics": dict(metrics),
        })

        return parameters, metrics
