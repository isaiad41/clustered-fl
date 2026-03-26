"""
Kardam strategy — momentum-based Byzantine-resilient aggregation.

Damaskinos et al., "Asynchronous Byzantine Machine Learning", 2018.

Uses two filters:
1. Lipschitz filter: reject updates that deviate too far from momentum
2. Momentum-based aggregation: exponential moving average of accepted updates
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union

from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from .fedavg import FedAvgStrategy


class KardamStrategy(FedAvgStrategy):
    """
    Kardam: momentum-based filtering for Byzantine resilience.

    Maintains a momentum buffer and rejects updates that deviate
    too far from the running average, then applies momentum-based
    aggregation.
    """

    def __init__(self, momentum: float = 0.9, lipschitz_threshold: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.momentum = momentum
        self.lipschitz_threshold = lipschitz_threshold
        self.momentum_buffer: Optional[List[np.ndarray]] = None

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        # Collect all updates
        all_params = []
        all_weights = []
        for _, fit_res in results:
            params = parameters_to_ndarrays(fit_res.parameters)
            all_params.append(params)
            all_weights.append(fit_res.num_examples)

        # Initialize momentum buffer
        if self.momentum_buffer is None:
            self.momentum_buffer = [np.zeros_like(p) for p in all_params[0]]
            # Set initial momentum to first received average
            total_w = sum(all_weights)
            for params, w in zip(all_params, all_weights):
                for i, p in enumerate(params):
                    self.momentum_buffer[i] += p * (w / total_w)

        # Lipschitz filter: reject outlier updates
        filtered_params = []
        filtered_weights = []
        for params, w in zip(all_params, all_weights):
            # Compute distance from momentum
            dist = sum(
                np.linalg.norm(p - m)
                for p, m in zip(params, self.momentum_buffer)
            )
            momentum_norm = sum(
                np.linalg.norm(m) for m in self.momentum_buffer
            )
            if momentum_norm == 0:
                momentum_norm = 1.0

            relative_dist = dist / momentum_norm

            if relative_dist < self.lipschitz_threshold:
                filtered_params.append(params)
                filtered_weights.append(w)

        if not filtered_params:
            # All rejected; fall back to momentum buffer
            return ndarrays_to_parameters(self.momentum_buffer), {
                "strategy": "Kardam",
                "num_clients": 0,
                "filtered_out": len(results),
            }

        # Weighted average of accepted updates
        total_w = sum(filtered_weights)
        aggregated = [np.zeros_like(p) for p in filtered_params[0]]
        for params, w in zip(filtered_params, filtered_weights):
            for i, p in enumerate(params):
                aggregated[i] += p * (w / total_w)

        # Apply momentum
        for i in range(len(self.momentum_buffer)):
            self.momentum_buffer[i] = (
                self.momentum * self.momentum_buffer[i]
                + (1 - self.momentum) * aggregated[i]
            )

        parameters = ndarrays_to_parameters(self.momentum_buffer)

        metrics = {
            "strategy": "Kardam",
            "num_clients": len(filtered_params),
            "filtered_out": len(results) - len(filtered_params),
        }

        self.round_metrics.append({
            "round": server_round,
            "aggregation_metrics": dict(metrics),
        })

        return parameters, metrics
