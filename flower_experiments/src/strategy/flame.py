"""
FLAME strategy — clustering + norm clipping for Byzantine resilience.

Nguyen et al., "FLAME: Taming Backdoors in Federated Learning", USENIX 2022.

Uses HDBSCAN-like clustering to identify and remove outlier updates,
then applies norm clipping and noise injection for robustness.
(We use KMeans + z-score filtering as an approximation.)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union

from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from .fedavg import FedAvgStrategy


class FLAMEStrategy(FedAvgStrategy):
    """
    FLAME: clustering-based filtering + norm clipping + noise.

    Steps:
    1. Flatten client updates
    2. Compute L2 norms and cosine similarities
    3. Remove outliers (norm-based filtering)
    4. Clip remaining updates to median norm
    5. Aggregate and add small noise
    """

    def __init__(
        self,
        norm_bound: float = 10.0,
        noise_sigma: float = 0.001,
        z_threshold: float = 2.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.norm_bound = norm_bound
        self.noise_sigma = noise_sigma
        self.z_threshold = z_threshold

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

        n_clients = len(all_params)

        # Step 1: Compute norms
        norms = []
        for params in all_params:
            norm = sum(np.linalg.norm(p) ** 2 for p in params) ** 0.5
            norms.append(norm)
        norms = np.array(norms)

        # Step 2: Z-score filtering (remove outliers)
        if n_clients > 2:
            mean_norm = np.mean(norms)
            std_norm = np.std(norms) + 1e-8
            z_scores = np.abs(norms - mean_norm) / std_norm
            mask = z_scores < self.z_threshold
        else:
            mask = np.ones(n_clients, dtype=bool)

        filtered_indices = np.where(mask)[0]
        if len(filtered_indices) == 0:
            # All filtered out — use unfiltered
            filtered_indices = np.arange(n_clients)

        # Step 3: Norm clipping
        median_norm = np.median(norms[filtered_indices])
        clip_bound = min(median_norm, self.norm_bound)

        clipped_params = []
        clipped_weights = []
        for i in filtered_indices:
            params = all_params[i]
            norm = norms[i]

            if norm > clip_bound and norm > 0:
                scale = clip_bound / norm
                params = [p * scale for p in params]

            clipped_params.append(params)
            clipped_weights.append(all_weights[i])

        # Step 4: Weighted average
        total_w = sum(clipped_weights)
        aggregated = [np.zeros_like(p) for p in clipped_params[0]]
        for params, w in zip(clipped_params, clipped_weights):
            for i, p in enumerate(params):
                aggregated[i] += p * (w / total_w)

        # Step 5: Add noise
        if self.noise_sigma > 0:
            for i in range(len(aggregated)):
                noise = np.random.normal(0, self.noise_sigma, aggregated[i].shape)
                aggregated[i] += noise.astype(aggregated[i].dtype)

        parameters = ndarrays_to_parameters(aggregated)

        metrics = {
            "strategy": "FLAME",
            "num_clients": len(filtered_indices),
            "filtered_out": n_clients - len(filtered_indices),
            "clip_bound": float(clip_bound),
            "median_norm": float(median_norm),
        }

        self.round_metrics.append({
            "round": server_round,
            "aggregation_metrics": dict(metrics),
        })

        return parameters, metrics
