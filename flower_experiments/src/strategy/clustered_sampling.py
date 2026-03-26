"""
Clustered Sampling strategy.

Sattler et al., "Clustered Federated Learning", 2020.

Groups clients by cosine similarity of their model updates,
then aggregates within each cluster before combining cluster averages.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from .fedavg import FedAvgStrategy


class ClusteredSamplingStrategy(FedAvgStrategy):
    """
    Clustered Sampling with cosine-similarity-based clustering.

    Each round:
    1. Flatten all client updates into vectors
    2. Compute pairwise cosine similarity
    3. Cluster clients using K-Means on similarity matrix
    4. Average within each cluster
    5. Average cluster results weighted by cluster size
    """

    def __init__(self, num_clusters: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.num_clusters = num_clusters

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
        n_clusters = min(self.num_clusters, n_clients)

        if n_clients <= n_clusters:
            # Not enough clients to cluster — fall back to FedAvg
            return super().aggregate_fit(server_round, results, failures)

        # Flatten updates to vectors
        flat_updates = []
        for params in all_params:
            flat = np.concatenate([p.flatten() for p in params])
            flat_updates.append(flat)
        flat_updates = np.array(flat_updates)

        # Cosine similarity + K-Means clustering
        sim_matrix = cosine_similarity(flat_updates)
        kmeans = KMeans(
            n_clusters=n_clusters, init="k-means++",
            n_init=10, random_state=42
        )
        cluster_labels = kmeans.fit_predict(sim_matrix)

        # Aggregate within each cluster, then combine
        cluster_params = []
        cluster_sizes = []

        for c in range(n_clusters):
            mask = cluster_labels == c
            if not np.any(mask):
                continue

            indices = np.where(mask)[0]
            cluster_weight = sum(all_weights[i] for i in indices)
            cluster_sizes.append(cluster_weight)

            # Weighted average within cluster
            cluster_avg = [np.zeros_like(p) for p in all_params[0]]
            for i in indices:
                w = all_weights[i] / cluster_weight
                for j, p in enumerate(all_params[i]):
                    cluster_avg[j] += p * w

            cluster_params.append(cluster_avg)

        # Combine cluster averages weighted by cluster size
        total_size = sum(cluster_sizes)
        aggregated = [np.zeros_like(p) for p in all_params[0]]
        for params, size in zip(cluster_params, cluster_sizes):
            w = size / total_size
            for i, p in enumerate(params):
                aggregated[i] += p * w

        parameters = ndarrays_to_parameters(aggregated)

        metrics = {
            "strategy": "ClusteredSampling",
            "num_clients": n_clients,
            "num_clusters": n_clusters,
            "cluster_sizes": str([int(s) for s in cluster_sizes]),
        }

        self.round_metrics.append({
            "round": server_round,
            "aggregation_metrics": dict(metrics),
        })

        return parameters, metrics
