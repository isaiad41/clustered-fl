"""
BCAFL strategy — Blockchain-based Clustered Asynchronous FL with Mutual Assessment.

This implements the core FL algorithm from the paper:

1. Bias-Based Clustering: Use last-layer bias updates Δb to cluster clients
   with similar data distributions (angular distance + entropy weight, Eq. 3)
2. Intra-Cluster Mutual Assessment: Within each cluster, evaluate peers'
   model quality via cross-validation on local data
3. Quality-Weighted Aggregation: Aggregate using MA-derived scores
   instead of sample-size weighting
4. (Optional) Asynchronous Cache: Buffer updates and aggregate
   when the cache hits a threshold

Blockchain aspects are abstracted away (paper ablation shows minimal
accuracy impact from blockchain vs centralized server).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from sklearn.cluster import KMeans

from flwr.common import (
    FitRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

from .fedavg import FedAvgStrategy


def _kmedoids_precomputed(distance_matrix: np.ndarray, n_clusters: int, max_iter: int = 100, seed: int = 42) -> np.ndarray:
    """
    Pure-Python k-medoids (PAM) on a precomputed distance matrix.
    Avoids dependency on scikit-learn-extra.
    """
    rng = np.random.RandomState(seed)
    n = len(distance_matrix)
    n_clusters = min(n_clusters, n)

    # Initialize medoids randomly
    medoids = rng.choice(n, n_clusters, replace=False)

    for _ in range(max_iter):
        # Assign each point to nearest medoid
        dists_to_medoids = distance_matrix[:, medoids]  # (n, k)
        labels = np.argmin(dists_to_medoids, axis=1)

        # Update medoids: for each cluster, find point that minimizes
        # total distance to all other cluster members
        new_medoids = medoids.copy()
        for k in range(n_clusters):
            members = np.where(labels == k)[0]
            if len(members) == 0:
                continue
            # Total distance from each member to all others in cluster
            intra_dists = distance_matrix[np.ix_(members, members)].sum(axis=1)
            best_local = np.argmin(intra_dists)
            new_medoids[k] = members[best_local]

        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids

    # Final assignment
    labels = np.argmin(distance_matrix[:, medoids], axis=1)
    return labels


class BCAFLStrategy(FedAvgStrategy):
    """
    BCAFL: Bias-Clustering + Mutual Assessment strategy.

    This is the paper's core contribution. Each round:
    1. Collect client updates and bias vectors
    2. Cluster clients by bias distance (Eq. 3)
    3. Within each cluster, compute mutual assessment scores
    4. Aggregate using MA scores as weights
    """

    def __init__(
        self,
        num_clusters: int = 4,
        cluster_method: str = "kmedoids",  # 'kmedoids' or 'kmeans'
        entropy_weight: float = 0.1,        # λ_ent
        ma_peers: int = 0,                  # 0 = all peers in cluster
        staleness_bound: int = 5,
        use_async: bool = False,
        global_model_params: Optional[List[np.ndarray]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_clusters = num_clusters
        self.cluster_method = cluster_method
        self.entropy_weight = entropy_weight
        self.ma_peers = ma_peers
        self.staleness_bound = staleness_bound
        self.use_async = use_async

        # Track global model for computing updates
        self.global_model_params = global_model_params

        # Per-round diagnostic info
        self.cluster_history = []
        self.ma_score_history = []
        self.weight_history = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        n_clients = len(results)

        # ── Step 0: Collect parameters, weights, and bias updates ──
        all_params = []
        all_weights = []
        all_biases = []
        client_ids = []

        for _, fit_res in results:
            params = parameters_to_ndarrays(fit_res.parameters)
            all_params.append(params)
            all_weights.append(fit_res.num_examples)

            cid = int(fit_res.metrics.get("cid", 0))
            client_ids.append(cid)

            # Extract bias update from metrics
            bias_dim = int(fit_res.metrics.get("bias_dim", 0))
            if bias_dim > 0:
                bias = np.array([
                    fit_res.metrics.get(f"bias_{i}", 0.0) for i in range(bias_dim)
                ])
            else:
                # Fallback: extract from last layer of model params
                bias = params[-1] if len(params) > 0 else np.zeros(10)

            all_biases.append(bias)

        biases = np.array(all_biases)

        # ── Step 1: Bias-Based Clustering (Eq. 3) ──
        n_clusters = min(self.num_clusters, n_clients)
        if n_clusters <= 1 or n_clients <= 2:
            cluster_labels = np.zeros(n_clients, dtype=int)
        else:
            distance_matrix = self._compute_bias_distance_matrix(biases)
            cluster_labels = self._cluster_clients(distance_matrix, n_clusters)

        # ── Step 2: Intra-Cluster Mutual Assessment ──
        ma_scores = self._compute_mutual_assessment(
            all_params, cluster_labels, all_weights
        )

        # ── Step 3: Quality-Weighted Aggregation ──
        # Normalize scores to get weights
        total_score = np.sum(ma_scores) + 1e-10
        quality_weights = ma_scores / total_score

        # Aggregate using quality weights
        aggregated = [np.zeros_like(p) for p in all_params[0]]
        for params, qw in zip(all_params, quality_weights):
            for i, p in enumerate(params):
                aggregated[i] += p * qw

        # ── Step 4: Update global model reference ──
        self.global_model_params = [p.copy() for p in aggregated]

        parameters = ndarrays_to_parameters(aggregated)

        # ── Diagnostics ──
        self.cluster_history.append(cluster_labels.tolist())
        self.ma_score_history.append(ma_scores.tolist())
        self.weight_history.append(quality_weights.tolist())

        metrics = {
            "strategy": "BCAFL",
            "num_clients": n_clients,
            "num_clusters": n_clusters,
            "cluster_labels": str(cluster_labels.tolist()),
            "ma_scores": str([f"{s:.4f}" for s in ma_scores]),
            "quality_weights": str([f"{w:.4f}" for w in quality_weights]),
        }

        self.round_metrics.append({
            "round": server_round,
            "cluster_labels": cluster_labels.tolist(),
            "ma_scores": ma_scores.tolist(),
            "quality_weights": quality_weights.tolist(),
            "aggregation_metrics": dict(metrics),
        })

        return parameters, metrics

    # ════════════════════════════════════════════════
    # Bias-Based Clustering (Paper Section V-B)
    # ════════════════════════════════════════════════

    def _compute_bias_distance_matrix(
        self, biases: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise distance matrix using angular bias distance
        + entropy disparity (Eq. 3 in paper).

        Distance(u, k) = arccos(cos_sim(Δb_u, Δb_k)) + λ_ent * |H(u) - H(k)|

        where H(·) is estimated from the bias vector itself as a proxy
        for label distribution entropy.
        """
        n = len(biases)
        dist_matrix = np.zeros((n, n))

        # Compute norms
        norms = np.linalg.norm(biases, axis=1, keepdims=True) + 1e-10
        normalized = biases / norms

        # Compute estimated entropy from bias (proxy for label distribution)
        # Use softmax of bias as pseudo-distribution, then compute entropy
        entropies = np.array([self._estimate_entropy(b) for b in biases])

        for i in range(n):
            for j in range(i + 1, n):
                # Angular distance
                cos_sim = np.clip(
                    np.dot(normalized[i], normalized[j]), -1.0, 1.0
                )
                angular_dist = np.arccos(cos_sim)

                # Entropy disparity
                entropy_diff = abs(entropies[i] - entropies[j])

                # Combined distance (Eq. 3)
                dist = angular_dist + self.entropy_weight * entropy_diff

                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist

        return dist_matrix

    def _estimate_entropy(self, bias: np.ndarray) -> float:
        """
        Estimate label distribution entropy from bias vector.

        Uses softmax of bias as a proxy probability distribution.
        """
        # Softmax to get pseudo-probabilities
        exp_b = np.exp(bias - np.max(bias))
        probs = exp_b / (np.sum(exp_b) + 1e-10)
        # Shannon entropy
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return float(entropy)

    def _cluster_clients(
        self, distance_matrix: np.ndarray, n_clusters: int
    ) -> np.ndarray:
        """
        Cluster clients using k-medoids (or k-means fallback).

        Paper uses k-medoids because it supports arbitrary distance metrics.
        """
        n = len(distance_matrix)

        if self.cluster_method == "kmedoids":
            try:
                labels = _kmedoids_precomputed(distance_matrix, n_clusters)
                return labels
            except Exception:
                pass  # fallback to kmeans

        # K-Means fallback (on distance features)
        kmeans = KMeans(
            n_clusters=n_clusters, init="k-means++",
            n_init=10, random_state=42,
        )
        labels = kmeans.fit_predict(distance_matrix)
        return labels

    # ════════════════════════════════════════════════
    # Mutual Assessment (Paper Section V-C)
    # ════════════════════════════════════════════════

    def _compute_mutual_assessment(
        self,
        all_params: List[List[np.ndarray]],
        cluster_labels: np.ndarray,
        sample_counts: List[int],
    ) -> np.ndarray:
        """
        Compute intra-cluster mutual assessment scores.

        For each cluster, score each client's model quality by:
        1. Compute pairwise cosine similarity of model updates within cluster
        2. Score: average similarity to other cluster members (agreement = quality)
        3. Combine with sample count (larger datasets → more reliable updates)

        In a real deployment, this would use cross-validation on local data.
        In simulation, we use model-similarity as a proxy:
        - Models that agree with their cluster peers are higher quality
        - Models that disagree (potential poisoning) get lower scores
        """
        n_clients = len(all_params)
        scores = np.ones(n_clients)  # default score = 1

        unique_clusters = np.unique(cluster_labels)

        for cluster_id in unique_clusters:
            member_indices = np.where(cluster_labels == cluster_id)[0]

            if len(member_indices) <= 1:
                # Single-member cluster, use default score
                continue

            # Flatten model params of cluster members
            flat_models = []
            for idx in member_indices:
                flat = np.concatenate([p.flatten() for p in all_params[idx]])
                flat_models.append(flat)
            flat_models = np.array(flat_models)

            # Compute pairwise cosine similarity within cluster
            norms = np.linalg.norm(flat_models, axis=1, keepdims=True) + 1e-10
            normalized = flat_models / norms
            sim_matrix = normalized @ normalized.T

            # Determine peers for evaluation
            n_members = len(member_indices)
            if self.ma_peers > 0 and self.ma_peers < n_members - 1:
                n_peers = self.ma_peers
            else:
                n_peers = n_members - 1  # evaluate all peers

            # Score: average similarity to top-k peers (excluding self)
            for local_i, global_i in enumerate(member_indices):
                sims = sim_matrix[local_i].copy()
                sims[local_i] = -np.inf  # exclude self

                if n_peers < n_members - 1:
                    # Sample subset of peers
                    peer_indices = np.argsort(-sims)[:n_peers]
                    avg_sim = np.mean(sims[peer_indices])
                else:
                    # Use all peers
                    mask = np.ones(n_members, dtype=bool)
                    mask[local_i] = False
                    avg_sim = np.mean(sims[mask])

                # Convert similarity to score ∈ (0, 1]
                # Higher similarity → higher score
                score = max(0.01, (avg_sim + 1.0) / 2.0)  # normalize from [-1,1] to [0,1]

                # Weight by sample count (mild influence)
                sample_weight = sample_counts[global_i] / (
                    sum(sample_counts[j] for j in member_indices) + 1e-10
                )
                scores[global_i] = score * (0.5 + 0.5 * sample_weight * n_members)

        # Ensure all scores are positive
        scores = np.maximum(scores, 0.01)

        return scores

    # ════════════════════════════════════════════════
    # Diagnostic methods (for paper figures)
    # ════════════════════════════════════════════════

    def get_diagnostics(self) -> Dict:
        """Return all recorded diagnostic information."""
        return {
            "cluster_history": self.cluster_history,
            "ma_score_history": self.ma_score_history,
            "weight_history": self.weight_history,
            "round_metrics": self.round_metrics,
        }
