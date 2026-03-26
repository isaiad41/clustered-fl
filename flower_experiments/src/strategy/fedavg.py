"""
FedAvg strategy — standard federated averaging baseline.

Simple weighted average of client parameters by sample count.
This is the vanilla baseline from McMahan et al. 2017.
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


class FedAvgStrategy(FedAvg):
    """
    Standard FedAvg strategy with logging hooks.

    Extends Flower's built-in FedAvg to add per-round metric logging.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.round_metrics = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Standard FedAvg aggregation with metric logging."""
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

        # Use Flower's built-in weighted averaging
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        metrics["strategy"] = "FedAvg"
        metrics["num_clients"] = len(results)

        self.round_metrics.append({
            "round": server_round,
            "client_metrics": client_metrics,
            "aggregation_metrics": dict(metrics),
        })

        return aggregated_params, metrics
