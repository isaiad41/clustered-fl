"""
FedProx strategy — FedAvg + proximal regularization.

Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020.

The proximal term μ/2 * ||w - w_global||^2 is applied client-side
(in client.py via proximal_mu parameter). The server-side aggregation
is identical to FedAvg -- simple weighted average.
"""

from .fedavg import FedAvgStrategy


class FedProxStrategy(FedAvgStrategy):
    """
    FedProx strategy.

    The proximal term is handled client-side. Server-side aggregation
    is identical to FedAvg.
    """

    def __init__(self, proximal_mu: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.proximal_mu = proximal_mu
