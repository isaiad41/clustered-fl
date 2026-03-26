"""
DDoS attack simulation.

Simulates DDoS by making targeted clients unresponsive
(they don't submit model updates in time).

In Flower simulation, this is modeled by having attacked clients
return the global model unchanged (no training), simulating timeout.
"""

import numpy as np
from typing import List


class DDoSAttack:
    """
    DDoS attack: client returns global model unchanged.

    This simulates a client that is unable to perform local training
    due to being overwhelmed by a DDoS attack.
    """

    def __call__(
        self,
        local_params: List[np.ndarray],
        global_params: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Return global model unchanged (no training happened)."""
        return [p.copy() for p in global_params]


def create_ddos_attack():
    """Factory function for attack_fn_factory pattern."""
    attack = DDoSAttack()
    def factory(cid: int):
        return attack
    return factory
