"""
Inverse Gradient (IG) poisoning attack.

Malicious clients invert their gradient updates to maximize global model loss.
This is one of the strongest untargeted poisoning attacks.

Paper setup: 1/3 of clients compromised.
"""

import numpy as np
from typing import List


class InverseGradientAttack:
    """
    Inverse gradient attack: sends -1 * (update - global) + global.

    This effectively pushes the model in the opposite direction of
    the honest gradient, degrading global model performance.
    """

    def __init__(self, scale: float = 1.0):
        """
        Args:
            scale: Scaling factor for the inverted gradient.
                   1.0 = full inversion, >1.0 = amplified attack.
        """
        self.scale = scale

    def __call__(
        self,
        local_params: List[np.ndarray],
        global_params: List[np.ndarray],
    ) -> List[np.ndarray]:
        """
        Invert the gradient update.

        Args:
            local_params: Parameters after local training
            global_params: Parameters before local training (global model)

        Returns:
            Poisoned parameters
        """
        poisoned = []
        for local_p, global_p in zip(local_params, global_params):
            update = local_p - global_p
            poisoned_p = global_p - self.scale * update
            poisoned.append(poisoned_p)
        return poisoned


def create_ig_attack(scale: float = 1.0):
    """Factory function for attack_fn_factory pattern."""
    attack = InverseGradientAttack(scale=scale)
    def factory(cid: int):
        return attack
    return factory
