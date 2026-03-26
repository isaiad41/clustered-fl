"""
Configuration loading and management.

All experiment hyperparameters are centralized in YAML configs.
Supports hierarchical configs with base + override pattern.
"""

import yaml
import copy
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class Config:
    """Central experiment configuration."""

    # === Experiment identity ===
    experiment_name: str = "default"
    seed: int = 42
    device: str = "cuda"

    # === Federation ===
    num_clients: int = 20
    num_rounds: int = 200
    clients_per_round: float = 0.3   # fraction of clients sampled per round
    local_epochs: int = 1
    local_lr: float = 0.1
    local_momentum: float = 0.9
    local_weight_decay: float = 1e-3
    local_batch_size: int = 64
    lr_decay: float = 1.0             # per-round LR decay: lr_t = lr * decay^round

    # === Strategy ===
    strategy: str = "fedavg"         # fedavg, bcafl, fedprox, fedasync, kardam, clustered_sampling, flame

    # === Model ===
    model_type: str = "convnet2"
    hidden_dim: int = 512
    num_classes: int = 10

    # === Data ===
    dataset: str = "cifar10"         # cifar10, femnist, celeba
    data_root: str = "./data"
    alpha: float = 0.01              # LDA concentration (lower = more non-IID)
    val_ratio: float = 0.1           # fraction of local data for validation

    # === BCAFL-specific ===
    num_clusters: int = 4
    cluster_method: str = "kmedoids"  # kmedoids, kmeans
    entropy_weight: float = 0.1       # λ_ent in distance metric
    ma_peers: int = 0                 # 0 = evaluate all peers in cluster
    staleness_bound: int = 5
    cache_ratio: float = 0.5          # ρ: async cache trigger ratio

    # === FedProx-specific ===
    proximal_mu: float = 0.01         # μ for proximal term

    # === FedAvgM-specific ===
    server_momentum: float = 0.9      # β for server momentum

    # === Kardam-specific ===
    kardam_momentum: float = 0.9

    # === FLAME-specific ===
    flame_noise_sigma: float = 0.001
    flame_norm_bound: float = 10.0

    # === Attack ===
    attack_type: str = "none"        # none, inverse_gradient, ddos
    attack_ratio: float = 0.0        # fraction of malicious clients

    # === Evaluation ===
    eval_frequency: int = 1           # evaluate every N rounds
    save_per_round: bool = True       # save metrics every round
    patience: int = 50                # early stop if no improvement for N rounds
    max_loss: float = 100.0           # early stop if loss exceeds this

    # === Output ===
    output_dir: str = "./results"
    log_level: str = "INFO"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for serialization."""
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        """Create Config from dict, ignoring unknown keys."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


def load_config(path: str) -> Config:
    """Load config from YAML file."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    # If there's a 'base' key, load that first and overlay
    if "base" in raw:
        base_path = Path(path).parent / raw.pop("base")
        base = load_config(str(base_path))
        base_dict = base.to_dict()
        base_dict.update(raw)
        return Config.from_dict(base_dict)

    return Config.from_dict(raw)


def merge_configs(base: Config, overrides: Dict[str, Any]) -> Config:
    """Merge overrides into a base config."""
    d = base.to_dict()
    d.update(overrides)
    return Config.from_dict(d)
