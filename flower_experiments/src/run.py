"""
Main entry point for BCAFL Flower experiments.

Usage:
    python src/run.py --config configs/bcafl_cifar10.yaml
    python src/run.py --config configs/baselines/fedavg.yaml --override num_rounds=50 seed=123
"""

import argparse
import json
import sys
import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import wandb
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import Config, load_config, merge_configs
from src.utils.seed import set_seed
from src.utils.metrics import compute_metrics
from src.models.convnet2 import ConvNet2, create_model
from src.data.datasets import (
    prepare_federated_data, get_dataset, get_num_classes,
)
from src.client import create_client_fn
from src.attacks.inverse_gradient import create_ig_attack
from src.attacks.ddos import create_ddos_attack

# Strategy imports
from src.strategy.fedavg import FedAvgStrategy
from src.strategy.fedprox import FedProxStrategy
from src.strategy.fedasync import FedAsyncStrategy
from src.strategy.kardam import KardamStrategy
from src.strategy.clustered_sampling import ClusteredSamplingStrategy
from src.strategy.flame import FLAMEStrategy
from src.strategy.bcafl import BCAFLStrategy
from src.strategy.fedavgm import FedAvgMStrategy


logger = logging.getLogger("bcafl")


def setup_logging(log_level: str = "INFO"):
    """Configure structured logging."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def create_strategy(
    cfg: Config,
    initial_parameters: fl.common.Parameters,
    evaluate_fn,
) -> fl.server.strategy.Strategy:
    """Create the FL strategy based on config."""

    common_kwargs = dict(
        fraction_fit=cfg.clients_per_round,
        fraction_evaluate=0.0,  # server-side evaluation instead
        min_fit_clients=max(1, int(cfg.num_clients * cfg.clients_per_round)),
        min_evaluate_clients=0,
        min_available_clients=cfg.num_clients,
        initial_parameters=initial_parameters,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=lambda server_round: {"current_round": server_round},
    )

    strategy_name = cfg.strategy.lower()

    if strategy_name == "fedavg":
        return FedAvgStrategy(**common_kwargs)

    elif strategy_name == "fedavgm":
        return FedAvgMStrategy(
            server_momentum=cfg.server_momentum, **common_kwargs
        )

    elif strategy_name == "fedprox":
        return FedProxStrategy(
            proximal_mu=cfg.proximal_mu, **common_kwargs
        )

    elif strategy_name == "fedasync":
        return FedAsyncStrategy(**common_kwargs)

    elif strategy_name == "kardam":
        return KardamStrategy(
            momentum=cfg.kardam_momentum, **common_kwargs
        )

    elif strategy_name == "clustered_sampling":
        return ClusteredSamplingStrategy(
            num_clusters=cfg.num_clusters, **common_kwargs
        )

    elif strategy_name == "flame":
        return FLAMEStrategy(
            norm_bound=cfg.flame_norm_bound,
            noise_sigma=cfg.flame_noise_sigma,
            **common_kwargs,
        )

    elif strategy_name == "bcafl":
        return BCAFLStrategy(
            num_clusters=cfg.num_clusters,
            cluster_method=cfg.cluster_method,
            entropy_weight=cfg.entropy_weight,
            ma_peers=cfg.ma_peers,
            staleness_bound=cfg.staleness_bound,
            **common_kwargs,
        )

    else:
        raise ValueError(f"Unknown strategy: {cfg.strategy}")


def create_evaluate_fn(model, test_loader, device, output_dir, tb_writer=None, use_wandb=False, patience=50, max_loss=100.0):
    """Create server-side centralized evaluation function with convergence tracking, TensorBoard, and wandb."""

    metrics_log = []
    best_accuracy = 0.0
    rounds_without_improvement = 0
    converged_at = None  # round when convergence was detected

    def evaluate_fn(server_round: int, parameters, config):
        nonlocal best_accuracy, rounds_without_improvement, converged_at

        """Evaluate global model on test set."""
        # Load parameters into model
        if isinstance(parameters, list):
            params = parameters
        else:
            params = parameters_to_ndarrays(parameters)
        params_dict = zip(model.state_dict().keys(), params)
        state_dict = OrderedDict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(device)

        result = compute_metrics(model, test_loader, device)

        # Track best accuracy
        if result["accuracy"] > best_accuracy + 0.001:
            best_accuracy = result["accuracy"]
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1

        # Log
        entry = {
            "round": server_round,
            "test_accuracy": result["accuracy"],
            "test_loss": result["loss"],
            "num_test_samples": result["num_samples"],
            "best_accuracy": best_accuracy,
            "no_improve_count": rounds_without_improvement,
        }
        metrics_log.append(entry)

        # Print progress
        extra = ""
        if server_round > 10:
            extra = f" | No-improve: {rounds_without_improvement}/{patience}"
        if converged_at is None and server_round >= 20:
            if rounds_without_improvement >= patience:
                converged_at = server_round
                extra += " *** CONVERGED ***"
                logger.info(f"CONVERGED at round {server_round}. Best: {best_accuracy:.4f}")

        logger.info(
            f"Round {server_round:3d} | "
            f"Test Acc: {result['accuracy']:.4f} | "
            f"Test Loss: {result['loss']:.4f} | "
            f"Best: {best_accuracy:.4f}{extra}"
        )

        # Save metrics incrementally
        metrics_path = Path(output_dir) / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics_log, f, indent=2)

        # TensorBoard logging
        if tb_writer is not None:
            tb_writer.add_scalar("accuracy/test", result["accuracy"], server_round)
            tb_writer.add_scalar("loss/test", result["loss"], server_round)
            tb_writer.add_scalar("accuracy/best", best_accuracy, server_round)
            tb_writer.add_scalar("convergence/no_improve_count", rounds_without_improvement, server_round)
            tb_writer.flush()

        # wandb logging
        if use_wandb:
            wandb.log({
                "round": server_round,
                "test_accuracy": result["accuracy"],
                "test_loss": result["loss"],
                "best_accuracy": best_accuracy,
                "no_improve_count": rounds_without_improvement,
            }, step=server_round)

        return result["loss"], {"accuracy": result["accuracy"]}

    return evaluate_fn



def run_experiment(cfg: Config):
    """Run a single FL experiment."""

    start_time = time.time()

    # ── Setup ──
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    num_classes = get_num_classes(cfg.dataset)

    # Create output directory
    output_dir = Path(cfg.output_dir) / cfg.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save frozen config
    with open(output_dir / "config.json", "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    logger.info("=" * 60)
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Strategy:   {cfg.strategy}")
    logger.info(f"Dataset:    {cfg.dataset} (α={cfg.alpha})")
    logger.info(f"Clients:    {cfg.num_clients} (sample {cfg.clients_per_round:.0%}/round)")
    logger.info(f"Rounds:     {cfg.num_rounds}")
    logger.info(f"Model:      {cfg.model_type} (hidden={cfg.hidden_dim})")
    logger.info(f"Attack:     {cfg.attack_type} ({cfg.attack_ratio:.0%})")
    logger.info(f"Seed:       {cfg.seed}")
    logger.info(f"Device:     {device}")
    logger.info(f"Output:     {output_dir}")
    logger.info("=" * 60)

    # ── Data ──
    logger.info("Preparing federated data...")
    client_loaders, test_loader, partition_stats = prepare_federated_data(
        dataset_name=cfg.dataset,
        num_clients=cfg.num_clients,
        alpha=cfg.alpha,
        data_root=cfg.data_root,
        batch_size=cfg.local_batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )

    # Save partition stats
    with open(output_dir / "partition_stats.json", "w") as f:
        json.dump(partition_stats, f, indent=2)

    logger.info(f"Data partitioned: {cfg.num_clients} clients, "
                f"avg {np.mean(partition_stats['samples_per_client']):.0f} samples/client, "
                f"avg {np.mean(partition_stats['classes_per_client']):.1f} classes/client")

    # ── Model ──
    model = create_model(
        dataset=cfg.dataset, hidden_dim=cfg.hidden_dim, num_classes=num_classes,
        model_type=cfg.model_type,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    # Get initial parameters
    initial_params = [val.cpu().numpy() for _, val in model.state_dict().items()]
    initial_parameters = ndarrays_to_parameters(initial_params)

    # ── Attack setup ──
    attack_fn_factory = None
    attack_client_ids = []
    if cfg.attack_type != "none" and cfg.attack_ratio > 0:
        n_attack = max(1, int(cfg.num_clients * cfg.attack_ratio))
        attack_client_ids = list(range(n_attack))  # First N clients are malicious

        if cfg.attack_type == "inverse_gradient":
            attack_fn_factory = create_ig_attack(scale=1.0)
        elif cfg.attack_type == "ddos":
            attack_fn_factory = create_ddos_attack()
        else:
            raise ValueError(f"Unknown attack type: {cfg.attack_type}")

        logger.info(f"Attack: {cfg.attack_type}, clients {attack_client_ids}")

    # ── Client function ──
    proximal_mu = cfg.proximal_mu if cfg.strategy.lower() == "fedprox" else 0.0

    def model_fn():
        return create_model(
            dataset=cfg.dataset, hidden_dim=cfg.hidden_dim, num_classes=num_classes,
            model_type=cfg.model_type,
        )

    client_fn = create_client_fn(
        client_loaders=client_loaders,
        model_fn=model_fn,
        device=device,
        local_epochs=cfg.local_epochs,
        local_lr=cfg.local_lr,
        local_momentum=cfg.local_momentum,
        local_weight_decay=cfg.local_weight_decay,
        lr_decay=cfg.lr_decay,
        proximal_mu=proximal_mu,
        attack_fn_factory=attack_fn_factory,
        attack_client_ids=attack_client_ids,
    )

    # ── Logging: TensorBoard + wandb ──
    eval_model = create_model(
        dataset=cfg.dataset, hidden_dim=cfg.hidden_dim, num_classes=num_classes,
        model_type=cfg.model_type,
    )
    tb_log_dir = Path(cfg.output_dir) / "tensorboard_logs" / cfg.experiment_name
    tb_writer = SummaryWriter(log_dir=str(tb_log_dir))

    # Initialize wandb
    wandb_name = f"{cfg.strategy}/{cfg.attack_type}/α={cfg.alpha}/s{cfg.seed}"
    wandb.init(
        project="bcafl-experiments",
        name=wandb_name,
        group=cfg.strategy,
        tags=[cfg.strategy, cfg.dataset, f"alpha_{cfg.alpha}", cfg.attack_type, f"seed_{cfg.seed}"],
        config={
            "strategy": cfg.strategy,
            "dataset": cfg.dataset,
            "alpha": cfg.alpha,
            "num_clients": cfg.num_clients,
            "num_rounds": cfg.num_rounds,
            "clients_per_round": cfg.clients_per_round,
            "local_lr": cfg.local_lr,
            "local_epochs": cfg.local_epochs,
            "local_batch_size": cfg.local_batch_size,
            "lr_decay": cfg.lr_decay,
            "attack_type": cfg.attack_type,
            "attack_ratio": cfg.attack_ratio,
            "seed": cfg.seed,
        },
        reinit=True,
    )
    logger.info(f"wandb run: {wandb.run.get_url()}")

    evaluate_fn = create_evaluate_fn(
        eval_model, test_loader, device, output_dir,
        tb_writer=tb_writer, use_wandb=True,
        patience=cfg.patience, max_loss=cfg.max_loss
    )

    # ── Strategy ──
    strategy = create_strategy(cfg, initial_parameters, evaluate_fn)

    # ── Run Flower simulation ──
    logger.info("Starting Flower simulation...")

    # Allocate GPU to Ray client actors when using CUDA
    gpu_per_client = 0.0
    if "cuda" in str(device):
        n_concurrent = max(1, int(cfg.num_clients * cfg.clients_per_round))
        gpu_per_client = 1.0 / n_concurrent  # Share single GPU among concurrent clients
        logger.info(f"GPU allocation: {gpu_per_client:.2f} GPU per client ({n_concurrent} concurrent)")

    stop_reason = "completed"
    try:
        fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=cfg.num_clients,
            config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1, "num_gpus": gpu_per_client},
        )
    except Exception as e:
        stop_reason = f"error: {str(e)[:200]}"
        logger.error(f"Simulation error: {e}")

    # ── Save final results ──
    elapsed = time.time() - start_time

    final_results = {
        "experiment_name": cfg.experiment_name,
        "strategy": cfg.strategy,
        "dataset": cfg.dataset,
        "alpha": cfg.alpha,
        "num_rounds": cfg.num_rounds,
        "seed": cfg.seed,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed,
        "elapsed_minutes": elapsed / 60,
    }

    # Load metrics to get final accuracy
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)
        if all_metrics:
            final_results["final_accuracy"] = all_metrics[-1]["test_accuracy"]
            final_results["final_loss"] = all_metrics[-1]["test_loss"]
            final_results["best_accuracy"] = max(
                m["test_accuracy"] for m in all_metrics
            )

    # Close wandb run
    wandb.finish()

    # Save strategy-specific diagnostics
    if hasattr(strategy, "get_diagnostics"):
        diag = strategy.get_diagnostics()
        with open(output_dir / "diagnostics.json", "w") as f:
            json.dump(diag, f, indent=2, default=str)

    with open(output_dir / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    logger.info("=" * 60)
    logger.info(f"Experiment complete in {elapsed/60:.1f} minutes")
    logger.info(f"Final accuracy:  {final_results.get('final_accuracy', 'N/A')}")
    logger.info(f"Best accuracy:   {final_results.get('best_accuracy', 'N/A')}")
    logger.info(f"Results saved:   {output_dir}")
    logger.info("=" * 60)

    return final_results


def parse_overrides(override_args: List[str]) -> Dict:
    """Parse key=value override arguments."""
    overrides = {}
    for arg in override_args:
        if "=" not in arg:
            continue
        key, value = arg.split("=", 1)
        # Try to parse as number
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                pass  # keep as string
        overrides[key] = value
    return overrides


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="BCAFL Flower Experiments")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to experiment config YAML"
    )
    parser.add_argument(
        "--override", nargs="*", default=[],
        help="Override config values (key=value)"
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)

    # Apply overrides
    if args.override:
        overrides = parse_overrides(args.override)
        cfg = merge_configs(cfg, overrides)

    setup_logging(cfg.log_level)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
