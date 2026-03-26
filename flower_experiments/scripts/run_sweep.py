"""
Batch experiment runner for BCAFL Flower experiments.

Generates and runs all experiments in the experiment matrix defined in
the implementation plan. Supports:
  - Parallel execution (multiple experiments per GPU)
  - Resume from failures (skips completed experiments)
  - Status tracking with JSON status file
  - Configurable experiment subsets

Usage:
    # Run all main comparison experiments
    python scripts/run_sweep.py --suite main

    # Run alpha sensitivity sweep
    python scripts/run_sweep.py --suite alpha_sweep

    # Run attack robustness sweep
    python scripts/run_sweep.py --suite attack_sweep

    # Run ablation study
    python scripts/run_sweep.py --suite ablation

    # Run everything
    python scripts/run_sweep.py --suite all

    # Dry run (print experiments without running)
    python scripts/run_sweep.py --suite main --dry-run

    # Limit parallelism
    python scripts/run_sweep.py --suite main --max-parallel 2
"""

import argparse
import json
import subprocess
import sys
import time
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.notify import EmailNotifier


# ════════════════════════════════════════════════
# Experiment Matrix Definitions
# ════════════════════════════════════════════════

STRATEGIES = ["bcafl", "fedavg", "fedprox", "fedasync", "kardam", "clustered_sampling", "flame"]
SEEDS = [42, 123, 456]

# Dataset-specific defaults
DATASET_CONFIGS = {
    "cifar10": {"hidden_dim": 512, "num_classes": 10, "in_channels": 3},
    "femnist": {"hidden_dim": 2048, "num_classes": 62, "in_channels": 1},
    "celeba": {"hidden_dim": 512, "num_classes": 2, "in_channels": 3},
}


@dataclass
class ExperimentSpec:
    """Specification for a single experiment."""
    name: str
    strategy: str
    dataset: str
    alpha: float
    num_rounds: int
    num_clients: int
    seed: int
    attack_type: str = "none"
    attack_ratio: float = 0.0
    hidden_dim: int = 512
    num_classes: int = 10
    local_epochs: int = 1
    num_clusters: int = 4
    proximal_mu: float = 0.01
    device: str = "cuda"
    extra_overrides: Optional[Dict[str, Any]] = None

    def to_override_args(self) -> List[str]:
        """Convert to CLI override arguments."""
        args = [
            f"experiment_name={self.name}",
            f"strategy={self.strategy}",
            f"dataset={self.dataset}",
            f"alpha={self.alpha}",
            f"num_rounds={self.num_rounds}",
            f"num_clients={self.num_clients}",
            f"seed={self.seed}",
            f"attack_type={self.attack_type}",
            f"attack_ratio={self.attack_ratio}",
            f"hidden_dim={self.hidden_dim}",
            f"num_classes={self.num_classes}",
            f"local_epochs={self.local_epochs}",
            f"num_clusters={self.num_clusters}",
            f"device={self.device}",
        ]
        if self.strategy == "fedprox":
            args.append(f"proximal_mu={self.proximal_mu}")
        if self.extra_overrides:
            for k, v in self.extra_overrides.items():
                args.append(f"{k}={v}")
        return args


def make_name(dataset: str, strategy: str, attack: str, alpha: float, seed: int, suffix: str = "") -> str:
    """Generate standardized experiment name."""
    atk = "none" if attack == "none" else f"{attack}{int(100*float(suffix or 0))}" if suffix else attack
    if attack != "none" and suffix:
        atk = f"{attack.replace('inverse_gradient','ig')}{suffix}"
    else:
        atk = attack.replace("inverse_gradient", "ig")
    name = f"{dataset}_{strategy}_{atk}_a{alpha}_s{seed}"
    return name


# ════════════════════════════════════════════════
# Suite Generators
# ════════════════════════════════════════════════

def generate_main_comparison() -> List[ExperimentSpec]:
    """Main comparison table (Table 5 in paper). 6 settings × 7 algorithms × 3 seeds = 126 experiments."""
    experiments = []

    settings = [
        # (dataset, alpha, attack_type, attack_ratio, num_rounds)
        ("cifar10", 0.01, "none", 0.0, 500),
        ("femnist", 0.01, "none", 0.0, 500),
        ("celeba", 0.01, "none", 0.0, 500),
        ("cifar10", 0.01, "inverse_gradient", 0.33, 500),
        ("femnist", 0.01, "inverse_gradient", 0.33, 500),
        ("cifar10", 0.01, "ddos", 0.33, 500),
    ]

    for dataset, alpha, atk, atk_ratio, rounds in settings:
        cfg = DATASET_CONFIGS[dataset]
        for strategy in STRATEGIES:
            for seed in SEEDS:
                atk_label = "none" if atk == "none" else f"{atk.replace('inverse_gradient','ig')}{int(atk_ratio*100)}"
                name = f"{dataset}_{strategy}_{atk_label}_a{alpha}_s{seed}"
                experiments.append(ExperimentSpec(
                    name=name,
                    strategy=strategy,
                    dataset=dataset,
                    alpha=alpha,
                    num_rounds=rounds,
                    num_clients=20,
                    seed=seed,
                    attack_type=atk,
                    attack_ratio=atk_ratio,
                    hidden_dim=cfg["hidden_dim"],
                    num_classes=cfg["num_classes"],
                ))
    return experiments


def generate_alpha_sweep() -> List[ExperimentSpec]:
    """Non-IID sensitivity (α sweep). 5 α × 4 strategies × 3 seeds = 60 experiments."""
    experiments = []
    alphas = [0.01, 0.05, 0.1, 0.5, 1.0]
    strategies = ["bcafl", "fedavg", "fedprox", "clustered_sampling"]

    for alpha in alphas:
        for strategy in strategies:
            for seed in SEEDS:
                name = f"cifar10_{strategy}_none_a{alpha}_s{seed}"
                experiments.append(ExperimentSpec(
                    name=name,
                    strategy=strategy,
                    dataset="cifar10",
                    alpha=alpha,
                    num_rounds=500,
                    num_clients=20,
                    seed=seed,
                    hidden_dim=512,
                    num_classes=10,
                ))
    return experiments


def generate_attack_sweep() -> List[ExperimentSpec]:
    """Attack ratio sweep. 5 ratios × 4 strategies × 3 seeds = 60 experiments."""
    experiments = []
    ratios = [0.0, 0.1, 0.2, 0.33, 0.5]
    strategies = ["bcafl", "fedavg", "kardam", "flame"]

    for ratio in ratios:
        for strategy in strategies:
            for seed in SEEDS:
                atk = "none" if ratio == 0 else "inverse_gradient"
                atk_label = "none" if ratio == 0 else f"ig{int(ratio*100)}"
                name = f"cifar10_{strategy}_{atk_label}_a0.01_s{seed}"
                experiments.append(ExperimentSpec(
                    name=name,
                    strategy=strategy,
                    dataset="cifar10",
                    alpha=0.01,
                    num_rounds=500,
                    num_clients=20,
                    seed=seed,
                    attack_type=atk,
                    attack_ratio=ratio,
                    hidden_dim=512,
                    num_classes=10,
                ))
    return experiments


def generate_ablation() -> List[ExperimentSpec]:
    """Ablation study. 4 variants × 2 conditions × 3 seeds = 24 experiments."""
    experiments = []
    conditions = [
        ("none", 0.0),
        ("inverse_gradient", 0.33),
    ]

    for atk, ratio in conditions:
        for seed in SEEDS:
            atk_label = "none" if atk == "none" else f"ig{int(ratio*100)}"

            # Full BCAFL
            experiments.append(ExperimentSpec(
                name=f"cifar10_bcafl_full_{atk_label}_s{seed}",
                strategy="bcafl", dataset="cifar10", alpha=0.01,
                num_rounds=500, num_clients=20, seed=seed,
                attack_type=atk, attack_ratio=ratio,
                hidden_dim=512, num_classes=10,
            ))

            # w/o clustering (num_clusters=1 → all clients in one cluster)
            experiments.append(ExperimentSpec(
                name=f"cifar10_bcafl_nocluster_{atk_label}_s{seed}",
                strategy="bcafl", dataset="cifar10", alpha=0.01,
                num_rounds=500, num_clients=20, seed=seed,
                attack_type=atk, attack_ratio=ratio,
                hidden_dim=512, num_classes=10,
                num_clusters=1,
            ))

            # w/o mutual assessment (fall back to FedAvg-like weighting via clustered_sampling)
            experiments.append(ExperimentSpec(
                name=f"cifar10_clustered_only_{atk_label}_s{seed}",
                strategy="clustered_sampling", dataset="cifar10", alpha=0.01,
                num_rounds=500, num_clients=20, seed=seed,
                attack_type=atk, attack_ratio=ratio,
                hidden_dim=512, num_classes=10,
            ))

            # w/o both (plain FedAvg)
            experiments.append(ExperimentSpec(
                name=f"cifar10_fedavg_ablation_{atk_label}_s{seed}",
                strategy="fedavg", dataset="cifar10", alpha=0.01,
                num_rounds=500, num_clients=20, seed=seed,
                attack_type=atk, attack_ratio=ratio,
                hidden_dim=512, num_classes=10,
            ))
    return experiments


def generate_scalability() -> List[ExperimentSpec]:
    """Peer sampling scalability. 4 peer counts × 3 seeds = 12 experiments."""
    experiments = []
    peer_counts = [3, 5, 10, 0]  # 0 = all peers

    for m in peer_counts:
        for seed in SEEDS:
            experiments.append(ExperimentSpec(
                name=f"cifar10_bcafl_peers{m}_s{seed}",
                strategy="bcafl", dataset="cifar10", alpha=0.01,
                num_rounds=500, num_clients=20, seed=seed,
                hidden_dim=512, num_classes=10,
                extra_overrides={"ma_peers": m},
            ))
    return experiments


SUITES = {
    "main": generate_main_comparison,
    "alpha_sweep": generate_alpha_sweep,
    "attack_sweep": generate_attack_sweep,
    "ablation": generate_ablation,
    "scalability": generate_scalability,
}


def generate_all() -> List[ExperimentSpec]:
    """All experiments combined (deduplicated by name)."""
    seen = {}
    for gen_fn in SUITES.values():
        for exp in gen_fn():
            if exp.name not in seen:
                seen[exp.name] = exp
    return list(seen.values())


# ════════════════════════════════════════════════
# Execution
# ════════════════════════════════════════════════

def get_status(output_dir: str, name: str) -> str:
    """Check experiment status: completed, failed, or pending."""
    result_dir = Path(output_dir) / name
    status_file = result_dir / "final_results.json"
    if status_file.exists():
        try:
            with open(status_file) as f:
                data = json.load(f)
            if "final_accuracy" in data:
                return "completed"
            return "failed"
        except Exception:
            return "failed"
    return "pending"


def run_single_experiment(
    exp: ExperimentSpec,
    base_config: str,
    output_dir: str,
    python_bin: str = "python3",
    run_py: str = "src/run.py",
) -> Dict[str, Any]:
    """Run a single experiment as a subprocess."""
    overrides = exp.to_override_args()
    overrides.append(f"output_dir={output_dir}")

    cmd = [python_bin, run_py, "--config", base_config, "--override"] + overrides

    start = time.time()
    result = {"name": exp.name, "status": "running", "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
        )
        elapsed = time.time() - start

        if proc.returncode == 0:
            result["status"] = "completed"
        else:
            result["status"] = "failed"
            result["error"] = proc.stderr[-2000:] if proc.stderr else "unknown error"

        result["elapsed_seconds"] = elapsed
        result["returncode"] = proc.returncode

    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
        result["elapsed_seconds"] = 7200

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def run_sweep(
    experiments: List[ExperimentSpec],
    base_config: str,
    output_dir: str,
    suite_name: str = "unknown",
    max_parallel: int = 1,
    python_bin: str = "python3",
    run_py: str = "src/run.py",
    dry_run: bool = False,
    retry_failed: bool = False,
    notifier: Optional[EmailNotifier] = None,
    notify_every: int = 10,  # send progress email every N experiments
):
    """Run all experiments in the sweep."""

    # Filter out completed experiments
    pending = []
    skipped = 0
    for exp in experiments:
        status = get_status(output_dir, exp.name)
        if status == "completed" and not retry_failed:
            skipped += 1
            continue
        if status == "failed" and not retry_failed:
            skipped += 1
            continue
        pending.append(exp)

    total = len(experiments)
    print(f"\n{'='*60}")
    print(f"BCAFL Sweep Runner")
    print(f"{'='*60}")
    print(f"Total experiments:    {total}")
    print(f"Skipped (completed):  {skipped}")
    print(f"To run:               {len(pending)}")
    print(f"Max parallel:         {max_parallel}")
    print(f"Output dir:           {output_dir}")
    print(f"Notifications:        {'ON' if notifier and notifier.is_configured else 'OFF'}")
    print(f"{'='*60}\n")

    if dry_run:
        print("DRY RUN — experiments that would be run:")
        for i, exp in enumerate(pending):
            print(f"  [{i+1:3d}] {exp.name}")
        return

    if not pending:
        print("All experiments already completed!")
        return

    sweep_start = time.time()

    # Run experiments
    results = []
    completed = 0
    failed = 0
    done_count = 0

    if max_parallel <= 1:
        # Sequential execution
        for i, exp in enumerate(pending):
            print(f"\n[{i+1}/{len(pending)}] Running: {exp.name}")
            result = run_single_experiment(exp, base_config, output_dir, python_bin, run_py)
            results.append(result)
            done_count += 1

            if result["status"] == "completed":
                completed += 1
                print(f"  ✓ Completed in {result.get('elapsed_seconds', 0):.0f}s")
            else:
                failed += 1
                print(f"  ✗ {result['status']}: {result.get('error', '')[:200]}")
                # Send failure notification immediately
                if notifier and notifier.is_configured:
                    notifier.notify_experiment_failed(
                        experiment_name=exp.name,
                        error_message=result.get("error", "Unknown error"),
                        suite_name=suite_name,
                    )

            # Send periodic progress notification
            if notifier and notifier.is_configured and done_count % notify_every == 0:
                notifier.notify_progress(
                    suite_name=suite_name,
                    current=done_count + skipped,
                    total=total,
                    last_result=result,
                )
    else:
        # Parallel execution
        with ProcessPoolExecutor(max_workers=max_parallel) as executor:
            futures = {}
            for exp in pending:
                future = executor.submit(
                    run_single_experiment, exp, base_config, output_dir, python_bin, run_py
                )
                futures[future] = exp

            for future in as_completed(futures):
                exp = futures[future]
                result = future.result()
                results.append(result)
                done_count += 1

                if result["status"] == "completed":
                    completed += 1
                    print(f"  ✓ {exp.name} ({result.get('elapsed_seconds', 0):.0f}s)")
                else:
                    failed += 1
                    print(f"  ✗ {exp.name}: {result['status']}")
                    if notifier and notifier.is_configured:
                        notifier.notify_experiment_failed(
                            experiment_name=exp.name,
                            error_message=result.get("error", "Unknown error"),
                            suite_name=suite_name,
                        )

                if notifier and notifier.is_configured and done_count % notify_every == 0:
                    notifier.notify_progress(
                        suite_name=suite_name,
                        current=done_count + skipped,
                        total=total,
                        last_result=result,
                    )

    sweep_elapsed = (time.time() - sweep_start) / 60

    # Save sweep summary
    summary_path = Path(output_dir) / "sweep_summary.json"
    summary = {
        "suite": suite_name,
        "total": total,
        "completed": completed + skipped,
        "failed": failed,
        "skipped": skipped,
        "elapsed_minutes": sweep_elapsed,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Sweep complete: {completed} succeeded, {failed} failed, {skipped} skipped")
    print(f"Elapsed: {sweep_elapsed:.1f} min")
    print(f"Summary saved: {summary_path}")
    print(f"{'='*60}")

    # Send final suite completion notification
    if notifier and notifier.is_configured:
        # Build results summary string
        results_text = ""
        for r in results[-10:]:  # last 10 results
            status_icon = "✓" if r["status"] == "completed" else "✗"
            results_text += f"  {status_icon} {r['name']} ({r.get('elapsed_seconds', 0):.0f}s)\n"
        if len(results) > 10:
            results_text = f"  ... (showing last 10 of {len(results)})\n" + results_text

        notifier.notify_suite_complete(
            suite_name=suite_name,
            total=total,
            completed=completed + skipped,
            failed=failed,
            elapsed_minutes=sweep_elapsed,
            results_summary=results_text,
        )


def main():
    parser = argparse.ArgumentParser(description="BCAFL Batch Experiment Runner")
    parser.add_argument(
        "--suite", type=str, required=True,
        choices=list(SUITES.keys()) + ["all"],
        help="Experiment suite to run"
    )
    parser.add_argument(
        "--base-config", type=str, default="configs/base.yaml",
        help="Base config YAML file"
    )
    parser.add_argument(
        "--output-dir", type=str, default="./results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--max-parallel", type=int, default=1,
        help="Maximum number of parallel experiments"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print experiments without running"
    )
    parser.add_argument(
        "--retry-failed", action="store_true",
        help="Retry failed experiments"
    )
    parser.add_argument(
        "--python", type=str, default="python3",
        help="Python executable"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Override device (cuda/cpu)"
    )
    parser.add_argument(
        "--notify", type=str, default="",
        help="Path to email notification config JSON (enables notifications)"
    )
    parser.add_argument(
        "--notify-every", type=int, default=10,
        help="Send progress email every N experiments (default: 10)"
    )
    args = parser.parse_args()

    # Setup notifier
    notifier = None
    if args.notify:
        notifier = EmailNotifier(config_path=args.notify)
        if notifier.is_configured:
            print(f"📧 Notifications enabled: {notifier.recipient}")
        else:
            print("⚠️  Notification config incomplete, notifications disabled")
            notifier = None

    # Generate experiments
    if args.suite == "all":
        experiments = generate_all()
    else:
        experiments = SUITES[args.suite]()

    # Override device
    for exp in experiments:
        exp.device = args.device

    # Run
    run_sweep(
        experiments=experiments,
        base_config=args.base_config,
        output_dir=args.output_dir,
        suite_name=args.suite,
        max_parallel=args.max_parallel,
        python_bin=args.python,
        dry_run=args.dry_run,
        retry_failed=args.retry_failed,
        notifier=notifier,
        notify_every=args.notify_every,
    )


if __name__ == "__main__":
    main()
