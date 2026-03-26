"""
Collect and aggregate results from experiment runs.

Scans the results directory for completed experiments and produces
a consolidated CSV/JSON summary for analysis and plotting.

Usage:
    python scripts/collect_results.py --results-dir ./results --output summary.csv
"""

import argparse
import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
import re


def parse_experiment_name(name: str) -> Dict[str, str]:
    """
    Parse standardized experiment name into components.

    Format: {dataset}_{strategy}_{attack}_{alpha}_{seed}
    Example: cifar10_bcafl_none_a0.01_s42
    """
    parts = name.split("_")
    result = {
        "experiment_name": name,
        "dataset": "",
        "strategy": "",
        "attack": "",
        "alpha": "",
        "seed": "",
    }

    # Extract seed (last part, starts with 's')
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith("s") and parts[i][1:].isdigit():
            result["seed"] = parts[i][1:]
            break

    # Extract alpha (second to last that starts with 'a')
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith("a") and not parts[i].startswith("ab"):
            try:
                float(parts[i][1:])
                result["alpha"] = parts[i][1:]
                break
            except ValueError:
                continue

    # Dataset is first part
    result["dataset"] = parts[0] if parts else ""

    # Strategy and attack are in the middle — heuristic parsing
    # Known strategies
    known_strategies = ["bcafl", "fedavg", "fedprox", "fedasync", "kardam",
                       "clustered", "flame"]

    for strat in known_strategies:
        if strat in name:
            if strat == "clustered":
                # Could be "clustered_sampling" or "clustered_only"
                if "clustered_sampling" in name:
                    result["strategy"] = "clustered_sampling"
                elif "clustered_only" in name:
                    result["strategy"] = "clustered_only"
                else:
                    result["strategy"] = "clustered_sampling"
            else:
                result["strategy"] = strat
            break

    # Attack
    if "ig33" in name or "ig10" in name or "ig20" in name or "ig50" in name:
        match = re.search(r"ig(\d+)", name)
        if match:
            result["attack"] = f"ig_{match.group(1)}%"
    elif "ddos" in name:
        result["attack"] = "ddos"
    else:
        result["attack"] = "none"

    return result


def collect_results(results_dir: str) -> List[Dict[str, Any]]:
    """Scan results directory and collect all experiment results."""
    results = []
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return results

    for exp_dir in sorted(results_path.iterdir()):
        if not exp_dir.is_dir():
            continue

        final_path = exp_dir / "final_results.json"
        metrics_path = exp_dir / "metrics.json"

        if not final_path.exists():
            continue

        try:
            with open(final_path) as f:
                final = json.load(f)

            # Parse experiment name
            parsed = parse_experiment_name(exp_dir.name)

            entry = {
                **parsed,
                "final_accuracy": final.get("final_accuracy", None),
                "final_loss": final.get("final_loss", None),
                "best_accuracy": final.get("best_accuracy", None),
                "elapsed_minutes": final.get("elapsed_minutes", None),
                "num_rounds": final.get("num_rounds", None),
            }

            # Load per-round metrics if available
            if metrics_path.exists():
                with open(metrics_path) as f:
                    metrics = json.load(f)
                if metrics:
                    # Extract convergence data
                    accuracies = [m["test_accuracy"] for m in metrics]
                    entry["round_accuracies"] = accuracies
                    entry["num_recorded_rounds"] = len(accuracies)

                    # Find round where accuracy first exceeds thresholds
                    for threshold in [0.2, 0.3, 0.4, 0.5]:
                        rounds_to = None
                        for r, acc in enumerate(accuracies):
                            if acc >= threshold:
                                rounds_to = r
                                break
                        entry[f"rounds_to_{int(threshold*100)}pct"] = rounds_to

            results.append(entry)

        except Exception as e:
            print(f"Warning: Failed to read {exp_dir.name}: {e}")

    return results


def save_csv(results: List[Dict], output_path: str):
    """Save results as CSV (without per-round data)."""
    if not results:
        print("No results to save")
        return

    # Exclude list fields from CSV
    csv_fields = [k for k in results[0].keys()
                  if not isinstance(results[0].get(k), list)]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"CSV saved: {output_path} ({len(results)} experiments)")


def save_json(results: List[Dict], output_path: str):
    """Save full results as JSON (including per-round data)."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"JSON saved: {output_path} ({len(results)} experiments)")


def print_summary_table(results: List[Dict]):
    """Print a summary table to console."""
    if not results:
        print("No results available")
        return

    # Group by (dataset, strategy, attack) and average over seeds
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r["dataset"], r["strategy"], r["attack"])
        if r.get("final_accuracy") is not None:
            groups[key].append(r["final_accuracy"])

    print(f"\n{'Dataset':<10} {'Strategy':<20} {'Attack':<10} {'Acc (mean±std)':<18} {'N'}")
    print("-" * 70)
    for (dataset, strategy, attack), accs in sorted(groups.items()):
        import numpy as np
        mean = np.mean(accs)
        std = np.std(accs)
        print(f"{dataset:<10} {strategy:<20} {attack:<10} {mean:.4f}±{std:.4f}      {len(accs)}")


def main():
    parser = argparse.ArgumentParser(description="Collect BCAFL experiment results")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--output", type=str, default="results_summary")
    parser.add_argument("--format", type=str, choices=["csv", "json", "both"], default="both")
    args = parser.parse_args()

    results = collect_results(args.results_dir)

    if not results:
        print("No completed experiments found.")
        return

    print(f"\nCollected {len(results)} experiment results")
    print_summary_table(results)

    # Save
    if args.format in ("csv", "both"):
        save_csv(results, f"{args.output}.csv")
    if args.format in ("json", "both"):
        save_json(results, f"{args.output}.json")


if __name__ == "__main__":
    main()
