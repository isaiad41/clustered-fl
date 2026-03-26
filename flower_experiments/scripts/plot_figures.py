"""
Paper figure generator for BCAFL experiments.

Generates publication-quality figures matching the paper's experiment section.
All figures are saved as PDF (vector) for LaTeX inclusion.

Usage:
    # Generate all figures from results
    python scripts/plot_figures.py --results-dir ./results --output-dir ./figures

    # Generate specific figure
    python scripts/plot_figures.py --results-dir ./results --figure convergence

    # List available figures
    python scripts/plot_figures.py --list

Figures:
    1. convergence     - Accuracy vs. round for all methods (Fig. 3)
    2. attack_bar      - Accuracy under attacks (bar chart)
    3. ablation        - BCAFL component ablation
    4. alpha_sweep     - Performance vs. non-IID degree α
    5. attack_ratio    - Performance vs. Byzantine ratio
    6. peer_sampling   - Accuracy/time trade-off for peer count
    7. main_table      - Console table for Table 5
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np

# Defer matplotlib import to avoid issues on headless systems
def _import_plt():
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    return plt, mticker


# ════════════════════════════════════════════════
# Style Configuration
# ════════════════════════════════════════════════

# Paper-consistent colors and markers
STRATEGY_STYLE = {
    "bcafl":              {"color": "#E63946", "marker": "s", "label": "BCAFL (Ours)", "linewidth": 2.5, "zorder": 10},
    "fedavg":             {"color": "#457B9D", "marker": "o", "label": "FedAvg",       "linewidth": 1.5, "zorder": 5},
    "fedprox":            {"color": "#2A9D8F", "marker": "^", "label": "FedProx",      "linewidth": 1.5, "zorder": 5},
    "fedasync":           {"color": "#E9C46A", "marker": "D", "label": "FedAsync",     "linewidth": 1.5, "zorder": 5},
    "kardam":             {"color": "#F4A261", "marker": "v", "label": "Kardam",       "linewidth": 1.5, "zorder": 5},
    "clustered_sampling": {"color": "#264653", "marker": "P", "label": "CFL",          "linewidth": 1.5, "zorder": 5},
    "flame":              {"color": "#A8DADC", "marker": "X", "label": "FLAME",        "linewidth": 1.5, "zorder": 5},
}

ABLATION_STYLE = {
    "bcafl_full":      {"color": "#E63946", "label": "BCAFL (Full)"},
    "bcafl_nocluster": {"color": "#F4A261", "label": "w/o Clustering"},
    "clustered_only":  {"color": "#2A9D8F", "label": "w/o MA"},
    "fedavg_ablation": {"color": "#457B9D", "label": "w/o Both (FedAvg)"},
}

DATASET_LABEL = {
    "cifar10": "CIFAR-10",
    "femnist": "FEMNIST",
    "celeba": "CelebA",
}


def apply_paper_style(plt):
    """Apply publication-quality style settings."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
    })


# ════════════════════════════════════════════════
# Data Loading
# ════════════════════════════════════════════════

def load_all_results(results_dir: str) -> List[Dict]:
    """Load all experiment results with per-round metrics."""
    results = []
    results_path = Path(results_dir)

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

            entry = {
                "name": exp_dir.name,
                "strategy": final.get("strategy", ""),
                "dataset": final.get("dataset", ""),
                "alpha": final.get("alpha", 0.01),
                "seed": final.get("seed", 42),
                "num_rounds": final.get("num_rounds", 0),
                "final_accuracy": final.get("final_accuracy"),
                "best_accuracy": final.get("best_accuracy"),
                "elapsed_minutes": final.get("elapsed_minutes"),
            }

            # Parse attack info from name
            name = exp_dir.name
            if "ig" in name:
                import re
                match = re.search(r"ig(\d+)", name)
                entry["attack"] = "ig"
                entry["attack_ratio"] = int(match.group(1)) / 100 if match else 0.33
            elif "ddos" in name:
                entry["attack"] = "ddos"
                entry["attack_ratio"] = 0.33
            else:
                entry["attack"] = "none"
                entry["attack_ratio"] = 0.0

            # Parse special variants for ablation
            if "nocluster" in name:
                entry["variant"] = "bcafl_nocluster"
            elif "clustered_only" in name:
                entry["variant"] = "clustered_only"
            elif "fedavg_ablation" in name:
                entry["variant"] = "fedavg_ablation"
            elif "full" in name and "bcafl" in name:
                entry["variant"] = "bcafl_full"
            else:
                entry["variant"] = entry["strategy"]

            # Parse peers for scalability
            import re
            peers_match = re.search(r"peers(\d+)", name)
            if peers_match:
                entry["ma_peers"] = int(peers_match.group(1))

            # Load per-round metrics
            if metrics_path.exists():
                with open(metrics_path) as f:
                    metrics = json.load(f)
                entry["round_accuracies"] = [m["test_accuracy"] for m in metrics]
                entry["round_losses"] = [m["test_loss"] for m in metrics]

            results.append(entry)

        except Exception as e:
            print(f"Warning: {exp_dir.name}: {e}")

    return results


def group_and_average(results: List[Dict], group_keys: List[str], value_key: str = "round_accuracies"):
    """Group results by keys and compute mean ± std across seeds."""
    groups = defaultdict(list)
    for r in results:
        key = tuple(r.get(k, "") for k in group_keys)
        val = r.get(value_key)
        if val is not None:
            groups[key].append(val)

    averaged = {}
    for key, values in groups.items():
        if isinstance(values[0], list):
            # Per-round data — align lengths
            min_len = min(len(v) for v in values)
            trimmed = [v[:min_len] for v in values]
            arr = np.array(trimmed)
            averaged[key] = {
                "mean": arr.mean(axis=0),
                "std": arr.std(axis=0),
                "n_seeds": len(values),
            }
        else:
            arr = np.array(values)
            averaged[key] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "n_seeds": len(values),
            }

    return averaged


# ════════════════════════════════════════════════
# Figure Generators
# ════════════════════════════════════════════════

def plot_convergence(results: List[Dict], output_dir: str, dataset: str = "cifar10", attack: str = "none"):
    """
    Fig 1: Convergence curves — accuracy vs. round for all strategies.
    One subplot per dataset or attack condition.
    """
    plt, mticker = _import_plt()
    apply_paper_style(plt)

    # Filter
    filtered = [r for r in results if r["dataset"] == dataset and r["attack"] == attack and "round_accuracies" in r]
    if not filtered:
        print(f"  No data for convergence: {dataset}, attack={attack}")
        return

    # Group by strategy, average across seeds
    grouped = group_and_average(filtered, ["strategy"], "round_accuracies")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))

    for (strategy,), data in sorted(grouped.items()):
        style = STRATEGY_STYLE.get(strategy, {"color": "gray", "marker": ".", "label": strategy, "linewidth": 1, "zorder": 1})
        rounds = np.arange(len(data["mean"]))
        ax.plot(rounds, data["mean"] * 100, color=style["color"], marker=style["marker"],
                label=style["label"], linewidth=style["linewidth"], markevery=max(1, len(rounds)//10),
                zorder=style.get("zorder", 1))
        ax.fill_between(rounds, (data["mean"] - data["std"]) * 100, (data["mean"] + data["std"]) * 100,
                        alpha=0.15, color=style["color"])

    atk_label = "" if attack == "none" else f" (under {attack.upper()} attack)"
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(f"{DATASET_LABEL.get(dataset, dataset)}{atk_label}")
    ax.legend(loc="lower right", framealpha=0.9, ncol=2)
    ax.set_xlim(0, None)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))

    suffix = f"_{attack}" if attack != "none" else ""
    path = Path(output_dir) / f"convergence_{dataset}{suffix}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_attack_bar(results: List[Dict], output_dir: str, dataset: str = "cifar10"):
    """
    Fig 2: Bar chart comparing accuracy under no-attack vs. attack.
    Groups by strategy, bars for each attack condition.
    """
    plt, _ = _import_plt()
    apply_paper_style(plt)

    conditions = [
        ("none", "No Attack"),
        ("ig", "IG Poisoning (33%)"),
        ("ddos", "DDoS (33%)"),
    ]

    strategies_ordered = ["bcafl", "fedavg", "fedprox", "fedasync", "kardam", "clustered_sampling", "flame"]

    # Collect data
    data = {}
    for r in results:
        if r["dataset"] != dataset or r.get("final_accuracy") is None:
            continue
        if r.get("variant") and r["variant"] != r["strategy"]:
            continue  # skip ablation variants
        key = (r["strategy"], r["attack"])
        if key not in data:
            data[key] = []
        data[key].append(r["final_accuracy"])

    if not data:
        print(f"  No data for attack_bar: {dataset}")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    x = np.arange(len(strategies_ordered))
    width = 0.25
    hatches = ["", "//", "\\\\"]

    for i, (atk, label) in enumerate(conditions):
        means = []
        stds = []
        for strat in strategies_ordered:
            vals = data.get((strat, atk), [])
            if vals:
                means.append(np.mean(vals) * 100)
                stds.append(np.std(vals) * 100)
            else:
                means.append(0)
                stds.append(0)

        bars = ax.bar(x + i * width, means, width, yerr=stds,
                      label=label, capsize=3, hatch=hatches[i], alpha=0.85,
                      edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Strategy")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(f"Performance Under Attacks — {DATASET_LABEL.get(dataset, dataset)}")
    ax.set_xticks(x + width)
    ax.set_xticklabels([STRATEGY_STYLE.get(s, {"label": s})["label"] for s in strategies_ordered],
                       rotation=15, ha="right")
    ax.legend(loc="upper right")
    ax.set_ylim(0, None)

    path = Path(output_dir) / f"attack_bar_{dataset}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_ablation(results: List[Dict], output_dir: str):
    """
    Fig 3: Ablation study — grouped bar chart.
    Compares BCAFL full vs. w/o clustering vs. w/o MA vs. FedAvg.
    """
    plt, _ = _import_plt()
    apply_paper_style(plt)

    conditions = [("none", "Benign"), ("ig", "IG Poisoning (33%)")]
    variants_ordered = ["bcafl_full", "bcafl_nocluster", "clustered_only", "fedavg_ablation"]

    data = {}
    for r in results:
        if r.get("variant") not in variants_ordered:
            continue
        if r.get("final_accuracy") is None:
            continue
        key = (r["variant"], r["attack"])
        if key not in data:
            data[key] = []
        data[key].append(r["final_accuracy"])

    if not data:
        print("  No data for ablation")
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    x = np.arange(len(variants_ordered))
    width = 0.35

    for i, (atk, label) in enumerate(conditions):
        means = []
        stds = []
        for var in variants_ordered:
            vals = data.get((var, atk), [])
            means.append(np.mean(vals) * 100 if vals else 0)
            stds.append(np.std(vals) * 100 if vals else 0)

        ax.bar(x + i * width, means, width, yerr=stds, label=label,
               capsize=3, alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Model Variant")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Ablation Study — CIFAR-10 (α=0.01)")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([ABLATION_STYLE.get(v, {"label": v})["label"] for v in variants_ordered],
                       rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, None)

    path = Path(output_dir) / "ablation.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_alpha_sweep(results: List[Dict], output_dir: str):
    """
    Fig 4: Line chart — accuracy vs. α for selected strategies.
    """
    plt, _ = _import_plt()
    apply_paper_style(plt)

    strategies = ["bcafl", "fedavg", "fedprox", "clustered_sampling"]

    # Group by (strategy, alpha)
    data = defaultdict(list)
    for r in results:
        if r["dataset"] != "cifar10" or r["attack"] != "none":
            continue
        if r["strategy"] not in strategies:
            continue
        if r.get("final_accuracy") is None:
            continue
        data[(r["strategy"], r["alpha"])].append(r["final_accuracy"])

    if not data:
        print("  No data for alpha_sweep")
        return

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))

    # Collect all alphas
    all_alphas = sorted(set(a for _, a in data.keys()))

    for strategy in strategies:
        style = STRATEGY_STYLE.get(strategy, {"color": "gray", "marker": ".", "label": strategy})
        alphas = []
        means = []
        stds = []
        for a in all_alphas:
            vals = data.get((strategy, a), [])
            if vals:
                alphas.append(a)
                means.append(np.mean(vals) * 100)
                stds.append(np.std(vals) * 100)

        if alphas:
            ax.errorbar(alphas, means, yerr=stds, color=style["color"],
                       marker=style["marker"], label=style["label"],
                       linewidth=style.get("linewidth", 1.5), capsize=4)

    ax.set_xlabel("Non-IID Concentration α (lower = more heterogeneous)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Impact of Data Heterogeneity — CIFAR-10")
    ax.set_xscale("log")
    ax.legend(loc="lower right")

    path = Path(output_dir) / "alpha_sweep.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_attack_ratio(results: List[Dict], output_dir: str):
    """
    Fig 5: Line chart — accuracy vs. Byzantine ratio.
    """
    plt, _ = _import_plt()
    apply_paper_style(plt)

    strategies = ["bcafl", "fedavg", "kardam", "flame"]

    data = defaultdict(list)
    for r in results:
        if r["dataset"] != "cifar10":
            continue
        if r["strategy"] not in strategies:
            continue
        if r.get("final_accuracy") is None:
            continue
        ratio = r.get("attack_ratio", 0.0)
        data[(r["strategy"], ratio)].append(r["final_accuracy"])

    if not data:
        print("  No data for attack_ratio")
        return

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))

    all_ratios = sorted(set(r for _, r in data.keys()))

    for strategy in strategies:
        style = STRATEGY_STYLE.get(strategy, {"color": "gray", "marker": ".", "label": strategy})
        ratios = []
        means = []
        stds = []
        for ratio in all_ratios:
            vals = data.get((strategy, ratio), [])
            if vals:
                ratios.append(ratio * 100)
                means.append(np.mean(vals) * 100)
                stds.append(np.std(vals) * 100)

        if ratios:
            ax.errorbar(ratios, means, yerr=stds, color=style["color"],
                       marker=style["marker"], label=style["label"],
                       linewidth=style.get("linewidth", 1.5), capsize=4)

    ax.set_xlabel("Byzantine Client Ratio (%)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Robustness Under Increasing Attack Ratio — CIFAR-10")
    ax.legend(loc="upper right")

    path = Path(output_dir) / "attack_ratio.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_peer_sampling(results: List[Dict], output_dir: str):
    """
    Fig 6: Accuracy vs. peer count for BCAFL.
    """
    plt, _ = _import_plt()
    apply_paper_style(plt)

    data = defaultdict(list)
    time_data = defaultdict(list)
    for r in results:
        if "ma_peers" not in r:
            continue
        if r.get("final_accuracy") is None:
            continue
        m = r["ma_peers"]
        data[m].append(r["final_accuracy"])
        if r.get("elapsed_minutes"):
            time_data[m].append(r["elapsed_minutes"])

    if not data:
        print("  No data for peer_sampling")
        return

    fig, ax1 = plt.subplots(1, 1, figsize=(6, 4))

    peers = sorted(data.keys())
    acc_means = [np.mean(data[m]) * 100 for m in peers]
    acc_stds = [np.std(data[m]) * 100 for m in peers]
    peer_labels = [str(m) if m > 0 else "All" for m in peers]

    ax1.errorbar(range(len(peers)), acc_means, yerr=acc_stds,
                color="#E63946", marker="s", linewidth=2, capsize=5, label="Accuracy")
    ax1.set_xlabel("Number of MA Peers (m)")
    ax1.set_ylabel("Test Accuracy (%)", color="#E63946")
    ax1.set_xticks(range(len(peers)))
    ax1.set_xticklabels(peer_labels)

    # Secondary axis for time if available
    if time_data:
        ax2 = ax1.twinx()
        time_means = [np.mean(time_data[m]) for m in peers]
        ax2.bar(range(len(peers)), time_means, alpha=0.3, color="#457B9D", label="Time")
        ax2.set_ylabel("Training Time (min)", color="#457B9D")

    ax1.set_title("Peer Sampling Scalability — BCAFL on CIFAR-10")

    path = Path(output_dir) / "peer_sampling.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def print_main_table(results: List[Dict]):
    """
    Table 5: Main comparison table printed to console (LaTeX-friendly).
    """
    strategies = ["bcafl", "fedavg", "fedprox", "fedasync", "kardam", "clustered_sampling", "flame"]
    datasets = ["cifar10", "femnist", "celeba"]
    attacks = ["none", "ig"]

    # Collect: (strategy, dataset, attack) -> [accuracies]
    data = defaultdict(list)
    for r in results:
        if r.get("final_accuracy") is None:
            continue
        if r.get("variant") and r["variant"] != r["strategy"]:
            continue
        data[(r["strategy"], r["dataset"], r["attack"])].append(r["final_accuracy"])

    print("\n" + "=" * 100)
    print("TABLE 5: Main Comparison (Accuracy %)")
    print("=" * 100)

    header = f"{'Strategy':<20}"
    for ds in datasets:
        for atk in attacks:
            label = f"{DATASET_LABEL.get(ds, ds)}" + ("" if atk == "none" else f" +{atk.upper()}")
            header += f" {label:>14}"
    print(header)
    print("-" * 100)

    for strat in strategies:
        label = STRATEGY_STYLE.get(strat, {"label": strat})["label"]
        row = f"{label:<20}"
        for ds in datasets:
            for atk in attacks:
                vals = data.get((strat, ds, atk), [])
                if vals:
                    mean = np.mean(vals) * 100
                    std = np.std(vals) * 100
                    cell = f"{mean:.1f}±{std:.1f}"
                else:
                    cell = "—"
                row += f" {cell:>14}"
        print(row)

    print("=" * 100)

    # Also print LaTeX format
    print("\n% LaTeX table rows:")
    for strat in strategies:
        label = STRATEGY_STYLE.get(strat, {"label": strat})["label"]
        if strat == "bcafl":
            row = f"\\textbf{{{label}}}"
        else:
            row = label
        for ds in datasets:
            for atk in attacks:
                vals = data.get((strat, ds, atk), [])
                if vals:
                    mean = np.mean(vals) * 100
                    std = np.std(vals) * 100
                    if strat == "bcafl":
                        cell = f"\\textbf{{{mean:.1f}}}±{std:.1f}"
                    else:
                        cell = f"{mean:.1f}±{std:.1f}"
                else:
                    cell = "—"
                row += f" & {cell}"
        row += " \\\\"
        print(row)


# ════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════

FIGURE_GENERATORS = {
    "convergence": lambda r, o: [
        plot_convergence(r, o, "cifar10", "none"),
        plot_convergence(r, o, "femnist", "none"),
        plot_convergence(r, o, "cifar10", "ig"),
    ],
    "attack_bar": lambda r, o: plot_attack_bar(r, o, "cifar10"),
    "ablation": lambda r, o: plot_ablation(r, o),
    "alpha_sweep": lambda r, o: plot_alpha_sweep(r, o),
    "attack_ratio": lambda r, o: plot_attack_ratio(r, o),
    "peer_sampling": lambda r, o: plot_peer_sampling(r, o),
    "main_table": lambda r, o: print_main_table(r),
}


def main():
    parser = argparse.ArgumentParser(description="BCAFL Paper Figure Generator")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--output-dir", type=str, default="./figures")
    parser.add_argument("--figure", type=str, default="all",
                       choices=list(FIGURE_GENERATORS.keys()) + ["all"])
    parser.add_argument("--list", action="store_true", help="List available figures")
    args = parser.parse_args()

    if args.list:
        print("Available figures:")
        for name in FIGURE_GENERATORS:
            print(f"  {name}")
        return

    # Load results
    results = load_all_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        print("Run experiments first: python scripts/run_sweep.py --suite main")
        return

    print(f"Loaded {len(results)} experiment results")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate figures
    if args.figure == "all":
        for name, gen_fn in FIGURE_GENERATORS.items():
            print(f"\nGenerating: {name}")
            try:
                gen_fn(results, str(output_dir))
            except Exception as e:
                print(f"  Error: {e}")
    else:
        print(f"\nGenerating: {args.figure}")
        FIGURE_GENERATORS[args.figure](results, str(output_dir))

    print(f"\nDone. Figures saved to: {output_dir}/")


if __name__ == "__main__":
    main()
