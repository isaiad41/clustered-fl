#!/usr/bin/env python3
"""
NIPS-Quality Visualization and Analysis for PE-FL Experiments

Generates publication-ready figures for federated learning experiments
comparing MA, PE, Hybrid, and other Non-IID aggregation methods.
"""

import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from matplotlib import rcParams

# Set publication-quality defaults
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['axes.titlesize'] = 12
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['legend.fontsize'] = 9
rcParams['figure.titlesize'] = 12
rcParams['pdf.fonttype'] = 42  # TrueType fonts
rcParams['ps.fonttype'] = 42

# Color palette (colorblind-friendly)
COLORS = {
    'FedAvg': '#E69F00',  # Orange
    'MA': '#56B4E9',      # Sky blue
    'PE': '#009E73',      # Green
    'Hybrid': '#D55E00',  # Vermillion
    'FedProx': '#CC79A7',  # Pink
    'Ditto': '#0072B2',   # Blue
}

def extract_training_curves(log_path, algorithm_name):
    """Extract round-by-round metrics from log file"""
    if not os.path.exists(log_path):
        return None

    rounds = []
    test_acc = []
    test_loss = []
    val_acc = []
    val_loss = []

    with open(log_path, 'r') as f:
        content = f.read()

    # Extract all Results_weighted_avg entries
    pattern = r"'Round': (\d+).*?'Results_weighted_avg':.*?'test_acc': np\.float64\(([0-9.]+)\).*?'test_avg_loss': np\.float64\(([0-9.]+)\).*?'val_acc': np\.float64\(([0-9.]+)\).*?'val_avg_loss': np\.float64\(([0-9.]+)\)"

    matches = re.finditer(pattern, content, re.DOTALL)

    for match in matches:
        rounds.append(int(match.group(1)))
        test_acc.append(float(match.group(2)))
        test_loss.append(float(match.group(3)))
        val_acc.append(float(match.group(4)))
        val_loss.append(float(match.group(5)))

    if not rounds:
        return None

    return {
        'algorithm': algorithm_name,
        'rounds': np.array(rounds),
        'test_acc': np.array(test_acc),
        'test_loss': np.array(test_loss),
        'val_acc': np.array(val_acc),
        'val_loss': np.array(val_loss),
    }

def plot_convergence_curves(curves_data, output_dir, metric='test_acc'):
    """
    Figure 1: Convergence curves comparing all algorithms
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    for data in curves_data:
        if data is None:
            continue

        algo = data['algorithm']
        color = COLORS.get(algo, '#333333')

        ax.plot(data['rounds'], data[metric],
                label=algo, color=color, linewidth=2, alpha=0.9)

    ax.set_xlabel('Communication Round')
    ax.set_ylabel('Test Accuracy' if 'acc' in metric else 'Test Loss')
    ax.set_title('Convergence Comparison on Non-IID FEMNIST')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([0.4, 1.0] if 'acc' in metric else [0, 2.0])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'convergence_{metric}.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'convergence_{metric}.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Generated convergence plot: {metric}")

def plot_final_performance_bar(curves_data, output_dir):
    """
    Figure 2: Bar chart of final performance
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    algorithms = []
    final_test_acc = []
    final_val_acc = []
    colors_list = []

    for data in curves_data:
        if data is None or len(data['test_acc']) == 0:
            continue

        algorithms.append(data['algorithm'])
        final_test_acc.append(data['test_acc'][-1])
        final_val_acc.append(data['val_acc'][-1])
        colors_list.append(COLORS.get(data['algorithm'], '#333333'))

    x = np.arange(len(algorithms))
    width = 0.6

    # Test accuracy
    bars1 = ax1.bar(x, final_test_acc, width, color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Final Test Performance')
    ax1.set_xticks(x)
    ax1.set_xticklabels(algorithms, rotation=45, ha='right')
    ax1.set_ylim([0.8, 0.95])
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=8)

    # Validation accuracy
    bars2 = ax2.bar(x, final_val_acc, width, color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Validation Accuracy')
    ax2.set_title('Final Validation Performance')
    ax2.set_xticks(x)
    ax2.set_xticklabels(algorithms, rotation=45, ha='right')
    ax2.set_ylim([0.75, 0.95])
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'final_performance_bars.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'final_performance_bars.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print("✓ Generated final performance bar chart")

def plot_convergence_speed(curves_data, output_dir, threshold=0.85):
    """
    Figure 3: Convergence speed comparison (rounds to reach threshold)
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    algorithms = []
    rounds_to_threshold = []
    colors_list = []

    for data in curves_data:
        if data is None:
            continue

        # Find first round where test_acc >= threshold
        idx = np.where(data['test_acc'] >= threshold)[0]
        if len(idx) > 0:
            rounds = idx[0] + 1  # +1 because rounds start at 1
            algorithms.append(data['algorithm'])
            rounds_to_threshold.append(rounds)
            colors_list.append(COLORS.get(data['algorithm'], '#333333'))

    x = np.arange(len(algorithms))
    bars = ax.barh(x, rounds_to_threshold, color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.2)

    ax.set_yticks(x)
    ax.set_yticklabels(algorithms)
    ax.set_xlabel('Rounds to Reach 85% Test Accuracy')
    ax.set_title('Convergence Speed Comparison')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')

    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f' {int(width)}',
                ha='left', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'convergence_speed.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'convergence_speed.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print("✓ Generated convergence speed comparison")

def perform_statistical_tests(curves_data, output_path):
    """
    Perform pairwise statistical significance tests
    """
    results = {}

    # Get final accuracies
    final_accs = {}
    for data in curves_data:
        if data is None or len(data['test_acc']) == 0:
            continue
        final_accs[data['algorithm']] = data['test_acc'][-10:]  # Last 10 rounds

    # Pairwise t-tests
    algorithms = list(final_accs.keys())
    p_values = {}

    for i, algo1 in enumerate(algorithms):
        for algo2 in algorithms[i+1:]:
            t_stat, p_val = stats.ttest_ind(final_accs[algo1], final_accs[algo2])
            p_values[f"{algo1} vs {algo2}"] = {
                't_statistic': float(t_stat),
                'p_value': float(p_val),
                'significant': p_val < 0.05
            }

    # Write results
    with open(output_path, 'w') as f:
        f.write("# Statistical Significance Tests\n\n")
        f.write("## Pairwise t-tests (last 10 rounds)\n\n")
        for comparison, result in p_values.items():
            sig_mark = "**" if result['significant'] else ""
            f.write(f"- {sig_mark}{comparison}{sig_mark}: p={result['p_value']:.4f}\n")

    print(f"✓ Generated statistical tests: {output_path}")

    return p_values

def export_metrics_table(curves_data, output_path):
    """
    Export comprehensive metrics table for paper
    """
    with open(output_path, 'w') as f:
        f.write("# Comprehensive Metrics Table\n\n")
        f.write("| Algorithm | Final Test Acc | Final Val Acc | Best Test Acc | Rounds to 85% | Avg Loss (final 10) |\n")
        f.write("|-----------|----------------|---------------|---------------|---------------|---------------------|\n")

        for data in curves_data:
            if data is None or len(data['test_acc']) == 0:
                continue

            final_test = data['test_acc'][-1]
            final_val = data['val_acc'][-1]
            best_test = np.max(data['test_acc'])

            # Rounds to 85%
            idx = np.where(data['test_acc'] >= 0.85)[0]
            rounds_to_85 = idx[0] + 1 if len(idx) > 0 else "N/A"

            # Average loss in final 10 rounds
            avg_loss = np.mean(data['test_loss'][-10:])

            f.write(f"| {data['algorithm']:12s} | {final_test:.4f} | {final_val:.4f} | {best_test:.4f} | {rounds_to_85} | {avg_loss:.4f} |\n")

    print(f"✓ Exported metrics table: {output_path}")

def main():
    """Main execution"""
    print("\n" + "="*60)
    print("PE-FL NIPS-Quality Visualization Generator")
    print("="*60 + "\n")

    logs_dir = 'logs'
    output_dir = 'figures'
    os.makedirs(output_dir, exist_ok=True)

    # Define experiments to analyze
    experiments = {
        'FedAvg': 'fedavg_full.log',
        'MA': 'ma_full.log',
        'PE': 'pe_real.log',
        'Hybrid': 'hybrid_full.log',
        'FedProx': 'fedprox_full.log',
        'Ditto': 'ditto_full.log',
    }

    # Extract training curves
    print("Extracting training curves...")
    curves_data = []
    for algo, log_file in experiments.items():
        log_path = os.path.join(logs_dir, log_file)
        data = extract_training_curves(log_path, algo)
        if data:
            print(f"  ✓ {algo}: {len(data['rounds'])} rounds")
            curves_data.append(data)
        else:
            print(f"  ✗ {algo}: No data found")

    if not curves_data:
        print("\n⚠️  No experiment data found. Check log files.\n")
        return

    print(f"\nGenerating figures...")

    # Generate all figures
    plot_convergence_curves(curves_data, output_dir, metric='test_acc')
    plot_convergence_curves(curves_data, output_dir, metric='test_loss')
    plot_final_performance_bar(curves_data, output_dir)
    plot_convergence_speed(curves_data, output_dir, threshold=0.85)

    # Statistical analysis
    print("\nPerforming statistical analysis...")
    p_values = perform_statistical_tests(curves_data, os.path.join(output_dir, 'statistical_tests.md'))

    # Export metrics
    export_metrics_table(curves_data, os.path.join(output_dir, 'metrics_table.md'))

    print("\n" + "="*60)
    print("✅ All visualizations generated successfully!")
    print(f"📁 Output directory: {output_dir}/")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()
