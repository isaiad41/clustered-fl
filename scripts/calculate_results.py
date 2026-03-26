#!/usr/bin/env python3
"""Calculate weighted average test accuracy from experiment logs."""

# FedAvg Round 30 results
fedavg_results = [
    (0.666667, 36),  # Client #1
    (0.891892, 74),  # Client #2
    (0.727273, 55),  # Client #3
    (0.794872, 78),  # Client #4
    (0.829268, 41),  # Client #5
]

# PE Round 30 results
pe_results = [
    (0.694444, 36),  # Client #1
    (0.864865, 74),  # Client #2
    (0.690909, 55),  # Client #3
    (0.820513, 78),  # Client #4
    (0.804878, 41),  # Client #5
]

# Hybrid Round 30 results
hybrid_results = [
    (0.722222, 36),  # Client #1
    (0.905405, 74),  # Client #2
    (0.745455, 55),  # Client #3
    (0.807692, 78),  # Client #4
    (0.829268, 41),  # Client #5
]

def calculate_weighted_avg(results):
    """Calculate weighted average test accuracy."""
    total_samples = sum(samples for _, samples in results)
    weighted_sum = sum(acc * samples for acc, samples in results)
    return weighted_sum / total_samples

print("=" * 80)
print("PE-FL Experiment Results (Round 30)")
print("=" * 80)
print()

fedavg_avg = calculate_weighted_avg(fedavg_results)
pe_avg = calculate_weighted_avg(pe_results)
hybrid_avg = calculate_weighted_avg(hybrid_results)

print(f"FedAvg (Baseline):  {fedavg_avg:.4f} ({fedavg_avg*100:.2f}%)")
print(f"PE:                 {pe_avg:.4f} ({pe_avg*100:.2f}%)")
print(f"Hybrid (MA+PE):     {hybrid_avg:.4f} ({hybrid_avg*100:.2f}%)")
print()

# Calculate improvements
pe_improvement = ((pe_avg - fedavg_avg) / fedavg_avg) * 100
hybrid_improvement = ((hybrid_avg - fedavg_avg) / fedavg_avg) * 100

print("Improvements over FedAvg:")
print(f"  PE:       {pe_improvement:+.2f}%")
print(f"  Hybrid:   {hybrid_improvement:+.2f}%")
print()

print("=" * 80)
print("Dataset Configuration:")
print("=" * 80)
print("  - Dataset: FEMNIST (62 classes)")
print("  - Splitter: LDA with α=0.1 (Non-IID)")
print("  - Clients: 10 total, 5 sampled per round (50%)")
print("  - Rounds: 30")
print("  - Subsample: 0.01 (~17 clients from 1745)")
print()
