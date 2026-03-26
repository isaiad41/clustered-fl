#!/bin/bash
# ============================================================
# BCAFL Flower Experiment Deployment Script
#
# Usage:
#   1. Copy this entire flower_experiments/ directory to your GPU server
#   2. Run: bash scripts/deploy.sh
#   3. Then run experiments via run_sweep.py
# ============================================================

set -e

echo "============================================"
echo "BCAFL Flower Experiment Deployment"
echo "============================================"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/4] Virtual environment already exists"
fi

# Activate
source venv/bin/activate

# Install dependencies
echo "[2/4] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
pip install matplotlib seaborn pandas  # For plotting

# Verify installation
echo "[3/4] Verifying installation..."
python3 -c "
import flwr
import torch
import torchvision
import sklearn
import numpy
print(f'  Flower:       {flwr.__version__}')
print(f'  PyTorch:      {torch.__version__}')
print(f'  CUDA:         {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU:          {torch.cuda.get_device_name(0)}')
    print(f'  GPU Memory:   {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
print(f'  TorchVision:  {torchvision.__version__}')
print(f'  Scikit-learn: {sklearn.__version__}')
print(f'  NumPy:        {numpy.__version__}')
"

# Download datasets
echo "[4/4] Pre-downloading datasets..."
python3 -c "
from src.data.datasets import get_dataset
print('  Downloading CIFAR-10...')
get_dataset('cifar10', './data', train=True)
get_dataset('cifar10', './data', train=False)
print('  Downloading FEMNIST (EMNIST ByClass)...')
get_dataset('femnist', './data', train=True)
get_dataset('femnist', './data', train=False)
print('  Done!')
"

echo ""
echo "============================================"
echo "Deployment complete!"
echo "============================================"
echo ""
echo "Quick start:"
echo "  source venv/bin/activate"
echo ""
echo "  # MVP test (CPU, ~2 min)"
echo "  python3 src/run.py --config configs/mvp_test.yaml"
echo ""
echo "  # Dry run to see all experiments"
echo "  python3 scripts/run_sweep.py --suite main --dry-run"
echo ""
echo "  # Run main comparison (GPU)"
echo "  python3 scripts/run_sweep.py --suite main --device cuda"
echo ""
echo "  # Run ALL experiments (GPU, ~24-48 hours)"
echo "  python3 scripts/run_sweep.py --suite all --device cuda"
echo ""
echo "  # Collect results and plot"
echo "  python3 scripts/collect_results.py"
echo "  python3 scripts/plot_figures.py"
echo ""
