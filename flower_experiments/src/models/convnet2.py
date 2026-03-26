"""
ConvNet-2 model matching the paper specification.

Architecture:
  - 2 convolutional layers (3→32→64) with ReLU + MaxPool
  - 2 fully-connected layers with configurable hidden dimension
  - Output layer for classification

Paper uses:
  - hidden=2048 for FEMNIST (62 classes)
  - hidden=512  for CIFAR-10 (10 classes) and CelebA (2 classes)
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from typing import List, Tuple


class ConvNet2(nn.Module):
    """ConvNet-2 as described in the BCAFL paper."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 512,
        num_classes: int = 10,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Compute flattened size dynamically
        self._flat_size = None  # set on first forward

        self.classifier = nn.Sequential(
            nn.Linear(1, hidden_dim),  # placeholder, replaced in _init_classifier
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

        # The last linear layer's bias is used for clustering
        self._bias_layer_name = "classifier.2.bias"

    def _init_classifier(self, flat_size: int):
        """Initialize classifier with correct input size."""
        self.classifier = nn.Sequential(
            nn.Linear(flat_size, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.num_classes),
        )
        self._flat_size = flat_size
        self._bias_layer_name = "classifier.2.bias"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)

        if self._flat_size is None:
            self._init_classifier(x.size(1))
            # Move new layers to same device as input
            self.classifier = self.classifier.to(x.device)

        x = self.classifier(x)
        return x

    def get_bias(self) -> torch.Tensor:
        """Extract last-layer bias vector (used for clustering)."""
        return self.classifier[2].bias.data.clone()

    def get_bias_update(self, prev_bias: torch.Tensor) -> torch.Tensor:
        """Compute bias update Δb = b_current - b_previous."""
        return self.get_bias() - prev_bias.to(self.get_bias().device)


def create_model(
    dataset: str = "cifar10",
    hidden_dim: int = 512,
    num_classes: int = 10,
    model_type: str = "convnet2",
):
    """
    Factory function to create model.

    Args:
        dataset: One of 'cifar10', 'cifar100', 'femnist', 'pathmnist', 'celeba'
        hidden_dim: Hidden layer dimension (convnet2 only)
        num_classes: Number of output classes
        model_type: 'convnet2' or 'resnet18'
    """
    # Determine input channels and spatial size per dataset
    DATASET_INFO = {
        "cifar10":   {"in_channels": 3, "img_size": 32},
        "cifar100":  {"in_channels": 3, "img_size": 32},
        "femnist":   {"in_channels": 1, "img_size": 28},
        "pathmnist": {"in_channels": 3, "img_size": 28},
        "celeba":    {"in_channels": 3, "img_size": 64},
    }
    info = DATASET_INFO.get(dataset, {"in_channels": 3, "img_size": 32})
    in_channels = info["in_channels"]
    img_size = info["img_size"]

    if model_type == "resnet18":
        from src.models.resnet import ResNet18Small
        model = ResNet18Small(
            in_channels=in_channels,
            num_classes=num_classes,
        )
        return model

    # Default: ConvNet2
    model = ConvNet2(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    )

    # Initialize classifier by doing a dummy forward pass
    dummy = torch.zeros(1, in_channels, img_size, img_size)
    with torch.no_grad():
        model(dummy)

    return model

