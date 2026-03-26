"""
ResNet-18 adapted for small images (CIFAR-10: 32x32, FEMNIST: 28x28).

Standard torchvision ResNet uses 7x7 conv + maxpool designed for 224x224 images.
For 32x32 images, we use 3x3 conv without maxpool (common practice in FL literature).

Provides `get_bias()` and `get_bias_update()` for BCAFL clustering compatibility.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18Small(nn.Module):
    """ResNet-18 adapted for small images (CIFAR-10/FEMNIST)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        pretrained: bool = False,
    ):
        super().__init__()
        # Load standard ResNet-18
        base = models.resnet18(weights=None)

        # Replace first conv: 7x7 stride 2 → 3x3 stride 1 (for 32x32 images)
        base.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        # Remove maxpool (keeps spatial resolution for small images)
        base.maxpool = nn.Identity()

        # Keep all residual layers
        self.features = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,  # Identity now
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )

        self.avgpool = base.avgpool  # AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512, num_classes)

        # For BCAFL clustering compatibility
        self._bias_layer_name = "fc.bias"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def get_bias(self) -> torch.Tensor:
        """Extract last-layer bias vector (used for BCAFL clustering)."""
        return self.fc.bias.data.clone()

    def get_bias_update(self, prev_bias: torch.Tensor) -> torch.Tensor:
        """Compute bias update Δb = b_current - b_previous."""
        return self.get_bias() - prev_bias.to(self.get_bias().device)
