import torch
import torch.nn as nn
from typing import Dict, Any


class WasteCNN(nn.Module):
    """
    WasteCNN - 3-Block Convolutional Neural Network for Waste Classification.
    Matches the architecture defined and trained in ml/src/model.py.
    """

    def __init__(self, num_classes: int = 6, dropout_rate: float = 0.4):
        super(WasteCNN, self).__init__()
        self.num_classes = num_classes

        # Feature Extractor: 3 Conv-Pool Blocks
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Spatial normalization to fixed 4x4 feature map
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.adaptive_pool(x)
        logits = self.classifier(x)
        return logits

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_name": "WasteCNN",
            "num_classes": self.num_classes,
            "input_shape": [3, 128, 128],
            "total_parameters": sum(p.numel() for p in self.parameters()),
        }
