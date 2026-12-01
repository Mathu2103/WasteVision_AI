import torch
import torch.nn as nn
from typing import Dict, Any


class WasteCNN(nn.Module):
    """
    Custom 3-Block Convolutional Neural Network for Waste Classification.

    Architecture Overview:
    - Input: (B, 3, 128, 128) - RGB Image Tensor
    - Block 1: Conv2d(3 -> 32, k=3, p=1) + BatchNorm + ReLU + MaxPool2d(2) -> (B, 32, 64, 64)
    - Block 2: Conv2d(32 -> 64, k=3, p=1) + BatchNorm + ReLU + MaxPool2d(2) -> (B, 64, 32, 32)
    - Block 3: Conv2d(64 -> 128, k=3, p=1) + BatchNorm + ReLU + MaxPool2d(2) -> (B, 128, 16, 16)
    - Pooling: AdaptiveAvgPool2d((4, 4)) -> (B, 128, 4, 4)
    - Classifier: Flatten(2048) -> Linear(128) -> ReLU -> Dropout(0.4) -> Linear(num_classes)
    """

    def __init__(self, num_classes: int = 6, dropout_rate: float = 0.4):
        super(WasteCNN, self).__init__()

        self.num_classes = num_classes

        # Feature Extraction: Convolutional Blocks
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

        # Spatial dimension reducer
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Classification Head: Fully Connected Layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward Propagation:
        1. x passes through 3 conv-pool blocks (extracts hierarchical visual patterns)
        2. Adaptive average pooling normalizes spatial shape
        3. Flattened feature vector is classified into raw logits
        """
        x = self.features(x)
        x = self.adaptive_pool(x)
        logits = self.classifier(x)
        return logits

    def get_config(self) -> Dict[str, Any]:
        """Returns architecture configuration for reproducibility and export."""
        return {
            "model_name": "WasteCNN",
            "num_classes": self.num_classes,
            "input_shape": [3, 128, 128],
            "conv_channels": [32, 64, 128],
            "fc_units": [128, self.num_classes],
            "dropout_rate": 0.4,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def get_model(num_classes: int = 6) -> WasteCNN:
    """Instantiates and returns the WasteCNN model."""
    return WasteCNN(num_classes=num_classes)


if __name__ == "__main__":
    model = get_model()
    cfg = model.get_config()
    print("WasteCNN Architecture Initialized:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    # Dummy tensor forward pass check
    dummy_input = torch.randn(2, 3, 128, 128)
    output = model(dummy_input)
    print(f"\nForward pass verification:")
    print(f"  Input Shape:  {dummy_input.shape}")
    print(f"  Output Shape: {output.shape} (Expected: [2, 6])")
