import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from typing import Dict, Any


class WasteMobileNetV2(nn.Module):
    """
    MobileNetV2 Transfer Learning Architecture for Waste Classification.
    Matches the architecture defined and trained in ml/src/mobilenet_model.py.
    """

    def __init__(self, num_classes: int = 6, dropout_rate: float = 0.2):
        super(WasteMobileNetV2, self).__init__()
        self.num_classes = num_classes

        # Base MobileNetV2 architecture without pretrained weights (weights loaded from checkpoint)
        base_model = mobilenet_v2(weights=None)
        self.features = base_model.features

        # Classification Head: Dropout -> Linear(1280, num_classes)
        in_features = base_model.classifier[1].in_features  # 1280
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_name": "MobileNetV2",
            "num_classes": self.num_classes,
            "input_shape": [3, 224, 224],
            "total_parameters": sum(p.numel() for p in self.parameters()),
        }
