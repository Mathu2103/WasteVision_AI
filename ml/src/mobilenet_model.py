import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from typing import Dict, Any, Optional

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}


class WasteMobileNetV2(nn.Module):
    """
    MobileNetV2 Transfer Learning Architecture for Waste Classification.

    Base Model: MobileNetV2 pretrained on ImageNet-1K (3.5M parameters)
    Feature Extractor: Inverted Residual blocks with linear bottlenecks
    Classification Head: Dropout(0.2) -> Linear(1280, 6)
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        freeze_features: bool = True,
        dropout_rate: float = 0.2,
    ):
        super(WasteMobileNetV2, self).__init__()
        self.num_classes = num_classes

        # Load MobileNetV2 backbone
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        base_model = mobilenet_v2(weights=weights)

        # Retain convolutional feature extractor
        self.features = base_model.features

        # Optionally freeze all feature extraction layers
        if freeze_features:
            self.freeze_backbone()

        # Replace classification head for 6 waste categories
        in_features = base_model.classifier[1].in_features  # 1280
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def freeze_backbone(self) -> None:
        """Freezes all layers in the feature extraction backbone."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreezes all layers for end-to-end fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True

    def unfreeze_top_blocks(self, num_blocks: int = 2) -> None:
        """
        Unfreezes only the topmost inverted residual blocks for fine-tuning
        while keeping earlier low-level feature detectors frozen.
        MobileNetV2 features has 19 sequential items (0 to 18).
        """
        total_layers = len(self.features)
        cutoff = max(0, total_layers - num_blocks)
        for i, layer in enumerate(self.features):
            requires_grad = i >= cutoff
            for param in layer.parameters():
                param.requires_grad = requires_grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        # MobileNetV2 pooling
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_parameter_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model_name": "MobileNetV2",
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
            "num_classes": self.num_classes,
        }


def get_mobilenet_model(
    num_classes: int = 6,
    pretrained: bool = True,
    freeze_features: bool = True,
) -> WasteMobileNetV2:
    """Instantiates and returns the WasteMobileNetV2 transfer learning model."""
    return WasteMobileNetV2(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_features=freeze_features,
    )


if __name__ == "__main__":
    model = get_mobilenet_model(pretrained=False, freeze_features=True)
    summary = model.get_parameter_summary()
    print("MobileNetV2 Initialized:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Forward pass output shape: {out.shape} (Expected: [2, 6])")
