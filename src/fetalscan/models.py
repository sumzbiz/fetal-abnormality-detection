"""Classifier networks (torch).

Every model ends in: last feature map -> global average pooling -> dropout -> linear. The class
score is then a linear function of the feature map, so the class activation map
``sum_k W[c, k] * F_k(x, y)`` is exact and equals Grad-CAM for this head (Grad-CAM's channel
weights are ``W[c, k] / (h * w)``). The shipped app computes it in NumPy from the ONNX model's
``features`` output and the head weights.
"""

from __future__ import annotations

import timm
import torch
from torch import nn

# Architecture name -> timm model (None: the small CNN trained from scratch).
ARCHITECTURES: dict[str, str | None] = {
    "baseline_cnn": None,
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "densenet121": "densenet121.tv_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
}

DISPLAY_NAMES = {
    "baseline_cnn": "Baseline CNN (from scratch)",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
    "densenet121": "DenseNet-121",
    "mobilenetv3_large": "MobileNetV3-Large",
    "convnext_tiny": "ConvNeXt-Tiny",
}


class BaselineCNN(nn.Module):
    """Five blocks of two 3x3 conv-BN-ReLU layers and a 2x2 max-pool (about 1.7 M parameters)."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 192, 256)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for c in channels:
            for _ in range(2):
                layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)]
                layers.append(nn.ReLU(inplace=True))
                c_in = c
            layers.append(nn.MaxPool2d(2))
        self.body = nn.Sequential(*layers)
        self.num_features = c_in

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Classifier(nn.Module):
    def __init__(
        self, arch: str, num_classes: int, dropout: float = 0.3, pretrained: bool = True
    ) -> None:
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {arch!r}; choose from {list(ARCHITECTURES)}")
        self.arch = arch
        timm_name = ARCHITECTURES[arch]
        self.post_norm: nn.Module = nn.Identity()
        if timm_name is None:
            self.backbone = BaselineCNN()
        else:
            self.backbone = timm.create_model(
                timm_name, pretrained=pretrained, num_classes=0, global_pool=""
            )
            if arch == "convnext_tiny":
                # ConvNeXt normalises after pooling; applying the same LayerNorm at every position
                # before pooling keeps the head linear in the feature map (exact CAM).
                self.post_norm = self.backbone.head.norm
                self.backbone.head = nn.Identity()
        self.num_features = int(self.backbone.num_features)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.num_features, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.post_norm(self.backbone.forward_features(x))

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.features(x)
        return self.fc(self.dropout(f.mean(dim=(2, 3)))), f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(x)[0]

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("fc.")]

    def head_parameters(self):
        return list(self.fc.parameters())


class ExportWrapper(nn.Module):
    """For ONNX export: returns (logits, features)."""

    def __init__(self, model: Classifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_with_features(x)
