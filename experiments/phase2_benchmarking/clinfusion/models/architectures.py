import torch
import torch.nn as nn
from typing import Optional
import timm

class ModelRegistry:
    """
    Centralized Architecture Factory for ClinFusion AI.
    Provides verified configurations for:
    1. Swin-Tiny Vision Transformer (Hierarchical shifted-window self-attention)
    2. EfficientNet-B0 (Compound-scaled inverted bottleneck CNN baseline)
    """
    @staticmethod
    def create_model(
        architecture: str,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.2
    ) -> nn.Module:
        arch = architecture.lower()
        if arch in ["swin_tiny", "swin-tiny", "swin"]:
            model_name = "swin_tiny_patch4_window7_224"
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        elif arch in ["efficientnet_b0", "efficientnet-b0", "effnet"]:
            model_name = "efficientnet_b0"
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        else:
            raise ValueError(f"Unsupported architecture: {architecture}. Supported: ['swin_tiny', 'efficientnet_b0']")
        
        return model

class SourceDiagnosticClassifier(nn.Module):
    """
    Diagnostic classifier model to evaluate dataset origin predictability.
    Evaluates how much domain/acquisition signal leaks through a given preprocessing pipeline.
    """
    def __init__(self, backbone_name: str = "resnet18", num_sources: int = 4, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=num_sources
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
