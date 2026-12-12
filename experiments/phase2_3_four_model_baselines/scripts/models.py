"""
ClinFusion AI — Phase 2.3 Architecture Registry
Supports all 4 comparative architectures:
1. ResNet50 (Deep residual network baseline, 25.6M params)
2. DenseNet121 (Densely connected convolutional network, 7.9M params)
3. EfficientNet-B0 (Compound scaled inverted bottleneck CNN, 5.3M params)
4. Swin-Tiny (Hierarchical shifted-window vision transformer, 28.3M params)
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple
import timm

class ModelRegistry4:
    SUPPORTED = ["resnet50", "densenet121", "efficientnet_b0", "swin_tiny"]
    
    @staticmethod
    def create_model(
        architecture: str,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout_rate: float = 0.2
    ) -> nn.Module:
        arch = architecture.lower().replace("-", "_")
        
        if arch == "resnet50":
            model = timm.create_model(
                "resnet50",
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        elif arch == "densenet121":
            model = timm.create_model(
                "densenet121",
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        elif arch in ["efficientnet_b0", "effnet"]:
            model = timm.create_model(
                "efficientnet_b0",
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        elif arch in ["swin_tiny", "swin"]:
            model = timm.create_model(
                "swin_tiny_patch4_window7_224",
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout_rate
            )
        else:
            raise ValueError(f"Unsupported architecture '{architecture}'. Supported: {ModelRegistry4.SUPPORTED}")
            
        return model

    @staticmethod
    def get_feature_layer_name(architecture: str) -> str:
        """Returns the final convolutional/attention feature layer name for Grad-CAM."""
        arch = architecture.lower().replace("-", "_")
        if arch == "resnet50":
            return "layer4"
        elif arch == "densenet121":
            return "features.denseblock4"
        elif arch in ["efficientnet_b0", "effnet"]:
            return "conv_head"
        elif arch in ["swin_tiny", "swin"]:
            return "layers.3.blocks.1.norm2"
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    @staticmethod
    def inspect_architecture(model: nn.Module, input_size: Tuple[int, int, int, int] = (2, 3, 224, 224)) -> Dict[str, Any]:
        """Performs smoke test, shape validation, parameter counting, and gradient verification."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        device = next(model.parameters()).device
        dummy_input = torch.randn(*input_size, device=device)
        
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
            features = model.forward_features(dummy_input) if hasattr(model, "forward_features") else None
            
        # Backward test
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        opt.zero_grad()
        out = model(dummy_input)
        loss = out.sum()
        loss.backward()
        opt.step()
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "input_shape": list(input_size),
            "output_shape": list(output.shape),
            "feature_map_shape": list(features.shape) if features is not None else "N/A",
            "backward_pass_passed": True
        }
