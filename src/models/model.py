import torch
import torch.nn as nn
import timm

class ClinFusionModel(nn.Module):
    """
    ClinFusion AI Unified Vision Classification Backbone.
    Supports all four comparative research architectures:
      1. Swin-Tiny (Hierarchical Vision Transformer, 27.52M params, 768-D embedding)
      2. DenseNet121 (Densely Connected CNN, 6.96M params, 1024-D embedding)
      3. ResNet50 (Deep Residual Network, 23.51M params, 2048-D embedding)
      4. EfficientNet-B0 (Compound Scaled Mobile CNN, 4.01M params, 1280-D embedding)
    """
    SUPPORTED_MODELS = {
        'swin_tiny_patch4_window7_224': 'swin_tiny_patch4_window7_224',
        'swin_tiny': 'swin_tiny_patch4_window7_224',
        'swin': 'swin_tiny_patch4_window7_224',
        'densenet121': 'densenet121',
        'densenet': 'densenet121',
        'resnet50': 'resnet50',
        'resnet': 'resnet50',
        'efficientnet_b0': 'efficientnet_b0',
        'efficientnet': 'efficientnet_b0',
        'effnet': 'efficientnet_b0'
    }

    def __init__(self, model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=True, drop_rate=0.2):
        super().__init__()
        canonical_name = self.SUPPORTED_MODELS.get(model_name.lower(), model_name)
        self.model_name = canonical_name
        self.num_classes = num_classes

        # Load backbone with classification head tailored to num_classes
        self.backbone = timm.create_model(
            canonical_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate
        )

    def forward(self, x):
        # ONLY image tensor x is passed to model, satisfying clinical safety boundary
        return self.backbone(x)

    def extract_features(self, x):
        """
        Extracts pooled penultimate feature representation for CBIR / vector indexing.
        Returns:
          - Swin-Tiny: [B, 768]
          - DenseNet121: [B, 1024]
          - ResNet50: [B, 2048]
          - EfficientNet-B0: [B, 1280]
        """
        if hasattr(self.backbone, 'forward_features') and hasattr(self.backbone, 'forward_head'):
            feats = self.backbone.forward_features(x)
            return self.backbone.forward_head(feats, pre_logits=True)
        elif hasattr(self.backbone, 'global_pool') and hasattr(self.backbone, 'forward_features'):
            feats = self.backbone.forward_features(x)
            return self.backbone.global_pool(feats)
        elif hasattr(self.backbone, 'forward_features'):
            feats = self.backbone.forward_features(x)
            if feats.dim() == 4:
                return feats.mean(dim=(2, 3))
            return feats
        else:
            return self.backbone(x)

    def get_gradcam_target_layer_name(self):
        """Returns the canonical target layer name for Grad-CAM explainability."""
        name = self.model_name.lower()
        if 'swin' in name:
            return 'backbone.layers.3.blocks.1.norm2'
        elif 'densenet' in name:
            return 'backbone.features.denseblock4'
        elif 'resnet' in name:
            return 'backbone.layer4'
        elif 'efficientnet' in name:
            return 'backbone.conv_head'
        else:
            return 'backbone.conv_head'

    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}

    def load_weights(self, checkpoint_path, device='cpu'):
        """Robustly loads model weights from either wrapped or unwrapped checkpoints."""
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                sd = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                sd = checkpoint['state_dict']
            else:
                sd = checkpoint
        else:
            sd = checkpoint

        first_key = next(iter(sd.keys()))
        if first_key.startswith('backbone.'):
            self.load_state_dict(sd)
        else:
            if hasattr(self, 'backbone'):
                self.backbone.load_state_dict(sd)
            else:
                self.load_state_dict(sd)
        self.to(device)
        self.eval()
        return self
