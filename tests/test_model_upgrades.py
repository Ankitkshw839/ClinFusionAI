"""
Unit tests for ClinFusion AI 4-Architecture Model Upgrades.
Verifies Swin-Tiny, DenseNet121, ResNet50, and EfficientNet-B0:
  1. Instantiation with 3 target classes
  2. Forward pass shape [B, 3]
  3. Penultimate feature extraction dimensions
  4. Automatic Grad-CAM target layer resolution and heatmap generation
  5. Weight loading from verified checkpoints
"""

import os
import unittest
import torch
import sys

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.xai.gradcam import ClinFusionGradCAM

class TestModelUpgrades(unittest.TestCase):
    ARCHITECTURES = {
        'swin_tiny': {
            'expected_params': 27.52,
            'feat_dim': 768,
            'layer': 'backbone.layers.3.blocks.1.norm2',
            'ckpt': r"D:\ClinFusionAI\checkpoints\best_swin_tiny.pth"
        },
        'densenet121': {
            'expected_params': 6.96,
            'feat_dim': 1024,
            'layer': 'backbone.features.denseblock4',
            'ckpt': r"D:\ClinFusionAI\checkpoints\best_densenet121.pth"
        },
        'resnet50': {
            'expected_params': 23.51,
            'feat_dim': 2048,
            'layer': 'backbone.layer4',
            'ckpt': r"D:\ClinFusionAI\checkpoints\best_resnet50.pth"
        },
        'efficientnet_b0': {
            'expected_params': 4.01,
            'feat_dim': 1280,
            'layer': 'backbone.conv_head',
            'ckpt': r"D:\ClinFusionAI\checkpoints\best_efficientnet_b0.pth"
        }
    }

    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_architectures_forward_and_features(self):
        for arch, meta in self.ARCHITECTURES.items():
            model = ClinFusionModel(model_name=arch, num_classes=3, pretrained=False).to(self.device)
            model.eval()
            x = torch.randn(2, 3, 224, 224, device=self.device)
            
            with torch.no_grad():
                logits = model(x)
                features = model.extract_features(x)
                
            self.assertEqual(logits.shape, (2, 3), f"Logits shape mismatch for {arch}")
            self.assertEqual(features.shape, (2, meta['feat_dim']), f"Feature shape mismatch for {arch}")
            self.assertEqual(model.get_gradcam_target_layer_name(), meta['layer'])

    def test_gradcam_auto_generation(self):
        for arch, meta in self.ARCHITECTURES.items():
            model = ClinFusionModel(model_name=arch, num_classes=3, pretrained=False).to(self.device)
            cam = ClinFusionGradCAM(model)
            self.assertEqual(cam.target_layer_name, meta['layer'])
            
            x = torch.randn(1, 3, 224, 224, device=self.device, requires_grad=True)
            res = cam.generate(x, target_class=1)
            self.assertEqual(res['heatmap'].shape, (224, 224))
            self.assertGreaterEqual(res['heatmap'].max(), 0.0)
            self.assertLessEqual(res['heatmap'].max(), 1.0)
            cam.cleanup()

    def test_checkpoint_loading(self):
        for arch, meta in self.ARCHITECTURES.items():
            if os.path.exists(meta['ckpt']):
                model = ClinFusionModel(model_name=arch, num_classes=3, pretrained=False)
                model.load_weights(meta['ckpt'], device=self.device)
                x = torch.randn(1, 3, 224, 224, device=self.device)
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(out.shape, (1, 3))

if __name__ == '__main__':
    unittest.main()
