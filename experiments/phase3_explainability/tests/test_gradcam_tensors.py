"""
Unit Tests for Phase 3 Grad-CAM Explainability Engine
Verifies tensor dimensions, gradient flow, spatial formatting, and heatmap normalization.
"""

import unittest
import torch
import numpy as np
import timm
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phase3_core.explainability.gradcam import DenseNetGradCAM, SwinGradCAM

class TestGradCAMTensors(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dn_model = timm.create_model("densenet121", num_classes=3, pretrained=False).to(self.device)
        self.swin_model = timm.create_model("swin_tiny_patch4_window7_224", num_classes=3, pretrained=False).to(self.device)
        self.dummy_input = torch.randn(1, 3, 224, 224, device=self.device)

    def test_densenet_gradcam_output_shape_and_range(self):
        cam_engine = DenseNetGradCAM(self.dn_model)
        heatmap, pred_c, conf, probs = cam_engine.generate_heatmap(self.dummy_input, target_class=0)
        
        self.assertEqual(heatmap.shape, (224, 224), "DenseNet heatmap must be 224x224")
        self.assertGreaterEqual(float(np.min(heatmap)), 0.0, "Heatmap min must be >= 0")
        self.assertLessEqual(float(np.max(heatmap)), 1.0, "Heatmap max must be <= 1")
        self.assertIn(pred_c, [0, 1, 2], "Predicted class must be in [0, 1, 2]")
        self.assertGreaterEqual(conf, 0.0, "Confidence must be non-negative")
        self.assertLessEqual(conf, 1.0, "Confidence must be <= 1.0")
        self.assertEqual(len(probs), 3, "Probabilities must sum over 3 classes")
        cam_engine.remove_hooks()

    def test_swin_gradcam_output_shape_and_range(self):
        cam_engine = SwinGradCAM(self.swin_model)
        heatmap, pred_c, conf, probs = cam_engine.generate_heatmap(self.dummy_input, target_class=2)
        
        self.assertEqual(heatmap.shape, (224, 224), "Swin-Tiny heatmap must be 224x224")
        self.assertGreaterEqual(float(np.min(heatmap)), 0.0, "Heatmap min must be >= 0")
        self.assertLessEqual(float(np.max(heatmap)), 1.0, "Heatmap max must be <= 1")
        self.assertIn(pred_c, [0, 1, 2], "Predicted class must be in [0, 1, 2]")
        self.assertGreaterEqual(conf, 0.0, "Confidence must be non-negative")
        self.assertLessEqual(conf, 1.0, "Confidence must be <= 1.0")
        cam_engine.remove_hooks()

    def test_swin_spatial_permutation(self):
        cam_engine = SwinGradCAM(self.swin_model)
        # Test [B, H, W, C]
        t4 = torch.randn(2, 7, 7, 768)
        formatted4 = cam_engine._format_tensor(t4)
        self.assertEqual(formatted4.shape, (2, 768, 7, 7), "Should permute [2, 7, 7, 768] to [2, 768, 7, 7]")

        # Test [B, N, C]
        t3 = torch.randn(2, 49, 768)
        formatted3 = cam_engine._format_tensor(t3)
        self.assertEqual(formatted3.shape, (2, 768, 7, 7), "Should reshape and permute [2, 49, 768] to [2, 768, 7, 7]")
        cam_engine.remove_hooks()

if __name__ == "__main__":
    unittest.main()
