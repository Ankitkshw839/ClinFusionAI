"""
Unit Tests for Phase 3 Localization Metrics and Coordinate Mapping
"""

import unittest
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phase3_core.localization.metrics import (
    map_bbox_to_letterbox_224,
    create_binary_mask_from_bboxes,
    compute_pointing_game_hit,
    compute_heatmap_mass_inside,
    compute_thresholded_localization_metrics
)

class TestLocalizationMetrics(unittest.TestCase):
    def test_square_coordinate_mapping(self):
        # 1024x1024 RSNA image
        x_224, y_224, w_224, h_224 = map_bbox_to_letterbox_224(
            x=512.0, y=256.0, w=256.0, h=512.0, orig_w=1024, orig_h=1024, target_size=224
        )
        self.assertAlmostEqual(x_224, 112.0)
        self.assertAlmostEqual(y_224, 56.0)
        self.assertAlmostEqual(w_224, 56.0)
        self.assertAlmostEqual(h_224, 112.0)

    def test_rectangular_coordinate_mapping(self):
        # Rectangular image: 800x400 (aspect 2:1) -> padded to 800x800
        # pad_top = (800 - 400)//2 = 200, scale = 224 / 800 = 0.28
        x_224, y_224, w_224, h_224 = map_bbox_to_letterbox_224(
            x=100.0, y=100.0, w=200.0, h=100.0, orig_w=800, orig_h=400, target_size=224
        )
        self.assertAlmostEqual(x_224, 100.0 * 0.28)
        self.assertAlmostEqual(y_224, (100.0 + 200.0) * 0.28)
        self.assertAlmostEqual(w_224, 200.0 * 0.28)
        self.assertAlmostEqual(h_224, 100.0 * 0.28)

    def test_pointing_game_hit_and_miss(self):
        bboxes = [(50.0, 50.0, 50.0, 50.0)]
        
        # Heatmap with peak inside box
        heatmap_hit = np.zeros((224, 224))
        heatmap_hit[70, 70] = 1.0 # (y=70, x=70) is inside [50..100]
        self.assertEqual(compute_pointing_game_hit(heatmap_hit, bboxes), 1)

        # Heatmap with peak outside box
        heatmap_miss = np.zeros((224, 224))
        heatmap_miss[150, 150] = 1.0 # (y=150, x=150) is outside
        self.assertEqual(compute_pointing_game_hit(heatmap_miss, bboxes), 0)

    def test_energy_inside_and_iou(self):
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[50:100, 50:100] = 1 # 50x50 = 2500 pixels

        # Perfectly aligned uniform heatmap
        heat = np.zeros((224, 224), dtype=np.float32)
        heat[50:100, 50:100] = 1.0
        
        energy = compute_heatmap_mass_inside(heat, mask)
        self.assertAlmostEqual(energy, 1.0)

        loc_res = compute_thresholded_localization_metrics(heat, mask, threshold=0.5)
        self.assertAlmostEqual(loc_res["iou"], 1.0)
        self.assertAlmostEqual(loc_res["dice"], 1.0)

if __name__ == "__main__":
    unittest.main()
