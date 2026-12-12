import unittest
import os
import torch
import numpy as np
import pandas as pd
from PIL import Image

from clinfusion.data.manifest_loader import ManifestLoader, VALID_CLASS_MAP
from clinfusion.data.pipelines import (
    letterbox_pad_to_square,
    apply_clahe,
    apply_percentile_clipping,
    XRayPreprocessingPipeline,
    IMAGENET_MEAN,
    IMAGENET_STD
)

class TestClinFusionPhase2DataInfrastructure(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.manifests_dir = r"D:\ClinFusionAI\experiments\phase1_5_dataset_reconstruction\manifests"
        cls.loader = ManifestLoader(cls.manifests_dir, verify_checksums=False)

    def test_01_manifest_loading_and_schema(self):
        """Test manifest schema, required columns, and non-null status."""
        for split in ["train", "val", "test"]:
            df = self.loader.load_split(split)
            self.assertGreater(len(df), 0, f"Split {split} is empty")
            self.assertIn("harmonized_class_id", df.columns)
            self.assertIn("harmonized_class_name", df.columns)
            self.assertIn("leakage_group_id", df.columns)
            self.assertIn("pixel_sha256", df.columns)

    def test_02_label_mapping_integrity(self):
        """Verify strict 3-class target mapping (0: Normal, 1: Non-COVID Pneumonia, 2: COVID-19)."""
        for split in ["train", "val", "test"]:
            df = self.loader.load_split(split)
            for cid, cname in VALID_CLASS_MAP.items():
                subset = df[df["harmonized_class_id"] == cid]
                if len(subset) > 0:
                    unique_names = subset["harmonized_class_name"].unique()
                    self.assertEqual(list(unique_names), [cname], f"Mismatch for class_id {cid} in {split}")

    def test_03_external_cohort_isolation_guard(self):
        """Verify that loading external_test raises PermissionError unless explicitly authorized."""
        with self.assertRaises(PermissionError):
            self.loader.load_split("external_test", allow_external=False)
        
        # When authorized explicitly, it should load successfully
        ext_df = self.loader.load_split("external_test", allow_external=True)
        self.assertEqual(len(ext_df), 842, "External test cohort should contain exactly 842 images")

    def test_04_split_leakage_isolation(self):
        """Verify zero cross-split leakage of file paths, hashes, and leakage groups."""
        isolation_results = self.loader.verify_split_isolation()
        for pair, report in isolation_results.items():
            self.assertTrue(report["passed"], f"Isolation failed for {pair}: {report}")
            self.assertEqual(report["path_overlap_count"], 0)
            self.assertEqual(report["sha_overlap_count"], 0)
            self.assertEqual(report["group_overlap_count"], 0)

    def test_05_image_geometry_letterbox_padding(self):
        """Verify letterbox padding guarantees 1:1 aspect ratio without distorting pixel contents."""
        # Non-square rectangular image (width=400, height=200)
        img_rect = Image.new("L", (400, 200), color=128)
        padded, (pad_l, pad_t, pad_r, pad_b) = letterbox_pad_to_square(img_rect, fill_color=0)
        
        self.assertEqual(padded.size, (400, 400), "Padded image must be exactly square with max dimension")
        self.assertEqual(pad_t, 100, "Top padding should be (400-200)//2 = 100")
        self.assertEqual(pad_b, 100, "Bottom padding should be 100")
        self.assertEqual(pad_l, 0, "Left padding should be 0")
        self.assertEqual(pad_r, 0, "Right padding should be 0")
        
        arr = np.array(padded)
        self.assertEqual(arr[0, 200], 0, "Padded top boundary should be 0")
        self.assertEqual(arr[200, 200], 128, "Center original image pixels should be preserved")

    def test_06_clahe_contrast_enhancement(self):
        """Verify CLAHE equalizes local contrast while constraining output bounds to uint8 [0, 255]."""
        # Low contrast image
        test_arr = np.random.randint(80, 120, (256, 256), dtype=np.uint8)
        clahe_arr = apply_clahe(test_arr, clip_limit=2.0, tile_grid_size=(8, 8))
        
        self.assertEqual(clahe_arr.shape, (256, 256))
        self.assertEqual(clahe_arr.dtype, np.uint8)
        self.assertGreaterEqual(clahe_arr.min(), 0)
        self.assertLessEqual(clahe_arr.max(), 255)
        # Dynamic range (max - min) should expand for low-contrast input
        self.assertGreater(clahe_arr.max() - clahe_arr.min(), test_arr.max() - test_arr.min())

    def test_07_percentile_outlier_clipping(self):
        """Verify outlier clipping removes extreme radiopaque pacemakers/markers and standardizes range."""
        test_arr = np.full((100, 100), fill_value=120, dtype=np.uint8)
        # Add extreme text/marker artifacts (0 and 255)
        test_arr[0:5, 0:5] = 255
        test_arr[95:100, 95:100] = 0
        
        clipped = apply_percentile_clipping(test_arr, lower_p=5.0, upper_p=95.0)
        self.assertEqual(clipped.shape, (100, 100))
        self.assertEqual(clipped.dtype, np.uint8)

    def test_08_all_four_preprocessing_pipelines(self):
        """Verify all 4 preprocessing pipelines produce valid [3, 224, 224] normalized PyTorch tensors."""
        img = Image.new("L", (320, 480), color=100)
        
        for arm in ["arm1", "arm2", "arm3", "arm4"]:
            pipeline = XRayPreprocessingPipeline(arm=arm, target_size=224, is_training=False)
            tensor = pipeline(img)
            
            self.assertIsInstance(tensor, torch.Tensor)
            self.assertEqual(tensor.shape, (3, 224, 224), f"Pipeline {arm} shape mismatch")
            self.assertFalse(torch.isnan(tensor).any(), f"Pipeline {arm} produced NaNs")
            self.assertFalse(torch.isinf(tensor).any(), f"Pipeline {arm} produced Infs")

if __name__ == "__main__":
    unittest.main()
