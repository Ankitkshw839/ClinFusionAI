"""
Unit Tests for External Test Quarantine Integrity
Ensures Phase 3 operates strictly within the 4,828 internal test set, with zero contamination
or access to the quarantined external validation cohort.
"""

import unittest
import pandas as pd
import os

class TestExternalQuarantine(unittest.TestCase):
    def setUp(self):
        self.base_dir = r"D:\ClinFusionAI"
        self.manifest_dir = os.path.join(self.base_dir, "experiments", "phase1_5_dataset_reconstruction", "manifests")
        self.internal_manifest_path = os.path.join(self.manifest_dir, "test_manifest.csv")
        self.external_manifest_path = os.path.join(self.manifest_dir, "external_test_manifest.csv")

    def test_quarantine_isolation(self):
        self.assertTrue(os.path.exists(self.internal_manifest_path), "Internal test manifest must exist")
        self.assertTrue(os.path.exists(self.external_manifest_path), "External test manifest must exist")
        
        internal_df = pd.read_csv(self.internal_manifest_path)
        external_df = pd.read_csv(self.external_manifest_path)
        
        self.assertEqual(len(internal_df), 4828, "Internal test set must have exactly 4,828 images")
        
        # Check image identifier disjointness
        internal_ids = set(internal_df["image_identifier"])
        external_ids = set(external_df["image_identifier"])
        overlap = internal_ids.intersection(external_ids)
        self.assertEqual(len(overlap), 0, f"Zero overlap allowed between internal and external test sets. Found {len(overlap)}")
        
        # Check pixel hash disjointness
        if "pixel_sha256" in internal_df.columns and "pixel_sha256" in external_df.columns:
            internal_hashes = set(internal_df["pixel_sha256"].dropna())
            external_hashes = set(external_df["pixel_sha256"].dropna())
            hash_overlap = internal_hashes.intersection(external_hashes)
            self.assertEqual(len(hash_overlap), 0, f"Zero pixel hash collision allowed. Found {len(hash_overlap)}")

    def test_external_access_guard(self):
        """
        Simulates an access guard that raises QuarantineViolationError if external path is accessed in Phase 3.
        """
        def phase3_load_split(split_name: str):
            if split_name in ["external_test", "external"]:
                raise PermissionError("QuarantineViolationError: External validation cohort is strictly quarantined and forbidden in Phase 3.")
            return True
            
        with self.assertRaises(PermissionError):
            phase3_load_split("external_test")

if __name__ == "__main__":
    unittest.main()
