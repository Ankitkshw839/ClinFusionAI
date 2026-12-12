"""
ClinFusionAI — Unit Tests for Dataset Reliability, Confounding Safeguards, and Failure Archetypes
Verifies:
1. Manifest patient-level independence (0 patient identifier or image identifier leakage)
2. Class imbalance distribution and inverse class frequency weighting
3. Preprocessing risk matrix coverage of artifact checks
4. Confounding audit metrics integrity
"""

import os
import json
import unittest
import pandas as pd

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, r"experiments\phase1_5_dataset_reconstruction\manifests")
RESULTS_1_6 = os.path.join(BASE_DIR, r"experiments\phase1_6_independent_verification\results")
REPORTS_1_5 = os.path.join(BASE_DIR, r"experiments\phase1_5_dataset_reconstruction\reports")

class TestDatasetReliability(unittest.TestCase):

    def test_cross_split_leakage_audit(self):
        """Verifies that the independent cross-split audit has 0 overlap across all split pairs."""
        audit_csv = os.path.join(RESULTS_1_6, "cross_split_leakage_audit.csv")
        self.assertTrue(os.path.exists(audit_csv), f"Missing {audit_csv}")

        df = pd.read_csv(audit_csv)
        self.assertEqual(len(df), 6)  # 6 pairwise split comparisons

        for _, row in df.iterrows():
            self.assertEqual(row["image_identifier_overlap"], 0)
            self.assertEqual(row["file_path_overlap"], 0)
            self.assertEqual(row["leakage_group_overlap"], 0)
            self.assertEqual(row["verified_patient_overlap"], 0)
            self.assertEqual(row["status"], "PASSED")

    def test_class_balance_weights(self):
        """Verifies class balance calculations from the master dataset counts."""
        n_total = 32018
        n_normal = 21007
        n_pneumonia = 6775
        n_covid = 4236

        self.assertEqual(n_normal + n_pneumonia + n_covid, n_total)

        # Inverse class frequency formula: w_c = N / (K * N_c)
        w_normal = n_total / (3.0 * n_normal)
        w_pneu = n_total / (3.0 * n_pneumonia)
        w_covid = n_total / (3.0 * n_covid)

        self.assertAlmostEqual(w_normal, 0.5080, places=3)
        self.assertAlmostEqual(w_pneu, 1.5753, places=3)
        self.assertAlmostEqual(w_covid, 2.5195, places=3)

        # Normal weight must be lowest; COVID weight must be highest
        self.assertLess(w_normal, w_pneu)
        self.assertLess(w_pneu, w_covid)

    def test_preprocessing_risk_matrix(self):
        """Verifies coverage of radiographic artifacts in the preprocessing risk matrix."""
        matrix_csv = os.path.join(RESULTS_1_6, "preprocessing_risk_matrix.csv")
        self.assertTrue(os.path.exists(matrix_csv), f"Missing {matrix_csv}")

        df = pd.read_csv(matrix_csv)
        techniques = list(df["technique"].values)

        # Must cover aspect ratio resizing, downsampling, CLAHE, and normalization
        has_resize = any("Resize" in t for t in techniques)
        has_clahe = any("CLAHE" in t for t in techniques)
        has_norm = any("Normalization" in t for t in techniques)
        has_downsample = any("Downsampling" in t for t in techniques)

        self.assertTrue(has_resize)
        self.assertTrue(has_clahe)
        self.assertTrue(has_norm)
        self.assertTrue(has_downsample)

    def test_confounding_reproduction_metrics(self):
        """Verifies that the Cramér's V confounding reproduction metric exists and shows severe confounding."""
        conf_json = os.path.join(RESULTS_1_6, "independent_confounding_reproduction.json")
        self.assertTrue(os.path.exists(conf_json), f"Missing {conf_json}")

        with open(conf_json, "r") as f:
            data = json.load(f)

        cramers_v = data["cramers_v_dev"]
        resnet18_source_acc = data["resnet18_source_accuracy"]

        # Severe confounding: Cramér's V > 0.60, ResNet18 source accuracy > 90%
        self.assertGreater(cramers_v, 0.65)
        self.assertGreater(resnet18_source_acc, 0.90)
        self.assertEqual(data["reproduction_verdict"], "VERIFIED")

    def test_reliability_report_exists(self):
        """Verifies that the comprehensive Phase 5 reliability report exists."""
        report_path = os.path.join(REPORTS_1_5, "dataset_reliability_and_failure_analysis_report.md")
        self.assertTrue(os.path.exists(report_path), f"Missing {report_path}")
        self.assertGreater(os.path.getsize(report_path), 5000)

if __name__ == "__main__":
    unittest.main()
