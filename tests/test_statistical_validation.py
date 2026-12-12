"""
ClinFusionAI — Unit Tests for Phase 3 Statistical Validation
Verifies validity of:
1. Standalone 95% bootstrap confidence intervals (B=2,500)
2. Per-class bootstrap confidence intervals
3. Formal pairwise statistical hypothesis tests (t-test, Mann-Whitney U, Wilcoxon, McNemar)
4. RSNA pneumonia localization statistical comparisons
5. Publication visualization artifacts
"""

import os
import unittest
import pandas as pd

BASE_DIR = r"D:\ClinFusionAI"
RESULTS_DIR = os.path.join(BASE_DIR, r"experiments\phase2_3_four_model_baselines\results")
VIZ_DIR = os.path.join(BASE_DIR, r"experiments\phase2_3_four_model_baselines\visualizations")

class TestStatisticalValidation(unittest.TestCase):

    def test_standalone_confidence_intervals(self):
        csv_path = os.path.join(RESULTS_DIR, "standalone_model_bootstrap_cis.csv")
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")

        df = pd.read_csv(csv_path)
        expected_models = {"swin_tiny", "densenet121", "resnet50", "efficientnet_b0"}
        expected_metrics = {"Precision", "Recall", "F1-Score", "ROC-AUC"}

        self.assertEqual(set(df["Architecture"].unique()), expected_models)
        self.assertEqual(set(df["Metric"].unique()), expected_metrics)
        self.assertEqual(len(df), 16)  # 4 models * 4 metrics

        for _, row in df.iterrows():
            pt = row["Point_Estimate"]
            low = row["95CI_Lower"]
            high = row["95CI_Upper"]
            se = row["Std_Error"]
            rounds = row["Bootstrap_Rounds"]

            self.assertEqual(rounds, 2500)
            self.assertGreater(se, 0.0)
            self.assertLessEqual(low, pt + 0.005, f"Lower CI {low} exceeds point {pt} for {row['Architecture']} {row['Metric']}")
            self.assertGreaterEqual(high, pt - 0.005, f"Upper CI {high} is less than point {pt} for {row['Architecture']} {row['Metric']}")
            self.assertGreaterEqual(pt, 0.0)
            self.assertLessEqual(pt, 1.0)

    def test_per_class_confidence_intervals(self):
        csv_path = os.path.join(RESULTS_DIR, "per_class_bootstrap_cis.csv")
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")

        df = pd.read_csv(csv_path)
        expected_classes = {"Normal", "Pneumonia", "COVID-19"}
        self.assertEqual(set(df["Class"].unique()), expected_classes)
        self.assertEqual(len(df), 48)  # 4 models * 3 classes * 4 metrics

        for _, row in df.iterrows():
            low = row["95CI_Lower"]
            pt = row["Point_Estimate"]
            high = row["95CI_Upper"]
            self.assertLessEqual(low, pt + 0.01)
            self.assertGreaterEqual(high, pt - 0.01)

    def test_formal_pairwise_statistical_tests(self):
        csv_path = os.path.join(RESULTS_DIR, "formal_pairwise_statistical_tests.csv")
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")

        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 6)  # 6 pairs for 4 models

        for _, row in df.iterrows():
            m1 = row["Model_1"]
            m2 = row["Model_2"]

            # Acc and F1 in valid range
            self.assertTrue(0.0 <= row["M1_Acc"] <= 1.0)
            self.assertTrue(0.0 <= row["M2_Acc"] <= 1.0)
            self.assertTrue(0.0 <= row["M1_F1"] <= 1.0)
            self.assertTrue(0.0 <= row["M2_F1"] <= 1.0)

            # Test p-values in [0, 1]
            t_p = float(row["Paired_t_pVal"])
            mw_p = float(row["MannWhitney_U_pVal"])
            w_p = float(row["Wilcoxon_pVal"])
            mcn_p_unadj = float(row["McNemar_pVal_Unadj"])
            mcn_p_holm = float(row["McNemar_pVal_Holm"])

            self.assertTrue(0.0 <= t_p <= 1.0)
            self.assertTrue(0.0 <= mw_p <= 1.0)
            self.assertTrue(0.0 <= w_p <= 1.0)
            self.assertTrue(0.0 <= mcn_p_unadj <= 1.0)
            self.assertTrue(0.0 <= mcn_p_holm <= 1.0)
            # Holm adjustment check
            self.assertGreaterEqual(mcn_p_holm, mcn_p_unadj - 1e-6)

        # Check ResNet50 vs EfficientNet-B0 Holm-Bonferroni non-significance (p ~ 0.7016)
        res_eff = df[(df["Model_1"] == "resnet50") & (df["Model_2"] == "efficientnet_b0")].iloc[0]
        self.assertFalse(res_eff["Significant_Holm_05"])

    def test_localization_statistical_validation(self):
        csv_path = os.path.join(RESULTS_DIR, "localization_statistical_validation.csv")
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")

        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 4)

        # DenseNet must concentrate significantly more energy inside box than Swin
        energy_row = df[df["Localization_Metric"] == "energy_inside_box"].iloc[0]
        self.assertGreater(energy_row["DenseNet121_Mean"], energy_row["Swin_Tiny_Mean"])
        self.assertTrue(energy_row["Significant_05"])

    def test_visualizations_exist(self):
        expected_figs = [
            "statistical_forest_plots.png",
            "roc_curves_with_confidence_bands.png",
            "localization_statistical_boxplots.png",
            "pairwise_hypothesis_matrix.png"
        ]
        for fig_name in expected_figs:
            fig_path = os.path.join(VIZ_DIR, fig_name)
            self.assertTrue(os.path.exists(fig_path), f"Missing figure: {fig_path}")
            self.assertGreater(os.path.getsize(fig_path), 50_000, f"Figure too small: {fig_path}")

if __name__ == "__main__":
    unittest.main()
