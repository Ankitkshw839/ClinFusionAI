"""
Unit Tests for Phase 3 Calibration Metrics and Temperature Scaling
"""

import unittest
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phase3_core.calibration.metrics import compute_calibration_metrics, ModelCalibrator

class TestCalibration(unittest.TestCase):
    def test_perfect_calibration(self):
        # 100 samples with 1.0 confidence and 100% accuracy
        y_true = np.array([0]*50 + [1]*50)
        probs = np.zeros((100, 2))
        probs[:50, 0] = 1.0
        probs[50:, 1] = 1.0
        
        metrics = compute_calibration_metrics(y_true, probs, num_bins=10)
        self.assertAlmostEqual(metrics["ece"], 0.0)
        self.assertAlmostEqual(metrics["brier_score"], 0.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)

    def test_overconfident_calibration(self):
        # Confidence 0.9, but accuracy 0.5 -> large calibration gap
        y_true = np.array([0]*50 + [1]*50)
        probs = np.zeros((100, 2))
        probs[:, 0] = 0.9
        probs[:, 1] = 0.1
        
        metrics = compute_calibration_metrics(y_true, probs, num_bins=10)
        self.assertGreater(metrics["ece"], 0.3)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)

    def test_temperature_scaling_optimization(self):
        # Overconfident logits where correct class has high logits
        val_logits = np.array([
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 10.0, 0.0],
            [10.0, 0.0, 0.0],
        ] * 20)
        # Induce some misclassifications
        val_labels = np.array([0, 1, 2, 0, 1] * 20)
        
        calibrator = ModelCalibrator()
        temp = calibrator.fit(val_logits, val_labels)
        self.assertGreater(temp, 1.0, "Overconfident logits should produce Temperature > 1.0")
        
        cal_probs = calibrator.predict_calibrated_probs(val_logits)
        self.assertEqual(cal_probs.shape, val_logits.shape)
        np.testing.assert_allclose(np.sum(cal_probs, axis=1), 1.0, atol=1e-5)

if __name__ == "__main__":
    unittest.main()
