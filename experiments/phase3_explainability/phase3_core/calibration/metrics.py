"""
ClinFusion AI — Phase 3 Calibration & Confidence Metrics
Implements:
1. Expected Calibration Error (ECE)
2. Maximum Calibration Error (MCE)
3. Brier Score (Multi-class Mean Squared Error of Probabilities)
4. Negative Log-Likelihood (NLL)
5. Temperature Scaling Optimizer (Learned exclusively on validation logits)
6. Reliability Diagram data generator
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Tuple, List, Optional

def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_bins: int = 15
) -> Dict[str, Any]:
    """
    Computes ECE, MCE, Brier score, and NLL from true class labels and predicted probabilities.
    y_true: [N] int in {0..C-1}
    probs: [N, C] float in [0, 1]
    """
    N, C = probs.shape
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    
    # 1. Brier Score: Mean squared error between one-hot ground truth and probability vectors
    y_one_hot = np.zeros_like(probs)
    for i, t in enumerate(y_true):
        y_one_hot[i, t] = 1.0
    brier_score = float(np.mean(np.sum((probs - y_one_hot)**2, axis=1)))
    
    # 2. Negative Log-Likelihood
    eps = 1e-12
    clipped_probs = np.clip(probs, eps, 1.0)
    true_class_probs = clipped_probs[np.arange(N), y_true]
    nll = float(-np.mean(np.log(true_class_probs)))
    
    # 3. Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    
    bin_data = []
    
    for b in range(num_bins):
        b_low, b_high = bin_boundaries[b], bin_boundaries[b + 1]
        in_bin = (confidences > b_low) & (confidences <= b_high) if b > 0 else (confidences >= b_low) & (confidences <= b_high)
        bin_count = int(np.sum(in_bin))
        
        if bin_count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            gap = abs(bin_acc - bin_conf)
            ece += (bin_count / N) * gap
            mce = max(mce, gap)
        else:
            bin_acc = 0.0
            bin_conf = 0.0
            gap = 0.0
            
        bin_data.append({
            "bin_idx": b,
            "bin_lower": float(b_low),
            "bin_upper": float(b_high),
            "bin_count": bin_count,
            "bin_accuracy": bin_acc,
            "bin_confidence": bin_conf,
            "calibration_gap": float(gap)
        })
        
    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier_score,
        "nll": nll,
        "mean_confidence": float(np.mean(confidences)),
        "accuracy": float(np.mean(accuracies)),
        "bin_details": bin_data
    }

class ModelCalibrator:
    """
    Learns scalar Temperature Scaling parameter T > 0 strictly on VALIDATION logits.
    """
    def __init__(self):
        self.temperature = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray, lr: float = 0.01, max_iter: int = 100) -> float:
        """
        Optimizes Temperature T on validation logits using CrossEntropyLoss / NLL.
        """
        val_logits_t = torch.tensor(val_logits, dtype=torch.float32)
        val_labels_t = torch.tensor(val_labels, dtype=torch.long)
        
        T_param = nn.Parameter(torch.ones(1) * 1.5)
        optimizer = optim.LBFGS([T_param], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()
        
        def closure():
            optimizer.zero_grad()
            # Enforce positive temperature
            T_val = torch.clamp(T_param, min=0.01, max=10.0)
            scaled_logits = val_logits_t / T_val
            loss = criterion(scaled_logits, val_labels_t)
            loss.backward()
            return loss
            
        optimizer.step(closure)
        self.temperature = float(torch.clamp(T_param, min=0.01, max=10.0).item())
        return self.temperature

    def predict_calibrated_probs(self, logits: np.ndarray) -> np.ndarray:
        """
        Scales logits by learned temperature T and applies softmax.
        """
        scaled_logits = logits / self.temperature
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
