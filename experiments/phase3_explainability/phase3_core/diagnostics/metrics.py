"""
ClinFusion AI — Phase 3 Diagnostic Performance Suite
Computes full diagnostic evaluation metrics, confidence intervals, ROC-AUC, PR-AUC, and confusion matrices.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, precision_recall_curve, auc, confusion_matrix
)

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def evaluate_diagnostic_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, Any]:
    """
    Evaluates complete diagnostic metrics over multi-class predictions.
    """
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    try:
        roc_ovr = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
    except Exception:
        roc_ovr = None
        
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    
    # Class-wise metrics
    per_class = {}
    roc_curves_data = {}
    pr_curves_data = {}
    
    for c_idx, c_name in enumerate(CLASS_NAMES):
        tp = int(cm[c_idx, c_idx])
        fn = int(np.sum(cm[c_idx, :]) - tp)
        fp = int(np.sum(cm[:, c_idx]) - tp)
        tn = int(len(y_true) - tp - fn - fp)
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
        f1_c = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        
        # ROC and PR curves
        bin_true = (y_true == c_idx).astype(int)
        c_prob = y_prob[:, c_idx]
        
        fpr, tpr, _ = roc_curve(bin_true, c_prob)
        c_roc_auc = float(auc(fpr, tpr))
        
        prec, rec, _ = precision_recall_curve(bin_true, c_prob)
        c_pr_auc = float(auc(rec, prec))
        
        per_class[c_name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
            "f1": f1_c,
            "roc_auc": c_roc_auc,
            "pr_auc": c_pr_auc
        }
        
        roc_curves_data[c_name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": c_roc_auc}
        pr_curves_data[c_name] = {"precision": prec.tolist(), "recall": rec.tolist(), "auc": c_pr_auc}
        
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_precision": float(prec_m),
        "macro_recall": float(rec_m),
        "macro_f1": float(f1_m),
        "weighted_f1": float(f1_w),
        "roc_auc_ovr": roc_ovr,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "roc_curves": roc_curves_data,
        "pr_curves": pr_curves_data
    }

def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Computes non-parametric bootstrap 95% confidence interval for a scalar metric.
    Returns: (point_estimate, ci_lower, ci_upper)
    """
    np.random.seed(seed)
    n = len(y_true)
    point_est = float(metric_fn(y_true, y_pred, y_prob))
    
    boot_vals = []
    for _ in range(n_bootstraps):
        idx = np.random.choice(n, size=n, replace=True)
        try:
            val = metric_fn(y_true[idx], y_pred[idx], y_prob[idx])
            if val is not None and not np.isnan(val):
                boot_vals.append(val)
        except Exception:
            continue
            
    if len(boot_vals) > 0:
        ci_lower = float(np.percentile(boot_vals, 2.5))
        ci_upper = float(np.percentile(boot_vals, 97.5))
    else:
        ci_lower, ci_upper = point_est, point_est
        
    return point_est, ci_lower, ci_upper
