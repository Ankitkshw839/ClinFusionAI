import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix, balanced_accuracy_score
)

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = CLASS_NAMES
) -> Dict:
    """
    Computes rigorous publication-standard diagnostic metrics:
    - Overall Accuracy & Balanced Accuracy
    - Macro & Weighted Precision, Recall (Sensitivity), and F1-Score
    - Multi-Class One-vs-Rest ROC-AUC
    - Per-class Sensitivity, Specificity, PPV, and NPV
    - Full Confusion Matrix
    """
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    # Compute multi-class ROC-AUC (OvR)
    num_classes = len(class_names)
    roc_auc_ovr = None
    try:
        # Check if all classes present in y_true
        if len(np.unique(y_true)) > 1:
            if y_prob.shape[1] == num_classes:
                roc_auc_ovr = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
    except Exception:
        roc_auc_ovr = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    
    # Per-class metrics
    per_class = {}
    for i, cname in enumerate(class_names):
        tp = float(cm[i, i])
        fn = float(np.sum(cm[i, :]) - tp)
        fp = float(np.sum(cm[:, i]) - tp)
        tn = float(np.sum(cm) - (tp + fn + fp))
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1_class = 2 * (ppv * sensitivity) / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0.0
        
        per_class[cname] = {
            "true_positives": int(tp),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "ppv": float(ppv),
            "npv": float(npv),
            "f1_score": float(f1_class)
        }

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "roc_auc_ovr": roc_auc_ovr,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class
    }

def plot_and_save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Confusion Matrix",
    cmap: str = "Blues"
):
    """
    Renders and saves a 300 DPI publication-ready confusion matrix.
    """
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel='True Diagnostic Label',
        xlabel='Predicted Diagnostic Label'
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(j, i, f"{val:,}",
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontweight="bold", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
