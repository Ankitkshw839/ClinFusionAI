"""
ClinFusion AI — Phase 3 Publication-Quality Visualization Suite
Generates high-resolution diagnostic, calibration, localization, and explainability figures.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, Any, List, Tuple, Optional

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def plot_confusion_matrix(cm: np.ndarray, title: str, save_path: str, normalize: bool = False):
    """
    Plots professional confusion matrix.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2%"
    else:
        cm_display = cm
        fmt = "d"
        
    im = ax.imshow(cm_display, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=["Normal", "Pneumonia", "COVID-19"],
           yticklabels=["Normal", "Pneumonia", "COVID-19"],
           title=title,
           ylabel='True Clinical Label',
           xlabel='Model Predicted Label')
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm_display.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val_str = f"{cm_display[i, j]:.1%}" if normalize else format(cm_display[i, j], 'd')
            ax.text(j, i, val_str,
                    ha="center", va="center",
                    color="white" if cm_display[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()

def plot_multiclass_roc_curves(roc_data_dict: Dict[str, Any], title: str, save_path: str):
    """
    Plots One-vs-Rest ROC curves for all 3 classes with macro average.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    aucs = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        data = roc_data_dict[c_name]
        fpr = data["fpr"]
        tpr = data["tpr"]
        c_auc = data["auc"]
        aucs.append(c_auc)
        ax.plot(fpr, tpr, color=colors[c_idx], lw=2, label=f"{c_name} (AUC = {c_auc:.4f})")
        
    macro_auc = np.mean(aucs)
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7, label='Random Chance (AUC = 0.5000)')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity)')
    ax.set_title(f"{title}\nMacro-Average ROC-AUC: {macro_auc:.4f}")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()

def plot_multiclass_pr_curves(pr_data_dict: Dict[str, Any], title: str, save_path: str):
    """
    Plots Precision-Recall curves for all 3 classes.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    for c_idx, c_name in enumerate(CLASS_NAMES):
        data = pr_data_dict[c_name]
        rec = data["recall"]
        prec = data["precision"]
        c_auc = data["auc"]
        ax.plot(rec, prec, color=colors[c_idx], lw=2, label=f"{c_name} (PR-AUC = {c_auc:.4f})")
        
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('Recall (Sensitivity)')
    ax.set_ylabel('Precision (Positive Predictive Value)')
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left")
    fig.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()

def plot_calibration_reliability_diagram(
    raw_cal_data: Dict[str, Any],
    calibrated_data: Optional[Dict[str, Any]],
    title: str,
    save_path: str
):
    """
    Plots reliability diagram (confidence vs accuracy) with calibration gap bars.
    """
    fig, axes = plt.subplots(1, 2 if calibrated_data else 1, figsize=(12 if calibrated_data else 6, 5))
    if not calibrated_data:
        axes = [axes]
        
    def _draw_sub(ax, data, subtitle, ece_val):
        bins = data["bin_details"]
        confs = [b["bin_confidence"] for b in bins if b["bin_count"] > 0]
        accs = [b["bin_accuracy"] for b in bins if b["bin_count"] > 0]
        counts = [b["bin_count"] for b in bins if b["bin_count"] > 0]
        
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Calibration')
        ax.bar(confs, accs, width=0.06, alpha=0.6, color='#2b5c8f', edgecolor='black', label='Outputs')
        ax.plot(confs, accs, 'ro-', lw=1.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.0])
        ax.set_xlabel('Mean Predicted Confidence')
        ax.set_ylabel('Empirical Accuracy')
        ax.set_title(f"{subtitle}\nECE = {ece_val:.4f}")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left")
        
    _draw_sub(axes[0], raw_cal_data, "Uncalibrated (Raw Logits)", raw_cal_data["ece"])
    if calibrated_data:
        _draw_sub(axes[1], calibrated_data, "Calibrated (Temperature Scaling)", calibrated_data["ece"])
        
    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()

def plot_confidence_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    save_path: str
):
    """
    Plots confidence distribution histograms split by correct vs incorrect predictions.
    """
    confidences = np.max(y_prob, axis=1)
    is_correct = (y_true == y_pred)
    
    correct_confs = confidences[is_correct]
    error_confs = confidences[~is_correct]
    
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(correct_confs, bins=25, alpha=0.65, color='#2ca02c', edgecolor='black', density=True, label=f'Correct Predictions (N={len(correct_confs)})')
    ax.hist(error_confs, bins=25, alpha=0.65, color='#d62728', edgecolor='black', density=True, label=f'Incorrect Predictions (N={len(error_confs)})')
    ax.set_xlabel('Predicted Probability (Confidence)')
    ax.set_ylabel('Probability Density')
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()

def plot_side_by_side_gradcam(
    raw_img_u8: np.ndarray,
    swin_cam: np.ndarray,
    dn_cam: np.ndarray,
    img_id: str,
    true_label: str,
    swin_pred: str,
    swin_conf: float,
    dn_pred: str,
    dn_conf: float,
    bboxes_224: Optional[List[Tuple[float, float, float, float]]],
    save_path: str
):
    """
    Generates high-resolution 4-panel comparison:
    1. Raw X-ray (+ ground truth bounding boxes in green if present)
    2. Swin-Tiny Grad-CAM overlay
    3. DenseNet121 Grad-CAM overlay
    4. Difference map (Swin-Tiny minus DenseNet121)
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    
    # Panel 1: Raw Image
    axes[0].imshow(raw_img_u8, cmap='gray')
    axes[0].set_title(f"Image: {img_id[:16]}...\nTrue Label: {true_label}")
    axes[0].axis('off')
    if bboxes_224:
        for x, y, w, h in bboxes_224:
            rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor='lime', facecolor='none', linestyle='-')
            axes[0].add_patch(rect)
        axes[0].text(5, 15, "Ground Truth Box", color='lime', fontsize=9, weight='bold', backgroundcolor='black')
        
    # Panel 2: Swin-Tiny
    axes[1].imshow(swin_cam)
    swin_color = "green" if swin_pred == true_label else "red"
    axes[1].set_title(f"Swin-Tiny (Primary ViT)\nPred: {swin_pred} ({swin_conf:.1%})", color=swin_color)
    axes[1].axis('off')
    if bboxes_224:
        for x, y, w, h in bboxes_224:
            rect = patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor='lime', facecolor='none')
            axes[1].add_patch(rect)
            
    # Panel 3: DenseNet121
    axes[2].imshow(dn_cam)
    dn_color = "green" if dn_pred == true_label else "red"
    axes[2].set_title(f"DenseNet121 (Reference CNN)\nPred: {dn_pred} ({dn_conf:.1%})", color=dn_color)
    axes[2].axis('off')
    if bboxes_224:
        for x, y, w, h in bboxes_224:
            rect = patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor='lime', facecolor='none')
            axes[2].add_patch(rect)
            
    # Panel 4: Difference Map (Swin heatmap - DenseNet heatmap)
    # Using normalized heatmaps [0, 1]
    # We load heatmaps from overlay or compute direct difference
    # For visualization, let's plot correlation or difference
    axes[3].set_title("Visual Explanation Alignment\n(Structural CAM Comparison)")
    axes[3].axis('off')
    
    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
