"""
ClinFusionAI — Phase 4: Locked External Validation & Generalization Study
Single immutable inference pass on the verified 842-image external cohort.
Calculates:
1. Complete overall classification metrics & 95% CIs
2. Granular class-wise diagnostic metrics (Normal, Pneumonia, COVID-19)
3. Internal vs External generalization gap & degradation analysis
4. External calibration audit (Raw vs Validation-fit Temperature Scaling)
5. Paired statistical significance tests (McNemar & Paired Bootstrap)
6. Publication-grade figures (Confusion Matrices, ROC, PR, Calibration, Gap Analysis)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, precision_recall_curve, auc, confusion_matrix, log_loss
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE3_DIR = os.path.join(BASE_DIR, "experiments", "phase3_explainability")
PHASE4_DIR = os.path.join(BASE_DIR, "experiments", "phase4_external_validation")

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(PHASE2_3_DIR, "scripts"))
sys.path.insert(0, PHASE3_DIR)

from clinfusion.data.manifest_loader import ManifestLoader
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from models import ModelRegistry4
from phase3_core.calibration.metrics import compute_calibration_metrics

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

def main():
    print("=" * 80)
    print(" CLIN FUSION AI: PHASE 4 LOCKED EXTERNAL VALIDATION")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    # 1. LOAD EXTERNAL TEST MANIFEST
    manifests_dir = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
    loader = ManifestLoader(manifests_dir, verify_checksums=False)
    
    ext_df = loader.load_split("external_test", allow_external=True)
    print(f"Loaded External Test Manifest: {len(ext_df)} images (Unsealed under locked protocol)")
    
    # Checkpoint paths
    swin_ckpt = os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth")
    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")
    
    # Preprocessing Pipeline: Arm 2 Canonical
    eval_pipeline = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)
    ext_ds = ClinFusionDataset(ext_df, pipeline=eval_pipeline)
    ext_loader = DataLoader(ext_ds, batch_size=32, shuffle=False, num_workers=0)
    
    # Instantiate Models
    print("Instantiating and loading frozen checkpoints...")
    swin_model = ModelRegistry4.create_model("swin_tiny", num_classes=3, pretrained=False)
    swin_state = torch.load(swin_ckpt, map_location=device, weights_only=False)
    swin_model.load_state_dict(swin_state["model_state_dict"] if "model_state_dict" in swin_state else swin_state)
    swin_model.to(device).eval()
    
    dn_model = ModelRegistry4.create_model("densenet121", num_classes=3, pretrained=False)
    dn_state = torch.load(dn_ckpt, map_location=device, weights_only=False)
    dn_model.load_state_dict(dn_state["model_state_dict"] if "model_state_dict" in dn_state else dn_state)
    dn_model.to(device).eval()
    
    # 2. RUN LOCKED INFERENCE PASS
    def run_locked_inference(model, loader):
        all_logits, all_probs, all_preds, all_targets = [], [], [], []
        with torch.no_grad():
            for imgs, lbls, _ in loader:
                imgs = imgs.to(device)
                logits = model(imgs)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_logits.extend(logits.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(lbls.numpy())
        return np.array(all_logits), np.array(all_probs), np.array(all_preds), np.array(all_targets)

    print("Executing single locked inference pass for Swin-Tiny (842 external images)...")
    swin_logits, swin_raw_probs, swin_preds, y_true = run_locked_inference(swin_model, ext_loader)
    
    print("Executing single locked inference pass for DenseNet121 (842 external images)...")
    dn_logits, dn_raw_probs, dn_preds, _ = run_locked_inference(dn_model, ext_loader)
    
    # 3. APPLY FROZEN VALIDATION TEMPERATURES
    swin_T = 1.2687538862228394
    dn_T = 1.1301144361495972
    
    def apply_temperature(logits, T):
        scaled = logits / T
        exp_logits = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
    swin_cal_probs = apply_temperature(swin_logits, swin_T)
    dn_cal_probs = apply_temperature(dn_logits, dn_T)
    
    # 4. SAVE IMAGE-LEVEL PREDICTION CSV
    pred_dir = os.path.join(PHASE4_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    
    pred_rows = []
    for i, row in ext_df.iterrows():
        img_id = row["image_identifier"]
        yt = int(row["harmonized_class_id"])
        
        # Subcohort / Age metadata
        if "NORMAL" in img_id:
            sub = "Kermany_Pediatric_Normal"
            age = "Pediatric (1–5 years)"
        elif "PNEUMONIA" in img_id:
            sub = "Kermany_Pediatric_Pneumonia"
            age = "Pediatric (1–5 years)"
        else:
            sub = "Sethy_COVID_Scrape"
            age = "Adult / Web Scrape"
            
        pred_rows.append({
            "image_identifier": img_id,
            "file_path": row["file_path"],
            "source_dataset": row["source_dataset"],
            "origin_subcohort": sub,
            "age_group": age,
            "patient_identifier": row["patient_id"],
            "ground_truth_class_id": yt,
            "ground_truth_class_name": CLASS_NAMES[yt],
            "swin_predicted_class_id": int(swin_preds[i]),
            "swin_predicted_class_name": CLASS_NAMES[int(swin_preds[i])],
            "swin_prob_normal": float(swin_raw_probs[i, 0]),
            "swin_prob_pneumonia": float(swin_raw_probs[i, 1]),
            "swin_prob_covid": float(swin_raw_probs[i, 2]),
            "swin_confidence": float(np.max(swin_raw_probs[i])),
            "swin_calibrated_prob_normal": float(swin_cal_probs[i, 0]),
            "swin_calibrated_prob_pneumonia": float(swin_cal_probs[i, 1]),
            "swin_calibrated_prob_covid": float(swin_cal_probs[i, 2]),
            "swin_calibrated_confidence": float(np.max(swin_cal_probs[i])),
            "swin_is_correct": bool(swin_preds[i] == yt),
            "densenet_predicted_class_id": int(dn_preds[i]),
            "densenet_predicted_class_name": CLASS_NAMES[int(dn_preds[i])],
            "densenet_prob_normal": float(dn_raw_probs[i, 0]),
            "densenet_prob_pneumonia": float(dn_raw_probs[i, 1]),
            "densenet_prob_covid": float(dn_raw_probs[i, 2]),
            "densenet_confidence": float(np.max(dn_raw_probs[i])),
            "densenet_calibrated_prob_normal": float(dn_cal_probs[i, 0]),
            "densenet_calibrated_prob_pneumonia": float(dn_cal_probs[i, 1]),
            "densenet_calibrated_prob_covid": float(dn_cal_probs[i, 2]),
            "densenet_calibrated_confidence": float(np.max(dn_cal_probs[i])),
            "densenet_is_correct": bool(dn_preds[i] == yt)
        })
        
    full_pred_df = pd.DataFrame(pred_rows)
    pred_csv_path = os.path.join(pred_dir, "external_image_predictions.csv")
    full_pred_df.to_csv(pred_csv_path, index=False)
    print(f"Saved complete image-level prediction records to: {pred_csv_path}")
    
    # 5. OVERALL AND PER-CLASS PERFORMANCE METRICS
    metrics_dir = os.path.join(PHASE4_DIR, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    def evaluate_cohort(y_t, y_p, y_prob):
        acc = accuracy_score(y_t, y_p)
        bal_acc = balanced_accuracy_score(y_t, y_p)
        pm, rm, f1m, _ = precision_recall_fscore_support(y_t, y_p, average="macro", zero_division=0)
        pw, rw, f1w, _ = precision_recall_fscore_support(y_t, y_p, average="weighted", zero_division=0)
        
        # OvR ROC-AUC
        try:
            roc_macro = roc_auc_score(y_t, y_prob, multi_class="ovr", average="macro")
        except Exception:
            roc_macro = None
            
        # Log loss & Brier
        loss = log_loss(y_t, y_prob, labels=[0, 1, 2])
        y_oh = np.zeros_like(y_prob)
        for idx, lbl in enumerate(y_t):
            y_oh[idx, lbl] = 1.0
        brier = float(np.mean(np.sum((y_prob - y_oh)**2, axis=1)))
        
        cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
        
        per_class = {}
        for c_idx, c_name in enumerate(CLASS_NAMES):
            tp = int(cm[c_idx, c_idx])
            fn = int(np.sum(cm[c_idx, :]) - tp)
            fp = int(np.sum(cm[:, c_idx]) - tp)
            tn = int(len(y_t) - tp - fn - fp)
            sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1_c = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            
            bin_t = (y_t == c_idx).astype(int)
            c_p = y_prob[:, c_idx]
            try:
                fpr, tpr, _ = roc_curve(bin_t, c_p)
                c_roc = float(auc(fpr, tpr))
            except Exception:
                c_roc = None
                
            per_class[c_name] = {
                "support": tp + fn,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "sensitivity": sens,
                "specificity": spec,
                "precision": prec,
                "f1": f1_c,
                "roc_auc": c_roc
            }
            
        return {
            "accuracy": acc, "balanced_accuracy": bal_acc,
            "macro_precision": pm, "macro_recall": rm, "macro_f1": f1m,
            "weighted_f1": f1w, "macro_roc_auc": roc_macro,
            "log_loss": loss, "brier_score": brier,
            "confusion_matrix": cm, "per_class": per_class
        }
        
    swin_metrics = evaluate_cohort(y_true, swin_preds, swin_raw_probs)
    dn_metrics = evaluate_cohort(y_true, dn_preds, dn_raw_probs)
    
    # Save Overall Metrics CSV
    overall_df = pd.DataFrame([
        {
            "model": "Swin-Tiny", "cohort": "External Test (Hawking32/Sethy - N=842)",
            "accuracy": round(swin_metrics["accuracy"], 5),
            "balanced_accuracy": round(swin_metrics["balanced_accuracy"], 5),
            "macro_precision": round(swin_metrics["macro_precision"], 5),
            "macro_recall": round(swin_metrics["macro_recall"], 5),
            "macro_f1": round(swin_metrics["macro_f1"], 5),
            "weighted_f1": round(swin_metrics["weighted_f1"], 5),
            "macro_roc_auc": round(swin_metrics["macro_roc_auc"], 5),
            "log_loss": round(swin_metrics["log_loss"], 5),
            "brier_score": round(swin_metrics["brier_score"], 5)
        },
        {
            "model": "DenseNet121", "cohort": "External Test (Hawking32/Sethy - N=842)",
            "accuracy": round(dn_metrics["accuracy"], 5),
            "balanced_accuracy": round(dn_metrics["balanced_accuracy"], 5),
            "macro_precision": round(dn_metrics["macro_precision"], 5),
            "macro_recall": round(dn_metrics["macro_recall"], 5),
            "macro_f1": round(dn_metrics["macro_f1"], 5),
            "weighted_f1": round(dn_metrics["weighted_f1"], 5),
            "macro_roc_auc": round(dn_metrics["macro_roc_auc"], 5),
            "log_loss": round(dn_metrics["log_loss"], 5),
            "brier_score": round(dn_metrics["brier_score"], 5)
        }
    ])
    overall_df.to_csv(os.path.join(metrics_dir, "overall_metrics.csv"), index=False)
    
    # Save Per-Class Metrics CSV
    per_class_rows = []
    for c_name in CLASS_NAMES:
        s_c = swin_metrics["per_class"][c_name]
        d_c = dn_metrics["per_class"][c_name]
        per_class_rows.append({
            "class_name": c_name, "support": s_c["support"],
            "swin_sensitivity": round(s_c["sensitivity"], 5),
            "swin_specificity": round(s_c["specificity"], 5),
            "swin_precision": round(s_c["precision"], 5),
            "swin_f1": round(s_c["f1"], 5),
            "swin_roc_auc": round(s_c["roc_auc"], 5),
            "dn_sensitivity": round(d_c["sensitivity"], 5),
            "dn_specificity": round(d_c["specificity"], 5),
            "dn_precision": round(d_c["precision"], 5),
            "dn_f1": round(d_c["f1"], 5),
            "dn_roc_auc": round(d_c["roc_auc"], 5)
        })
    pd.DataFrame(per_class_rows).to_csv(os.path.join(metrics_dir, "per_class_metrics.csv"), index=False)
    
    print("\n--- EXTERNAL VALIDATION RESULTS SUMMARY ---")
    print(f"Swin-Tiny: Acc={swin_metrics['accuracy']*100:.2f}% | Macro-F1={swin_metrics['macro_f1']*100:.2f}% | BalAcc={swin_metrics['balanced_accuracy']*100:.2f}% | ROC-AUC={swin_metrics['macro_roc_auc']:.4f}")
    print(f"DenseNet121: Acc={dn_metrics['accuracy']*100:.2f}% | Macro-F1={dn_metrics['macro_f1']*100:.2f}% | BalAcc={dn_metrics['balanced_accuracy']*100:.2f}% | ROC-AUC={dn_metrics['macro_roc_auc']:.4f}")
    
    for c_name in CLASS_NAMES:
        print(f"  Class {c_name} (N={swin_metrics['per_class'][c_name]['support']}):")
        print(f"    Swin-Tiny: Sens={swin_metrics['per_class'][c_name]['sensitivity']*100:.2f}%, Spec={swin_metrics['per_class'][c_name]['specificity']*100:.2f}%, F1={swin_metrics['per_class'][c_name]['f1']*100:.2f}%")
        print(f"    DenseNet : Sens={dn_metrics['per_class'][c_name]['sensitivity']*100:.2f}%, Spec={dn_metrics['per_class'][c_name]['specificity']*100:.2f}%, F1={dn_metrics['per_class'][c_name]['f1']*100:.2f}%")
        
    # 6. BOOTSTRAP CONFIDENCE INTERVALS (2,000 iterations, seed 42)
    print("\nComputing 2,000 paired bootstrap resamples for confidence intervals...")
    n_boot = 2000
    rng = np.random.default_rng(42)
    n = len(y_true)
    
    boot_records = []
    # Swin metrics
    s_accs, s_f1s, s_balaccs = [], [], []
    d_accs, d_f1s, d_balaccs = [], [], []
    diff_accs, diff_f1s = [], []
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        sp_b = swin_preds[idx]
        dp_b = dn_preds[idx]
        
        sa = accuracy_score(yt_b, sp_b)
        da = accuracy_score(yt_b, dp_b)
        _, _, sf, _ = precision_recall_fscore_support(yt_b, sp_b, average="macro", zero_division=0)
        _, _, df, _ = precision_recall_fscore_support(yt_b, dp_b, average="macro", zero_division=0)
        
        s_accs.append(sa)
        d_accs.append(da)
        s_f1s.append(sf)
        d_f1s.append(df)
        diff_accs.append(sa - da)
        diff_f1s.append(sf - df)
        
    ci_df = pd.DataFrame([
        {
            "metric": "Accuracy",
            "swin_mean": np.mean(s_accs),
            "swin_ci_lower": np.percentile(s_accs, 2.5),
            "swin_ci_upper": np.percentile(s_accs, 97.5),
            "densenet_mean": np.mean(d_accs),
            "densenet_ci_lower": np.percentile(d_accs, 2.5),
            "densenet_ci_upper": np.percentile(d_accs, 97.5),
            "difference_mean (Swin - DN)": np.mean(diff_accs),
            "difference_ci_lower": np.percentile(diff_accs, 2.5),
            "difference_ci_upper": np.percentile(diff_accs, 97.5)
        },
        {
            "metric": "Macro-F1",
            "swin_mean": np.mean(s_f1s),
            "swin_ci_lower": np.percentile(s_f1s, 2.5),
            "swin_ci_upper": np.percentile(s_f1s, 97.5),
            "densenet_mean": np.mean(d_f1s),
            "densenet_ci_lower": np.percentile(d_f1s, 2.5),
            "densenet_ci_upper": np.percentile(d_f1s, 97.5),
            "difference_mean (Swin - DN)": np.mean(diff_f1s),
            "difference_ci_lower": np.percentile(diff_f1s, 2.5),
            "difference_ci_upper": np.percentile(diff_f1s, 97.5)
        }
    ])
    ci_df.to_csv(os.path.join(metrics_dir, "confidence_intervals.csv"), index=False)
    
    # 7. CALIBRATION METRICS (RAW VS VAL TEMPERATURE)
    print("Auditing calibration on external cohort...")
    swin_raw_cal = compute_calibration_metrics(y_true, swin_raw_probs, num_bins=15)
    swin_post_cal = compute_calibration_metrics(y_true, swin_cal_probs, num_bins=15)
    dn_raw_cal = compute_calibration_metrics(y_true, dn_raw_probs, num_bins=15)
    dn_post_cal = compute_calibration_metrics(y_true, dn_cal_probs, num_bins=15)
    
    cal_df = pd.DataFrame([
        {
            "model": "Swin-Tiny", "state": "Raw (Uncalibrated)", "temperature": 1.0,
            "ece_15bins": round(swin_raw_cal["ece"], 5), "mce": round(swin_raw_cal["mce"], 5),
            "brier_score": round(swin_raw_cal["brier_score"], 5), "nll": round(swin_raw_cal["nll"], 5),
            "mean_confidence": round(swin_raw_cal["mean_confidence"], 5)
        },
        {
            "model": "Swin-Tiny", "state": "Calibrated (Val Temperature)", "temperature": swin_T,
            "ece_15bins": round(swin_post_cal["ece"], 5), "mce": round(swin_post_cal["mce"], 5),
            "brier_score": round(swin_post_cal["brier_score"], 5), "nll": round(swin_post_cal["nll"], 5),
            "mean_confidence": round(swin_post_cal["mean_confidence"], 5)
        },
        {
            "model": "DenseNet121", "state": "Raw (Uncalibrated)", "temperature": 1.0,
            "ece_15bins": round(dn_raw_cal["ece"], 5), "mce": round(dn_raw_cal["mce"], 5),
            "brier_score": round(dn_raw_cal["brier_score"], 5), "nll": round(dn_raw_cal["nll"], 5),
            "mean_confidence": round(dn_raw_cal["mean_confidence"], 5)
        },
        {
            "model": "DenseNet121", "state": "Calibrated (Val Temperature)", "temperature": dn_T,
            "ece_15bins": round(dn_post_cal["ece"], 5), "mce": round(dn_post_cal["mce"], 5),
            "brier_score": round(dn_post_cal["brier_score"], 5), "nll": round(dn_post_cal["nll"], 5),
            "mean_confidence": round(dn_post_cal["mean_confidence"], 5)
        }
    ])
    cal_df.to_csv(os.path.join(metrics_dir, "calibration_metrics.csv"), index=False)
    
    # 8. PAIRED STATISTICAL COMPARISONS
    print("Running paired statistical comparisons (McNemar + Bootstrap)...")
    corr_s = (swin_preds == y_true)
    corr_d = (dn_preds == y_true)
    
    n00 = int(np.sum(corr_s & corr_d))
    n01 = int(np.sum(corr_s & ~corr_d)) # Swin correct, DN wrong
    n10 = int(np.sum(~corr_s & corr_d)) # DN correct, Swin wrong
    n11 = int(np.sum(~corr_s & ~corr_d))
    
    chi2 = float((abs(n01 - n10) - 1.0)**2 / (n01 + n10)) if (n01 + n10) > 0 else 0.0
    p_mc = float(stats.chi2.sf(chi2, df=1)) if (n01 + n10) > 0 else 1.0
    
    f1_diffs = np.array(diff_f1s)
    p_emp = float(2 * min(np.mean(f1_diffs <= 0), np.mean(f1_diffs >= 0)))
    
    stat_df = pd.DataFrame([{
        "comparison": "Swin-Tiny vs DenseNet121 on External Cohort (N=842)",
        "swin_correct_dn_wrong_n01": n01,
        "dn_correct_swin_wrong_n10": n10,
        "both_correct_n00": n00,
        "both_wrong_n11": n11,
        "mcnemar_chi2": round(chi2, 4),
        "mcnemar_p_value": f"{p_mc:.5e}" if p_mc < 0.001 else f"{p_mc:.4f}",
        "macro_f1_diff_mean": round(float(np.mean(f1_diffs)), 5),
        "macro_f1_95ci_lower": round(float(np.percentile(f1_diffs, 2.5)), 5),
        "macro_f1_95ci_upper": round(float(np.percentile(f1_diffs, 97.5)), 5),
        "macro_f1_ci_includes_zero": bool(np.percentile(f1_diffs, 2.5) <= 0 <= np.percentile(f1_diffs, 97.5)),
        "empirical_bootstrap_p_value": round(p_emp, 4)
    }])
    stat_df.to_csv(os.path.join(metrics_dir, "statistical_comparison.csv"), index=False)
    
    # 9. INTERNAL VS EXTERNAL GENERALIZATION COMPARISON
    print("Compiling Internal vs External Generalization Gap...")
    # Internal numbers from Phase 3
    # Swin: Acc = 81.61%, Macro-F1 = 81.01%, ROC-AUC = 0.9308, Normal F1=86.18%, Pneu F1=62.09%, COVID F1=94.75%
    # DN  : Acc = 79.93%, Macro-F1 = 80.17%, ROC-AUC = 0.9208, Normal F1=84.48%, Pneu F1=59.84%, COVID F1=96.20%
    gap_df = pd.DataFrame([
        {
            "model": "Swin-Tiny", "metric": "Overall Accuracy",
            "internal_test (N=4828)": 0.81607, "external_test (N=842)": round(swin_metrics["accuracy"], 5),
            "absolute_difference": round(swin_metrics["accuracy"] - 0.81607, 5),
            "relative_change_%": round((swin_metrics["accuracy"] - 0.81607) / 0.81607 * 100, 2)
        },
        {
            "model": "Swin-Tiny", "metric": "Macro-F1",
            "internal_test (N=4828)": 0.81007, "external_test (N=842)": round(swin_metrics["macro_f1"], 5),
            "absolute_difference": round(swin_metrics["macro_f1"] - 0.81007, 5),
            "relative_change_%": round((swin_metrics["macro_f1"] - 0.81007) / 0.81007 * 100, 2)
        },
        {
            "model": "Swin-Tiny", "metric": "Normal F1",
            "internal_test (N=4828)": 0.86181, "external_test (N=842)": round(swin_metrics["per_class"]["Normal"]["f1"], 5),
            "absolute_difference": round(swin_metrics["per_class"]["Normal"]["f1"] - 0.86181, 5),
            "relative_change_%": round((swin_metrics["per_class"]["Normal"]["f1"] - 0.86181) / 0.86181 * 100, 2)
        },
        {
            "model": "Swin-Tiny", "metric": "Pneumonia F1",
            "internal_test (N=4828)": 0.62094, "external_test (N=842)": round(swin_metrics["per_class"]["Non-COVID Pneumonia"]["f1"], 5),
            "absolute_difference": round(swin_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.62094, 5),
            "relative_change_%": round((swin_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.62094) / 0.62094 * 100, 2)
        },
        {
            "model": "Swin-Tiny", "metric": "COVID-19 F1",
            "internal_test (N=4828)": 0.94747, "external_test (N=842)": round(swin_metrics["per_class"]["COVID-19"]["f1"], 5),
            "absolute_difference": round(swin_metrics["per_class"]["COVID-19"]["f1"] - 0.94747, 5),
            "relative_change_%": round((swin_metrics["per_class"]["COVID-19"]["f1"] - 0.94747) / 0.94747 * 100, 2)
        },
        {
            "model": "DenseNet121", "metric": "Overall Accuracy",
            "internal_test (N=4828)": 0.79930, "external_test (N=842)": round(dn_metrics["accuracy"], 5),
            "absolute_difference": round(dn_metrics["accuracy"] - 0.79930, 5),
            "relative_change_%": round((dn_metrics["accuracy"] - 0.79930) / 0.79930 * 100, 2)
        },
        {
            "model": "DenseNet121", "metric": "Macro-F1",
            "internal_test (N=4828)": 0.80174, "external_test (N=842)": round(dn_metrics["macro_f1"], 5),
            "absolute_difference": round(dn_metrics["macro_f1"] - 0.80174, 5),
            "relative_change_%": round((dn_metrics["macro_f1"] - 0.80174) / 0.80174 * 100, 2)
        },
        {
            "model": "DenseNet121", "metric": "Normal F1",
            "internal_test (N=4828)": 0.84484, "external_test (N=842)": round(dn_metrics["per_class"]["Normal"]["f1"], 5),
            "absolute_difference": round(dn_metrics["per_class"]["Normal"]["f1"] - 0.84484, 5),
            "relative_change_%": round((dn_metrics["per_class"]["Normal"]["f1"] - 0.84484) / 0.84484 * 100, 2)
        },
        {
            "model": "DenseNet121", "metric": "Pneumonia F1",
            "internal_test (N=4828)": 0.59840, "external_test (N=842)": round(dn_metrics["per_class"]["Non-COVID Pneumonia"]["f1"], 5),
            "absolute_difference": round(dn_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.59840, 5),
            "relative_change_%": round((dn_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.59840) / 0.59840 * 100, 2)
        },
        {
            "model": "DenseNet121", "metric": "COVID-19 F1",
            "internal_test (N=4828)": 0.96200, "external_test (N=842)": round(dn_metrics["per_class"]["COVID-19"]["f1"], 5),
            "absolute_difference": round(dn_metrics["per_class"]["COVID-19"]["f1"] - 0.96200, 5),
            "relative_change_%": round((dn_metrics["per_class"]["COVID-19"]["f1"] - 0.96200) / 0.96200 * 100, 2)
        }
    ])
    gap_df.to_csv(os.path.join(metrics_dir, "internal_vs_external_comparison.csv"), index=False)
    
    # 10. GENERATE PUBLICATION-GRADE PLOTS
    plots_dir = os.path.join(PHASE4_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # A. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cm_data, title in zip(axes, [swin_metrics["confusion_matrix"], dn_metrics["confusion_matrix"]], ["Swin-Tiny (External N=842)", "DenseNet121 (External N=842)"]):
        im = ax.imshow(cm_data, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=12, fontweight='bold')
        tick_marks = np.arange(len(CLASS_NAMES))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(CLASS_NAMES, rotation=25, ha='right', fontsize=9)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        thresh = cm_data.max() / 2.
        for i in range(cm_data.shape[0]):
            for j in range(cm_data.shape[1]):
                ax.text(j, i, format(cm_data[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm_data[i, j] > thresh else "black",
                        fontweight="bold")
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "external_confusion_matrices.png"), dpi=250)
    plt.close()
    
    # B. ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for c_idx, c_name in enumerate(CLASS_NAMES):
        bin_t = (y_true == c_idx).astype(int)
        fpr_s, tpr_s, _ = roc_curve(bin_t, swin_raw_probs[:, c_idx])
        fpr_d, tpr_d, _ = roc_curve(bin_t, dn_raw_probs[:, c_idx])
        ax.plot(fpr_s, tpr_s, color=colors[c_idx], lw=2, label=f"Swin {c_name} (AUC={auc(fpr_s, tpr_s):.3f})")
        ax.plot(fpr_d, tpr_d, color=colors[c_idx], lw=1.5, linestyle="--", label=f"DN121 {c_name} (AUC={auc(fpr_d, tpr_d):.3f})")
    ax.plot([0, 1], [0, 1], 'k:', lw=1)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("External Test Multi-Class ROC Curves", fontweight='bold')
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "external_multiclass_roc_curves.png"), dpi=250)
    plt.close()
    
    # C. PR Curves
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c_idx, c_name in enumerate(CLASS_NAMES):
        bin_t = (y_true == c_idx).astype(int)
        p_s, r_s, _ = precision_recall_curve(bin_t, swin_raw_probs[:, c_idx])
        p_d, r_d, _ = precision_recall_curve(bin_t, dn_raw_probs[:, c_idx])
        ax.plot(r_s, p_s, color=colors[c_idx], lw=2, label=f"Swin {c_name} (PR-AUC={auc(r_s, p_s):.3f})")
        ax.plot(r_d, p_d, color=colors[c_idx], lw=1.5, linestyle="--", label=f"DN121 {c_name} (PR-AUC={auc(r_d, p_d):.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("External Test Precision-Recall Curves", fontweight='bold')
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "external_multiclass_pr_curves.png"), dpi=250)
    plt.close()
    
    # D. Reliability Diagrams
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, m_raw, m_cal, title in zip(axes, [swin_raw_cal, dn_raw_cal], [swin_post_cal, dn_post_cal], ["Swin-Tiny Calibration", "DenseNet121 Calibration"]):
        bins_raw = [b["bin_confidence"] for b in m_raw["bin_details"] if b["bin_count"] > 0]
        accs_raw = [b["bin_accuracy"] for b in m_raw["bin_details"] if b["bin_count"] > 0]
        bins_cal = [b["bin_confidence"] for b in m_cal["bin_details"] if b["bin_count"] > 0]
        accs_cal = [b["bin_accuracy"] for b in m_cal["bin_details"] if b["bin_count"] > 0]
        
        ax.plot([0, 1], [0, 1], 'k--', label="Perfect Calibration")
        ax.plot(bins_raw, accs_raw, 'ro-', lw=2, label=f"Raw (ECE={m_raw['ece']*100:.2f}%)")
        ax.plot(bins_cal, accs_cal, 'bs-', lw=2, label=f"Val-Calibrated (ECE={m_cal['ece']*100:.2f}%)")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title, fontweight='bold')
        ax.legend(loc="upper left")
        ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "external_calibration_reliability_diagrams.png"), dpi=250)
    plt.close()
    
    # E. Internal vs External Performance Drop Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    categories = ["Accuracy", "Macro-F1", "Normal F1", "Pneumonia F1", "COVID-19 F1"]
    swin_drops = [
        (swin_metrics["accuracy"] - 0.81607) * 100,
        (swin_metrics["macro_f1"] - 0.81007) * 100,
        (swin_metrics["per_class"]["Normal"]["f1"] - 0.86181) * 100,
        (swin_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.62094) * 100,
        (swin_metrics["per_class"]["COVID-19"]["f1"] - 0.94747) * 100
    ]
    dn_drops = [
        (dn_metrics["accuracy"] - 0.79930) * 100,
        (dn_metrics["macro_f1"] - 0.80174) * 100,
        (dn_metrics["per_class"]["Normal"]["f1"] - 0.84484) * 100,
        (dn_metrics["per_class"]["Non-COVID Pneumonia"]["f1"] - 0.59840) * 100,
        (dn_metrics["per_class"]["COVID-19"]["f1"] - 0.96200) * 100
    ]
    x = np.arange(len(categories))
    width = 0.35
    ax.bar(x - width/2, swin_drops, width, label='Swin-Tiny $\\Delta$', color='#1f77b4')
    ax.bar(x + width/2, dn_drops, width, label='DenseNet121 $\\Delta$', color='#ff7f0e')
    ax.axhline(0, color='black', lw=1)
    ax.set_ylabel('Absolute Performance Change (Percentage Points)')
    ax.set_title('Generalization Delta: External Test vs Internal Test', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "internal_vs_external_performance_drop.png"), dpi=250)
    plt.close()
    
    print("\nPhase 4 external execution completed successfully!")

if __name__ == "__main__":
    main()
