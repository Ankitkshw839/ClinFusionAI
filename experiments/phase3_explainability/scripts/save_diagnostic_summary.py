import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\ClinFusionAI\experiments\phase3_explainability")
from phase3_core.diagnostics.metrics import evaluate_diagnostic_performance

BASE_DIR = r"D:\ClinFusionAI"
PHASE3_DIR = os.path.join(BASE_DIR, "experiments", "phase3_explainability")
pred_dir = os.path.join(PHASE3_DIR, "results", "predictions")

swin_pred_df = pd.read_csv(os.path.join(pred_dir, "swin_tiny_phase3_predictions.csv"))
dn_pred_df = pd.read_csv(os.path.join(pred_dir, "densenet121_phase3_predictions.csv"))

y_true = swin_pred_df["y_true"].values
swin_preds = swin_pred_df["y_pred"].values
swin_probs = swin_pred_df[["prob_normal", "prob_pneumonia", "prob_covid"]].values

dn_preds = dn_pred_df["y_pred"].values
dn_probs = dn_pred_df[["prob_normal", "prob_pneumonia", "prob_covid"]].values

swin_diag = evaluate_diagnostic_performance(y_true, swin_preds, swin_probs)
dn_diag = evaluate_diagnostic_performance(y_true, dn_preds, dn_probs)

out_dir = os.path.join(PHASE3_DIR, "results", "diagnostics")
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(out_dir, "swin_tiny_diagnostics.json"), "w") as f:
    json.dump({k: v for k, v in swin_diag.items() if k not in ["roc_curves", "pr_curves"]}, f, indent=2)

with open(os.path.join(out_dir, "densenet121_diagnostics.json"), "w") as f:
    json.dump({k: v for k, v in dn_diag.items() if k not in ["roc_curves", "pr_curves"]}, f, indent=2)

print("Swin-Tiny:")
print(f"  Macro-F1: {swin_diag['macro_f1']*100:.2f}% | Acc: {swin_diag['accuracy']*100:.2f}% | Balanced Acc: {swin_diag['balanced_accuracy']*100:.2f}% | ROC-AUC: {swin_diag['roc_auc_ovr']:.4f}")
for c, m in swin_diag["per_class"].items():
    print(f"  Class {c}: Sens={m['sensitivity']*100:.2f}%, Spec={m['specificity']*100:.2f}%, PPV={m['ppv']*100:.2f}%, F1={m['f1']*100:.2f}%, ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}")

print("\nDenseNet121:")
print(f"  Macro-F1: {dn_diag['macro_f1']*100:.2f}% | Acc: {dn_diag['accuracy']*100:.2f}% | Balanced Acc: {dn_diag['balanced_accuracy']*100:.2f}% | ROC-AUC: {dn_diag['roc_auc_ovr']:.4f}")
for c, m in dn_diag["per_class"].items():
    print(f"  Class {c}: Sens={m['sensitivity']*100:.2f}%, Spec={m['specificity']*100:.2f}%, PPV={m['ppv']*100:.2f}%, F1={m['f1']*100:.2f}%, ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}")
