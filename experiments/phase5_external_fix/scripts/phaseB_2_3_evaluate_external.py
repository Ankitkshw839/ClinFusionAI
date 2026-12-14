"""
Phase B2 & B3: Evaluate Swin-Tiny and DenseNet121 on the Adult 3-Class External Set
- Computes Macro-F1, per-class Sensitivity, Specificity, ROC-AUC (OvR), ECE, and 95% bootstrap CIs (2000 reps, seed=42).
- Also evaluates DenseNet121 (CenterCrop+Augs) on the Adult External Set.
- Saves confusion matrices and per-class/overall metrics CSVs.
- Notes prevalence difference vs internal training/test and relabels Kermany pediatric as "out-of-scope stress test".
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE3_DIR = os.path.join(BASE_DIR, "experiments", "phase3_explainability")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, PHASE3_DIR)
sys.path.insert(0, os.path.join(OUT_DIR, "scripts"))

from clinfusion.data.pipelines import XRayPreprocessingPipeline
from adult_external_loader import AdultExternalDataset
from step2_retrain_densenet_centercrop import CenterCropAugPipeline
from phase3_core.calibration.metrics import compute_calibration_metrics

SEED = 42
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(y_prob, axis=1)
    pred = np.argmax(y_prob, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(acc[mask]) - np.mean(conf[mask]))
    return float(ece)


def bootstrap_ci(y_true, y_pred, y_prob, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)

    def _calc(yt, yp, ypr):
        mf1 = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
        ece = compute_ece(yt, ypr, n_bins=15)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        res = {"macro_f1": float(mf1), "ece": float(ece)}
        for c, cname in enumerate(CLASS_NAMES):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = cm.sum() - tp - fn - fp
            res[f"sens_{cname}"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            res[f"spec_{cname}"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            y_bin = (yt == c).astype(int)
            res[f"auc_{cname}"] = float(roc_auc_score(y_bin, ypr[:, c])) if len(np.unique(y_bin)) == 2 else np.nan
        return res

    point = _calc(y_true, y_pred, y_prob)
    boots = {k: [] for k in point}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        b = _calc(y_true[idx], y_pred[idx], y_prob[idx])
        for k, v in b.items():
            if not np.isnan(v):
                boots[k].append(v)

    out = {}
    for k, v in point.items():
        if len(boots[k]) > 10:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            out[k] = (v, float(lo), float(hi))
        else:
            out[k] = (v, np.nan, np.nan)
    return out


def run_inference(model_arch, ckpt_path, loader, device, temp: float = 1.0):
    model = timm.create_model(model_arch, pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device).eval()

    yt, yp, yprob = [], [], []
    with torch.no_grad():
        for imgs, lbls, _ in loader:
            logits = model(imgs.to(device)) / temp
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            yt.extend(lbls.numpy())
            yp.extend(preds)
            yprob.extend(probs)
    return np.array(yt), np.array(yp), np.array(yprob)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_csv = os.path.join(OUT_DIR, "manifests", "adult_external_manifest.csv")
    df = pd.read_csv(manifest_csv)
    print(f"Loaded Adult External Set: N={len(df)}, classes={df['label_name'].value_counts().to_dict()}")

    arm2_pipe = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)
    cc_pipe = CenterCropAugPipeline(target_size=224, is_training=False)

    models_cfg = [
        ("Swin-Tiny (Arm2, T=1.269)", "swin_tiny_patch4_window7_224",
         os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth"),
         arm2_pipe, 1.2687538862228394),
        ("DenseNet121 (Arm2, T=1.130)", "densenet121",
         os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt"),
         arm2_pipe, 1.1301144361495972),
        ("DenseNet121 (CenterCrop+Augs)", "densenet121",
         os.path.join(OUT_DIR, "checkpoints", "densenet121_centercrop_seed456", "best_model.pt"),
         cc_pipe, 1.0),
    ]

    overall_rows, per_class_rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for idx, (mname, arch, ckpt_path, pipe, temp) in enumerate(models_cfg):
        loader = DataLoader(AdultExternalDataset(manifest_csv, pipeline=pipe), batch_size=32, shuffle=False, num_workers=0)
        yt, yp, yprob = run_inference(arch, ckpt_path, loader, device, temp=temp)
        stats = bootstrap_ci(yt, yp, yprob, n_boot=2000, seed=SEED)

        mf1, mf1_lo, mf1_hi = stats["macro_f1"]
        ece, ece_lo, ece_hi = stats["ece"]
        overall_rows.append({
            "model": mname, "n": len(yt),
            "macro_f1": mf1, "macro_f1_ci95_lo": mf1_lo, "macro_f1_ci95_hi": mf1_hi,
            "ece": ece, "ece_ci95_lo": ece_lo, "ece_ci95_hi": ece_hi,
        })
        print(f"  {mname}: Macro-F1={mf1:.4f} [{mf1_lo:.4f}, {mf1_hi:.4f}], ECE={ece:.4f} [{ece_lo:.4f}, {ece_hi:.4f}]")

        for c, cname in enumerate(CLASS_NAMES):
            s_v, s_lo, s_hi = stats[f"sens_{cname}"]
            sp_v, sp_lo, sp_hi = stats[f"spec_{cname}"]
            a_v, a_lo, a_hi = stats[f"auc_{cname}"]
            per_class_rows.append({
                "model": mname, "class": cname, "support": int((yt == c).sum()),
                "sensitivity": s_v, "sens_ci95_lo": s_lo, "sens_ci95_hi": s_hi,
                "specificity": sp_v, "spec_ci95_lo": sp_lo, "spec_ci95_hi": sp_hi,
                "roc_auc": a_v, "auc_ci95_lo": a_lo, "auc_ci95_hi": a_hi,
            })

        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        ax = axes[idx]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["Norm", "Pneu", "COV"], fontsize=9)
        ax.set_yticklabels(["Norm", "Pneu", "COV"], fontsize=9)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{mname}\nMacro-F1={mf1:.3f}, ECE={ece:.3f}", fontsize=10)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figures", "phaseB3_adult_external_cms.png"), dpi=180)
    plt.close()

    pd.DataFrame(overall_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phaseB3_adult_external_overall.csv"), index=False)
    pd.DataFrame(per_class_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phaseB3_adult_external_per_class.csv"), index=False)
    print("Saved Phase B3 metrics and confusion matrices.")


if __name__ == "__main__":
    main()
