"""
Phase A6 & A7:
- A6: Test-time BatchNorm adaptation (TTA-BN) for DenseNet121 on unlabeled pediatric images (N=809).
      Reports Macro-F1 and per-class sensitivity/specificity before vs after (with 95% bootstrap CIs).
- A7: Wilson 95% confidence intervals for COVID-19 sensitivity (n=33) for both Swin-Tiny and DenseNet121.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
from sklearn.metrics import f1_score, confusion_matrix

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE4_PRED_CSV = os.path.join(BASE_DIR, "experiments", "phase4_external_validation", "predictions", "external_image_predictions.csv")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    """Exact Wilson score 95% confidence interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_metrics_with_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)

    def _calc(yt, yp):
        mf1 = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        res = {"macro_f1": float(mf1)}
        for c, cname in enumerate(CLASS_NAMES):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = cm.sum() - tp - fn - fp
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            res[f"sens_{cname}"] = float(sens)
            res[f"spec_{cname}"] = float(spec)
        return res

    point = _calc(y_true, y_pred)
    boot_vals = {k: [] for k in point}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        b = _calc(y_true[idx], y_pred[idx])
        for k, v in b.items():
            boot_vals[k].append(v)

    out = {}
    for k, v in point.items():
        lo, hi = np.percentile(boot_vals[k], [2.5, 97.5])
        out[k] = {"val": v, "ci95_lo": float(lo), "ci95_hi": float(hi)}
    return out


def run_a6():
    print("\n=== A6: Test-Time BatchNorm Adaptation (DenseNet121) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))
    ped_df = ext_df[ext_df["harmonized_class_id"] != 2].reset_index(drop=True)

    pipeline = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)
    ped_loader = DataLoader(ClinFusionDataset(ped_df, pipeline=pipeline), batch_size=32, shuffle=False, num_workers=0)
    ext_loader = DataLoader(ClinFusionDataset(ext_df, pipeline=pipeline), batch_size=32, shuffle=False, num_workers=0)

    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")
    model = timm.create_model("densenet121", pretrained=False, num_classes=3)
    ckpt = torch.load(dn_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device)

    def predict(m, loader):
        m.eval()
        yt, yp = [], []
        with torch.no_grad():
            for imgs, lbls, _ in loader:
                logits = m(imgs.to(device))
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                yt.extend(lbls.numpy())
                yp.extend(preds)
        return np.array(yt), np.array(yp)

    # 1. Before TTA-BN
    y_true_before, y_pred_before = predict(model, ext_loader)
    metrics_before = compute_metrics_with_ci(y_true_before, y_pred_before, seed=SEED)

    # 2. Recompute BN running stats on unlabeled pediatric images (cumulative moving average: momentum=None)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.reset_running_stats()
            m.momentum = None
            m.train()
        else:
            m.eval()

    with torch.no_grad():
        for imgs, _, _ in ped_loader:
            _ = model(imgs.to(device))

    # 3. After TTA-BN
    y_true_after, y_pred_after = predict(model, ext_loader)
    metrics_after = compute_metrics_with_ci(y_true_after, y_pred_after, seed=SEED)

    rows = []
    for stage, mdict in [("Before_TTA_BN", metrics_before), ("After_TTA_BN", metrics_after)]:
        for metric_name, vals in mdict.items():
            rows.append({
                "stage": stage,
                "metric": metric_name,
                "value": vals["val"],
                "ci95_lo": vals["ci95_lo"],
                "ci95_hi": vals["ci95_hi"],
            })
        ped_covid_fp_rate = float(np.mean((y_pred_before if stage == "Before_TTA_BN" else y_pred_after)[y_true_before != 2] == 2))
        rows.append({
            "stage": stage,
            "metric": "pediatric_false_covid_rate",
            "value": ped_covid_fp_rate,
            "ci95_lo": np.nan,
            "ci95_hi": np.nan,
        })
        print(f"  {stage}: Macro-F1={mdict['macro_f1']['val']:.4f} [{mdict['macro_f1']['ci95_lo']:.4f}, {mdict['macro_f1']['ci95_hi']:.4f}], "
              f"PedFalseCOVID={ped_covid_fp_rate:.4f}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA6_tta_bn_densenet.csv"), index=False)
    return out_df


def run_a7():
    print("\n=== A7: Wilson 95% CIs for COVID-19 Sensitivity (n=33) ===")
    pred_df = pd.read_csv(PHASE4_PRED_CSV)
    cov = pred_df[pred_df["ground_truth_class_id"] == 2]
    n = len(cov)

    rows = []
    for mname, col in [("Swin-Tiny", "swin_predicted_class_id"), ("DenseNet121", "densenet_predicted_class_id")]:
        k = int((cov[col] == 2).sum())
        p, lo, hi = wilson_ci(k, n)
        rows.append({
            "model": mname,
            "tp": k,
            "n": n,
            "sensitivity": p,
            "wilson_ci95_lo": lo,
            "wilson_ci95_hi": hi,
        })
        print(f"  {mname}: {k}/{n} = {p:.4f} (95% Wilson CI: [{lo:.4f}, {hi:.4f}])")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA7_wilson_ci_covid.csv"), index=False)
    return out_df


if __name__ == "__main__":
    run_a6()
    run_a7()
