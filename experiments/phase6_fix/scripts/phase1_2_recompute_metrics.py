"""
Phase 1.2: Recompute External Metrics on Both Full and Deduplicated External Sets
for Baseline Models (Swin-Tiny Arm2 seed123, DenseNet121 Arm2 seed456, DenseNet121 CenterCrop seed456).
Reports: Macro-F1 (bootstrap CI), ECE (bootstrap CI), per-class Sensitivity (Wilson 95% CI),
Specificity (bootstrap CI), and ROC-AUC (bootstrap CI).
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase6_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(PHASE5_DIR, "scripts"))

from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import load_xray_image
from step2_retrain_densenet_centercrop import CenterCropAugPipeline

SEED = 42
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]


class FlexManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, path_col: str, lbl_col: str, pipeline):
        self.df = df.reset_index(drop=True)
        self.path_col = path_col
        self.lbl_col = lbl_col
        self.pipeline = pipeline

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_xray_image(row[self.path_col])
        return self.pipeline(img), int(row[self.lbl_col]), idx


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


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


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42):
    y_pred = np.argmax(y_prob, axis=1)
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

    overall = {}
    for k, v in point.items():
        if len(boots[k]) > 10:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            overall[k] = (v, float(lo), float(hi))
        else:
            overall[k] = (v, np.nan, np.nan)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class = {}
    for c, cname in enumerate(CLASS_NAMES):
        tp = int(cm[c, c])
        supp = int((y_true == c).sum())
        sens, s_lo, s_hi = wilson_ci(tp, supp)
        sp_v, sp_lo, sp_hi = overall[f"spec_{cname}"]
        a_v, a_lo, a_hi = overall[f"auc_{cname}"]
        per_class[cname] = {
            "support": supp, "tp": tp,
            "sens": sens, "sens_wilson_lo": s_lo, "sens_wilson_hi": s_hi,
            "spec": sp_v, "spec_ci95_lo": sp_lo, "spec_ci95_hi": sp_hi,
            "auc": a_v, "auc_ci95_lo": a_lo, "auc_ci95_hi": a_hi,
        }

    return overall["macro_f1"], overall["ece"], per_class


def run_inference(df, path_col, lbl_col, arch, ckpt_path, pipe, temp, device):
    ds = FlexManifestDataset(df, path_col, lbl_col, pipe)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    model = timm.create_model(arch, pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.to(device).eval()

    yt, yprob = [], []
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for imgs, lbls, _ in loader:
            logits = model(imgs.to(device, non_blocking=True)).float() / temp
            probs = F.softmax(logits, dim=1).cpu().numpy()
            yt.extend(lbls.numpy())
            yprob.extend(probs)
    return np.array(yt), np.vstack(yprob)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 1.2: Recomputing Full & Deduplicated Metrics on {device} ===")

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
         os.path.join(PHASE5_DIR, "checkpoints", "densenet121_centercrop_seed456", "best_model.pt"),
         cc_pipe, 1.0),
    ]

    datasets_cfg = [
        ("Legacy_Ext_Full_842", os.path.join(MANIFEST_DIR, "external_test_manifest.csv"), "file_path", "harmonized_class_id"),
        ("Legacy_Ext_Dedup_vs_OrigTrain", os.path.join(OUT_DIR, "manifests", "legacy_external_dedup_vs_orig_train.csv"), "file_path", "harmonized_class_id"),
        ("Adult_Ext_Full_135", os.path.join(PHASE5_DIR, "manifests", "adult_external_manifest.csv"), "path", "label"),
        ("Adult_Ext_Dedup", os.path.join(OUT_DIR, "manifests", "adult_external_dedup.csv"), "path", "label"),
    ]

    overall_rows, per_class_rows = [], []
    for dname, csv_path, pcol, lcol in datasets_cfg:
        df = pd.read_csv(csv_path)
        print(f"\n--- Dataset: {dname} (N={len(df)}) ---")
        for mname, arch, ckpt_path, pipe, temp in models_cfg:
            yt, yprob = run_inference(df, pcol, lcol, arch, ckpt_path, pipe, temp, device)
            (mf1, mf1_lo, mf1_hi), (ece, ece_lo, ece_hi), pc = evaluate_predictions(yt, yprob, n_boot=2000, seed=SEED)
            overall_rows.append({
                "dataset": dname, "n": len(yt), "model": mname,
                "macro_f1": mf1, "macro_f1_ci95_lo": mf1_lo, "macro_f1_ci95_hi": mf1_hi,
                "ece": ece, "ece_ci95_lo": ece_lo, "ece_ci95_hi": ece_hi,
            })
            print(f"  {mname}: Macro-F1={mf1:.4f} [{mf1_lo:.4f}, {mf1_hi:.4f}], ECE={ece:.4f} | "
                  f"COVID Sens={pc['COVID-19']['sens']:.3f} [{pc['COVID-19']['sens_wilson_lo']:.3f}, {pc['COVID-19']['sens_wilson_hi']:.3f}]")
            for cname, cdict in pc.items():
                per_class_rows.append({
                    "dataset": dname, "model": mname, "class": cname, **cdict
                })

    pd.DataFrame(overall_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phase1_2_overall_metrics.csv"), index=False)
    pd.DataFrame(per_class_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phase1_2_per_class_metrics.csv"), index=False)
    print("\nSaved phase1_2_overall_metrics.csv and phase1_2_per_class_metrics.csv")


if __name__ == "__main__":
    main()
