"""
Phase 2.1 & 2.2: Lung-Mask Shortcut Test (No New Training)
Evaluates Phase 1 baseline DenseNet121 checkpoints (seeds 42, 123, 456) on:
  - Internal_Test_4828 (using XRV PSPNet lung masks)
  - CQX_Test_1242 (using COVID-QU-Ex ground-truth lung masks)
in 3 versions: Original, Lungs-Only (outside mask = 0), Background-Only (lungs = 0).
Reports Macro-F1 and COVID-19 ROC-AUC (mean +/- SD, 95% bootstrap CIs) and saves bar plot.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
PHASE7_CACHE = os.path.join(PHASE7_DIR, "cache", "arm2_224")
PHASE7_CKPT = os.path.join(PHASE7_DIR, "checkpoints", "phase1_densenet121_arm2")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
ARM2_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
FIG_DIR = os.path.join(OUT_DIR, "figures")

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, evaluate_probs

SEEDS = [42, 123, 456]
BOOT_SEED = 42


@torch.no_grad()
def predict_masked(model, imgs_u8: np.ndarray, masks_u8: np.ndarray, mode: str, device: torch.device, batch_size: int = 64):
    model.eval()
    probs_list = []
    n = len(imgs_u8)
    with torch.amp.autocast("cuda"):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(imgs_u8[s:e]).unsqueeze(1).to(device, non_blocking=True)
            mb = torch.from_numpy(masks_u8[s:e]).unsqueeze(1).to(device, non_blocking=True)
            if mode == "lungs_only":
                xb = xb * mb
            elif mode == "background_only":
                xb = xb * (1 - mb)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            logits = model(imgs).float()
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs_list)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 2.1-2.2: Lung-Mask Shortcut Test on {device} ===")

    datasets = {
        "Internal_Test_4828": (
            np.load(os.path.join(PHASE7_CACHE, "internal_test_imgs.npy")),
            np.load(os.path.join(ARM2_CACHE, "internal_test_xrv_masks.npy")),
            np.load(os.path.join(PHASE7_CACHE, "internal_test_labels.npy")),
        ),
        "CQX_Test_1242": (
            np.load(os.path.join(ARM2_CACHE, "cqx_test_imgs.npy")),
            np.load(os.path.join(ARM2_CACHE, "cqx_test_masks.npy")),
            np.load(os.path.join(ARM2_CACHE, "cqx_test_labels.npy")),
        ),
    }

    rows = []
    for seed in SEEDS:
        ckpt_path = os.path.join(PHASE7_CKPT, f"seed_{seed}", "best_model.pt")
        model = timm.create_model("densenet121", pretrained=False, num_classes=3)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        for dname, (imgs, msks, lbls) in datasets.items():
            for mode in ["original", "lungs_only", "background_only"]:
                yprob = predict_masked(model, imgs, msks, mode, device)
                res = evaluate_probs(lbls, yprob, n_boot=2000, seed=BOOT_SEED)
                mf1, mf1_lo, mf1_hi = res["macro_f1"]
                cov_auc = res["per_class"]["COVID-19"]["auc"]
                cov_lo = res["per_class"]["COVID-19"]["auc_ci95_lo"]
                cov_hi = res["per_class"]["COVID-19"]["auc_ci95_hi"]
                cov_sens = res["per_class"]["COVID-19"]["sens"]
                rows.append({
                    "seed": seed, "dataset": dname, "mode": mode, "n": len(lbls),
                    "macro_f1": mf1, "macro_f1_ci95_lo": mf1_lo, "macro_f1_ci95_hi": mf1_hi,
                    "covid_auc": cov_auc, "covid_auc_ci95_lo": cov_lo, "covid_auc_ci95_hi": cov_hi,
                    "covid_sens": cov_sens,
                })
                print(f"  Seed {seed} | {dname} [{mode}]: Macro-F1={mf1:.4f}, COVID-AUC={cov_auc:.4f}, COVID-Sens={cov_sens:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(METRIC_DIR, "phase2_1_lung_mask_shortcut_per_seed.csv"), index=False)

    agg_rows = []
    for (dname, mode), grp in df.groupby(["dataset", "mode"], sort=False):
        agg_rows.append({
            "dataset": dname, "mode": mode, "n": int(grp["n"].iloc[0]),
            "macro_f1_mean": float(grp["macro_f1"].mean()), "macro_f1_sd": float(grp["macro_f1"].std(ddof=1)),
            "covid_auc_mean": float(grp["covid_auc"].mean()), "covid_auc_sd": float(grp["covid_auc"].std(ddof=1)),
            "covid_sens_mean": float(grp["covid_sens"].mean()), "covid_sens_sd": float(grp["covid_sens"].std(ddof=1)),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(METRIC_DIR, "phase2_1_lung_mask_shortcut_summary.csv"), index=False)
    print("\n--- Aggregated Shortcut Test Summary ---")
    print(agg_df.to_string(index=False))

    # Plot bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    modes = ["original", "lungs_only", "background_only"]
    labels = ["Original", "Lungs-Only", "Background-Only"]
    x = np.arange(len(modes))
    w = 0.35

    for idx, (metric, title) in enumerate([("macro_f1", "Macro-F1"), ("covid_auc", "COVID-19 ROC-AUC")]):
        ax = axes[idx]
        for j, dname in enumerate(["Internal_Test_4828", "CQX_Test_1242"]):
            sub = agg_df[agg_df["dataset"] == dname].set_index("mode").loc[modes]
            ax.bar(x + (j - 0.5) * w, sub[f"{metric}_mean"], width=w, yerr=sub[f"{metric}_sd"],
                   capsize=4, label=dname)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(title)
        ax.set_title(f"Phase 1 Baseline: {title} Under Masking")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "phase2_lung_mask_shortcut_bars.png"), dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
