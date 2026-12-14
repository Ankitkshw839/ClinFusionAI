"""
Phase 2.0:
1) Drop the 23 remaining lateral-view BIMCV scans from COVID-QU-Ex manifests & cached arrays.
2) Generate & cache XRV PSPNet lung masks (224x224 uint8 {0, 1}) for internal_test (4,828),
   plus report mask area-fraction sanity check and save a 50-sample visual grid.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_CACHE = os.path.join(BASE_DIR, "experiments", "phase7_improve", "cache", "arm2_224")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
ARM2_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
FIG_DIR = os.path.join(OUT_DIR, "figures")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)


def drop_laterals():
    ded_path = os.path.join(OUT_DIR, "manifests", "covidquex_dedup_manifest.csv")
    df = pd.read_csv(ded_path)
    n_lat = int(df["is_lateral_tag"].sum())
    df_front = df[~df["is_lateral_tag"]].reset_index(drop=True)
    out_manifest = os.path.join(OUT_DIR, "manifests", "covidquex_dedup_frontal_manifest.csv")
    df_front.to_csv(out_manifest, index=False)
    print(f"Dropped {n_lat} lateral-view BIMCV scans: {len(df)} -> {len(df_front)} frontal scans.")
    print("Split x Class after dropping laterals:")
    print(pd.crosstab(df_front["original_split"], df_front["label_name"]))

    # Filter cached arrays for Train/Val/Test
    for sp in ["Train", "Val", "Test"]:
        sp_low = sp.lower()
        sub_mask = ~df[df["original_split"] == sp]["is_lateral_tag"].values
        imgs = np.load(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_imgs.npy"))[sub_mask]
        msks = np.load(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_masks.npy"))[sub_mask]
        lbls = np.load(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_labels.npy"))[sub_mask]
        np.save(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_imgs.npy"), imgs)
        np.save(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_masks.npy"), msks)
        np.save(os.path.join(ARM2_CACHE, f"cqx_{sp_low}_labels.npy"), lbls)
        print(f"  Updated cqx_{sp_low}: {imgs.shape}")


@torch.no_grad()
def generate_xrv_masks(split_name: str, device: torch.device, batch_size: int = 16):
    out_mask_path = os.path.join(ARM2_CACHE, f"{split_name}_xrv_masks.npy")
    imgs_u8 = np.load(os.path.join(PHASE7_CACHE, f"{split_name}_imgs.npy"))
    if os.path.exists(out_mask_path):
        msks = np.load(out_mask_path)
        print(f"Loaded existing XRV masks for {split_name}: {msks.shape}")
        return imgs_u8, msks

    print(f"Generating XRV PSPNet lung masks for {split_name} ({len(imgs_u8)} images)...")
    seg = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    # Left Lung = index 4, Right Lung = index 5
    n = len(imgs_u8)
    msks = np.empty((n, 224, 224), dtype=np.uint8)

    with torch.amp.autocast("cuda"):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(imgs_u8[s:e]).unsqueeze(1).float().to(device)
            xb = (xb / 255.0) * 2048.0 - 1024.0
            xb_512 = F.interpolate(xb, size=(512, 512), mode="bilinear", align_corners=False)
            logits = seg(xb_512).float()
            # PSPNet outputs raw logits; > 0 corresponds to sigmoid > 0.5
            lung_512 = ((logits[:, 4] > 0.0) | (logits[:, 5] > 0.0)).float().unsqueeze(1)
            lung_224 = (F.interpolate(lung_512, size=(224, 224), mode="nearest").squeeze(1) > 0.5).cpu().numpy().astype(np.uint8)
            msks[s:e] = lung_224
            if (s // batch_size) % 50 == 0:
                print(f"  {e}/{n}...")

    np.save(out_mask_path, msks)
    print(f"Saved {out_mask_path} ({msks.nbytes / 1e6:.1f} MB)")
    return imgs_u8, msks


def sanity_check_masks(imgs_u8: np.ndarray, msks: np.ndarray, name: str):
    fracs = msks.reshape(len(msks), -1).mean(axis=1)
    stats = {
        "name": name,
        "n": len(msks),
        "area_frac_mean": float(fracs.mean()),
        "area_frac_std": float(fracs.std()),
        "area_frac_p05": float(np.percentile(fracs, 5)),
        "area_frac_p50": float(np.percentile(fracs, 50)),
        "area_frac_p95": float(np.percentile(fracs, 95)),
        "empty_masks_lt_005": int((fracs < 0.05).sum()),
        "oversized_masks_gt_075": int((fracs > 0.75).sum()),
    }
    print(f"  Mask area-fraction sanity ({name}): mean={stats['area_frac_mean']:.3f}±{stats['area_frac_std']:.3f}, "
          f"p05={stats['area_frac_p05']:.3f}, p95={stats['area_frac_p95']:.3f}, "
          f"empty(<5%)={stats['empty_masks_lt_005']}, oversized(>75%)={stats['oversized_masks_gt_075']}")

    # Visual grid on 50 random samples
    rng = np.random.RandomState(SEED)
    idx50 = rng.choice(len(imgs_u8), size=min(50, len(imgs_u8)), replace=False)
    fig, axes = plt.subplots(5, 10, figsize=(20, 10))
    axes = axes.flatten()
    for i, idx in enumerate(idx50):
        img = imgs_u8[idx]
        msk = msks[idx]
        rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        # Tint lung mask lightly in green
        rgb[:, :, 1] = np.where(msk > 0, np.minimum(255.0, rgb[:, :, 1] * 0.7 + 75.0), rgb[:, :, 1])
        axes[i].imshow(rgb.astype(np.uint8))
        axes[i].set_title(f"{fracs[idx]:.2f}", fontsize=7)
        axes[i].axis("off")
    plt.suptitle(f"XRV PSPNet Lung Mask Sanity Check (50 Random {name} Samples, Area Fraction)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"phase2_xrv_mask_sanity_{name}.png"), dpi=160)
    plt.close()
    return stats


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drop_laterals()
    imgs_te, msks_te = generate_xrv_masks("internal_test", device, batch_size=16)
    st = sanity_check_masks(imgs_te, msks_te, "internal_test")
    with open(os.path.join(METRIC_DIR, "phase2_xrv_mask_sanity_internal_test.json"), "w") as f:
        json.dump(st, f, indent=2)


if __name__ == "__main__":
    main()
