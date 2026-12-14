"""
Step 1 (Pre-Phase B): Investigate the 29 train + 1 val Kermany-pattern images
- Report their labels, sources, identifiers, and aspect ratios
- Save a 2x5 visual verification grid of 10 samples
- Check exact SHA256 and pHash (dist <= 8) overlap with the 809 external Kermany images
- Produce cleaned train_manifest_clean.csv and val_manifest_clean.csv (without overwriting originals)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
CLEAN_MANIFEST_DIR = os.path.join(OUT_DIR, "manifests")
os.makedirs(CLEAN_MANIFEST_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "metrics"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.dataset import load_xray_image

SEED = 42
np.random.seed(SEED)


def compute_phash(file_path: str) -> np.ndarray:
    img = load_xray_image(file_path).resize((32, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    low_freq = d[:8, :8].flatten()
    med = np.median(low_freq[1:])
    return (low_freq > med).astype(np.uint8)


def get_kermany_mask(df: pd.DataFrame) -> pd.Series:
    is_hawking = df["source_dataset"].str.contains("Hawking32|Sethy|Kermany", case=False, na=False)
    is_kermany_id = df["image_identifier"].str.contains(r"^(?:NORMAL|PNEUMONIA)-", case=False, na=False)
    is_ped_path = df["file_path"].str.contains(r"pediatric|kermany|child", case=False, na=False)
    is_sethy_covid = is_hawking & df["image_identifier"].str.contains("COVID", case=False, na=False)
    is_kermany_ped = is_hawking & (~is_sethy_covid)
    return is_kermany_ped | is_kermany_id | is_ped_path


def main():
    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    val_df = pd.read_csv(os.path.join(MANIFEST_DIR, "val_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))

    ext_ped = ext_df[ext_df["harmonized_class_id"] != 2].reset_index(drop=True)

    tr_mask = get_kermany_mask(train_df)
    va_mask = get_kermany_mask(val_df)

    tr_kerm = train_df[tr_mask].copy()
    tr_kerm["orig_split"] = "train"
    va_kerm = val_df[va_mask].copy()
    va_kerm["orig_split"] = "val"

    kerm_all = pd.concat([tr_kerm, va_kerm], ignore_index=True)
    print(f"Found {len(tr_kerm)} train + {len(va_kerm)} val = {len(kerm_all)} Kermany-pattern images.")
    print("Label distribution (train):", tr_kerm["harmonized_class_name"].value_counts().to_dict())
    print("Label distribution (val):", va_kerm["harmonized_class_name"].value_counts().to_dict())
    print("Source distribution:", kerm_all["source_dataset"].value_counts().to_dict())

    # Check overlap with 809 external Kermany images (SHA256 + pHash)
    ext_sha = set(ext_ped["pixel_sha256"].dropna().tolist())
    exact_sha = int(kerm_all["pixel_sha256"].isin(ext_sha).sum())

    kerm_hashes = np.array([compute_phash(p) for p in kerm_all["file_path"]], dtype=np.int32)
    ext_hashes = np.array([compute_phash(p) for p in ext_ped["file_path"]], dtype=np.int32)
    dists = (kerm_hashes[:, None, :] != ext_hashes[None, :, :]).sum(axis=2)
    min_dists = dists.min(axis=1)
    min_idx = dists.argmin(axis=1)

    kerm_all["min_phash_to_ext809"] = min_dists
    kerm_all["closest_ext_id"] = [ext_ped.loc[i, "image_identifier"] for i in min_idx]
    kerm_all["exact_sha_match"] = kerm_all["pixel_sha256"].isin(ext_sha)
    kerm_all["phash_le_8"] = kerm_all["min_phash_to_ext809"] <= 8

    n_phash_8 = int(kerm_all["phash_le_8"].sum())
    n_phash_0 = int((kerm_all["min_phash_to_ext809"] == 0).sum())
    print(f"Overlap with 809 external Kermany: exact SHA256={exact_sha}, pHash<=8={n_phash_8}, pHash==0={n_phash_0}")
    print(f"Min pHash distance range: {min_dists.min()} to {min_dists.max()}")

    kerm_all.to_csv(os.path.join(OUT_DIR, "metrics", "step1_kermany_in_train_val.csv"), index=False)

    # Visual verification grid on 10 random samples
    sample10 = kerm_all.sample(n=min(10, len(kerm_all)), random_state=SEED).reset_index(drop=True)
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    axes = axes.flatten()
    for i, row in sample10.iterrows():
        img = load_xray_image(row["file_path"])
        axes[i].imshow(img, cmap="gray")
        ar = row["width"] / max(1, row["height"])
        axes[i].set_title(
            f"[{row['orig_split']}] {row['image_identifier'][:16]}\n"
            f"Lbl: {row['harmonized_class_name'][:12]} | AR:{ar:.2f} | pH:{row['min_phash_to_ext809']}",
            fontsize=8
        )
        axes[i].axis("off")
    plt.suptitle("Visual Verification: 10 Kermany-Pattern Images Found in Train/Val", fontsize=12)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", "step1_kermany_train_val_samples.png")
    plt.savefig(fig_path, dpi=180)
    plt.close()

    # Save cleaned manifests
    train_clean = train_df[~tr_mask].reset_index(drop=True)
    val_clean = val_df[~va_mask].reset_index(drop=True)
    train_clean.to_csv(os.path.join(CLEAN_MANIFEST_DIR, "train_manifest_clean.csv"), index=False)
    val_clean.to_csv(os.path.join(CLEAN_MANIFEST_DIR, "val_manifest_clean.csv"), index=False)

    summary = {
        "train_orig_n": len(train_df),
        "train_removed_kermany_n": int(tr_mask.sum()),
        "train_clean_n": len(train_clean),
        "train_removed_labels": tr_kerm["harmonized_class_name"].value_counts().to_dict(),
        "val_orig_n": len(val_df),
        "val_removed_kermany_n": int(va_mask.sum()),
        "val_clean_n": len(val_clean),
        "val_removed_labels": va_kerm["harmonized_class_name"].value_counts().to_dict(),
        "exact_sha_overlap_with_ext809": exact_sha,
        "phash_le_8_overlap_with_ext809": n_phash_8,
        "phash_eq_0_overlap_with_ext809": n_phash_0,
        "min_phash_dist": int(min_dists.min()),
    }
    with open(os.path.join(OUT_DIR, "metrics", "step1_kermany_leak_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved cleaned manifests and Step 1 summary.")


if __name__ == "__main__":
    main()
