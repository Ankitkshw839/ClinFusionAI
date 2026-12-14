"""
Phase A1, A2, A3: Data & Leakage Audit (No Retraining)
- A1: Check train/val/internal-test manifests for pediatric images (metadata, filenames, size/AR heuristics).
- A2: Document Arm 2 preprocessing and compare Kermany pediatric vs training images (size, aspect ratio, intensity histograms).
- A3: Leakage check (pHash & embedding cosine similarity) between 33 external COVID images and ALL training COVID images.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
from scipy.stats import wasserstein_distance
import torch
from torch.utils.data import DataLoader
import timm

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE4_PRED_CSV = os.path.join(BASE_DIR, "experiments", "phase4_external_validation", "predictions", "external_image_predictions.csv")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
os.makedirs(os.path.join(OUT_DIR, "metrics"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset, load_xray_image

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def compute_phash(file_path: str) -> np.ndarray:
    """Compute 64-bit perceptual hash (pHash) via 32x32 DCT."""
    img = load_xray_image(file_path).resize((32, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    low_freq = d[:8, :8].flatten()
    # Exclude DC component [0] when computing median
    med = np.median(low_freq[1:])
    return (low_freq > med).astype(np.uint8)


def hamming_dist(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.sum(h1 != h2))


def run_a1():
    print("\n=== A1: Checking train/val/internal-test for pediatric images ===")
    splits = ["train", "val", "test", "external_test"]
    records = []
    for sp in splits:
        df = pd.read_csv(os.path.join(MANIFEST_DIR, f"{sp}_manifest.csv"))
        # 1. Explicit Kermany / Hawking32 pattern check
        is_hawking = df["source_dataset"].str.contains("Hawking32|Sethy|Kermany", case=False, na=False)
        is_kermany_id = df["image_identifier"].str.contains(r"^(?:NORMAL|PNEUMONIA)-", case=False, na=False)
        is_ped_path = df["file_path"].str.contains(r"pediatric|kermany|child", case=False, na=False)
        # In Hawking32, NORMAL-* and PNEUMONIA-* are Kermany pediatric, COVID-* are adult web-scrape
        is_sethy_covid = is_hawking & df["image_identifier"].str.contains("COVID", case=False, na=False)
        is_kermany_ped = is_hawking & (~is_sethy_covid)

        # 2. Size & aspect ratio heuristics (Kermany images typically have wide aspect ratio > 1.25 and width != 1024/299)
        ar = df["width"] / df["height"].replace(0, np.nan)
        non_square_wide = (ar > 1.25) & (df["width"] != 1024) & (df["width"] != 299)

        rec = {
            "split": sp,
            "total": len(df),
            "hawking32_sethy_total": int(is_hawking.sum()),
            "kermany_pediatric_pattern": int((is_kermany_ped | is_kermany_id | is_ped_path).sum()),
            "sethy_covid_pattern": int(is_sethy_covid.sum()),
            "wide_ar_gt_1.25_non_rsna_non_covidqu": int(non_square_wide.sum()),
        }
        records.append(rec)
        print(f"  {sp}: total={rec['total']}, hawking32={rec['hawking32_sethy_total']}, "
              f"kermany_ped={rec['kermany_pediatric_pattern']}, sethy_covid={rec['sethy_covid_pattern']}, "
              f"wide_ar_heuristic={rec['wide_ar_gt_1.25_non_rsna_non_covidqu']}")

        # Breakdown by source for wide_ar_heuristic
        if sp != "external_test":
            by_src = df[non_square_wide]["source_dataset"].value_counts().to_dict()
            print(f"    wide_ar breakdown by source ({sp}): {by_src}")

    # Also check Cohen metadata if present for age < 18
    cohen_meta_candidates = [
        os.path.join(BASE_DIR, "datasets", "cohen_covid_chestxray", "metadata.csv"),
        os.path.join(BASE_DIR, "datasets", "unified_metadata.csv"),
    ]
    for p in cohen_meta_candidates:
        if os.path.exists(p):
            mdf = pd.read_csv(p, low_memory=False)
            age_cols = [c for c in mdf.columns if "age" in c.lower()]
            if age_cols:
                for ac in age_cols:
                    ages = pd.to_numeric(mdf[ac], errors="coerce").dropna()
                    n_ped = int((ages < 18).sum())
                    print(f"  Metadata {os.path.basename(p)} col '{ac}': non-null={len(ages)}, age<18={n_ped}, min_age={ages.min() if len(ages) else None}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA1_pediatric_check.csv"), index=False)
    return out_df


def run_a2():
    print("\n=== A2: Image Size, Aspect Ratio, and Intensity Histogram Comparison ===")
    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))

    kermany_df = ext_df[ext_df["harmonized_class_id"] != 2].copy()
    ext_covid_df = ext_df[ext_df["harmonized_class_id"] == 2].copy()

    def summarize_stats(df, name):
        ar = df["width"] / df["height"].replace(0, np.nan)
        return {
            "cohort": name,
            "n": len(df),
            "width_median": float(df["width"].median()),
            "width_iqr": float(df["width"].quantile(0.75) - df["width"].quantile(0.25)),
            "height_median": float(df["height"].median()),
            "height_iqr": float(df["height"].quantile(0.75) - df["height"].quantile(0.25)),
            "ar_mean": float(ar.mean()),
            "ar_std": float(ar.std()),
            "ar_median": float(ar.median()),
            "ar_p05": float(ar.quantile(0.05)),
            "ar_p95": float(ar.quantile(0.95)),
            "pixel_mean_avg": float(df["pixel_mean"].mean()),
            "pixel_mean_std": float(df["pixel_mean"].std()),
            "pixel_std_avg": float(df["pixel_std"].mean()),
            "pixel_std_std": float(df["pixel_std"].std()),
        }

    stats_rows = [
        summarize_stats(train_df, "Train (All)"),
        summarize_stats(train_df[train_df["source_dataset"] == "RSNA"], "Train (RSNA)"),
        summarize_stats(train_df[train_df["source_dataset"] == "COVID-19 Radiography"], "Train (COVID-19 Radiography)"),
        summarize_stats(train_df[train_df["source_dataset"] == "Cohen et al."], "Train (Cohen et al.)"),
        summarize_stats(kermany_df, "External Kermany Pediatric (N=809)"),
        summarize_stats(ext_covid_df, "External Adult COVID (N=33)"),
    ]

    # Sample 800 train images and all 809 Kermany images to compute full 256-bin intensity histograms
    # and border-zero fraction (in raw and after Arm 2 letterbox)
    train_sample = train_df.sample(n=800, random_state=SEED)
    hist_bins = np.arange(257)

    def compute_intensity_profile(df_sub):
        hist_sum = np.zeros(256, dtype=np.float64)
        p01_list, p50_list, p99_list, near_black_list = [], [], [], []
        for p in df_sub["file_path"]:
            img = load_xray_image(p)
            arr = np.asarray(img, dtype=np.uint8)
            h, _ = np.histogram(arr, bins=hist_bins, density=True)
            hist_sum += h
            p01_list.append(np.percentile(arr, 1))
            p50_list.append(np.percentile(arr, 50))
            p99_list.append(np.percentile(arr, 99))
            near_black_list.append(np.mean(arr < 10))
        hist_avg = hist_sum / len(df_sub)
        return hist_avg, float(np.mean(p01_list)), float(np.mean(p50_list)), float(np.mean(p99_list)), float(np.mean(near_black_list))

    tr_hist, tr_p01, tr_p50, tr_p99, tr_blk = compute_intensity_profile(train_sample)
    ke_hist, ke_p01, ke_p50, ke_p99, ke_blk = compute_intensity_profile(kermany_df)
    co_hist, co_p01, co_p50, co_p99, co_blk = compute_intensity_profile(ext_covid_df)

    w_dist_ke = float(wasserstein_distance(np.arange(256), np.arange(256), tr_hist, ke_hist))
    w_dist_co = float(wasserstein_distance(np.arange(256), np.arange(256), tr_hist, co_hist))

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA2_image_stats.csv"), index=False)

    hist_summary = {
        "train_sample_n": len(train_sample),
        "train_p01_mean": tr_p01, "train_p50_mean": tr_p50, "train_p99_mean": tr_p99, "train_near_black_frac": tr_blk,
        "kermany_p01_mean": ke_p01, "kermany_p50_mean": ke_p50, "kermany_p99_mean": ke_p99, "kermany_near_black_frac": ke_blk,
        "ext_covid_p01_mean": co_p01, "ext_covid_p50_mean": co_p50, "ext_covid_p99_mean": co_p99, "ext_covid_near_black_frac": co_blk,
        "wasserstein_train_vs_kermany": w_dist_ke,
        "wasserstein_train_vs_ext_covid": w_dist_co,
    }
    with open(os.path.join(OUT_DIR, "metrics", "phaseA2_intensity_summary.json"), "w") as f:
        json.dump(hist_summary, f, indent=2)

    # Save histogram data for plotting
    np.savez(
        os.path.join(OUT_DIR, "metrics", "phaseA2_histograms.npz"),
        train_hist=tr_hist, kermany_hist=ke_hist, ext_covid_hist=co_hist
    )
    print("  Saved phaseA2_image_stats.csv and phaseA2_intensity_summary.json")
    print(f"  Wasserstein distance (Train vs Kermany): {w_dist_ke:.2f}, (Train vs ExtCOVID): {w_dist_co:.2f}")
    return stats_df, hist_summary


def extract_embeddings(df, model_name, ckpt_path, device):
    pipeline = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)
    ds = ClinFusionDataset(df, pipeline=pipeline)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    arch = "swin_tiny_patch4_window7_224" if model_name == "swin_tiny" else "densenet121"
    model = timm.create_model(arch, pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device).eval()

    embs = []
    with torch.no_grad():
        for imgs, _, _ in loader:
            imgs = imgs.to(device)
            feat = model.forward_features(imgs)
            emb = model.forward_head(feat, pre_logits=True)
            emb = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            embs.append(emb.cpu().numpy())
    return np.vstack(embs).astype(np.float32)


def run_a3():
    print("\n=== A3: Leakage Check (33 External COVID vs ALL Training COVID) ===")
    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))

    train_covid = train_df[train_df["harmonized_class_id"] == 2].reset_index(drop=True)
    ext_covid = ext_df[ext_df["harmonized_class_id"] == 2].reset_index(drop=True)
    print(f"  Training COVID count: {len(train_covid)}, External COVID count: {len(ext_covid)}")

    # 1. Exact SHA256 check
    train_sha = set(train_covid["pixel_sha256"].dropna().tolist())
    exact_sha_matches = ext_covid["pixel_sha256"].isin(train_sha).sum()
    print(f"  Exact pixel_sha256 matches: {exact_sha_matches}")

    # 2. pHash check
    print("  Computing pHash for training and external COVID images...")
    tr_hashes = np.array([compute_phash(p) for p in train_covid["file_path"]], dtype=np.int32)
    ex_hashes = np.array([compute_phash(p) for p in ext_covid["file_path"]], dtype=np.int32)
    # Pairwise hamming distances [33, 2926]
    phash_dists = (ex_hashes[:, None, :] != tr_hashes[None, :, :]).sum(axis=2)
    min_phash = phash_dists.min(axis=1)
    min_phash_idx = phash_dists.argmin(axis=1)

    # 3. Embedding cosine similarity (Swin-Tiny and DenseNet121)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    swin_ckpt = os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth")
    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")

    print("  Extracting Swin-Tiny embeddings for COVID cohorts...")
    tr_swin = extract_embeddings(train_covid, "swin_tiny", swin_ckpt, device)
    ex_swin = extract_embeddings(ext_covid, "swin_tiny", swin_ckpt, device)
    cos_swin = ex_swin @ tr_swin.T
    max_cos_swin = cos_swin.max(axis=1)
    max_cos_swin_idx = cos_swin.argmax(axis=1)

    print("  Extracting DenseNet121 embeddings for COVID cohorts...")
    tr_dn = extract_embeddings(train_covid, "densenet121", dn_ckpt, device)
    ex_dn = extract_embeddings(ext_covid, "densenet121", dn_ckpt, device)
    cos_dn = ex_dn @ tr_dn.T
    max_cos_dn = cos_dn.max(axis=1)
    max_cos_dn_idx = cos_dn.argmax(axis=1)

    rows = []
    for i in range(len(ext_covid)):
        near_dup = (min_phash[i] <= 8) or (max_cos_swin[i] > 0.98) or (max_cos_dn[i] > 0.98)
        rows.append({
            "ext_image_id": ext_covid.loc[i, "image_identifier"],
            "ext_path": ext_covid.loc[i, "file_path"],
            "min_phash_dist": int(min_phash[i]),
            "closest_phash_train_id": train_covid.loc[min_phash_idx[i], "image_identifier"],
            "closest_phash_train_src": train_covid.loc[min_phash_idx[i], "source_dataset"],
            "max_cos_swin": float(max_cos_swin[i]),
            "closest_swin_train_id": train_covid.loc[max_cos_swin_idx[i], "image_identifier"],
            "max_cos_densenet": float(max_cos_dn[i]),
            "closest_dn_train_id": train_covid.loc[max_cos_dn_idx[i], "image_identifier"],
            "is_near_duplicate": bool(near_dup),
        })

    leak_df = pd.DataFrame(rows)
    leak_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA3_covid_leakage_check.csv"), index=False)

    n_dup_phash = int((leak_df["min_phash_dist"] <= 8).sum())
    n_dup_swin = int((leak_df["max_cos_swin"] > 0.98).sum())
    n_dup_dn = int((leak_df["max_cos_densenet"] > 0.98).sum())
    n_dup_any = int(leak_df["is_near_duplicate"].sum())
    print(f"  Near-duplicates: pHash<=8: {n_dup_phash}, Swin cos>0.98: {n_dup_swin}, DN cos>0.98: {n_dup_dn}, Union: {n_dup_any}")

    # Recompute COVID sensitivity excluding near-duplicates using Phase 4 predictions
    pred_df = pd.read_csv(PHASE4_PRED_CSV)
    pred_covid = pred_df[pred_df["ground_truth_class_id"] == 2].merge(
        leak_df[["ext_image_id", "is_near_duplicate"]],
        left_on="image_identifier", right_on="ext_image_id", how="left"
    )
    clean_covid = pred_covid[~pred_covid["is_near_duplicate"]]
    swin_sens_all = float((pred_covid["swin_predicted_class_id"] == 2).mean())
    dn_sens_all = float((pred_covid["densenet_predicted_class_id"] == 2).mean())
    swin_sens_clean = float((clean_covid["swin_predicted_class_id"] == 2).mean()) if len(clean_covid) > 0 else np.nan
    dn_sens_clean = float((clean_covid["densenet_predicted_class_id"] == 2).mean()) if len(clean_covid) > 0 else np.nan

    sens_summary = {
        "n_ext_covid_total": len(pred_covid),
        "n_near_duplicates_union": n_dup_any,
        "n_near_duplicates_phash_le_8": n_dup_phash,
        "n_near_duplicates_swin_gt_098": n_dup_swin,
        "n_near_duplicates_dn_gt_098": n_dup_dn,
        "n_ext_covid_clean": len(clean_covid),
        "swin_sensitivity_all": swin_sens_all,
        "swin_sensitivity_clean": swin_sens_clean,
        "densenet_sensitivity_all": dn_sens_all,
        "densenet_sensitivity_clean": dn_sens_clean,
    }
    with open(os.path.join(OUT_DIR, "metrics", "phaseA3_leakage_summary.json"), "w") as f:
        json.dump(sens_summary, f, indent=2)
    print("  Sensitivity summary:", json.dumps(sens_summary, indent=2))
    return leak_df, sens_summary


if __name__ == "__main__":
    run_a1()
    run_a2()
    run_a3()
