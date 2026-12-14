"""
Phase 1.1: Re-run A3 deduplication on ALL external sets using fixed int32 pHash (<=8),
Swin-Tiny & DenseNet121 embedding cosine (>0.98), and exact pixel SHA256.
Produces deduplicated manifests and summary table under experiments/phase6_fix/.
"""

import os
import sys
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader
import timm

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase6_fix")

os.makedirs(os.path.join(OUT_DIR, "manifests"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "metrics"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "cache"), exist_ok=True)

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(OUT_DIR, "tests"))

from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset, load_xray_image
from test_phash import compute_phash_array, pairwise_phash_hamming

SEED = 42
np.random.seed(SEED)


def extract_all_features(paths, swin_ckpt, dn_ckpt, device):
    """Single-pass feature extraction: pHash + Swin-Tiny + DenseNet121 embeddings."""
    pipe = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)

    swin_m = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=3)
    c1 = torch.load(swin_ckpt, map_location="cpu", weights_only=False)
    swin_m.load_state_dict(c1["model_state_dict"] if "model_state_dict" in c1 else c1)
    swin_m.to(device).eval()

    dn_m = timm.create_model("densenet121", pretrained=False, num_classes=3)
    c2 = torch.load(dn_ckpt, map_location="cpu", weights_only=False)
    dn_m.load_state_dict(c2["model_state_dict"] if "model_state_dict" in c2 else c2)
    dn_m.to(device).eval()

    def _load_one(p):
        img = load_xray_image(p)
        ph = compute_phash_array(np.asarray(img.resize((32, 32), Image.Resampling.BICUBIC), dtype=np.uint8))
        t = pipe(img)
        return ph, t

    phashes, swin_embs, dn_embs = [], [], []
    bs = 64
    with ThreadPoolExecutor(max_workers=8) as ex, torch.no_grad(), torch.amp.autocast("cuda"):
        for start in range(0, len(paths), bs):
            batch_paths = paths[start:start + bs]
            res = list(ex.map(_load_one, batch_paths))
            phashes.append(np.array([r[0] for r in res], dtype=np.int32))
            tensors = torch.stack([r[1] for r in res]).to(device, non_blocking=True)

            fs = swin_m.forward_features(tensors)
            es = swin_m.forward_head(fs, pre_logits=True)
            es = es / (torch.norm(es, p=2, dim=1, keepdim=True) + 1e-10)
            swin_embs.append(es.float().cpu().numpy())

            fd = dn_m.forward_features(tensors)
            ed = dn_m.forward_head(fd, pre_logits=True)
            ed = ed / (torch.norm(ed, p=2, dim=1, keepdim=True) + 1e-10)
            dn_embs.append(ed.float().cpu().numpy())

            if (start // bs) % 50 == 0:
                print(f"  Processed {min(start + bs, len(paths))}/{len(paths)} images...")

    return np.vstack(phashes), np.vstack(swin_embs).astype(np.float32), np.vstack(dn_embs).astype(np.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 1.1: External Set Deduplication on {device} ===")

    train_orig = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    train_clean = pd.read_csv(os.path.join(PHASE5_DIR, "manifests", "train_manifest_clean.csv"))
    clean_ids = set(train_clean["image_identifier"].tolist())
    is_in_clean = train_orig["image_identifier"].isin(clean_ids).values

    cache_file = os.path.join(OUT_DIR, "cache", "train_orig_features.npz")
    swin_ckpt = os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth")
    dn_ckpt = os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt")

    if os.path.exists(cache_file):
        print("Loading cached training pHashes and embeddings...")
        c = np.load(cache_file)
        tr_phashes = c["phashes"]
        tr_swin = c["swin_embs"]
        tr_dn = c["dn_embs"]
    else:
        print(f"Computing pHashes & embeddings for {len(train_orig)} training images (single-pass, caching to disk)...")
        tr_phashes, tr_swin, tr_dn = extract_all_features(train_orig["file_path"].tolist(), swin_ckpt, dn_ckpt, device)
        np.savez(cache_file, phashes=tr_phashes, swin_embs=tr_swin, dn_embs=tr_dn)
        print("Cached training features.")

    tr_sha_orig = set(train_orig["pixel_sha256"].dropna().tolist())
    tr_sha_clean = set(train_clean["pixel_sha256"].dropna().tolist())

    ext_legacy = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))
    ext_adult = pd.read_csv(os.path.join(PHASE5_DIR, "manifests", "adult_external_manifest.csv"))

    sets_to_check = [
        ("Legacy_External_842", ext_legacy, "file_path", "harmonized_class_id", "vs_orig_train", np.ones(len(train_orig), dtype=bool), tr_sha_orig, "legacy_external_dedup_vs_orig_train.csv"),
        ("Legacy_External_842", ext_legacy, "file_path", "harmonized_class_id", "vs_clean_train", is_in_clean, tr_sha_clean, "legacy_external_dedup_vs_clean_train.csv"),
        ("Adult_External_135", ext_adult, "path", "label", "vs_clean_train", is_in_clean, tr_sha_clean, "adult_external_dedup.csv"),
    ]

    summary_rows = []
    feat_cache = {}
    for set_name, df_ext, path_col, lbl_col, ref_name, tr_mask, tr_sha_set, out_csv in sets_to_check:
        if set_name not in feat_cache:
            paths = df_ext[path_col].tolist()
            feat_cache[set_name] = extract_all_features(paths, swin_ckpt, dn_ckpt, device)
        ex_ph, ex_sw, ex_dn = feat_cache[set_name]

        # Exact SHA
        sha_dup = df_ext["pixel_sha256"].isin(tr_sha_set).values
        # pHash <= 8
        ph_mat = pairwise_phash_hamming(ex_ph, tr_phashes[tr_mask])
        min_ph = ph_mat.min(axis=1)
        ph_dup = (min_ph <= 8)
        # Cosine > 0.98
        max_sw = (ex_sw @ tr_swin[tr_mask].T).max(axis=1)
        max_dn = (ex_dn @ tr_dn[tr_mask].T).max(axis=1)
        sw_dup = (max_sw > 0.98)
        dn_dup = (max_dn > 0.98)

        is_dup = sha_dup | ph_dup | sw_dup | dn_dup
        df_clean = df_ext[~is_dup].reset_index(drop=True)
        df_clean.to_csv(os.path.join(OUT_DIR, "manifests", out_csv), index=False)

        vc_before = df_ext[lbl_col].value_counts().to_dict()
        vc_after = df_clean[lbl_col].value_counts().to_dict()
        row = {
            "set": set_name,
            "reference_train": ref_name,
            "n_before": len(df_ext),
            "n_removed_sha": int(sha_dup.sum()),
            "n_removed_phash_le8": int(ph_dup.sum()),
            "n_removed_swin_cos_gt098": int(sw_dup.sum()),
            "n_removed_dn_cos_gt098": int(dn_dup.sum()),
            "n_removed": int(is_dup.sum()),
            "n_after": len(df_clean),
            "normal_before": int(vc_before.get(0, 0)),
            "pneumonia_before": int(vc_before.get(1, 0)),
            "covid_before": int(vc_before.get(2, 0)),
            "normal_after": int(vc_after.get(0, 0)),
            "pneumonia_after": int(vc_after.get(1, 0)),
            "covid_after": int(vc_after.get(2, 0)),
        }
        summary_rows.append(row)
        print(f"  {set_name} ({ref_name}): {row['n_before']} -> removed {row['n_removed']} "
              f"(pHash={row['n_removed_phash_le8']}, Swin={row['n_removed_swin_cos_gt098']}, DN={row['n_removed_dn_cos_gt098']}) "
              f"-> {row['n_after']} [Norm={row['normal_after']}, Pneu={row['pneumonia_after']}, COV={row['covid_after']}]")

    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phase1_1_dedup_summary.csv"), index=False)
    print("Saved phase1_1_dedup_summary.csv")


if __name__ == "__main__":
    main()
