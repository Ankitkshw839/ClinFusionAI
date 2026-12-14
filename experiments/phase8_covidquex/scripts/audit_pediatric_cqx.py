"""
Pediatric Contamination Audit on Remaining Frontal Deduplicated COVID-QU-Ex (N=5,281):
1. Compute int32 pHash and Swin/DenseNet cosine similarity between CQX Normal/Pneumonia
   and ALL 809 Kermany external images using looser thresholds (pHash <= 12, cosine > 0.95).
   Save a 40-sample visual grid of near-matches.
2. Train a LogisticRegression probe on frozen Phase 1 DenseNet121 embeddings
   (809 Kermany pediatric vs 2,000 internal adult Normal/Pneumonia) and score all 5,281 CQX images.
   Save a 10x10 visual grid of the top 100 CQX images by P(pediatric).
3. Save audit CSV so suspected pediatric images can be cleanly removed before retraining.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import timm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE5_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")
PHASE7_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
PHASE7_CACHE = os.path.join(PHASE7_DIR, "cache", "arm2_224")
PHASE7_CKPT = os.path.join(PHASE7_DIR, "checkpoints", "phase1_densenet121_arm2", "seed_42", "best_model.pt")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
sys.path.insert(0, os.path.join(OUT_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform
from phase1_2_dedup_and_manifest import gpu_min_phash_and_max_cos

SEED = 42
np.random.seed(SEED)


@torch.no_grad()
def extract_dn_embs(model, imgs_u8: np.ndarray, device: torch.device, batch_size: int = 64):
    model.eval()
    embs = []
    n = len(imgs_u8)
    with torch.amp.autocast("cuda"):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(imgs_u8[s:e]).unsqueeze(1).to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            f = model.forward_features(imgs)
            emb = model.forward_head(f, pre_logits=True)
            emb = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            embs.append(emb.float().cpu().numpy())
    return np.vstack(embs).astype(np.float32)


def save_grid(imgs_u8: np.ndarray, titles: list, out_path: str, nrows: int, ncols: int, suptitle: str):
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.1, nrows * 2.2))
    axes = axes.flatten()
    for i in range(nrows * ncols):
        if i < len(imgs_u8):
            axes[i].imshow(imgs_u8[i], cmap="gray")
            axes[i].set_title(titles[i], fontsize=6.5)
        axes[i].axis("off")
    plt.suptitle(suptitle, fontsize=11, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Pediatric Contamination Audit on {device} ===")

    # Load full CQX index & features to map frontal dedup rows back to cached features
    cqx_full = pd.read_csv(os.path.join(OUT_DIR, "manifests", "covidquex_full_manifest.csv"))
    cqx_front = pd.read_csv(os.path.join(OUT_DIR, "manifests", "covidquex_dedup_frontal_manifest.csv"))
    front_paths = set(cqx_front["path"].tolist())
    keep_mask = cqx_full["path"].isin(front_paths).values

    cf = np.load(os.path.join(CACHE_DIR, "cqx_all_features.npz"))
    cqx_ph = cf["phashes"][keep_mask]
    cqx_sw = cf["swin_embs"][keep_mask]
    cqx_dn = cf["dn_embs"][keep_mask]
    cqx_imgs = np.load(os.path.join(CACHE_DIR, "cqx_all_imgs_224.npy"), mmap_mode="r")[keep_mask]

    # Align order with cqx_full[keep_mask]
    df_audit = cqx_full[keep_mask].reset_index(drop=True)

    # Load Kermany 809 features from existing_non_train_ref_features.npz
    leg_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))
    kerm_mask = (leg_df["harmonized_class_id"] != 2).values
    rc = np.load(os.path.join(CACHE_DIR, "existing_non_train_ref_features.npz"))
    kerm_ph = rc["legacy_ph"][kerm_mask]
    kerm_sw = rc["legacy_sw"][kerm_mask]
    kerm_dn = rc["legacy_dn"][kerm_mask]

    # 1. Looser similarity check (pHash <= 12, cos > 0.95) vs 809 Kermany
    min_ph, max_sw, max_dn = gpu_min_phash_and_max_cos(cqx_ph, cqx_sw, cqx_dn, kerm_ph, kerm_sw, kerm_dn, device)
    df_audit["min_phash_to_kerm809"] = min_ph
    df_audit["max_swin_cos_to_kerm809"] = max_sw
    df_audit["max_dn_cos_to_kerm809"] = max_dn
    df_audit["loose_near_match_kerm"] = (min_ph <= 12) | (max_sw > 0.95) | (max_dn > 0.95)

    tr_np = df_audit[(df_audit["original_split"] == "Train") & (df_audit["label"] != 2)]
    print(f"\n[Step 1] CQX Train Normal/Pneumonia (N={len(tr_np)}) vs 809 Kermany (pHash<=12 or cos>0.95):")
    print(f"  pHash<=12: {(tr_np['min_phash_to_kerm809'] <= 12).sum()}, "
          f"Swin>0.95: {(tr_np['max_swin_cos_to_kerm809'] > 0.95).sum()}, "
          f"DN>0.95: {(tr_np['max_dn_cos_to_kerm809'] > 0.95).sum()}, "
          f"Union: {tr_np['loose_near_match_kerm'].sum()} ({100*tr_np['loose_near_match_kerm'].mean():.1f}%)")

    # Save 40 random samples from near-matches in Train Normal/Pneumonia
    near_matches = tr_np[tr_np["loose_near_match_kerm"]]
    if len(near_matches) > 0:
        samp40 = near_matches.sample(n=min(40, len(near_matches)), random_state=SEED)
        idx40 = samp40.index.values
        titles40 = [
            f"{r['label_name'][:4]} pH:{r['min_phash_to_kerm809']} c:{max(r['max_swin_cos_to_kerm809'], r['max_dn_cos_to_kerm809']):.2f}"
            for _, r in samp40.iterrows()
        ]
        save_grid(cqx_imgs[idx40], titles40, os.path.join(FIG_DIR, "audit_40_near_matches.png"), 5, 8,
                  "Audit Step 1: 40 Random CQX Train Normal/Pneumonia Near-Matches (pHash<=12 or cos>0.95 vs Kermany)")

    # 2. Pediatric vs Adult Probe on frozen Phase 1 DenseNet121 embeddings
    model = timm.create_model("densenet121", pretrained=False, num_classes=3)
    ckpt = torch.load(PHASE7_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    # Load Kermany 809 cached imgs & internal train_clean Normal/Pneumonia (sample 2000)
    leg_imgs = np.load(os.path.join(PHASE7_CACHE, "legacy_ext_full_imgs.npy"))[kerm_mask]
    tr_imgs_all = np.load(os.path.join(PHASE7_CACHE, "train_clean_imgs.npy"))
    tr_lbls_all = np.load(os.path.join(PHASE7_CACHE, "train_clean_labels.npy"))
    adult_np_idx = np.where(tr_lbls_all != 2)[0]
    rng = np.random.RandomState(SEED)
    adult_samp_idx = rng.choice(adult_np_idx, size=2000, replace=False)
    adult_imgs = tr_imgs_all[adult_samp_idx]

    emb_kerm = extract_dn_embs(model, leg_imgs, device)
    emb_adult = extract_dn_embs(model, adult_imgs, device)
    X_probe = np.vstack([emb_adult, emb_kerm])
    y_probe = np.concatenate([np.zeros(len(emb_adult)), np.ones(len(emb_kerm))])

    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(scaler.fit_transform(X_probe), y_probe)

    emb_cqx = extract_dn_embs(model, np.array(cqx_imgs, dtype=np.uint8), device)
    p_ped = clf.predict_proba(scaler.transform(emb_cqx))[:, 1]
    df_audit["p_pediatric_probe"] = p_ped
    df_audit["pred_pediatric"] = p_ped > 0.5

    print("\n[Step 2] Share of remaining CQX predicted pediatric (P > 0.5) by Split x Class:")
    grp_tbl = df_audit.groupby(["original_split", "label_name"]).agg(
        n=("pred_pediatric", "count"),
        n_pred_ped=("pred_pediatric", "sum"),
        pct_pred_ped=("pred_pediatric", lambda x: 100.0 * np.mean(x)),
        n_loose_match=("loose_near_match_kerm", "sum"),
        n_union_suspect=("pred_pediatric", lambda x: 0),
    ).reset_index()
    df_audit["is_suspected_pediatric"] = df_audit["loose_near_match_kerm"] | df_audit["pred_pediatric"]
    for idx, r in grp_tbl.iterrows():
        sub = df_audit[(df_audit["original_split"] == r["original_split"]) & (df_audit["label_name"] == r["label_name"])]
        grp_tbl.loc[idx, "n_union_suspect"] = int(sub["is_suspected_pediatric"].sum())
    print(grp_tbl.to_string(index=False))

    # Top 100 by P(pediatric) score
    top100 = df_audit.sort_values("p_pediatric_probe", ascending=False).head(100)
    idx100 = top100.index.values
    titles100 = [f"{r['original_split'][:2]}:{r['label_name'][:4]} {r['p_pediatric_probe']:.2f}" for _, r in top100.iterrows()]
    save_grid(cqx_imgs[idx100], titles100, os.path.join(FIG_DIR, "audit_top100_pediatric_probe.png"), 10, 10,
              "Audit Step 2: Top 100 CQX Images by Pediatric Probe Score P(pediatric)")

    df_audit.to_csv(os.path.join(METRIC_DIR, "audit_pediatric_cqx_scores.csv"), index=False)
    grp_tbl.to_csv(os.path.join(METRIC_DIR, "audit_pediatric_cqx_summary.csv"), index=False)
    print("\nSaved audit CSVs and visual grids.")


if __name__ == "__main__":
    main()
