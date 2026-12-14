"""
Phase A4: OOD Analysis using Existing FAISS Gallery & DenseNet121/Swin-Tiny Embeddings
- kNN distance (k=5) to the existing 6,000-image FAISS training gallery (L2 distance on unit-norm embeddings)
- Mahalanobis distance with class-conditional Gaussians (shrinkage-regularized covariance)
- Cohorts: Internal test (N=4828), External pediatric (N=809), External adult COVID (N=33)
- Reports AUROC (Internal test vs External pediatric) with 95% bootstrap CIs (2000 reps, seed=42)
- Saves distance histograms and metrics CSVs.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import timm
import faiss
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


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


def knn_l2_distance(index, queries: np.ndarray, k: int = 5) -> np.ndarray:
    """FAISS IndexFlatIP stores unit-norm vectors; L2 dist = sqrt(max(0, 2 - 2 * ip))."""
    ips, _ = index.search(queries, k)
    l2_sq = np.clip(2.0 - 2.0 * ips, 0.0, None)
    l2 = np.sqrt(l2_sq)
    return l2.mean(axis=1)


def fit_class_conditional_mahalanobis(train_embs: np.ndarray, train_labels: np.ndarray):
    """Fit class-conditional means and shared LedoitWolf-shrunk precision matrix (standard Lee et al. 2018)."""
    classes = sorted(np.unique(train_labels))
    means = {}
    centered = []
    for c in classes:
        mask = (train_labels == c)
        mu = train_embs[mask].mean(axis=0)
        means[c] = mu
        centered.append(train_embs[mask] - mu)
    centered_all = np.vstack(centered)
    lw = LedoitWolf(assume_centered=True).fit(centered_all)
    precision = lw.precision_.astype(np.float64)
    return means, precision


def compute_mahalanobis(queries: np.ndarray, means: dict, precision: np.ndarray) -> np.ndarray:
    dists = []
    q64 = queries.astype(np.float64)
    for c, mu in means.items():
        diff = q64 - mu[None, :]
        # sqrt((x - mu)^T P (x - mu))
        md_sq = np.einsum("ij,jk,ik->i", diff, precision, diff)
        dists.append(np.sqrt(np.clip(md_sq, 0.0, None)))
    return np.min(np.vstack(dists), axis=0)


def bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    auroc = roc_auc_score(y_true, scores)
    boots = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(roc_auc_score(y_true[idx], scores[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auroc), float(lo), float(hi)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase A4 OOD Analysis on {device}")

    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train_manifest.csv"))
    test_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))

    ext_ped_df = ext_df[ext_df["harmonized_class_id"] != 2].reset_index(drop=True)
    ext_cov_df = ext_df[ext_df["harmonized_class_id"] == 2].reset_index(drop=True)

    # Balanced 6,000-image training subset (matching FAISS gallery construction) for class-conditional Gaussians
    gal_parts = []
    for c in [0, 1, 2]:
        sub = train_df[train_df["harmonized_class_id"] == c]
        gal_parts.append(sub.sample(n=min(len(sub), 2000), random_state=SEED))
    gal_df = pd.concat(gal_parts).reset_index(drop=True)
    gal_labels = gal_df["harmonized_class_id"].values

    models_cfg = {
        "Swin-Tiny": {
            "arch_key": "swin_tiny",
            "ckpt": os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth"),
            "faiss": os.path.join(VECTOR_DB_DIR, "cxr_faiss_swin_tiny.index"),
        },
        "DenseNet121": {
            "arch_key": "densenet121",
            "ckpt": os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt"),
            "faiss": os.path.join(VECTOR_DB_DIR, "cxr_faiss_densenet121.index"),
        },
    }

    summary_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for row_idx, (mname, cfg) in enumerate(models_cfg.items()):
        print(f"\n--- {mname} ---")
        idx = faiss.read_index(cfg["faiss"])
        print(f"  Loaded FAISS gallery: {cfg['faiss']} (ntotal={idx.ntotal}, d={idx.d})")

        gal_emb = extract_embeddings(gal_df, cfg["arch_key"], cfg["ckpt"], device)
        test_emb = extract_embeddings(test_df, cfg["arch_key"], cfg["ckpt"], device)
        ped_emb = extract_embeddings(ext_ped_df, cfg["arch_key"], cfg["ckpt"], device)
        cov_emb = extract_embeddings(ext_cov_df, cfg["arch_key"], cfg["ckpt"], device)

        # kNN k=5
        knn_test = knn_l2_distance(idx, test_emb, k=5)
        knn_ped = knn_l2_distance(idx, ped_emb, k=5)
        knn_cov = knn_l2_distance(idx, cov_emb, k=5)

        # Mahalanobis
        means, prec = fit_class_conditional_mahalanobis(gal_emb, gal_labels)
        mah_test = compute_mahalanobis(test_emb, means, prec)
        mah_ped = compute_mahalanobis(ped_emb, means, prec)
        mah_cov = compute_mahalanobis(cov_emb, means, prec)

        # AUROC: Internal Test (0) vs External Pediatric (1)
        y_bin = np.concatenate([np.zeros(len(test_emb)), np.ones(len(ped_emb))])
        knn_auroc, knn_lo, knn_hi = bootstrap_auroc_ci(y_bin, np.concatenate([knn_test, knn_ped]), seed=SEED)
        mah_auroc, mah_lo, mah_hi = bootstrap_auroc_ci(y_bin, np.concatenate([mah_test, mah_ped]), seed=SEED)

        # Also AUROC: Internal Test (0) vs External Adult COVID (1)
        y_cov = np.concatenate([np.zeros(len(test_emb)), np.ones(len(cov_emb))])
        knn_cov_auroc, knn_cov_lo, knn_cov_hi = bootstrap_auroc_ci(y_cov, np.concatenate([knn_test, knn_cov]), seed=SEED)
        mah_cov_auroc, mah_cov_lo, mah_cov_hi = bootstrap_auroc_ci(y_cov, np.concatenate([mah_test, mah_cov]), seed=SEED)

        print(f"  kNN (k=5) L2: Test={knn_test.mean():.4f}±{knn_test.std():.4f}, Ped={knn_ped.mean():.4f}±{knn_ped.std():.4f}, ExtCOVID={knn_cov.mean():.4f}±{knn_cov.std():.4f}")
        print(f"    AUROC (Test vs Ped): {knn_auroc:.4f} [{knn_lo:.4f}, {knn_hi:.4f}]")
        print(f"  Mahalanobis: Test={mah_test.mean():.2f}±{mah_test.std():.2f}, Ped={mah_ped.mean():.2f}±{mah_ped.std():.2f}, ExtCOVID={mah_cov.mean():.2f}±{mah_cov.std():.2f}")
        print(f"    AUROC (Test vs Ped): {mah_auroc:.4f} [{mah_lo:.4f}, {mah_hi:.4f}]")

        for metric_name, t_arr, p_arr, c_arr, a_ped, lo_ped, hi_ped, a_cov, lo_cov, hi_cov in [
            ("FAISS_kNN_k5_L2", knn_test, knn_ped, knn_cov, knn_auroc, knn_lo, knn_hi, knn_cov_auroc, knn_cov_lo, knn_cov_hi),
            ("Mahalanobis_ClassCond", mah_test, mah_ped, mah_cov, mah_auroc, mah_lo, mah_hi, mah_cov_auroc, mah_cov_lo, mah_cov_hi),
        ]:
            summary_rows.append({
                "model": mname,
                "metric": metric_name,
                "internal_test_mean": float(t_arr.mean()),
                "internal_test_std": float(t_arr.std()),
                "internal_test_median": float(np.median(t_arr)),
                "ext_pediatric_mean": float(p_arr.mean()),
                "ext_pediatric_std": float(p_arr.std()),
                "ext_pediatric_median": float(np.median(p_arr)),
                "ext_covid_mean": float(c_arr.mean()),
                "ext_covid_std": float(c_arr.std()),
                "ext_covid_median": float(np.median(c_arr)),
                "auroc_test_vs_ped": a_ped,
                "auroc_test_vs_ped_ci95_lo": lo_ped,
                "auroc_test_vs_ped_ci95_hi": hi_ped,
                "auroc_test_vs_ext_covid": a_cov,
                "auroc_test_vs_ext_covid_ci95_lo": lo_cov,
                "auroc_test_vs_ext_covid_ci95_hi": hi_cov,
            })

        # Plot kNN histogram
        ax = axes[row_idx, 0]
        ax.hist(knn_test, bins=40, density=True, alpha=0.55, label=f"Internal Test (n={len(knn_test)})", color="#2b6cb0")
        ax.hist(knn_ped, bins=40, density=True, alpha=0.55, label=f"Ext Pediatric (n={len(knn_ped)})", color="#e53e3e")
        ax.hist(knn_cov, bins=15, density=True, alpha=0.65, label=f"Ext Adult COVID (n={len(knn_cov)})", color="#38a169")
        ax.set_title(f"{mname} — FAISS kNN (k=5) Distance\nTest vs Ped AUROC = {knn_auroc:.3f} [{knn_lo:.3f}, {knn_hi:.3f}]")
        ax.set_xlabel("Mean L2 Distance to Top-5 Gallery Neighbors")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

        # Plot Mahalanobis histogram
        ax = axes[row_idx, 1]
        ax.hist(mah_test, bins=40, density=True, alpha=0.55, label=f"Internal Test (n={len(mah_test)})", color="#2b6cb0")
        ax.hist(mah_ped, bins=40, density=True, alpha=0.55, label=f"Ext Pediatric (n={len(mah_ped)})", color="#e53e3e")
        ax.hist(mah_cov, bins=15, density=True, alpha=0.65, label=f"Ext Adult COVID (n={len(mah_cov)})", color="#38a169")
        ax.set_title(f"{mname} — Class-Conditional Mahalanobis\nTest vs Ped AUROC = {mah_auroc:.3f} [{mah_lo:.3f}, {mah_hi:.3f}]")
        ax.set_xlabel("Min Class-Conditional Mahalanobis Distance")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", "phaseA4_ood_distance_histograms.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    out_csv = os.path.join(OUT_DIR, "metrics", "phaseA4_ood_metrics.csv")
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} and {fig_path}")


if __name__ == "__main__":
    main()
