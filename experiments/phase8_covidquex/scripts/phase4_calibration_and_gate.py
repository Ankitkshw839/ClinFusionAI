"""
Phase 4: Calibration (Temperature Scaling) & Mahalanobis OOD Gate Refresh
Primary: Arm C-NoCQX (p=1.0, 3 seeds: 42, 123, 456)
Secondary: Audited Arm C (p=1.0, 3 seeds: 42, 123, 456)
- Fits scalar Temperature T on val_clean ONLY (lungs-only masked).
- Fits class-conditional Mahalanobis gate on 6,000-image balanced train_clean gallery (lungs-only masked).
- Sets threshold tau_95 at 95% TPR on val_clean ONLY (NO COVID-QU-Ex data in threshold set).
- Evaluates ECE before/after T-scaling, Gate AUROC, abstention rates, false-abstention rates,
  and end-to-end P(false report | classifier error) through SafeClinFusionGate + Config D.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
PHASE7_CACHE = os.path.join(PHASE7_DIR, "cache", "arm2_224")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
CQX_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
CKPT_BASE = os.path.join(OUT_DIR, "checkpoints")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
FIG_DIR = os.path.join(OUT_DIR, "figures")

sys.path.insert(0, os.path.join(PHASE7_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, compute_ece

SEEDS = [42, 123, 456]
SEED = 42
CONF_THRESH = 0.60


def load_masked_split(split_name: str):
    imgs = np.load(os.path.join(PHASE7_CACHE, f"{split_name}_imgs.npy"))
    msks = np.load(os.path.join(CQX_CACHE, f"{split_name}_xrv_masks.npy"))
    lbls = np.load(os.path.join(PHASE7_CACHE, f"{split_name}_labels.npy"))
    return imgs * msks, lbls


@torch.no_grad()
def extract_logits_and_embs(model, imgs_u8: np.ndarray, device: torch.device, batch_size: int = 64):
    model.eval()
    logits_list, embs_list = [], []
    n = len(imgs_u8)
    with torch.amp.autocast("cuda"):
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xb = torch.from_numpy(imgs_u8[s:e]).unsqueeze(1).to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="imagenet")
            feat = model.forward_features(imgs)
            emb = model.forward_head(feat, pre_logits=True)
            emb_norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            logits = model.forward_head(feat, pre_logits=False)
            embs_list.append(emb_norm.float().cpu().numpy())
            logits_list.append(logits.float().cpu().numpy())
    return np.vstack(logits_list).astype(np.float64), np.vstack(embs_list).astype(np.float32)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def nll(T):
        scaled = val_logits / T
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return -float(np.mean(log_probs[np.arange(len(val_labels)), val_labels]))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def softmax_np(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    s = logits / T
    s -= np.max(s, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_mahalanobis(gal_embs: np.ndarray, gal_labels: np.ndarray):
    means = {}
    centered = []
    for c in [0, 1, 2]:
        m = (gal_labels == c)
        mu = gal_embs[m].mean(axis=0)
        means[c] = mu
        centered.append(gal_embs[m] - mu)
    lw = LedoitWolf(assume_centered=True).fit(np.vstack(centered))
    return means, lw.precision_.astype(np.float64)


def score_mahalanobis(embs: np.ndarray, means: dict, prec: np.ndarray) -> np.ndarray:
    q64 = embs.astype(np.float64)
    dists = []
    for c in [0, 1, 2]:
        diff = q64 - means[c][None, :]
        md_sq = np.einsum("ij,jk,ik->i", diff, prec, diff)
        dists.append(np.sqrt(np.clip(md_sq, 0.0, None)))
    return np.min(np.vstack(dists), axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 4: Calibration & Mahalanobis Gate Refresh on {device} ===")

    tr_imgs, tr_y = load_masked_split("train_clean")
    va_imgs, va_y = load_masked_split("val_clean")
    te_imgs, te_y = load_masked_split("internal_test")
    ad_imgs, ad_y = load_masked_split("adult_ext_dedup")
    af_imgs, af_y = load_masked_split("adult_ext_full")
    pd_imgs, pd_y = load_masked_split("legacy_ext_dedup_clean")
    pf_imgs, pf_y = load_masked_split("legacy_ext_full")

    # Mask out COVID (if any) for pediatric stress test
    pd_mask = (pd_y != 2)
    pd_imgs, pd_y = pd_imgs[pd_mask], pd_y[pd_mask]
    pf_mask = (pf_y != 2)
    pf_imgs, pf_y = pf_imgs[pf_mask], pf_y[pf_mask]

    # Balanced 6,000-image gallery from train_clean
    rng = np.random.RandomState(SEED)
    gal_idx = np.concatenate([rng.choice(np.where(tr_y == c)[0], size=2000, replace=False) for c in [0, 1, 2]])
    gal_imgs, gal_y = tr_imgs[gal_idx], tr_y[gal_idx]

    models_spec = [
        ("ArmC_NoCQX_Primary", "phase3_arm_c_no_cqx"),
        ("Audited_ArmC_p10_Secondary", "phase3_audited_arm_c_p10"),
    ]

    cal_rows, gate_rows = [], []
    plot_cache = {}

    for label, ckpt_folder in models_spec:
        print(f"\n--- {label} ---")
        for seed in SEEDS:
            ckpt_path = os.path.join(CKPT_BASE, ckpt_folder, f"seed_{seed}", "best_model.pt")
            model = timm.create_model("densenet121", pretrained=False, num_classes=3)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"])
            model.to(device).eval()

            _, gal_e = extract_logits_and_embs(model, gal_imgs, device)
            va_l, va_e = extract_logits_and_embs(model, va_imgs, device)
            te_l, te_e = extract_logits_and_embs(model, te_imgs, device)
            ad_l, ad_e = extract_logits_and_embs(model, ad_imgs, device)
            af_l, af_e = extract_logits_and_embs(model, af_imgs, device)
            pd_l, pd_e = extract_logits_and_embs(model, pd_imgs, device)
            pf_l, pf_e = extract_logits_and_embs(model, pf_imgs, device)

            # 1. Temperature scaling on val_clean ONLY
            T = fit_temperature(va_l, va_y)
            for dname, lg, yt in [
                ("Val_Clean_4671", va_l, va_y),
                ("Internal_Test_4828", te_l, te_y),
                ("Adult_Ext_Dedup_65", ad_l, ad_y),
                ("Adult_Ext_Full_135", af_l, af_y),
                ("Pediatric_Dedup_708", pd_l, pd_y),
            ]:
                p_raw = softmax_np(lg, 1.0)
                p_cal = softmax_np(lg, T)
                ece_before = compute_ece(yt, p_raw)
                ece_after = compute_ece(yt, p_cal)
                cal_rows.append({
                    "model": label, "seed": seed, "dataset": dname,
                    "temperature": T, "ece_before": ece_before, "ece_after": ece_after
                })

            # 2. Class-conditional Mahalanobis gate (threshold on val_clean ONLY, 95% TPR)
            means, prec = fit_mahalanobis(gal_e, gal_y)
            md_va = score_mahalanobis(va_e, means, prec)
            tau_95 = float(np.percentile(md_va, 95.0))

            md_te = score_mahalanobis(te_e, means, prec)
            md_ad = score_mahalanobis(ad_e, means, prec)
            md_af = score_mahalanobis(af_e, means, prec)
            md_pd = score_mahalanobis(pd_e, means, prec)
            md_pf = score_mahalanobis(pf_e, means, prec)

            auroc_708 = float(roc_auc_score(np.concatenate([np.zeros(len(md_te)), np.ones(len(md_pd))]),
                                            np.concatenate([md_te, md_pd])))
            auroc_809 = float(roc_auc_score(np.concatenate([np.zeros(len(md_te)), np.ones(len(md_pf))]),
                                            np.concatenate([md_te, md_pf])))

            # Calibrated probs for Config D (max_prob < 0.60)
            p_te_cal = softmax_np(te_l, T)
            p_ad_cal = softmax_np(ad_l, T)
            p_pd_cal = softmax_np(pd_l, T)

            te_ood = md_te > tau_95
            ad_ood = md_ad > tau_95
            af_ood = md_af > tau_95
            pd_ood = md_pd > tau_95
            pf_ood = md_pf > tau_95

            te_cfgd = te_ood | (np.max(p_te_cal, axis=1) < CONF_THRESH)
            ad_cfgd = ad_ood | (np.max(p_ad_cal, axis=1) < CONF_THRESH)
            pd_cfgd = pd_ood | (np.max(p_pd_cal, axis=1) < CONF_THRESH)

            # Cascading error P(report generated | classifier error)
            te_err = (np.argmax(p_te_cal, axis=1) != te_y)
            ad_err = (np.argmax(p_ad_cal, axis=1) != ad_y)
            pd_err = (np.argmax(p_pd_cal, axis=1) != pd_y)

            pd_pred = np.argmax(p_pd_cal, axis=1)
            fcov_before = float(np.mean(pd_pred == 2))
            fcov_after_ood = float(np.mean((pd_pred == 2) & (~pd_ood)))
            fcov_after_cfgd = float(np.mean((pd_pred == 2) & (~pd_cfgd)))

            gate_rows.append({
                "model": label, "seed": seed, "temperature": T, "tau_95": tau_95,
                "gate_auroc_708": auroc_708, "gate_auroc_809": auroc_809,
                "ped708_abst_ood": float(np.mean(pd_ood)),
                "ped809_abst_ood": float(np.mean(pf_ood)),
                "ped708_abst_cfgd": float(np.mean(pd_cfgd)),
                "indist_false_abst_ood": float(np.mean(te_ood)),
                "indist_false_abst_cfgd": float(np.mean(te_cfgd)),
                "adult_ext65_abst_ood": float(np.mean(ad_ood)),
                "adult_ext65_abst_cfgd": float(np.mean(ad_cfgd)),
                "adult_ext135_abst_ood": float(np.mean(af_ood)),
                "ped708_cascade_ood": float(np.mean(~pd_ood[pd_err])),
                "ped708_cascade_cfgd": float(np.mean(~pd_cfgd[pd_err])),
                "indist_cascade_ood": float(np.mean(~te_ood[te_err])),
                "indist_cascade_cfgd": float(np.mean(~te_cfgd[te_err])),
                "adult_ext65_cascade_ood": float(np.mean(~ad_ood[ad_err])),
                "adult_ext65_cascade_cfgd": float(np.mean(~ad_cfgd[ad_err])),
                "ped708_fcov_before": fcov_before,
                "ped708_fcov_after_ood": fcov_after_ood,
                "ped708_fcov_after_cfgd": fcov_after_cfgd,
            })

            if seed == 42:
                plot_cache[label] = (md_te, md_ad, md_pd, tau_95, auroc_708, te_y, p_te_cal, ad_y, p_ad_cal)
                np.savez(
                    os.path.join(CKPT_BASE, f"phase4_gate_{label.lower()}_seed42.npz"),
                    means_0=means[0], means_1=means[1], means_2=means[2],
                    precision=prec, threshold=tau_95, temperature=T, conf_threshold=CONF_THRESH
                )

    cal_df = pd.DataFrame(cal_rows)
    gate_df = pd.DataFrame(gate_rows)
    cal_df.to_csv(os.path.join(METRIC_DIR, "phase4_calibration_per_seed.csv"), index=False)
    gate_df.to_csv(os.path.join(METRIC_DIR, "phase4_gate_per_seed.csv"), index=False)

    cal_agg = cal_df.groupby(["model", "dataset"], sort=False).agg(
        T_mean=("temperature", "mean"), T_sd=("temperature", "std"),
        ece_before_mean=("ece_before", "mean"), ece_before_sd=("ece_before", "std"),
        ece_after_mean=("ece_after", "mean"), ece_after_sd=("ece_after", "std"),
    ).reset_index()
    cal_agg.to_csv(os.path.join(METRIC_DIR, "phase4_calibration_summary.csv"), index=False)

    gate_agg = gate_df.groupby("model", sort=False).agg(["mean", "std"]).reset_index()
    gate_agg.columns = ["_".join(c).strip("_") for c in gate_agg.columns]
    gate_agg.to_csv(os.path.join(METRIC_DIR, "phase4_gate_summary.csv"), index=False)

    print("\n=== Calibration Summary ===")
    print(cal_agg.to_string(index=False))
    print("\n=== Gate Summary (Mean +/- SD) ===")
    for _, r in gate_agg.iterrows():
        print(f"  {r['model']}: AUROC(708)={r['gate_auroc_708_mean']:.4f}±{r['gate_auroc_708_std']:.4f} | "
              f"PedAbst(OOD)={100*r['ped708_abst_ood_mean']:.2f}±{100*r['ped708_abst_ood_std']:.2f}% | "
              f"InDistFalseAbst={100*r['indist_false_abst_ood_mean']:.2f}±{100*r['indist_false_abst_ood_std']:.2f}% | "
              f"AdultExt65Abst={100*r['adult_ext65_abst_ood_mean']:.2f}±{100*r['adult_ext65_abst_ood_std']:.2f}% | "
              f"PedCascade(OOD+CfgD)={100*r['ped708_cascade_cfgd_mean']:.2f}±{100*r['ped708_cascade_cfgd_std']:.2f}% | "
              f"PedFCOV={100*r['ped708_fcov_before_mean']:.1f}%->{100*r['ped708_fcov_after_cfgd_mean']:.1f}%")

    # Plot gate distributions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for idx, (label, _) in enumerate(models_spec):
        md_te, md_ad, md_pd, tau, auroc, _, _, _, _ = plot_cache[label]
        ax = axes[idx]
        ax.hist(md_te, bins=40, density=True, alpha=0.55, label=f"Internal Test (n={len(md_te)})", color="#2b6cb0")
        ax.hist(md_ad, bins=18, density=True, alpha=0.55, label=f"Adult Ext Dedup (n={len(md_ad)})", color="#38a169")
        ax.hist(md_pd, bins=40, density=True, alpha=0.55, label=f"Pediatric Dedup (n={len(md_pd)})", color="#e53e3e")
        ax.axvline(tau, color="black", linestyle="--", linewidth=2, label=f"Val 95% TPR τ={tau:.1f}")
        ax.set_title(f"{label} (Seed 42)\nGate AUROC={auroc:.3f}")
        ax.set_xlabel("Class-Conditional Mahalanobis Distance")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "phase4_mahalanobis_gate_distributions.png"), dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
