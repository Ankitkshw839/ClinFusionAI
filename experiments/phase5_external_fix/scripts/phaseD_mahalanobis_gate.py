"""
Phase D: Mahalanobis OOD Safety Gate + Config D Abstention Integration
- D1: Class-conditional Mahalanobis OOD gate placed BEFORE classifier & LLM report stage.
      Threshold chosen strictly on internal validation data (95% in-distribution TPR -> 95th percentile).
- D2: If OOD, skip classification & report generation -> "Outside validated population: no diagnosis generated."
- D4: Reports gate AUROC (internal test vs pediatric), pediatric abstention rate, adult in-dist false-abstention rate,
      adult external abstention rate, and end-to-end cascading error rate before vs after gate.
- D5: Integrates with Config D low-confidence abstention logic (OOD or max_prob < conf_thresh).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
MANIFEST_DIR = os.path.join(BASE_DIR, "experiments", "phase1_5_dataset_reconstruction", "manifests")
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, os.path.join(OUT_DIR, "scripts"))

from clinfusion.data.pipelines import XRayPreprocessingPipeline
from clinfusion.data.dataset import ClinFusionDataset
from adult_external_loader import AdultExternalDataset

SEED = 42
OOD_MESSAGE = "Outside validated population: no diagnosis generated."
LOW_CONF_MESSAGE = "Low diagnostic confidence: abstaining from automated diagnosis."


class MahalanobisOODGate:
    """Pre-classifier / pre-LLM OOD safety gate using class-conditional Mahalanobis distance."""
    def __init__(self, means: dict, precision: np.ndarray, threshold: float, conf_threshold: float = 0.60):
        self.means = means
        self.precision = precision
        self.threshold = float(threshold)
        self.conf_threshold = float(conf_threshold)

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        q64 = embeddings.astype(np.float64)
        dists = []
        for _, mu in self.means.items():
            diff = q64 - mu[None, :]
            md_sq = np.einsum("ij,jk,ik->i", diff, self.precision, diff)
            dists.append(np.sqrt(np.clip(md_sq, 0.0, None)))
        return np.min(np.vstack(dists), axis=0)

    def evaluate_gate(self, embeddings: np.ndarray, probs: np.ndarray, use_config_d_conf: bool = True):
        """
        Returns decision per sample:
        - 'OOD_ABSTAIN': OOD_MESSAGE (skips classifier & LLM)
        - 'CONF_ABSTAIN': LOW_CONF_MESSAGE (Config D low-confidence abstention)
        - 'ACCEPT': proceed to report generation
        """
        md = self.score(embeddings)
        max_p = np.max(probs, axis=1)
        decisions = []
        for d, p in zip(md, max_p):
            if d > self.threshold:
                decisions.append(("OOD_ABSTAIN", OOD_MESSAGE))
            elif use_config_d_conf and p < self.conf_threshold:
                decisions.append(("CONF_ABSTAIN", LOW_CONF_MESSAGE))
            else:
                decisions.append(("ACCEPT", None))
        return md, decisions


def extract_embs_and_probs(dataset, arch, ckpt_path, device, temp: float = 1.0):
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    model = timm.create_model(arch, pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device).eval()

    embs, probs, lbls_all = [], [], []
    with torch.no_grad():
        for imgs, lbls, _ in loader:
            imgs = imgs.to(device)
            feat = model.forward_features(imgs)
            emb = model.forward_head(feat, pre_logits=True)
            emb_norm = emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)
            logits = model.forward_head(feat, pre_logits=False) / temp
            pr = F.softmax(logits, dim=1)
            embs.append(emb_norm.cpu().numpy())
            probs.append(pr.cpu().numpy())
            lbls_all.extend(lbls.numpy())
    return np.vstack(embs).astype(np.float32), np.vstack(probs).astype(np.float32), np.array(lbls_all)


def fit_mahalanobis(train_embs: np.ndarray, train_labels: np.ndarray):
    means = {}
    centered = []
    for c in sorted(np.unique(train_labels)):
        mask = (train_labels == c)
        mu = train_embs[mask].mean(axis=0)
        means[int(c)] = mu
        centered.append(train_embs[mask] - mu)
    lw = LedoitWolf(assume_centered=True).fit(np.vstack(centered))
    return means, lw.precision_.astype(np.float64)


def bootstrap_rate_ci(mask_bool: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    pt = float(np.mean(mask_bool))
    n = len(mask_bool)
    boots = [float(np.mean(mask_bool[rng.randint(0, n, n)])) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase D: Mahalanobis OOD Safety Gate on {device} ===")

    train_clean = pd.read_csv(os.path.join(OUT_DIR, "manifests", "train_manifest_clean.csv"))
    val_clean = pd.read_csv(os.path.join(OUT_DIR, "manifests", "val_manifest_clean.csv"))
    test_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test_manifest.csv"))
    ext_df = pd.read_csv(os.path.join(MANIFEST_DIR, "external_test_manifest.csv"))
    ped_df = ext_df[ext_df["harmonized_class_id"] != 2].reset_index(drop=True)
    adult_ext_csv = os.path.join(OUT_DIR, "manifests", "adult_external_manifest.csv")

    # 6,000-image balanced clean training gallery
    gal_df = pd.concat([
        train_clean[train_clean["harmonized_class_id"] == c].sample(n=2000, random_state=SEED)
        for c in [0, 1, 2]
    ]).reset_index(drop=True)

    # Validation subset (1,500 stratified or full 4,671 — let's use full 4,671 for exact threshold!)
    pipe = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)
    gal_ds = ClinFusionDataset(gal_df, pipeline=pipe)
    val_ds = ClinFusionDataset(val_clean, pipeline=pipe)
    test_ds = ClinFusionDataset(test_df, pipeline=pipe)
    ped_ds = ClinFusionDataset(ped_df, pipeline=pipe)
    adult_ext_ds = AdultExternalDataset(adult_ext_csv, pipeline=pipe)

    models_cfg = {
        "Swin-Tiny": {
            "arch": "swin_tiny_patch4_window7_224",
            "ckpt": os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth"),
            "temp": 1.2687538862228394,
        },
        "DenseNet121": {
            "arch": "densenet121",
            "ckpt": os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt"),
            "temp": 1.1301144361495972,
        },
    }

    summary_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for idx, (mname, cfg) in enumerate(models_cfg.items()):
        print(f"\n--- {mname} ---")
        gal_e, _, gal_y = extract_embs_and_probs(gal_ds, cfg["arch"], cfg["ckpt"], device, cfg["temp"])
        val_e, val_p, val_y = extract_embs_and_probs(val_ds, cfg["arch"], cfg["ckpt"], device, cfg["temp"])
        test_e, test_p, test_y = extract_embs_and_probs(test_ds, cfg["arch"], cfg["ckpt"], device, cfg["temp"])
        ped_e, ped_p, ped_y = extract_embs_and_probs(ped_ds, cfg["arch"], cfg["ckpt"], device, cfg["temp"])
        aext_e, aext_p, aext_y = extract_embs_and_probs(adult_ext_ds, cfg["arch"], cfg["ckpt"], device, cfg["temp"])

        means, prec = fit_mahalanobis(gal_e, gal_y)

        # D1: Choose threshold strictly on internal validation (95% in-distribution TPR)
        temp_gate = MahalanobisOODGate(means, prec, threshold=0.0)
        md_val = temp_gate.score(val_e)
        tau_95 = float(np.percentile(md_val, 95.0))
        gate = MahalanobisOODGate(means, prec, threshold=tau_95, conf_threshold=0.60)
        print(f"  Internal Val 95% TPR Threshold: tau = {tau_95:.4f}")

        md_test = gate.score(test_e)
        md_ped = gate.score(ped_e)
        md_aext = gate.score(aext_e)

        # Gate AUROC (internal test vs pediatric)
        y_bin = np.concatenate([np.zeros(len(md_test)), np.ones(len(md_ped))])
        auroc = float(roc_auc_score(y_bin, np.concatenate([md_test, md_ped])))

        # Abstention rates (OOD-only)
        ped_ood = (md_ped > tau_95)
        test_ood = (md_test > tau_95)
        aext_ood = (md_aext > tau_95)

        ped_abst, ped_lo, ped_hi = bootstrap_rate_ci(ped_ood, seed=SEED)
        test_false_abst, test_lo, test_hi = bootstrap_rate_ci(test_ood, seed=SEED)
        aext_abst, aext_lo, aext_hi = bootstrap_rate_ci(aext_ood, seed=SEED)

        # Cascading errors: P(false report | classifier error) = P(not abstained | error)
        # On pediatric stress test:
        ped_pred = np.argmax(ped_p, axis=1)
        ped_err = (ped_pred != ped_y)
        ped_cascade_ood_only = float(np.mean(~ped_ood[ped_err])) if np.any(ped_err) else 0.0
        # Overall pediatric false-COVID rate before vs after OOD gate
        ped_fcov_before = float(np.mean(ped_pred == 2))
        ped_fcov_after_ood = float(np.mean((ped_pred == 2) & (~ped_ood)))

        # With Config D (OOD OR max_prob < 0.60)
        ped_maxp = np.max(ped_p, axis=1)
        test_maxp = np.max(test_p, axis=1)
        ped_cfgd = ped_ood | (ped_maxp < 0.60)
        test_cfgd = test_ood | (test_maxp < 0.60)
        ped_cascade_cfgd = float(np.mean(~ped_cfgd[ped_err])) if np.any(ped_err) else 0.0
        ped_fcov_after_cfgd = float(np.mean((ped_pred == 2) & (~ped_cfgd)))

        # Internal test cascading error rate: P(not abstained | error)
        test_pred = np.argmax(test_p, axis=1)
        test_err = (test_pred != test_y)
        test_cascade_ood = float(np.mean(~test_ood[test_err])) if np.any(test_err) else 0.0
        test_cascade_cfgd = float(np.mean(~test_cfgd[test_err])) if np.any(test_err) else 0.0

        print(f"  Gate AUROC (Test vs Ped): {auroc:.4f}")
        print(f"  Pediatric Abstention (OOD-only): {100*ped_abst:.2f}% [{100*ped_lo:.2f}%, {100*ped_hi:.2f}%]")
        print(f"  Adult In-Dist False Abstention (OOD-only): {100*test_false_abst:.2f}% [{100*test_lo:.2f}%, {100*test_hi:.2f}%]")
        print(f"  Adult External Abstention (OOD-only): {100*aext_abst:.2f}% [{100*aext_lo:.2f}%, {100*aext_hi:.2f}%]")
        print(f"  Ped Cascading Error P(report|err): Before=100.0% -> OOD-Gate={100*ped_cascade_ood_only:.2f}% -> OOD+ConfigD={100*ped_cascade_cfgd:.2f}%")
        print(f"  Ped False-COVID Rate: Before={100*ped_fcov_before:.2f}% -> OOD-Gate={100*ped_fcov_after_ood:.2f}% -> OOD+ConfigD={100*ped_fcov_after_cfgd:.2f}%")

        summary_rows.append({
            "model": mname,
            "val_tau_95": tau_95,
            "gate_auroc_test_vs_ped": auroc,
            "ped_abstention_ood": ped_abst, "ped_abst_ci95_lo": ped_lo, "ped_abst_ci95_hi": ped_hi,
            "adult_indist_false_abst_ood": test_false_abst, "indist_ci95_lo": test_lo, "indist_ci95_hi": test_hi,
            "adult_ext_abst_ood": aext_abst, "aext_ci95_lo": aext_lo, "aext_ci95_hi": aext_hi,
            "ped_cascade_before": 1.0,
            "ped_cascade_ood_only": ped_cascade_ood_only,
            "ped_cascade_ood_configD": ped_cascade_cfgd,
            "ped_false_covid_before": ped_fcov_before,
            "ped_false_covid_after_ood": ped_fcov_after_ood,
            "ped_false_covid_after_cfgd": ped_fcov_after_cfgd,
            "indist_abst_ood_configD": float(np.mean(test_cfgd)),
            "indist_cascade_ood_only": test_cascade_ood,
            "indist_cascade_ood_configD": test_cascade_cfgd,
        })

        # Plot thresholded Mahalanobis distribution
        ax = axes[idx]
        ax.hist(md_test, bins=40, density=True, alpha=0.55, label=f"Internal Test (n={len(md_test)})", color="#2b6cb0")
        ax.hist(md_aext, bins=25, density=True, alpha=0.55, label=f"Adult External (n={len(md_aext)})", color="#38a169")
        ax.hist(md_ped, bins=40, density=True, alpha=0.55, label=f"Pediatric OOD (n={len(md_ped)})", color="#e53e3e")
        ax.axvline(tau_95, color="black", linestyle="--", linewidth=2, label=f"Val 95% TPR τ={tau_95:.1f}")
        ax.set_title(f"{mname} Mahalanobis Gate\nPed Abstain={100*ped_abst:.1f}%, In-Dist False Abst={100*test_false_abst:.1f}%")
        ax.set_xlabel("Class-Conditional Mahalanobis Distance")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

        # Save fitted gate parameters for reuse
        np.savez(
            os.path.join(OUT_DIR, "checkpoints", f"mahalanobis_gate_{mname.lower().replace('-', '_')}.npz"),
            means_0=means[0], means_1=means[1], means_2=means[2],
            precision=prec, threshold=tau_95, conf_threshold=0.60
        )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figures", "phaseD_mahalanobis_gate_distributions.png"), dpi=180)
    plt.close()

    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "metrics", "phaseD_gate_metrics.csv"), index=False)
    print("\nSaved Phase D gate metrics, parameters, and distributions.")


if __name__ == "__main__":
    main()
