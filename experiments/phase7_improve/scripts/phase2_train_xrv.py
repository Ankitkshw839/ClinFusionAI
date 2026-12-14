"""
Phase 2: CXR-Pretrained Weights (TorchXRayVision densenet121-res224-all, 3 Seeds: 42, 123, 456)
Input normalization: grayscale 1-channel mapped linearly from [0, 255] to [-1024, 1024].
Tests two schedules:
  1) XRV_1Stage: Full fine-tune with same recipe as Phase 1 (lr=1e-4, AdamW, Cosine, max 15 ep, patience 5)
  2) XRV_2Stage: Head-only for 2 epochs (lr=1e-3), then full fine-tune with lower LR (lr=3e-5) for up to 13 epochs (patience 5)
Compares both against Phase 1 (ImageNet) via paired t-tests across seeds [42, 123, 456].
"""

import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from sklearn.metrics import f1_score

BASE_DIR = r"D:\ClinFusionAI"
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase7_improve")
CACHE_DIR = os.path.join(OUT_DIR, "cache", "arm2_224")
CKPT_BASE = os.path.join(OUT_DIR, "checkpoints")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
os.makedirs(METRIC_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(OUT_DIR, "scripts"))
from common_eval import apply_gpu_batch_transform, evaluate_probs, paired_t_test

SEEDS = [42, 123, 456]
BOOT_SEED = 42
MAX_EPOCHS = 15
PATIENCE = 5
BATCH_SIZE = 32


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cached_tensors(split_name: str):
    imgs = np.load(os.path.join(CACHE_DIR, f"{split_name}_imgs.npy"))
    lbls = np.load(os.path.join(CACHE_DIR, f"{split_name}_labels.npy"))
    return torch.from_numpy(imgs).unsqueeze(1), torch.from_numpy(lbls).long()


def compute_class_weights(labels: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
    vals, cnts = torch.unique(labels, return_counts=True)
    counts = {int(v): int(c) for v, c in zip(vals, cnts)}
    total = len(labels)
    return torch.tensor([total / (num_classes * counts.get(c, 1)) for c in range(num_classes)], dtype=torch.float32)


def create_xrv_model(num_classes: int = 3, drop_rate: float = 0.2):
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.op_threshs = None
    model.apply_sigmoid = False
    in_feats = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=drop_rate),
        nn.Linear(in_feats, num_classes)
    )
    return model


@torch.no_grad()
def predict_tensors(model, imgs_u8: torch.Tensor, labels: torch.Tensor, device: torch.device, batch_size: int = 64):
    model.eval()
    probs_list = []
    with torch.amp.autocast("cuda"):
        for start in range(0, len(imgs_u8), batch_size):
            xb = imgs_u8[start:start + batch_size].to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=False, norm_mode="xrv")
            logits = model(imgs).float()
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
    return labels.numpy(), np.vstack(probs_list)


def train_variant_seed(variant: str, seed: int, device: torch.device, tr_x, tr_y, va_x, va_y):
    seed_dir = os.path.join(CKPT_BASE, f"phase2_{variant}", f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_path = os.path.join(seed_dir, "best_model.pt")
    hist_path = os.path.join(seed_dir, "history.json")

    if os.path.exists(hist_path) and os.path.exists(best_path):
        with open(hist_path) as f:
            h = json.load(f)
        print(f"\n=== {variant} Seed {seed} already done (best_epoch={h['best_epoch']}, ValMacroF1={h['best_val_macro_f1']:.4f}) ===")
        return best_path

    print(f"\n=== Training {variant} (Seed {seed}) ===")
    set_seed(seed)
    model = create_xrv_model(num_classes=3, drop_rate=0.2).to(device)
    weights = compute_class_weights(tr_y).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    if variant == "xrv_1stage":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    elif variant == "xrv_2stage":
        # Stage 1: freeze backbone for 2 epochs, train head only
        for p in model.features.parameters():
            p.requires_grad = False
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = None
    else:
        raise ValueError(variant)

    best_val_f1 = -1.0
    best_ep = 0
    epochs_no_improve = 0
    history = []
    n_train = len(tr_x)
    g = torch.Generator().manual_seed(seed)

    for ep in range(1, MAX_EPOCHS + 1):
        if variant == "xrv_2stage" and ep == 3:
            print("  [Stage 2] Unfreezing backbone and fine-tuning at lr=3e-5...")
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS - 2, eta_min=1e-6)

        t0 = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=g)
        loss_sum = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = tr_x[idx].to(device, non_blocking=True)
            yb = tr_y[idx].to(device, non_blocking=True)
            imgs = apply_gpu_batch_transform(xb, is_training=True, norm_mode="xrv")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(yb)

        if scheduler is not None:
            scheduler.step()

        vy, vprob = predict_tensors(model, va_x, va_y, device, batch_size=64)
        val_f1 = float(f1_score(vy, np.argmax(vprob, axis=1), average="macro", zero_division=0))
        dt = time.time() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        stage_tag = "S1-Head" if (variant == "xrv_2stage" and ep <= 2) else "Full"
        print(f"  Epoch {ep:02d}/{MAX_EPOCHS} [{stage_tag}] | Loss={loss_sum/n_train:.4f} | ValMacroF1={val_f1:.4f} | PeakVRAM={peak_mb:.0f} MB | {dt:.1f}s")

        torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": val_f1, "seed": seed},
                   os.path.join(seed_dir, f"epoch_{ep:02d}.pt"))
        history.append({"epoch": ep, "stage": stage_tag, "train_loss": loss_sum / n_train, "val_macro_f1": val_f1, "peak_vram_mb": peak_mb, "time_s": dt})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_ep = ep
            epochs_no_improve = 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_macro_f1": val_f1, "seed": seed}, best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE and ep >= 4:
                print(f"  Early stopping at epoch {ep} (best epoch {best_ep}, ValMacroF1={best_val_f1:.4f})")
                break

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    with open(hist_path, "w") as f:
        json.dump({"variant": variant, "seed": seed, "best_epoch": best_ep, "best_val_macro_f1": best_val_f1, "peak_vram_mb": peak_vram_mb, "history": history}, f, indent=2)
    return best_path


def evaluate_and_compare(device: torch.device):
    eval_splits = [
        ("internal_test", "Internal_Test_4828", None),
        ("adult_ext_full", "Adult_Ext_Full_135", None),
        ("adult_ext_dedup", "Adult_Ext_Dedup_65", None),
        ("legacy_ext_full", "Pediatric_Stress_Full_809", lambda y: y != 2),
        ("legacy_ext_dedup_clean", "Pediatric_Stress_Dedup_708", lambda y: y != 2),
    ]
    cached_data = {dname: (load_cached_tensors(sp), mask_fn) for sp, dname, mask_fn in eval_splits}

    per_seed_rows, per_class_rows = [], []
    for variant in ["xrv_1stage", "xrv_2stage"]:
        prob_bank = {dname: [] for _, dname, _ in eval_splits}
        y_bank = {}
        for seed in SEEDS:
            ckpt_path = os.path.join(CKPT_BASE, f"phase2_{variant}", f"seed_{seed}", "best_model.pt")
            model = create_xrv_model(num_classes=3, drop_rate=0.2)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device).eval()

            for _, dname, _ in eval_splits:
                (x_u8, y_t), mask_fn = cached_data[dname]
                yt, yprob = predict_tensors(model, x_u8, y_t, device, batch_size=64)
                if mask_fn is not None:
                    m = mask_fn(yt)
                    yt_eval, yprob_eval = yt[m], yprob[m]
                else:
                    yt_eval, yprob_eval = yt, yprob

                prob_bank[dname].append(yprob_eval)
                y_bank[dname] = yt_eval

                res = evaluate_probs(yt_eval, yprob_eval, n_boot=2000, seed=BOOT_SEED)
                mf1, mf1_lo, mf1_hi = res["macro_f1"]
                ece, ece_lo, ece_hi = res["ece"]
                cn_auc, cn_lo, cn_hi = res["covid_vs_normal_auc"]
                fcov, fcov_lo, fcov_hi, k_fcov, n_ncov = res["false_covid_rate"]

                per_seed_rows.append({
                    "variant": variant, "seed": seed, "dataset": dname, "n": res["n"],
                    "macro_f1": mf1, "macro_f1_ci95_lo": mf1_lo, "macro_f1_ci95_hi": mf1_hi,
                    "ece": ece, "ece_ci95_lo": ece_lo, "ece_ci95_hi": ece_hi,
                    "covid_vs_normal_auc": cn_auc, "cn_auc_ci95_lo": cn_lo, "cn_auc_ci95_hi": cn_hi,
                    "false_covid_rate": fcov, "fcov_wilson_lo": fcov_lo, "fcov_wilson_hi": fcov_hi,
                    "false_covid_k": k_fcov, "non_covid_n": n_ncov,
                })
                for cname, cdict in res["per_class"].items():
                    per_class_rows.append({"variant": variant, "seed": seed, "dataset": dname, "class": cname, **cdict})

        np.savez(os.path.join(METRIC_DIR, f"phase2_{variant}_eval_probs.npz"),
                 **{f"{k}_y": v for k, v in y_bank.items()},
                 **{f"{k}_probs": np.stack(v, axis=0) for k, v in prob_bank.items()})

    seed_df = pd.DataFrame(per_seed_rows)
    pc_df = pd.DataFrame(per_class_rows)
    seed_df.to_csv(os.path.join(METRIC_DIR, "phase2_per_seed_metrics.csv"), index=False)
    pc_df.to_csv(os.path.join(METRIC_DIR, "phase2_per_class_metrics.csv"), index=False)

    # Aggregate mean +/- SD and run paired t-tests against Phase 1
    p1_df = pd.read_csv(os.path.join(METRIC_DIR, "phase1_per_seed_metrics.csv"))
    agg_rows = []
    paired_rows = []

    for variant in ["xrv_1stage", "xrv_2stage"]:
        v_df = seed_df[seed_df["variant"] == variant]
        print(f"\n--- Summary: {variant} ---")
        for dname, grp in v_df.groupby("dataset", sort=False):
            p1_grp = p1_df[p1_df["dataset"] == dname].sort_values("seed")
            grp_s = grp.sort_values("seed")
            row = {"variant": variant, "dataset": dname, "n": int(grp["n"].iloc[0])}
            for col in ["macro_f1", "ece", "covid_vs_normal_auc", "false_covid_rate"]:
                vals = grp_s[col].dropna().values
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
                row[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                if len(vals) == 3 and len(p1_grp[col].dropna()) == 3:
                    p1_vals = p1_grp[col].values
                    mdiff, sdiff, tstat, pval = paired_t_test(vals, p1_vals)
                    paired_rows.append({
                        "variant": variant, "dataset": dname, "metric": col,
                        "phase1_mean": float(np.mean(p1_vals)), "phase2_mean": float(np.mean(vals)),
                        "mean_diff": mdiff, "sd_diff": sdiff, "t_stat": tstat, "p_value": pval
                    })
            agg_rows.append(row)
            print(f"  [{dname}] Macro-F1={row['macro_f1_mean']:.4f}±{row['macro_f1_sd']:.4f} | "
                  f"CN-AUC={row['covid_vs_normal_auc_mean']:.4f}±{row['covid_vs_normal_auc_sd']:.4f} | "
                  f"ECE={row['ece_mean']:.4f}±{row['ece_sd']:.4f} | "
                  f"FalseCOVID={100*row['false_covid_rate_mean']:.2f}±{100*row['false_covid_rate_sd']:.2f}%")

    pd.DataFrame(agg_rows).to_csv(os.path.join(METRIC_DIR, "phase2_summary_mean_sd.csv"), index=False)
    pd.DataFrame(paired_rows).to_csv(os.path.join(METRIC_DIR, "phase2_paired_tests_vs_phase1.csv"), index=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 2: TorchXRayVision DenseNet121 on {device} ===")
    tr_x, tr_y = load_cached_tensors("train_clean")
    va_x, va_y = load_cached_tensors("val_clean")
    for variant in ["xrv_1stage", "xrv_2stage"]:
        for seed in SEEDS:
            train_variant_seed(variant, seed, device, tr_x, tr_y, va_x, va_y)
    print("\n=== Evaluating Phase 2 Variants & Comparing to Phase 1 ===")
    evaluate_and_compare(device)


if __name__ == "__main__":
    main()
