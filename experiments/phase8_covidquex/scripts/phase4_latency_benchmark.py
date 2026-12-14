"""
Phase 4.4: Inference Latency & Segmentation Failure Rate Benchmark
Benchmarks added per-image latency on RTX 4060 Laptop GPU (batch_size=1 & batch_size=32) for:
  1) XRV PSPNet 512x512 lung segmentation
  2) DenseNet121 224x224 forward + embedding extraction
  3) Class-conditional Mahalanobis gate scoring
Also compiles segmentation failure rates (area_frac < 0.05 or > 0.75) across all evaluated cohorts.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
import torchxrayvision as xrv

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_CACHE = os.path.join(BASE_DIR, "experiments", "phase7_improve", "cache", "arm2_224")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
CQX_CACHE = os.path.join(OUT_DIR, "cache", "arm2_224")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")


def bench_fn(fn, warmup=10, reps=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0  # ms


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 4.4: Latency & Segmentation Failure Benchmark on {device} ===")

    seg = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    dn = timm.create_model("densenet121", pretrained=False, num_classes=3).to(device).eval()
    gate = np.load(os.path.join(OUT_DIR, "checkpoints", "phase4_gate_armc_nocqx_primary_seed42.npz"))
    means = np.stack([gate["means_0"], gate["means_1"], gate["means_2"]])  # [3, 1024]
    prec = gate["precision"]  # [1024, 1024]

    lat_rows = []
    for bs in [1, 32]:
        x_u8 = torch.randint(0, 256, (bs, 1, 224, 224), device=device, dtype=torch.float32)

        def run_pspnet():
            with torch.no_grad(), torch.amp.autocast("cuda"):
                x_xrv = (x_u8 / 255.0) * 2048.0 - 1024.0
                x_512 = F.interpolate(x_xrv, size=(512, 512), mode="bilinear", align_corners=False)
                out = seg(x_512)
                m = ((out[:, 4] > 0) | (out[:, 5] > 0)).float().unsqueeze(1)
                _ = F.interpolate(m, size=(224, 224), mode="nearest")

        def run_densenet():
            with torch.no_grad(), torch.amp.autocast("cuda"):
                x_in = (x_u8 / 255.0).repeat(1, 3, 1, 1)
                f = dn.forward_features(x_in)
                e = dn.forward_head(f, pre_logits=True)
                _ = dn.forward_head(f, pre_logits=False)

        emb_np = np.random.randn(bs, 1024).astype(np.float64)

        def run_mahalanobis():
            for c in range(3):
                diff = emb_np - means[c][None, :]
                _ = np.einsum("ij,jk,ik->i", diff, prec, diff)

        t_seg = bench_fn(run_pspnet, warmup=5, reps=30) / bs
        t_dn = bench_fn(run_densenet, warmup=10, reps=50) / bs
        t_mah = bench_fn(run_mahalanobis, warmup=10, reps=100) / bs
        total = t_seg + t_dn + t_mah
        lat_rows.append({
            "batch_size": bs,
            "pspnet_ms_per_img": t_seg,
            "densenet_ms_per_img": t_dn,
            "mahalanobis_ms_per_img": t_mah,
            "total_ms_per_img": total,
            "seg_overhead_pct": 100.0 * t_seg / total,
        })
        print(f"  Batch={bs}: PSPNet={t_seg:.2f} ms/img | DenseNet121={t_dn:.2f} ms/img | Mahalanobis={t_mah:.3f} ms/img | Total={total:.2f} ms/img")

    pd.DataFrame(lat_rows).to_csv(os.path.join(METRIC_DIR, "phase4_latency_benchmark.csv"), index=False)

    # Compile segmentation failure rates
    seg_rows = []
    for sp in ["train_clean", "val_clean", "internal_test", "adult_ext_full", "adult_ext_dedup", "legacy_ext_full", "legacy_ext_dedup_clean"]:
        msks = np.load(os.path.join(CQX_CACHE, f"{sp}_xrv_masks.npy"))
        fracs = msks.reshape(len(msks), -1).mean(axis=1)
        n_empty = int((fracs < 0.05).sum())
        n_over = int((fracs > 0.75).sum())
        seg_rows.append({
            "cohort": sp, "n": len(msks),
            "area_mean": float(fracs.mean()), "area_sd": float(fracs.std()),
            "empty_lt_5pct": n_empty, "oversized_gt_75pct": n_over,
            "failure_rate_pct": 100.0 * (n_empty + n_over) / len(msks),
        })
    seg_df = pd.DataFrame(seg_rows)
    seg_df.to_csv(os.path.join(METRIC_DIR, "phase4_seg_failure_rates.csv"), index=False)
    print("\n=== Segmentation Failure Rates ===")
    print(seg_df.to_string(index=False))


if __name__ == "__main__":
    main()
