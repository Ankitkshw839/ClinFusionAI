"""
Shared dataset, GPU-accelerated normalization/augmentation, metric, Wilson/bootstrap CI,
and paired-test utilities for experiments/phase7_improve/.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from scipy import stats

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]


class CachedArm2Dataset(Dataset):
    """Fast disk-cached Arm 2 (224x224 uint8) dataset; returns raw uint8 [1, H, W] for GPU-accelerated norm/aug."""
    def __init__(self, cache_dir: str, split_name: str, is_training: bool = False, norm_mode: str = "imagenet", load_to_ram: bool = True):
        npy_path = os.path.join(cache_dir, f"{split_name}_imgs.npy")
        self.imgs = np.load(npy_path) if load_to_ram else np.load(npy_path, mmap_mode="r")
        self.labels = np.load(os.path.join(cache_dir, f"{split_name}_labels.npy"))
        self.is_training = is_training
        self.norm_mode = norm_mode

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        arr = np.array(self.imgs[idx], dtype=np.uint8, copy=True)
        t = torch.from_numpy(arr).unsqueeze(0)
        return t, int(self.labels[idx])


def apply_gpu_batch_transform(batch_u8: torch.Tensor, is_training: bool = False, norm_mode: str = "imagenet") -> torch.Tensor:
    """
    GPU-accelerated Arm 2 augmentation + normalization on uint8 batch [B, 1, 224, 224].
    Matches PIL hflip(p=0.5) + bilinear rotate(+-5 deg) + ImageNet or XRV [-1024, 1024] norm.
    """
    x = batch_u8.float()
    B = x.shape[0]
    device = x.device

    if is_training:
        flip_mask = (torch.rand(B, device=device) < 0.5).view(B, 1, 1, 1)
        x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

        angles = (torch.rand(B, device=device) * 10.0 - 5.0) * (np.pi / 180.0)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        zeros = torch.zeros(B, device=device)
        theta = torch.stack([
            torch.stack([cos_a, -sin_a, zeros], dim=1),
            torch.stack([sin_a, cos_a, zeros], dim=1),
        ], dim=1)
        grid = torch.nn.functional.affine_grid(theta, x.size(), align_corners=False)
        x = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    if norm_mode == "imagenet":
        x = (x / 255.0).repeat(1, 3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
    elif norm_mode == "xrv":
        x = (x / 255.0) * 2048.0 - 1024.0
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")

    return x


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(y_prob, axis=1)
    pred = np.argmax(y_prob, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(acc[mask]) - np.mean(conf[mask]))
    return float(ece)


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42):
    y_pred = np.argmax(y_prob, axis=1)
    rng = np.random.RandomState(seed)

    def _calc(yt, yp, ypr):
        mf1 = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)
        ece = compute_ece(yt, ypr, n_bins=15)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        res = {"macro_f1": float(mf1), "ece": float(ece)}
        for c, cname in enumerate(CLASS_NAMES):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = cm.sum() - tp - fn - fp
            res[f"spec_{cname}"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            yb = (yt == c).astype(int)
            res[f"auc_{cname}"] = float(roc_auc_score(yb, ypr[:, c])) if len(np.unique(yb)) == 2 else np.nan
        cn_mask = np.isin(yt, [0, 2])
        if np.any(cn_mask) and len(np.unique(yt[cn_mask])) == 2:
            yt_cn = (yt[cn_mask] == 2).astype(int)
            denom = ypr[cn_mask, 0] + ypr[cn_mask, 2] + 1e-12
            score_cn = ypr[cn_mask, 2] / denom
            res["covid_vs_normal_auc"] = float(roc_auc_score(yt_cn, score_cn))
        else:
            res["covid_vs_normal_auc"] = np.nan
        return res

    point = _calc(y_true, y_pred, y_prob)
    boots = {k: [] for k in point}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        b = _calc(y_true[idx], y_pred[idx], y_prob[idx])
        for k, v in b.items():
            if not np.isnan(v):
                boots[k].append(v)

    ci_dict = {}
    for k, v in point.items():
        if len(boots[k]) > 10:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            ci_dict[k] = (v, float(lo), float(hi))
        else:
            ci_dict[k] = (v, np.nan, np.nan)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class = {}
    for c, cname in enumerate(CLASS_NAMES):
        tp = int(cm[c, c])
        supp = int((y_true == c).sum())
        sens, s_lo, s_hi = wilson_ci(tp, supp)
        sp_v, sp_lo, sp_hi = ci_dict[f"spec_{cname}"]
        a_v, a_lo, a_hi = ci_dict[f"auc_{cname}"]
        per_class[cname] = {
            "support": supp,
            "not_estimable": bool(supp < 20),
            "tp": tp,
            "sens": sens, "sens_wilson_lo": s_lo, "sens_wilson_hi": s_hi,
            "spec": sp_v, "spec_ci95_lo": sp_lo, "spec_ci95_hi": sp_hi,
            "auc": a_v, "auc_ci95_lo": a_lo, "auc_ci95_hi": a_hi,
        }

    non_cov = (y_true != 2)
    n_non_cov = int(non_cov.sum())
    k_fcov = int((y_pred[non_cov] == 2).sum()) if n_non_cov > 0 else 0
    fcov, fcov_lo, fcov_hi = wilson_ci(k_fcov, n_non_cov)

    return {
        "n": int(n),
        "macro_f1": ci_dict["macro_f1"],
        "ece": ci_dict["ece"],
        "covid_vs_normal_auc": ci_dict["covid_vs_normal_auc"],
        "false_covid_rate": (fcov, fcov_lo, fcov_hi, k_fcov, n_non_cov),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def paired_t_test(vals_a, vals_b):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    return float(diff.mean()), float(diff.std(ddof=1)), float(t_stat), float(p_val)
