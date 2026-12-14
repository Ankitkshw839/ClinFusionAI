"""
Phase A5: Grad-CAM on 30 Random Pediatric False-COVID Cases per Model
- Samples 30 random pediatric false-COVID cases (GT != COVID, Pred == COVID) per model (seed=42).
- Uses Phase 3 BaseGradCAM for Swin-Tiny and DenseNet121 targeting class 2 (COVID-19).
- Checks whether peak Grad-CAM activation falls outside the lung region:
  1) In letterbox padding or outer 10% border of the 224x224 frame
  2) Outside the central lung field box within the content area (x in [0.18, 0.82], y in [0.18, 0.82] of content)
- Saves 5x6 overlay grids per model and summary CSV/JSON.
"""

import os
import sys
import json
import cv2
import numpy as np
import pandas as pd
import torch
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
PHASE2_2_DIR = os.path.join(BASE_DIR, "experiments", "phase2_2_corrective_training")
PHASE2_3_DIR = os.path.join(BASE_DIR, "experiments", "phase2_3_four_model_baselines")
PHASE3_DIR = os.path.join(BASE_DIR, "experiments", "phase3_explainability")
PHASE4_PRED_CSV = os.path.join(BASE_DIR, "experiments", "phase4_external_validation", "predictions", "external_image_predictions.csv")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase5_external_fix")

sys.path.insert(0, PHASE2_BENCH_DIR)
sys.path.insert(0, PHASE3_DIR)

from clinfusion.data.pipelines import XRayPreprocessingPipeline, letterbox_pad_to_square
from clinfusion.data.dataset import load_xray_image
from phase3_core.explainability.gradcam import BaseGradCAM

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def get_module_by_name(model, name: str):
    curr = model
    for part in name.split("."):
        if part.isdigit():
            curr = curr[int(part)]
        else:
            curr = getattr(curr, part)
    return curr


def get_content_box_224(pil_img, target_size=224):
    """Return (x0, y0, x1, y1) of the actual image content inside the 224x224 letterboxed frame."""
    w, h = pil_img.size
    max_dim = max(w, h)
    pad_left = (max_dim - w) // 2
    pad_top = (max_dim - h) // 2
    scale = target_size / max_dim
    x0 = int(round(pad_left * scale))
    y0 = int(round(pad_top * scale))
    x1 = int(round((pad_left + w) * scale))
    y1 = int(round((pad_top + h) * scale))
    return x0, y0, x1, y1


def classify_peak_location(py: int, px: int, content_box, size=224):
    x0, y0, x1, y1 = content_box
    in_letterbox = not (x0 <= px < x1 and y0 <= py < y1)
    margin = int(0.10 * size)
    in_outer_border = (px < margin) or (px >= size - margin) or (py < margin) or (py >= size - margin)

    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    # Central lung region heuristic within the radiograph content
    lx0, lx1 = x0 + 0.18 * cw, x0 + 0.82 * cw
    ly0, ly1 = y0 + 0.18 * ch, y0 + 0.82 * ch
    in_lung_box = (lx0 <= px <= lx1) and (ly0 <= py <= ly1)

    outside_lung = in_letterbox or (not in_lung_box)
    if in_letterbox:
        zone = "letterbox_pad"
    elif in_outer_border:
        zone = "outer_border"
    elif not in_lung_box:
        zone = "peripheral_anatomy"
    else:
        zone = "lung_region"
    return outside_lung, in_letterbox, in_outer_border, zone


def run_model_gradcam(model_name, arch, ckpt_path, layer_name, is_swin, pred_col, pred_df, device):
    print(f"\n--- Grad-CAM for {model_name} ---")
    false_cov = pred_df[(pred_df["ground_truth_class_id"] != 2) & (pred_df[pred_col] == 2)].copy()
    sample_df = false_cov.sample(n=min(30, len(false_cov)), random_state=SEED).reset_index(drop=True)
    print(f"  Total pediatric false-COVID: {len(false_cov)}, sampled: {len(sample_df)}")

    model = timm.create_model(arch, pretrained=False, num_classes=3)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd)
    model.to(device).eval()

    target_layer = get_module_by_name(model, layer_name)
    cam_engine = BaseGradCAM(model, target_layer, is_swin=is_swin)
    pipeline = XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)

    fig, axes = plt.subplots(5, 6, figsize=(18, 15))
    axes = axes.flatten()

    records = []
    for i, row in sample_df.iterrows():
        pil_img = load_xray_image(row["file_path"])
        cbox = get_content_box_224(pil_img, 224)
        tensor = pipeline(pil_img).unsqueeze(0).to(device)

        heatmap, pred_cls, conf, _ = cam_engine.generate_heatmap(tensor, target_class=2, target_size=(224, 224))
        py, px = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        outside_lung, in_lb, in_border, zone = classify_peak_location(int(py), int(px), cbox, 224)

        records.append({
            "model": model_name,
            "image_identifier": row["image_identifier"],
            "gt_class": row["ground_truth_class_name"],
            "pred_class_verify": int(pred_cls),
            "covid_prob": float(conf),
            "peak_x": int(px),
            "peak_y": int(py),
            "outside_lung": bool(outside_lung),
            "in_letterbox_pad": bool(in_lb),
            "in_outer_10pct_border": bool(in_border),
            "zone": zone,
        })

        # Create overlay
        padded, _ = letterbox_pad_to_square(pil_img, fill_color=0)
        bg = np.array(padded.resize((224, 224)), dtype=np.uint8)
        bg_rgb = cv2.cvtColor(bg, cv2.COLOR_GRAY2RGB)
        hm_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(bg_rgb, 0.55, hm_color, 0.45, 0)

        ax = axes[i]
        ax.imshow(overlay)
        ax.plot(px, py, marker="*", color="white", markersize=9, markeredgecolor="black")
        tag = "OUT" if outside_lung else "LUNG"
        ax.set_title(f"{row['image_identifier'][:14]}\nGT:{row['ground_truth_class_name'][:4]} p:{conf:.2f} [{tag}]", fontsize=8)
        ax.axis("off")

    cam_engine.remove_hooks()
    plt.suptitle(f"{model_name} — Grad-CAM on 30 Pediatric False-COVID Cases (Target: COVID-19)", fontsize=14, y=0.995)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "figures", f"phaseA5_gradcam_{model_name.lower().replace('-', '_')}.png")
    plt.savefig(fig_path, dpi=180)
    plt.close()

    res_df = pd.DataFrame(records)
    n_out = int(res_df["outside_lung"].sum())
    n_lb = int(res_df["in_letterbox_pad"].sum())
    n_brd = int(res_df["in_outer_10pct_border"].sum())
    print(f"  Peak outside lung region: {n_out}/{len(res_df)} ({100*n_out/len(res_df):.1f}%)")
    print(f"  Zone breakdown: {res_df['zone'].value_counts().to_dict()}")
    return res_df


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred_df = pd.read_csv(PHASE4_PRED_CSV)

    swin_df = run_model_gradcam(
        "Swin-Tiny", "swin_tiny_patch4_window7_224",
        os.path.join(PHASE2_2_DIR, "checkpoints", "swin_tiny", "arm2_seed123", "best_model.pth"),
        "layers.3.blocks.1.norm2", True, "swin_predicted_class_id", pred_df, device
    )
    dn_df = run_model_gradcam(
        "DenseNet121", "densenet121",
        os.path.join(PHASE2_3_DIR, "checkpoints", "densenet121", "arm2_seed456", "best_model.pt"),
        "features.denseblock4", False, "densenet_predicted_class_id", pred_df, device
    )

    all_df = pd.concat([swin_df, dn_df], ignore_index=True)
    all_df.to_csv(os.path.join(OUT_DIR, "metrics", "phaseA5_gradcam_cases.csv"), index=False)

    summary = {}
    for m, sub in all_df.groupby("model"):
        summary[m] = {
            "n_cases": int(len(sub)),
            "outside_lung_count": int(sub["outside_lung"].sum()),
            "outside_lung_pct": float(100.0 * sub["outside_lung"].mean()),
            "in_letterbox_pad_count": int(sub["in_letterbox_pad"].sum()),
            "in_outer_10pct_border_count": int(sub["in_outer_10pct_border"].sum()),
            "zone_counts": sub["zone"].value_counts().to_dict(),
        }
    with open(os.path.join(OUT_DIR, "metrics", "phaseA5_gradcam_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Phase A5 Grad-CAM results.")


if __name__ == "__main__":
    main()
