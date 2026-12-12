"""
Quantitative Grad-CAM Localization Evaluation for ClinFusion AI (Swin-Tiny).

Compares Swin-Tiny Grad-CAM activations against radiologist-provided RSNA
pneumonia bounding boxes across the entire test split.

CLINICAL DISCLAIMER:
  Grad-CAM is an interpretability method that visualizes regions contributing
  to the model's prediction. It does NOT establish clinical correctness, causal
  reasoning, or diagnostic validity. Quantitative overlap with radiologist
  annotations measures spatial agreement only, not clinical equivalence.

METRICS COMPUTED:
  1. Energy Inside Box (EIB): Fraction of total Grad-CAM activation mass that
     falls inside the union of all ground-truth bounding boxes for that image.
     EIB = sum(cam[inside_boxes]) / sum(cam[all_pixels]).
     Range: [0, 1]. Higher = model attends more to annotated regions.

  2. Pointing Game Hit Rate: Binary metric. A "hit" occurs when the single
     pixel with the maximum Grad-CAM activation falls inside any ground-truth
     bounding box. Report the fraction of images that score a hit.

  3. IoU (Intersection over Union): Between the thresholded Grad-CAM region
     (cam >= 0.5 * max) and the union of ground-truth bounding boxes.
     IoU = |intersection| / |union|.

All metrics are reported separately for correctly and incorrectly classified
Pneumonia cases.
"""

import os
import sys
import json
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from torchvision import transforms

sys.path.append(r"D:\ClinFusionAI")
from src.models.model import ClinFusionModel
from src.data.dataset import ClinFusionDataset
from src.xai.gradcam import ClinFusionGradCAM, create_xai_visualization


def parse_boxes(boxes_str):
    """Parse bounding box JSON string into list of [x, y, w, h] lists."""
    try:
        boxes = json.loads(boxes_str) if isinstance(boxes_str, str) else boxes_str
        return [[b['x'], b['y'], b['width'], b['height']] for b in boxes]
    except Exception:
        return []


def boxes_to_mask(boxes, H, W):
    """Create a binary mask of shape (H, W) from bounding boxes."""
    mask = np.zeros((H, W), dtype=bool)
    for (x, y, w, h) in boxes:
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        mask[y1:y2, x1:x2] = True
    return mask


def scale_boxes(boxes, orig_size, target_size):
    """Scale bounding boxes from original image resolution to target resolution."""
    orig_H, orig_W = orig_size
    tgt_H, tgt_W = target_size
    sx = tgt_W / orig_W
    sy = tgt_H / orig_H
    return [[x * sx, y * sy, w * sx, h * sy] for (x, y, w, h) in boxes]


def compute_metrics(cam, box_mask):
    """
    Compute Energy Inside Box, Pointing Game, and IoU.

    Parameters
    ----------
    cam : np.ndarray, shape (H, W), float32 in [0, 1]
    box_mask : np.ndarray, shape (H, W), bool

    Returns
    -------
    dict with keys: energy_inside_box, pointing_game_hit, iou
    """
    total_energy = cam.sum()
    if total_energy == 0:
        return {'energy_inside_box': 0.0, 'pointing_game_hit': False, 'iou': 0.0}

    # 1. Energy Inside Box
    eib = float(cam[box_mask].sum() / total_energy)

    # 2. Pointing Game
    max_pos = np.unravel_index(cam.argmax(), cam.shape)
    hit = bool(box_mask[max_pos[0], max_pos[1]])

    # 3. IoU between thresholded CAM and box mask
    threshold = 0.5 * cam.max()
    cam_binary = cam >= threshold
    intersection = np.logical_and(cam_binary, box_mask).sum()
    union = np.logical_or(cam_binary, box_mask).sum()
    iou = float(intersection / union) if union > 0 else 0.0

    return {'energy_inside_box': eib, 'pointing_game_hit': hit, 'iou': iou}


def main():
    print("=" * 70)
    print("QUANTITATIVE GRAD-CAM LOCALIZATION EVALUATION (Swin-Tiny)")
    print("=" * 70)

    output_dir = r"D:\ClinFusionAI\outputs\xai"
    os.makedirs(output_dir, exist_ok=True)

    # --- Load data ---
    metadata_csv = r"D:\ClinFusionAI\datasets\unified_metadata_balanced.csv"
    df = pd.read_csv(metadata_csv)
    test_pneu = df[(df['split'] == 'test') & (df['label'] == 'Pneumonia')].copy()
    test_pneu = test_pneu[test_pneu['boxes'].notna() & (test_pneu['boxes'] != '[]')].reset_index(drop=True)
    print(f"Test Pneumonia images with bounding boxes: {len(test_pneu)}")

    # --- Load model ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    checkpoint_path = r"D:\ClinFusionAI\checkpoints\best_model.pth"
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if (isinstance(ckpt, dict) and 'model_state_dict' in ckpt) else ckpt

    model = ClinFusionModel(model_name='swin_tiny_patch4_window7_224', num_classes=3, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = ClinFusionDataset(test_pneu, transform=eval_transform)
    gradcam = ClinFusionGradCAM(model, target_layer_name='backbone.norm')

    class_names = {0: "Normal", 1: "Pneumonia", 2: "COVID-19"}

    # --- Evaluation loop ---
    results = []
    # Track representative examples for saving
    best_localization = {'eib': -1, 'data': None}
    worst_localization = {'eib': 2, 'data': None}
    false_positive_example = None   # Normal pred on a Pneumonia image (already wrong)
    false_negative_example = None   # Pneumonia misclassified as Normal

    total_start = time.perf_counter()

    for idx in range(len(dataset)):
        img_tensor, true_label_idx, meta = dataset[idx]
        row = test_pneu.iloc[idx]

        input_b = img_tensor.unsqueeze(0).to(device)

        # Generate Grad-CAM
        cam_result = gradcam.generate(input_b, target_class=None)
        pred_idx = cam_result['predicted_class']
        proba = cam_result['probabilities']
        heatmap = cam_result['heatmap']  # (224, 224), float32 in [0, 1]

        # Parse and scale bounding boxes to 224x224
        raw_boxes = parse_boxes(row['boxes'])
        # RSNA DICOMs are 1024x1024
        scaled_boxes = scale_boxes(raw_boxes, orig_size=(1024, 1024), target_size=(224, 224))
        box_mask = boxes_to_mask(scaled_boxes, 224, 224)

        # Compute metrics
        metrics = compute_metrics(heatmap, box_mask)
        is_correct = (pred_idx == 1)  # True label is always Pneumonia here

        result_entry = {
            'patient_id': meta['patient_id'],
            'pred_class': class_names[pred_idx],
            'pred_prob': float(proba[pred_idx]),
            'is_correct': is_correct,
            'energy_inside_box': metrics['energy_inside_box'],
            'pointing_game_hit': metrics['pointing_game_hit'],
            'iou': metrics['iou'],
            'num_boxes': len(raw_boxes),
        }
        results.append(result_entry)

        # Track representative examples
        if is_correct and metrics['energy_inside_box'] > best_localization['eib']:
            best_localization['eib'] = metrics['energy_inside_box']
            best_localization['data'] = (idx, row, meta, heatmap, pred_idx, proba, scaled_boxes)

        if is_correct and metrics['energy_inside_box'] < worst_localization['eib']:
            worst_localization['eib'] = metrics['energy_inside_box']
            worst_localization['data'] = (idx, row, meta, heatmap, pred_idx, proba, scaled_boxes)

        if not is_correct and pred_idx == 0 and false_negative_example is None:
            false_negative_example = (idx, row, meta, heatmap, pred_idx, proba, scaled_boxes)

        if not is_correct and pred_idx == 2 and false_positive_example is None:
            false_positive_example = (idx, row, meta, heatmap, pred_idx, proba, scaled_boxes)

        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{len(dataset)} images...")

    total_elapsed = time.perf_counter() - total_start
    gradcam.release()

    # --- Aggregate results ---
    results_df = pd.DataFrame(results)

    correct_df = results_df[results_df['is_correct'] == True]
    incorrect_df = results_df[results_df['is_correct'] == False]

    print(f"\nTotal evaluation time: {total_elapsed:.1f}s ({total_elapsed/len(results)*1000:.0f} ms/image)")
    print(f"\nTotal Pneumonia test images evaluated: {len(results_df)}")
    print(f"  Correctly classified:   {len(correct_df)}")
    print(f"  Incorrectly classified: {len(incorrect_df)}")

    def report_group(name, group_df):
        if len(group_df) == 0:
            print(f"\n--- {name}: No images ---")
            return
        print(f"\n--- {name} (N={len(group_df)}) ---")
        print(f"  Energy Inside Box (EIB):  mean={group_df['energy_inside_box'].mean():.4f}, "
              f"median={group_df['energy_inside_box'].median():.4f}, "
              f"std={group_df['energy_inside_box'].std():.4f}")
        print(f"  Pointing Game Hit Rate:   {group_df['pointing_game_hit'].mean():.4f} "
              f"({group_df['pointing_game_hit'].sum():.0f}/{len(group_df)})")
        print(f"  IoU (thresh=0.5*max):     mean={group_df['iou'].mean():.4f}, "
              f"median={group_df['iou'].median():.4f}, "
              f"std={group_df['iou'].std():.4f}")

    report_group("Correctly Classified Pneumonia", correct_df)
    report_group("Incorrectly Classified Pneumonia", incorrect_df)

    # --- Save quantitative results ---
    csv_path = os.path.join(output_dir, "xai_quantitative_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nPer-image results saved to: {csv_path}")

    summary = {
        'disclaimer': (
            "Grad-CAM is an interpretability method that visualizes regions "
            "contributing to the model prediction. It does NOT establish "
            "clinical correctness, causal reasoning, or diagnostic validity. "
            "Quantitative overlap with radiologist annotations measures spatial "
            "agreement only, not clinical equivalence."
        ),
        'model': 'swin_tiny_patch4_window7_224',
        'target_layer': 'backbone.norm',
        'tensor_shape_before': '(7, 7, 768)',
        'tensor_shape_after': '(768, 7, 7)',
        'total_images': len(results_df),
        'total_time_seconds': round(total_elapsed, 2),
        'ms_per_image': round(total_elapsed / len(results) * 1000, 1),
        'correctly_classified': {
            'count': int(len(correct_df)),
            'energy_inside_box_mean': round(float(correct_df['energy_inside_box'].mean()), 4) if len(correct_df) else None,
            'energy_inside_box_median': round(float(correct_df['energy_inside_box'].median()), 4) if len(correct_df) else None,
            'pointing_game_hit_rate': round(float(correct_df['pointing_game_hit'].mean()), 4) if len(correct_df) else None,
            'iou_mean': round(float(correct_df['iou'].mean()), 4) if len(correct_df) else None,
            'iou_median': round(float(correct_df['iou'].median()), 4) if len(correct_df) else None,
        },
        'incorrectly_classified': {
            'count': int(len(incorrect_df)),
            'energy_inside_box_mean': round(float(incorrect_df['energy_inside_box'].mean()), 4) if len(incorrect_df) else None,
            'energy_inside_box_median': round(float(incorrect_df['energy_inside_box'].median()), 4) if len(incorrect_df) else None,
            'pointing_game_hit_rate': round(float(incorrect_df['pointing_game_hit'].mean()), 4) if len(incorrect_df) else None,
            'iou_mean': round(float(incorrect_df['iou'].mean()), 4) if len(incorrect_df) else None,
            'iou_median': round(float(incorrect_df['iou'].median()), 4) if len(incorrect_df) else None,
        }
    }

    json_path = os.path.join(output_dir, "xai_quantitative_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary JSON saved to: {json_path}")

    # --- Save representative visual examples ---
    print("\nSaving representative visual examples...")

    import pydicom

    def load_raw_image(image_path):
        if image_path.lower().endswith('.dcm'):
            dcm = pydicom.dcmread(image_path)
            px = dcm.pixel_array
            if px.max() > 0:
                px = (px / px.max() * 255.0).astype(np.uint8)
            else:
                px = px.astype(np.uint8)
            return Image.fromarray(px).convert('RGB')
        else:
            return Image.open(image_path).convert('RGB')

    def save_example(tag, example_data):
        if example_data is None:
            print(f"  [{tag}] No example available.")
            return
        idx, row, meta, heatmap, pred_idx, proba, scaled_boxes = example_data
        orig_pil = load_raw_image(row['image_path'])

        # Build the box JSON in the format expected by create_xai_visualization
        raw_boxes = parse_boxes(row['boxes'])
        box_json = json.dumps(raw_boxes)

        composite, overlay = create_xai_visualization(
            orig_pil, heatmap, class_names[pred_idx], proba[pred_idx], bbox_json=box_json
        )

        filename = f"xai_quant_{tag}_{meta['patient_id']}_composite.png"
        filepath = os.path.join(output_dir, filename)
        composite.save(filepath)
        print(f"  [{tag}] Saved: {filepath}")

    save_example("best_localization", best_localization['data'])
    save_example("worst_localization", worst_localization['data'])
    save_example("false_negative", false_negative_example)
    save_example("false_positive_covid", false_positive_example)

    print("\n" + "=" * 70)
    print("QUANTITATIVE XAI EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
