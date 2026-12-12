"""
ClinFusion AI — Phase 3 Localization Evaluation Metrics
Implements:
1. Pointing Game Accuracy (peak coordinate hits ground-truth box)
2. Heatmap Energy / Mass Inside Annotated Region (proportion of activation within box)
3. Multi-threshold Bounding-Box Overlap: IoU, Dice, Precision, Recall
4. Coordinate mapping from raw original coordinates to letterboxed 224x224 space
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional

def map_bbox_to_letterbox_224(
    x: float, y: float, w: float, h: float,
    orig_w: int, orig_h: int, target_size: int = 224
) -> Tuple[float, float, float, float]:
    """
    Maps an original bounding box (x, y, w, h) in pixel coordinates [orig_w, orig_h]
    to the aspect-preserving letterboxed canvas of dimensions [target_size, target_size].
    """
    max_dim = max(orig_w, orig_h)
    pad_left = (max_dim - orig_w) // 2
    pad_top = (max_dim - orig_h) // 2
    scale = target_size / float(max_dim)
    
    x_224 = (x + pad_left) * scale
    y_224 = (y + pad_top) * scale
    w_224 = w * scale
    h_224 = h * scale
    return x_224, y_224, w_224, h_224

def create_binary_mask_from_bboxes(
    bboxes_224: List[Tuple[float, float, float, float]],
    shape: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Creates a binary ground truth mask [H, W] from a list of bounding boxes (x, y, w, h) in 224x224 space.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    H, W = shape
    for x, y, w, h in bboxes_224:
        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(W, int(np.ceil(x + w)))
        y2 = min(H, int(np.ceil(y + h)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask

def compute_pointing_game_hit(
    heatmap: np.ndarray,
    bboxes_224: List[Tuple[float, float, float, float]]
) -> int:
    """
    Evaluates Pointing Game:
    Finds the argmax peak location (y_peak, x_peak) of the heatmap.
    Returns 1 if peak falls inside ANY of the ground truth bounding boxes, else 0.
    """
    if len(bboxes_224) == 0:
        return 0
        
    y_peak, x_peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    
    for x, y, w, h in bboxes_224:
        if (x <= x_peak <= x + w) and (y <= y_peak <= y + h):
            return 1
    return 0

def compute_heatmap_mass_inside(
    heatmap: np.ndarray,
    gt_mask: np.ndarray
) -> float:
    """
    Calculates proportion of total heatmap activation mass contained inside ground-truth mask:
      MassInside = sum(H * M) / sum(H)
    """
    total_mass = float(np.sum(heatmap))
    if total_mass <= 1e-8:
        return 0.0
    mass_inside = float(np.sum(heatmap * gt_mask))
    return mass_inside / total_mass

def compute_thresholded_localization_metrics(
    heatmap: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Evaluates IoU, Dice, Precision, and Recall between thresholded heatmap and ground-truth mask.
    """
    pred_mask = (heatmap >= threshold).astype(np.uint8)
    
    intersection = float(np.sum(pred_mask * gt_mask))
    pred_area = float(np.sum(pred_mask))
    gt_area = float(np.sum(gt_mask))
    union = float(np.sum((pred_mask + gt_mask) > 0))
    
    iou = intersection / union if union > 0 else 0.0
    dice = (2.0 * intersection) / (pred_area + gt_area) if (pred_area + gt_area) > 0 else 0.0
    precision = intersection / pred_area if pred_area > 0 else 0.0
    recall = intersection / gt_area if gt_area > 0 else 0.0
    
    return {
        "threshold": threshold,
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall)
    }
