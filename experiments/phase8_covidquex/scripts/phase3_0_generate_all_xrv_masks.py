"""
Phase 3.0: Generate & cache XRV PSPNet lung masks (224x224 uint8 {0, 1}) for:
- train_clean (21,647)
- val_clean (4,671)
- adult_ext_full (135), adult_ext_dedup (65)
- legacy_ext_full (842), legacy_ext_dedup_clean (716)
Reports area-fraction sanity checks and saves 50-sample visual grids for train_clean and pediatric.
"""

import os
import sys
import json
import numpy as np
import torch

BASE_DIR = r"D:\ClinFusionAI"
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
sys.path.insert(0, os.path.join(OUT_DIR, "scripts"))

from phase2_0_drop_laterals_and_xrv_masks import generate_xrv_masks, sanity_check_masks


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 3.0: Generating XRV Lung Masks on {device} ===")

    splits = [
        ("val_clean", True),
        ("adult_ext_full", False),
        ("adult_ext_dedup", False),
        ("legacy_ext_full", False),
        ("legacy_ext_dedup_clean", True),
        ("train_clean", True),
    ]

    all_stats = []
    for sp, make_grid in splits:
        imgs, msks = generate_xrv_masks(sp, device, batch_size=16)
        if make_grid:
            st = sanity_check_masks(imgs, msks, sp)
        else:
            fracs = msks.reshape(len(msks), -1).mean(axis=1)
            st = {
                "name": sp, "n": len(msks),
                "area_frac_mean": float(fracs.mean()), "area_frac_std": float(fracs.std()),
                "area_frac_p05": float(np.percentile(fracs, 5)), "area_frac_p50": float(np.percentile(fracs, 50)),
                "area_frac_p95": float(np.percentile(fracs, 95)),
                "empty_masks_lt_005": int((fracs < 0.05).sum()),
                "oversized_masks_gt_075": int((fracs > 0.75).sum()),
            }
            print(f"  Mask area-fraction sanity ({sp}): mean={st['area_frac_mean']:.3f}±{st['area_frac_std']:.3f}, empty={st['empty_masks_lt_005']}")
        all_stats.append(st)

    with open(os.path.join(METRIC_DIR, "phase3_0_all_xrv_mask_sanity.json"), "w") as f:
        json.dump(all_stats, f, indent=2)
    print("Done generating all XRV lung masks.")


if __name__ == "__main__":
    main()
