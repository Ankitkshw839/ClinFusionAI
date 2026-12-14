"""
Phase B1: Reusable PyTorch Dataset & Loader for the Adult External Validation Set
Manifest schema: path, label, label_name, source, age_group, split, patient_id, width, height, pixel_sha256
"""

import os
import sys
import pandas as pd
from torch.utils.data import Dataset, DataLoader

BASE_DIR = r"D:\ClinFusionAI"
PHASE2_BENCH_DIR = os.path.join(BASE_DIR, "experiments", "phase2_benchmarking")
sys.path.insert(0, PHASE2_BENCH_DIR)

from clinfusion.data.dataset import load_xray_image
from clinfusion.data.pipelines import XRayPreprocessingPipeline


class AdultExternalDataset(Dataset):
    def __init__(self, manifest_csv: str, pipeline=None):
        self.df = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.pipeline = pipeline or XRayPreprocessingPipeline(arm="arm2", target_size=224, is_training=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = load_xray_image(row["path"])
        tensor = self.pipeline(img)
        return tensor, int(row["label"]), idx


def get_adult_external_loader(
    manifest_csv: str = os.path.join(BASE_DIR, "experiments", "phase5_external_fix", "manifests", "adult_external_manifest.csv"),
    batch_size: int = 32,
    pipeline=None,
) -> DataLoader:
    ds = AdultExternalDataset(manifest_csv, pipeline=pipeline)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
