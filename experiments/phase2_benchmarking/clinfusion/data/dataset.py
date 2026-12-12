import os
import torch
import pydicom
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from typing import Optional, Callable
from clinfusion.data.pipelines import XRayPreprocessingPipeline

def load_xray_image(file_path: str) -> Image.Image:
    """
    Robust reader for both native DICOM files (.dcm) and standard images (.png, .jpg).
    Standardizes photometric interpretation and produces a uint8 PIL Image (mode 'L').
    """
    if file_path.lower().endswith(".dcm"):
        dcm = pydicom.dcmread(file_path)
        arr = dcm.pixel_array.astype(np.float32)
        if hasattr(dcm, "RescaleSlope") and hasattr(dcm, "RescaleIntercept"):
            arr = arr * float(dcm.RescaleSlope) + float(dcm.RescaleIntercept)
        if getattr(dcm, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = np.max(arr) - arr
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            arr_u8 = ((arr - arr_min) / (arr_max - arr_min) * 255.0).astype(np.uint8)
        else:
            arr_u8 = np.zeros(arr.shape, dtype=np.uint8)
        return Image.fromarray(arr_u8, mode="L")
    else:
        with Image.open(file_path) as raw:
            return raw.convert("L")

class ClinFusionDataset(Dataset):
    """
    PyTorch Dataset for ClinFusion AI.
    Features:
    - On-the-fly image loading from raw disk archives without altering originals.
    - Selectable 4-Arm preprocessing pipeline.
    - Dual task support: Disease classification (classes: 0, 1, 2) or Source diagnostic prediction (0..3).
    """
    def __init__(
        self,
        df: pd.DataFrame,
        pipeline: Optional[Callable] = None,
        task: str = "disease",
        source_to_id: Optional[dict] = None
    ):
        self.df = df.reset_index(drop=True)
        self.pipeline = pipeline if pipeline is not None else XRayPreprocessingPipeline(arm="arm2", is_training=False)
        self.task = task
        self.source_to_id = source_to_id

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        file_path = row["file_path"]
        
        try:
            img = load_xray_image(file_path)
        except Exception as e:
            # Fallback black canvas in rare read error
            img = Image.new("L", (224, 224), color=0)

        tensor = self.pipeline(img)

        if self.task == "disease":
            label = int(row["harmonized_class_id"])
        elif self.task == "source":
            if self.source_to_id is not None:
                label = self.source_to_id.get(row["source_dataset"], 0)
            else:
                label = 0
        else:
            raise ValueError(f"Unknown task: {self.task}")

        return tensor, label, idx
