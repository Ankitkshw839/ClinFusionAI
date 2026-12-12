import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from typing import Tuple, Optional

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def letterbox_pad_to_square(image: Image.Image, fill_color: int = 0) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """
    Pads an image to a square canvas preserving original aspect ratio.
    Returns (padded_image, (left, top, right, bottom) padding coordinates).
    """
    w, h = image.size
    if w == h:
        return image, (0, 0, 0, 0)
    
    max_dim = max(w, h)
    new_img = Image.new("L", (max_dim, max_dim), fill_color)
    
    pad_left = (max_dim - w) // 2
    pad_top = (max_dim - h) // 2
    new_img.paste(image, (pad_left, pad_top))
    
    pad_right = max_dim - w - pad_left
    pad_bottom = max_dim - h - pad_top
    return new_img, (pad_left, pad_top, pad_right, pad_bottom)

def apply_clahe(img_arr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization to a uint8 grayscale array.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img_arr)

def apply_percentile_clipping(img_arr: np.ndarray, lower_p: float = 1.0, upper_p: float = 99.0) -> np.ndarray:
    """
    Clips extreme outliers (pacemakers, radiopaque text, border noise)
    using empirical percentiles and rescales to 0-255 uint8.
    """
    v_min, v_max = np.percentile(img_arr, (lower_p, upper_p))
    if v_max <= v_min:
        return img_arr
    clipped = np.clip(img_arr, v_min, v_max)
    norm = ((clipped - v_min) / (v_max - v_min) * 255.0).astype(np.uint8)
    return norm

class XRayPreprocessingPipeline:
    """
    Unified 4-Arm Preprocessing Pipeline Engine.
    Arm 1: Direct Bilinear Resize (Naive baseline)
    Arm 2: Aspect-Preserving Letterbox Padding + Bicubic Downsampling
    Arm 3: Letterbox Padding + Bicubic Resize + CLAHE (Contrast Harmonization)
    Arm 4: Robust Percentile Clipping (1st-99th) + Letterbox + Bicubic + CLAHE (Fully Standardized)
    """
    def __init__(self, arm: str = "arm2", target_size: int = 224, is_training: bool = False):
        arm = arm.lower()
        if arm not in ["arm1", "arm2", "arm3", "arm4"]:
            raise ValueError(f"Unknown preprocessing arm: {arm}. Choose from: arm1, arm2, arm3, arm4")
        self.arm = arm
        self.target_size = target_size
        self.is_training = is_training

    def __call__(self, img: Image.Image) -> torch.Tensor:
        """
        Input: Grayscale PIL Image (mode 'L')
        Output: Normalized 3-channel PyTorch Tensor [3, target_size, target_size]
        """
        if img.mode != "L":
            img = img.convert("L")

        arr = np.array(img, dtype=np.uint8)

        # ARM 4: Outlier clipping prior to geometric transformation
        if self.arm == "arm4":
            arr = apply_percentile_clipping(arr, lower_p=1.0, upper_p=99.0)
            img = Image.fromarray(arr, mode="L")

        # ARM 1: Naive Direct Resize
        if self.arm == "arm1":
            img_resized = img.resize((self.target_size, self.target_size), Image.Resampling.BILINEAR)
            arr_proc = np.array(img_resized, dtype=np.uint8)

        # ARM 2, 3, 4: Aspect-Preserving Letterbox + Bicubic Resize
        else:
            img_padded, _ = letterbox_pad_to_square(img, fill_color=0)
            img_resized = img_padded.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)
            arr_proc = np.array(img_resized, dtype=np.uint8)

            # ARM 3 and ARM 4: Apply CLAHE after spatial standardization
            if self.arm in ["arm3", "arm4"]:
                arr_proc = apply_clahe(arr_proc, clip_limit=2.0, tile_grid_size=(8, 8))

        # Data augmentation (during training only)
        # Note: Horizontal flip is clinically valid for chest X-ray disease detection
        # (after verifying no dextrocardia dependence). Mild rotation (+/- 5 deg) mimics slight patient tilt.
        img_out = Image.fromarray(arr_proc, mode="L")
        if self.is_training:
            if torch.rand(1).item() > 0.5:
                img_out = TF.hflip(img_out)
            angle = float(torch.empty(1).uniform_(-5.0, 5.0).item())
            img_out = TF.rotate(img_out, angle, interpolation=TF.InterpolationMode.BILINEAR)

        # Convert to 3-channel Tensor
        tensor = TF.to_tensor(img_out) # [1, H, W] in [0, 1]
        tensor = tensor.repeat(3, 1, 1) # [3, H, W]

        # Standardize using ImageNet statistics for pretrained backbone compatibility
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return tensor
