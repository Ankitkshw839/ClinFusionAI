"""
ClinFusion AI — Phase 3 Grad-CAM Explainability Engine
Supports standard CNNs (DenseNet121) and Hierarchical Vision Transformers (Swin-Tiny)
Implements mathematically rigorous Grad-CAM formulation:
  alpha_k^c = GAP(d(y^c) / d(A_k))
  L^c = ReLU(sum_k alpha_k^c * A_k)
Handles transformer token spatial permutation [B, H, W, C] -> [B, C, H, W]
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, Union

class BaseGradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module, is_swin: bool = False):
        self.model = model
        self.target_layer = target_layer
        self.is_swin = is_swin
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _format_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Formats activation/gradient tensors to standard [B, C, H, W] format.
        Handles Swin Transformer token layouts:
          [B, 49, 768] -> [B, 7, 7, 768] -> [B, 768, 7, 7]
          [B, 7, 7, 768] -> [B, 768, 7, 7]
        """
        if not self.is_swin:
            return tensor
        
        # Swin Tensor handling
        if tensor.dim() == 3: # [B, N, C], e.g., [B, 49, 768]
            B, N, C = tensor.shape
            H = W = int(np.sqrt(N))
            tensor = tensor.view(B, H, W, C)
        
        if tensor.dim() == 4 and tensor.shape[-1] > tensor.shape[1]: # [B, H, W, C]
            tensor = tensor.permute(0, 3, 1, 2) # [B, C, H, W]
            
        return tensor

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        target_size: Tuple[int, int] = (224, 224)
    ) -> Tuple[np.ndarray, int, float, np.ndarray]:
        """
        Generates Grad-CAM heatmap for a single image tensor [1, 3, 224, 224].
        Returns:
          heatmap: 2D np.ndarray [H, W] normalized to [0, 1]
          pred_class: int predicted class index
          confidence: float softmax probability of the target class
          probs: 1D np.ndarray of all class probabilities
        """
        self.model.eval()
        self.model.zero_grad()
        
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
            
        input_tensor = input_tensor.requires_grad_(True)
        
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
        pred_class = int(np.argmax(probs))
        
        if target_class is None:
            target_class = pred_class
            
        confidence = float(probs[target_class])
        
        # Backward pass on target class score
        score = logits[0, target_class]
        score.backward(retain_graph=False)
        
        assert self.activations is not None, "Forward hook did not capture activations"
        assert self.gradients is not None, "Backward hook did not capture gradients"
        
        act = self._format_tensor(self.activations) # [1, C, H, W]
        grad = self._format_tensor(self.gradients)  # [1, C, H, W]
        
        # GAP of gradients over spatial dimensions (H, W) -> weights alpha_k [1, C, 1, 1]
        alpha = torch.mean(grad, dim=(2, 3), keepdim=True)
        
        # Weighted combination of feature maps
        cam = torch.sum(alpha * act, dim=1, keepdim=True) # [1, 1, H, W]
        
        # Rectified Linear Unit (ReLU) to isolate positive contributions
        cam = F.relu(cam)
        
        # Upsample to target size
        cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy() # [target_size[0], target_size[1]]
        
        # Normalization to [0, 1]
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max > cam_min:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam)
            
        return cam_norm, pred_class, confidence, probs

    def overlay_heatmap(
        self,
        raw_img_u8: np.ndarray,
        heatmap: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.4
    ) -> np.ndarray:
        """
        Blends 2D heatmap [0, 1] with raw grayscale or RGB uint8 image [H, W] or [H, W, 3].
        Returns:
          overlay: uint8 RGB image [H, W, 3]
        """
        if raw_img_u8.ndim == 2:
            base_rgb = cv2.cvtColor(raw_img_u8, cv2.COLOR_GRAY2RGB)
        else:
            base_rgb = raw_img_u8.copy()
            
        h, w = base_rgb.shape[:2]
        if heatmap.shape != (h, w):
            heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            heatmap_resized = heatmap
            
        heat_u8 = np.uint8(255 * heatmap_resized)
        heat_color = cv2.applyColorMap(heat_u8, colormap)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
        
        overlay = np.uint8(alpha * heat_color + (1.0 - alpha) * base_rgb)
        return overlay

class DenseNetGradCAM(BaseGradCAM):
    def __init__(self, model: nn.Module):
        # DenseNet121: final batch norm layer of features before pooling
        if hasattr(model, "features") and hasattr(model.features, "norm5"):
            target_layer = model.features.norm5
        elif hasattr(model, "features") and hasattr(model.features, "denseblock4"):
            target_layer = model.features.denseblock4
        else:
            raise ValueError("Could not automatically locate final feature block in DenseNet121")
        super().__init__(model, target_layer=target_layer, is_swin=False)

class SwinGradCAM(BaseGradCAM):
    def __init__(self, model: nn.Module):
        # Swin-Tiny: swin.norm or layers[3].blocks[1].norm2
        if hasattr(model, "norm") and isinstance(model.norm, nn.LayerNorm):
            target_layer = model.norm
        elif hasattr(model, "layers") and len(model.layers) > 3:
            target_layer = model.layers[3].blocks[-1].norm2
        else:
            raise ValueError("Could not automatically locate target norm layer in Swin-Tiny")
        super().__init__(model, target_layer=target_layer, is_swin=True)
