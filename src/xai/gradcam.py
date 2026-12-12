"""
ClinFusion AI Explainability (XAI) Engine
Supports both CNN (EfficientNet-B0) and Vision Transformer (Swin-Tiny) backbones.

Clinical Disclaimer:
  Grad-CAM/Visual Explanations highlight image regions that contribute to the 
  model's visual activation scores. They DO NOT prove clinical diagnostic reasoning, 
  causal mechanism, or true pathological boundaries.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

class ClinFusionGradCAM:
    """
    Universal Grad-CAM visual explanation generator for ClinFusion AI models.
    Supports standard CNNs (EfficientNet) and Swin Transformers (Swin-Tiny token reshaping).
    """
    def __init__(self, model, target_layer_name=None):
        self.model = model
        self.model.eval()
        
        # Auto-detect target layer if not provided
        self.model_name = getattr(model, 'model_name', 'unknown').lower()
        self.is_swin = ('swin' in self.model_name) or hasattr(model.backbone, 'layers')
        
        if target_layer_name is None:
            if hasattr(self.model, 'get_gradcam_target_layer_name'):
                self.target_layer_name = self.model.get_gradcam_target_layer_name()
            elif self.is_swin:
                self.target_layer_name = 'backbone.layers.3.blocks.1.norm2'
            elif 'densenet' in self.model_name:
                self.target_layer_name = 'backbone.features.denseblock4'
            elif 'resnet' in self.model_name:
                self.target_layer_name = 'backbone.layer4'
            elif 'efficientnet' in self.model_name:
                self.target_layer_name = 'backbone.conv_head'
            else:
                self.target_layer_name = 'backbone.conv_head'
        else:
            self.target_layer_name = target_layer_name
            
        self.target_layer = self._resolve_layer(self.target_layer_name)
        
        self._activations = None
        self._gradients = None
        
        # Register hooks
        self._forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)
        
    def _resolve_layer(self, layer_name):
        module = self.model
        for attr in layer_name.split('.'):
            module = getattr(module, attr)
        return module

    def _save_activation(self, module, input, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        Generates Grad-CAM heatmap for the given input tensor.
        Handles spatial 2D feature maps (CNN) and 1D token sequences (Swin Transformer).
        """
        start_time = time.perf_counter()
        
        input_tensor = input_tensor.clone().requires_grad_(True)
        
        # Forward pass
        output = self.model(input_tensor)
        probabilities = F.softmax(output, dim=1).detach().cpu().numpy()[0]
        predicted_class = int(output.argmax(dim=1).item())
        
        if target_class is None:
            target_class = predicted_class
            
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward(retain_graph=False)
        
        raw_activations = self._activations[0] # (C, H, W) or (L, C) or (H, W, C)
        raw_gradients = self._gradients[0]     # Same shape as activations
        
        tensor_shape_before = tuple(raw_activations.shape)
        
        # Handle Swin Transformer Token Reshaping and CNN 2D feature maps
        if len(raw_activations.shape) == 2:
            # Token sequence format: (L, C) e.g. (49, 768) where 49 = 7x7 spatial grid
            L, C = raw_activations.shape
            grid_size = int(torch.sqrt(torch.tensor(float(L))).item())
            activations = raw_activations.permute(1, 0).reshape(C, grid_size, grid_size)
            gradients = raw_gradients.permute(1, 0).reshape(C, grid_size, grid_size)
        elif len(raw_activations.shape) == 3:
            # Check if channel is trailing: (H, W, C)
            if raw_activations.shape[0] == raw_activations.shape[1] and raw_activations.shape[2] > raw_activations.shape[0]:
                activations = raw_activations.permute(2, 0, 1)
                gradients = raw_gradients.permute(2, 0, 1)
            else:
                # Standard CNN format: (C, H, W) e.g. (1024, 7, 7) or (2048, 7, 7) or (1280, 7, 7)
                activations = raw_activations
                gradients = raw_gradients
        else:
            activations = raw_activations
            gradients = raw_gradients

        tensor_shape_after = tuple(activations.shape) # Always (C, H, W)
        
        # Compute weights via Global Average Pooling over spatial dimensions (H, W)
        weights = gradients.mean(dim=(1, 2)) # (C,)
        
        # Weighted sum of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=activations.dtype, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        # ReLU activation (keep positive contributions)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
            
        # Resize to input spatial resolution (e.g. 224x224)
        heatmap_resized = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        
        elapsed_time_ms = (time.perf_counter() - start_time) * 1000.0
        
        return {
            'heatmap': heatmap_resized,
            'predicted_class': predicted_class,
            'probabilities': probabilities,
            'target_class': target_class,
            'layer_name': self.target_layer_name,
            'shape_before': tensor_shape_before,
            'shape_after': tensor_shape_after,
            'elapsed_ms': elapsed_time_ms
        }

    def release(self):
        self._forward_hook.remove()
        self._backward_hook.remove()

    def cleanup(self):
        self.release()

def create_xai_visualization(original_pil_img, heatmap, pred_class_name, proba, bbox_json=None):
    """
    Creates a 4-panel visual explanation composite:
    1. Original X-Ray
    2. Grad-CAM Heatmap
    3. Overlaid Heatmap on Original X-Ray
    4. Annotated Overlay with Ground-Truth Bounding Boxes (if available for RSNA Pneumonia)
    """
    img_np = np.array(original_pil_img.convert('RGB'))
    H, W = img_np.shape[:2]
    
    # Resize heatmap to original image dimensions
    heatmap_resized = cv2.resize(heatmap, (W, H))
    
    # Apply JET colormap
    heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Blend overlay
    alpha = 0.4
    overlay = (alpha * heatmap_rgb.astype(float) + (1 - alpha) * img_np.astype(float)).astype(np.uint8)
    
    # Create composite panel image
    canvas_w = W * 3
    canvas_h = H
    composite = Image.new('RGB', (canvas_w, canvas_h))
    
    composite.paste(Image.fromarray(img_np), (0, 0))
    composite.paste(Image.fromarray(heatmap_rgb), (W, 0))
    
    overlay_pil = Image.fromarray(overlay)
    
    # If bounding boxes are present (e.g. RSNA Pneumonia ground truth), draw them in green
    if bbox_json and bbox_json != '[]' and bbox_json != '':
        try:
            boxes = json.loads(bbox_json) if isinstance(bbox_json, str) else bbox_json
            draw = ImageDraw.Draw(overlay_pil)
            for box in boxes:
                # Box format: [x, y, width, height]
                if len(box) == 4:
                    bx, by, bw, bh = box
                    draw.rectangle([bx, by, bx + bw, by + bh], outline='lime', width=4)
        except Exception:
            pass
            
    composite.paste(overlay_pil, (W * 2, 0))
    
    # Annotate with prediction text
    draw_comp = ImageDraw.Draw(composite)
    text = f"Pred: {pred_class_name} ({proba*100:.1f}%)"
    draw_comp.rectangle([10, 10, 250, 45], fill='black')
    draw_comp.text((15, 18), text, fill='lime')
    
    return composite, overlay_pil
