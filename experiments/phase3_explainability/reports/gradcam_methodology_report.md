# ClinFusionAI — Phase 3: Grad-CAM Methodology & Architecture Explainability Report
**Document ID:** `CF-P3-REP-01`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Target Architectures:** Swin-Tiny (`swin_tiny_arm2_seed123`, SHA-256: `de6d50554dc8f51d3e3f5b33d22814e68f52dce6be12b42ba8c13850e332a946`) & DenseNet121 (`densenet121_arm2_seed456`, SHA-256: `56051862dfbccd9b82cba4ffde7b7f483baf44da10b24c7c2f3f75e8477e22a4`)

---

## 1. Executive Summary

This report establishes the research-grade implementation, mathematical formulation, and architecture-specific adaptations of Gradient-weighted Class Activation Mapping (Grad-CAM) for ClinFusionAI Phase 3. Both the primary hierarchical Vision Transformer (**Swin-Tiny**) and the benchmark convolutional network (**DenseNet121**) were equipped with deterministic, hooked Grad-CAM engines designed to operate strictly on frozen checkpoints under the canonical Arm 2 preprocessing pipeline (Letterbox $224 \times 224$, Bicubic interpolation, ImageNet normalization, without CLAHE or intensity distortions).

Key methodological implementations documented in this report:
1. **Mathematical Rigor**: Formal gradient extraction, global average pooling, ReLU activation filtering, and bilinear upsampling to input resolution ($224 \times 224$).
2. **Vision Transformer Spatial Adaptation**: Exact extraction of spatial token embeddings from `swin.norm` with shape `[B, 7, 7, 768]`, followed by formal tensor permutation to channel-first representation `[B, 768, 7, 7]` before pooling and weighting.
3. **CNN Feature Adaptation**: Target layer extraction from `features.norm5` (`[B, 1024, 7, 7]`) in DenseNet121 immediately preceding global average pooling and linear classification.
4. **Counterfactual Dual-CAM Generation**: Independent calculation of Ground-Truth-Class CAMs ($L^{y_{\text{true}}}$) and Predicted-Class CAMs ($L^{y_{\text{pred}}}$) to decouple diagnostic failure modes into feature misinterpretation versus anatomical mislocalization.
5. **Hook Lifecycle Management**: Isolated forward and full backward hook registration with deterministic cleanup to prevent GPU memory leakage and computational graph interference.

---

## 2. Mathematical Formulation of Grad-CAM

Grad-CAM uses the gradient information flowing into the final feature maps of a neural network to assign importance values to each spatial location for a particular class of interest.

### 2.1 Forward Propagation & Feature Extraction
Let $A \in \mathbb{R}^{B \times C \times H \times W}$ represent the target feature activation tensor extracted from the designated final spatial layer:
- For DenseNet121: $C = 1024, H = 7, W = 7$.
- For Swin-Tiny: $C = 768, H = 7, W = 7$ (after tensor permutation).

Let $y^c$ denote the unnormalized logit score for class $c \in \{0, 1, 2\}$ (0: Normal, 1: Non-COVID Pneumonia, 2: COVID-19) prior to the softmax activation:
$$y^c = f_c(A)$$

### 2.2 Gradient Computation & Channel Importance Weights
The gradient of the target class score $y^c$ with respect to each feature activation map $A_k \in \mathbb{R}^{H \times W}$ (where $k \in \{1, \dots, C\}$) is calculated via backward backpropagation:
$$\frac{\partial y^c}{\partial A_k}$$

The channel importance weights $\alpha_k^c$ are computed by applying spatial Global Average Pooling (GAP) across the height $H$ and width $W$:
$$\alpha_k^c = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial y^c}{\partial A_{k, i, j}}$$

Here, $\alpha_k^c$ captures the linear importance of feature map $k$ for class $c$.

### 2.3 Linear Combination & Rectified Linear Activation (ReLU)
The weighted combination of forward feature activation maps is computed and passed through a Rectified Linear Unit (ReLU) to isolate features that have a positive influence on the target class score:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k=1}^C \alpha_k^c A_k \right)$$

Features that correlate negatively with class $c$ (which contribute to other diagnostic categories) are suppressed to zero by the ReLU operation.

### 2.4 Spatial Upsampling & Normalization
The resulting coarse $7 \times 7$ saliency map is spatially interpolated to match the network input resolution ($224 \times 224$) via bilinear interpolation:
$$M^c(x, y) = \text{BilinearUpsample}\left(L_{\text{Grad-CAM}}^c, \text{size}=(224, 224)\right)$$

To ensure visual interpretability and quantitative comparability across cases, the heatmap is strictly min-max normalized:
$$\widetilde{M}^c(x, y) = \frac{M^c(x, y) - \min(M^c)}{\max(M^c) - \min(M^c) + \epsilon}$$
where $\epsilon = 10^{-8}$ prevents division by zero in degenerate constant-activation cases.

---

## 3. Architecture-Specific Adaptations

### 3.1 Swin-Tiny Hierarchical Vision Transformer
In Swin-Tiny, visual representations are processed as non-overlapping patches ($4 \times 4$ pixels) merged hierarchically across 4 stages. At Stage 4, the token sequence has reduced spatial resolution ($7 \times 7$) and channel dimension $C = 768$.

Unlike standard CNNs, the final normalization layer `swin.norm` outputs tensors formatted as:
$$\mathbf{Z}_{\text{stage4}} \in \mathbb{R}^{B \times H \times W \times C} \quad (B, 7, 7, 768)$$

Direct application of standard 2D convolution hooks fails because gradients and activations have channels in the trailing dimension. In `phase3_core/explainability/gradcam.py`:
1. The forward hook captures tensor $\mathbf{Z} \in \mathbb{R}^{B \times 7 \times 7 \times 768}$.
2. The forward representation is permuted to:
   $$\mathbf{A}_{\text{swin}} = \mathbf{Z}.\text{permute}(0, 3, 1, 2) \in \mathbb{R}^{B \times 768 \times 7 \times 7}$$
3. The backward hook captures $\mathbf{G} = \frac{\partial y^c}{\partial \mathbf{Z}} \in \mathbb{R}^{B \times 7 \times 7 \times 768}$, which is identically permuted:
   $$\mathbf{G}_{\text{swin}} = \mathbf{G}.\text{permute}(0, 3, 1, 2) \in \mathbb{R}^{B \times 768 \times 7 \times 7}$$
4. Channel weights $\alpha_k^c = \text{mean}_{H, W}(\mathbf{G}_{\text{swin}})$ and linear sum $\sum_k \alpha_k^c \mathbf{A}_k$ are then calculated in standard PyTorch tensor format.

### 3.2 DenseNet121 Convolutional Baseline
In DenseNet121, all layers within each dense block are connected directly to subsequent layers. The final convolutional representation resides in `features.norm5` (the Batch Normalization layer terminating DenseBlock 4), immediately before ReLU and Adaptive Global Average Pooling.
- Activation Shape: `[B, 1024, 7, 7]`.
- Gradient Shape: `[B, 1024, 7, 7]`.
- Because DenseNet feature maps preserve standard NCHW ordering, no permutation is needed.

---

## 4. Predicted-Class vs Ground-Truth-Class CAMs

In medical diagnostic auditing, explaining *only* the predicted class obscures why a failure occurred. In ClinFusionAI Phase 3:
1. **Predicted-Class CAM ($L^{y_{\text{pred}}}$)**: Evaluates what visual evidence caused the model to reach its classification decision. If an image is misclassified, $L^{y_{\text{pred}}}$ highlights what features triggered the error.
2. **Ground-Truth-Class CAM ($L^{y_{\text{true}}}$)**: Evaluates whether the model retained latent sensitivity to the actual pathology. For example, if a true Pneumonia case is misclassified as Normal, $L^{y_{\text{true}}=1}$ reveals whether the network located the consolidation but failed to surpass the decision threshold, or whether it completely overlooked the lesion.

---

## 5. Overlay Blending & Visualization Standard

All heatmaps generated in Phase 3 adhere to publication standards:
- **Colormap**: OpenCV `COLORMAP_JET` (blue = zero salience, green/yellow = intermediate salience, red = peak salience).
- **Blending Parameter**: $\alpha = 0.45$ overlay transparency with $1 - \alpha = 0.55$ underlying grayscale radiograph:
  $$I_{\text{overlay}} = \alpha \cdot \text{ColorMap}(\widetilde{M}) + (1 - \alpha) \cdot I_{\text{orig}}$$
- **Coordinate Fidelity**: When overlaid onto raw radiographs, coordinate mappings account for aspect-preserving letterbox padding to ensure zero spatial distortion.

---

## 6. Implementation Verification

The Grad-CAM engines were verified via unit testing in [test_gradcam_tensors.py](file:///D:/ClinFusionAI/experiments/phase3_explainability/tests/test_gradcam_tensors.py):
- Shape validation ($224 \times 224$ float32 outputs).
- Heatmap value bounding in $[0.0, 1.0]$.
- Complete hook removal without memory retention.
- Zero NaN/Inf propagation across all test batches.
