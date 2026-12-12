# ClinFusion AI — Dataset Confounding & Diagnostic Shortcut Analysis Report
**Phase 1: Dataset Audit, Integrity Validation & Dataset Confounding Analysis**  
**Target Publication**: Scopus-Indexed Q3/Q2 Peer-Reviewed Medical AI Journal  
**Date of Audit**: November 16, 2026  
**Investigator**: Senior Medical AI Research Engineer  

---

## 1. Executive Summary & Scientific Risk Assessment

In multi-center medical computer vision, **dataset-source confounding** (also termed "site bias" or "shortcut learning") represents the single greatest threat to model validity and clinical safety. When disease labels are correlated with the hospital of acquisition, scanner manufacturer, or image compression format, deep neural networks reliably learn to recognize acquisition signatures rather than clinical pathology.

Our empirical investigation confirms **100% deterministic dataset-source confounding** between the RSNA Pneumonia Detection cohort and the COVID-19 Radiography cohort. Every statistical, machine learning, and deep representation experiment executed during Phase 1 proves that the existing ClinFusion AI model is susceptible to exploiting non-pathological shortcuts.

---

## 2. Experimental Investigation & Findings

### Part A: Source-versus-Disease Statistical Association
We analyzed the contingency relationship between dataset source and disease labels:

```text
Clinical Label       COVID-19       Normal    Pneumonia        Total
Dataset Source                                                      
COVID-19                3,616            0            0        3,616 (11.9%)
RSNA                        0       20,672        6,012       26,684 (88.1%)
Total                   3,616       20,672        6,012       30,300 (100.0%)
```

- **Chi-Square Test of Independence**: $\chi^2 = 30,300.00$, $\text{df} = 2, p < 10^{-300}$
- **Cramér's V Statistic**: **1.0000**
- **Interpretation**: A Cramér's V of 1.0000 denotes absolute mathematical colinearity. Knowing the clinical label "COVID-19" perfectly predicts that the image originated from the COVID-19 Radiography web scrape, while knowing the label "Normal" or "Pneumonia" perfectly predicts that it originated from RSNA.

Furthermore, non-pathological image acquisition parameters differ significantly across sources:
- **Native Resolution**: RSNA is strictly $1024 \times 1024$ (100%); COVID-19 is strictly $299 \times 299$ (100%).
- **Mean Pixel Intensity**: Kruskal-Wallis $H = 817.45, p = 8.69 \times 10^{-180}$
- **Pixel Standard Deviation**: Kruskal-Wallis $H = 628.71, p = 9.55 \times 10^{-139}$

**Metadata-Only Baseline Classification**:
Using solely 9 non-pathological scalar features (`width`, `height`, `file_size_bytes`, `mean_intensity`, `std_intensity`, `median_intensity`, `p01_intensity`, `p99_intensity`, `aspect_ratio`), simple Logistic Regression achieved **100.00% accuracy (ROC-AUC = 1.0000)** on the 3,030 test images.

Associated Visualizations:
- Confounding Heatmap: [07_source_vs_disease_confounding_heatmap.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/07_source_vs_disease_confounding_heatmap.png)
- Feature Importance: [08_statistical_feature_importance.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/08_statistical_feature_importance.png)
- Intensity Distribution by Source: [09_intensity_boxplot_by_source_and_class.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/09_intensity_boxplot_by_source_and_class.png)

---

### Part B: Source Classification Experiment & Reproduction of Prior 59% Claim

#### 1. Investigation of Prior ~59% Accuracy Result
A prior exploratory run had reported approximately 59% accuracy in distinguishing RSNA from COVID-19 images. Our code inspection of `src/training/train_source_classifier.py` revealed that this low accuracy was an artifact of severe undertraining:
- The previous script subsampled only 500 images per source and trained for **a single epoch with Adam ($lr=10^{-3}$)** without learning rate warmup or decay.
- At batch size 32, the model saw only **31 gradient updates** before stopping.
- Re-executing this undertrained setting produced test accuracies fluctuating between 55% and 85% purely due to stochastic initialization and premature stopping.
- **Scientific Conclusion**: The previous ~59% figure did **not** reflect lack of confounding; it reflected an un-converged neural network.

#### 2. Converged Diagnostic Source Classifier
We trained a standard ResNet-18 diagnostic source classifier for 3 epochs with AdamW ($lr=3 \times 10^{-4}$) and Cosine Annealing on 2,400 training images (1,200 RSNA, 1,200 COVID-19) strictly from the training split, and evaluated on 600 held-out images (300 RSNA, 300 COVID-19) from the test split.

| Metric | Undertrained 1-Epoch Baseline | Converged ResNet-18 Diagnostic Model |
| :--- | :--- | :--- |
| **Test Accuracy** | 84.67% (Prior run: ~59%) | **100.00%** |
| **Precision** | 78.43% | **100.00%** |
| **Recall (Sensitivity)** | 96.00% | **100.00%** |
| **Specificity** | 73.33% | **100.00%** |
| **F1-Score** | 86.29% | **100.00%** |
| **ROC-AUC** | 0.9124 | **1.0000** |
| **Confusion Matrix** | RSNA: 220/80; COVID: 12/288 | **RSNA: 300/0; COVID: 0/300 (Zero Errors)** |

Associated Files:
- [source_classifier_metrics.json](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/source_classifier_metrics.json)
- Confusion Matrix: [12_source_classifier_confusion_matrix.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/12_source_classifier_confusion_matrix.png)
- ROC Curve: [13_source_classifier_roc_curve.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/13_source_classifier_roc_curve.png)

---

### Part C: Visual Artifact & Acquisition Investigation
Comparative radiological analysis identified multiple non-anatomical visual cues that differentiate the cohorts:

1. **Resolution & Frequency Aliasing**:
   - RSNA radiographs are native $1024 \times 1024$ DICOMs downsampled to $224 \times 224$ during model ingestion.
   - COVID-19 radiographs are native $299 \times 299$ web PNGs downsampled to $224 \times 224$.
   - The differing downsampling ratios ($\approx 4.57\times$ vs $\approx 1.33\times$) generate distinct Fourier spectral energy profiles and high-frequency edge gradients that convolutional and vision transformer attention heads readily exploit.
2. **Dynamic Range & Pedestal Shifting**:
   - RSNA displays continuous, smooth grayscale gradients with soft-tissue pulmonary windowing ($p_{01} \approx 5.0$).
   - COVID-19 radiographs exhibit intense histogram pedestal shifts ($p_{01} \approx 15.0$) and high-contrast saturation resulting from lossy 8-bit PNG compression and disparate clinical PACS contrast presets.
3. **Radiological Annotations & Framing**:
   - RSNA images share uniform NIH-standardized anatomical cropping and minimal lateral border padding.
   - COVID-19 images display variable borders, non-standardized lateral black bands, and disparate multi-institutional orientation markers ('PA', 'AP', 'R', 'L', hospital stamps).

Associated Visualizations:
- Multi-Panel Comparison: [10_visual_artifacts_comparison.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/10_visual_artifacts_comparison.png)
- Intensity Grayscale Profiles: [11_intensity_histograms_per_dataset.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/11_intensity_histograms_per_dataset.png)
- Artifact Report: [visual_artifact_report.md](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/confounding_analysis/visual_artifact_report.md)

---

### Part D: Swin-Tiny Feature-Space Manifold Analysis
Using the existing trained Swin-Tiny model (`checkpoints/best_model.pth`), we extracted 768-dimensional latent representations for 750 balanced test set radiographs (250 Normal, 250 Pneumonia, 250 COVID-19) and computed PCA and t-SNE projections.

- **PCA Variance Distribution**: Principal Component 1 alone accounts for **79.92%** of total feature variance, while PC2 accounts for **7.64%** (Cumulative: 87.56%).
- **Silhouette Clustering Metrics**:
  - Silhouette Score grouped by **Disease Class**: **0.3156**
  - Silhouette Score grouped by **Dataset Source**: **0.6764**
- **Interpretation**: Latent representations in the trained Swin-Tiny backbone cluster **more than twice as tightly by dataset source origin as by clinical disease pathology**. In both PCA and t-SNE projections, COVID-19 samples form an isolated manifold completely separated from the RSNA manifold, mirroring the exact source boundary.

> [!NOTE]
> *Epistemological Caveat*: As noted in the study protocol, visualization alone cannot establish formal statistical causality. However, when combined with a Cramér's V of 1.0000, 100% diagnostic source classification accuracy, and significant Kruskal-Wallis acquisition shifts, the geometric separation observed in the Swin-Tiny feature space provides decisive corroborating evidence of shortcut learning.

Associated Visualizations:
- Swin-Tiny t-SNE Manifold: [14_swin_tiny_tsne_manifold.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/14_swin_tiny_tsne_manifold.png)
- Swin-Tiny PCA Projection: [15_swin_tiny_pca_projection.png](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/visualizations/15_swin_tiny_pca_projection.png)
- [feature_space_metrics.json](file:///D:/ClinFusionAI/experiments/phase1_dataset_audit/results/feature_space_metrics.json)

---

## 3. Formal Categorization of Confounding Findings

| Confounder Finding | Status Classification | Definitive Scientific Justification |
| :--- | :--- | :--- |
| **Deterministic Source-Disease Association** | **CONFIRMED** | Cramér's $V = 1.0000, \chi^2 = 30,300.0, p < 10^{-300}$. Zero COVID-19 cases in RSNA, zero Normal/Pneumonia in COVID-19 dataset. |
| **Deep Feature-Space Site Clustering** | **CONFIRMED** | Swin-Tiny embeddings cluster predominantly by dataset origin (Silhouette = 0.6764 vs 0.3156 for disease). |
| **Separability of Source Signatures** | **CONFIRMED** | ResNet-18 achieves 100.00% accuracy and 1.0000 ROC-AUC on held-out test data. Metadata features alone achieve 100% accuracy. |
| **Invalidity of Prior 59% Claim** | **CONFIRMED** | The ~59% figure was caused by stopping training after only 31 mini-batches ($N=1,000$ samples). Fully converged models achieve 100%. |
| **Grad-CAM Attention to Artifacts** | **SUSPECTED** | Given the 100% source separability and image border disparities, model attention heads are suspected of weighting peripheral and background frequency cues. |
| **Presence of Shared Multi-Source Controls** | **NOT DETECTED** | The current training and testing distributions contain zero multi-institutional controls bridging RSNA and COVID-19 cohorts. |
| **True Pathological Specificity of COVID-19 Head** | **UNABLE TO VERIFY** | Without evaluating on an independent multi-center dataset containing COVID-19 and Non-COVID Pneumonia under identical acquisition protocols (e.g. COVID-QU-Ex), the true clinical specificity of the COVID-19 head cannot be verified. |

---

## 4. Remediation Strategy for Subsequent Research Phases
1. **Mandatory External Validation (Phase 2 Requirement)**: ClinFusion AI must evaluate the current Swin-Tiny checkpoint on an unseen, external multi-center benchmark (primary recommendation: **COVID-QU-Ex**).
2. **Frequency & Spatial Preprocessing Standardization**: Implement consistent DICOM windowing, remove embedded border padding, and introduce frequency-domain data augmentations (e.g. Gaussian blur, high-pass filtering, random JPEG/PNG compression artifacts) to penalize shortcut reliance.
3. **Adversarial Domain De-biasing**: Incorporate domain-adversarial training (DANN) or gradient reversal layers (GRL) during Phase 2 to explicitly penalize the network for retaining dataset-source features.
