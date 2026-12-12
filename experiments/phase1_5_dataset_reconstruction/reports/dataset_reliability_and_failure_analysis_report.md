# ClinFusionAI — Dataset Reliability, Confounding Safeguards & Failure-Case Audit
**Document ID:** `CF-P5-REP-DATASET-RELIABILITY`  
**Phase:** Phase 5 Dataset & Reliability Improvements  
**Date:** November 2026  
**Master Cohort Size:** $N = 32,018$ Chest Radiographs (Master Reconstructed Pool)  
**External Locked Cohort:** $N = 842$ Quarantined Radiographs  
**Internal Test Cohort:** $N = 4,828$ Radiographs  

---

## 1. Executive Summary

This report delivers a comprehensive audit of data provenance, patient-level leakage safeguards, class reweighting mechanics, radiographic artifact risks, source confounding vulnerabilities, and diagnostic failure archetypes in **ClinFusionAI**.

### Core Reliability Findings:
1. **Zero Cross-Split Patient Leakage**: Authentic medical record identifiers permitted verified patient-level partitioning across Stanford CheXpert, PadChest, and RSNA cohorts, with mathematically proven **0% patient, identifier, and file-path overlap** between Train ($N=21,676$), Validation ($N=4,672$), Internal Test ($N=4,828$), and External Test ($N=842$).
2. **Severe Source-Class Confounding**: Bivariate analysis across public repositories confirmed profound confounding (Cramér's $V = 0.6914, p < 0.0001$). A shallow ResNet-18 model trained on raw downsampled pixels predicts the source repository with **$94.84\%$ accuracy**, confirming that public medical imaging models are exposed to scanner-specific shortcut learning.
3. **Catastrophic External Generalization Breakdown**: Evaluating frozen internal classifiers on the quarantined external cohort ($N=842$) resulted in a complete diagnostic collapse: Swin-Tiny accuracy fell to **$38.12\%$** (macro-F1: $32.64\%$) and DenseNet121 accuracy fell to **$30.64\%$** (macro-F1: $26.04\%$), caused by pediatric thoracic divergence and demographic-source collinearity.
4. **Viral vs. Bacterial Radiographic Feature Overlap**: Feature overlap between viral ground-glass opacities and atypical bacterial bronchopneumonia caused substantial misclassification on uncurated multi-source cases (Cohen et al. pneumonia cases showed $>50\%$ false-positive COVID-19 predictions).

---

## 2. Patient-Level Dataset Splitting & Provenance Audit

### 2.1 Master Cohort Provenance
The master cohort ($N = 32,018$) was constructed from four major public chest radiograph repositories:
- **Stanford CheXpert:** Adult tertiary medical center radiographs with authentic, anonymized patient identifiers.
- **PadChest:** University Hospital of San Juan (Alicante, Spain) containing authentic hospital patient identifiers.
- **RSNA Pneumonia Challenge:** Curated subset of NIH ChestX-ray8 with authentic patient identifiers and expert radiologist bounding boxes.
- **COVID-19 Open Repositories:** Aggregated open collections (Cohen et al., BIMCV-COVID19, GitHub open repositories).

```
+-----------------------------------------------------------------------------------------+
|                                MASTER COHORT (N = 32,018)                              |
+---------------------------+---------------------------+---------------------------------+
| Normal: 21,007 (65.61%)   | Pneumonia: 6,775 (21.16%) | COVID-19: 4,236 (13.23%)        |
+---------------------------+---------------------------+---------------------------------+
                                         |
     +-----------------------------------+-----------------------------------+
     |                                                                       |
[Internal Cohort: N = 31,176]                               [Quarantined External: N = 842]
  - Train: 21,676 (67.70%)                                    - Kermany Pediatric: 809
  - Val:    4,672 (14.59%)                                    - Sethy Adult COVID:  33
  - Test:   4,828 (15.08%)                                    (Locked until post-training)
```

### 2.2 Cross-Split Independence Audit
Bitwise SHA-256 cryptographic deduplication and patient-level identifier verification were executed across all split pairs.

| Split Pair | Identifier Overlap | File Path Overlap | Patient Identifier Overlap | Audit Status |
| :--- | :---: | :---: | :---: | :---: |
| **Train vs. Validation** | 0 | 0 | 0 | **PASSED (Zero Leakage)** |
| **Train vs. Internal Test** | 0 | 0 | 0 | **PASSED (Zero Leakage)** |
| **Train vs. External Test** | 0 | 0 | 0 | **PASSED (Zero Leakage)** |
| **Validation vs. Internal Test** | 0 | 0 | 0 | **PASSED (Zero Leakage)** |
| **Validation vs. External Test** | 0 | 0 | 0 | **PASSED (Zero Leakage)** |
| **Internal Test vs. External Test**| 0 | 0 | 0 | **PASSED (Zero Leakage)** |

---

## 3. Class Balancing and Loss Reweighting Mechanics

### 3.1 Class Imbalance Ratio
The master dataset exhibits severe class imbalance:
- Class 0 (Normal): $N_0 = 21,007$ ($65.61\%$) — Majority baseline
- Class 1 (Non-COVID Pneumonia): $N_1 = 6,775$ ($21.16\%$) — $3.10\times$ imbalance
- Class 2 (COVID-19): $N_2 = 4,236$ ($13.23\%$) — $4.96\times$ imbalance

### 3.2 Effective Sample & Inverse Frequency Reweighting
To prevent the models from degenerating into majority-class predictors, two balancing strategies were implemented:

1. **Inverse Class Frequency Weighting:**
   $$w_c = \frac{N_{\text{total}}}{K \cdot N_c}$$
   where $K = 3$ is the number of diagnostic classes.
   - $w_{\text{Normal}} = \frac{32,018}{3 \times 21,007} = \mathbf{0.508}$
   - $w_{\text{Pneumonia}} = \frac{32,018}{3 \times 6,775} = \mathbf{1.575}$
   - $w_{\text{COVID-19}} = \frac{32,018}{3 \times 4,236} = \mathbf{2.520}$

2. **Weighted Cross-Entropy Loss:**
   $$\mathcal{L}_{\text{WCE}}(\mathbf{y}, \hat{\mathbf{y}}) = - \sum_{c=0}^2 w_c \cdot y_c \log\left(\frac{e^{\hat{y}_c}}{\sum_{j=0}^2 e^{\hat{y}_j}}\right)$$

3. **Empirical Impact:**
   Class reweighting boosted minority COVID-19 recall to $>92\%$ and achieved balanced accuracy of **$82.92\%$** (Swin-Tiny) and **$81.60\%$** (DenseNet121) on the internal test set, compared to an unweighted model where minority recall fell below $68\%$.

---

## 4. Radiographic Artifact Checks & Preprocessing Matrix

Standardization of chest radiographs across diverse scanner manufacturers (Siemens, GE, Philips, Canon) requires careful artifact mitigation.

| Preprocessing Technique | Clinical Risk Level | Mechanism of Harm | Mitigation Strategy in ClinFusionAI |
| :--- | :---: | :--- | :--- |
| **Direct Anisotropic Resize (Squashing)** | **HIGH** | Distorts the cardiothoracic ratio, elongates heart silhouette, and distorts rib angles for non-square radiographs (aspect ratios $0.61 \text{ to } 1.56$). | **Aspect-Preserving Letterboxing:** Square canvas padding (fill=0) before bicubic downsampling. |
| **Aggressive Bilinear Downsampling** | **MODERATE** | Downsampling $1024 \times 1024$ DICOMs to $224 \times 224$ blurs fine reticular interstitial patterns and early subpleural ground-glass haziness. | Anti-aliased **Bicubic interpolation** with anti-aliasing filter. |
| **Unconstrained CLAHE (Clip Limit > 3.0)** | **MODERATE** | Amplifies high-frequency quantum mottle (Poisson noise), exaggerates rib edge halos, and over-sharpens text burn-in markers. | Constrained clip limit $\le 2.0$ over an $8 \times 8$ tile grid, applied only to luminance. |
| **Global Min-Max Normalization ($0 \to 1$)** | **HIGH** | Extreme pixel outliers (radiopaque lead 'L'/'R' markers, surgical wires, pacemakers) compress the dynamic range of soft-tissue lung parenchyma to near-zero. | **Robust 1st–99th Percentile Intensity Clipping** prior to channel normalization. |
| **ImageNet RGB Channel Normalization** | **LOW** | Discrepancy between natural RGB images and grayscale radiographs. | Single-channel grayscale replication across 3 channels followed by standard ImageNet ($\mu, \sigma$) standardization to preserve transfer learning weights. |

---

## 5. Explicit Safeguards Against RSNA and COVID-19 Confounding

### 5.1 Confounding Quantification
In public CXR datasets, collection site and diagnostic label are deeply entangled:
- RSNA: Composed almost entirely of Normal and Non-COVID Pneumonia cases collected from NIH.
- COVID-19 Repositories: Collected during acute pandemic outbreaks from international hospital intensive care units, frequently featuring AP supine portable imaging, ICU monitor lines, and distinctive radiopaque markers.

The bivariate association between repository source and diagnostic label yielded a **Cramér's $V$ of $0.6914$** ($\chi^2 = 29,814.6, df=6, p < 0.0001$). A shallow ResNet-18 trained solely to predict the source repository achieved **$94.84\%$ accuracy**, confirming that models can achieve superficially high classification performance by classifying scanner noise rather than disease pathology.

### 5.2 Quarantined External Validation Safeguard
To detect whether ClinFusionAI models rely on hospital-specific shortcuts, the **Kermany Pediatric Cohort ($N=809$) + Sethy Adult COVID ($N=33$)** was quarantined during all training and hyperparameter selection.

When evaluated on this quarantined cohort, both models suffered severe collapse:
- **Swin-Tiny:** Accuracy fell from **$81.61\%$ to $38.12\%$**; COVID-19 Precision plummeted to **$4.26\%$**.
- **DenseNet121:** Accuracy fell from **$79.93\%$ to $30.64\%$**; COVID-19 Precision fell to **$3.85\%$**.

On 304 healthy pediatric children (`Kermany_Pediatric_Normal`), Swin-Tiny misclassified **253 ($83.2\%$) as COVID-19**! This empirical failure conclusively proved that the model had memorized low-contrast, non-adult global texture patterns as a shortcut for COVID-19.

---

## 6. Diagnostic Failure-Case Archetypes: Viral vs. Bacterial Pneumonia

Detailed clinical analysis of misclassified radiographs revealed four distinct pathological failure archetypes:

```
+-------------------------------------------------------------------------------------------------+
|                              DIAGNOSTIC FAILURE ARCHETYPES                                      |
+-------------------------------------------------------------------------------------------------+
| 1. VIRAL vs. BACTERIAL RADIOGRAPHIC OVERLAP                                                     |
|    - Interstitial infiltrates vs. patchy bronchopneumonia                                       |
|    - Confluent viral consolidation (ARDS / DAD) mimicking dense bacterial lobar pneumonia      |
|    - Result: Cohen et al. pneumonia cases showed >50% misclassification as COVID-19            |
+-------------------------------------------------------------------------------------------------+
| 2. HILAR BRONCHOVASCULAR CONVERGENCE & VASCULAR CROWDING                                        |
|    - Prominent pulmonary vessel convergence in poor inspiratory effort                          |
|    - Result: Normal radiographs misclassified as perihilar pneumonia (17.7% false-positive rate)|
+-------------------------------------------------------------------------------------------------+
| 3. RETROCARDIC & RETRODIAPHRAGMATIC MASKING                                                     |
|    - Dense cardiac silhouette masks left lower lobe alveolar opacification                     |
|    - Result: True bacterial pneumonias misclassified as Normal (25.7% false-negative rate)      |
+-------------------------------------------------------------------------------------------------+
| 4. PEDIATRIC ANATOMICAL DIVERGENCE                                                              |
|    - Horizontal cartilaginous ribs, thymic sail signs, small thoracic volume                   |
|    - Result: 83.2% false-positive COVID-19 classifications in healthy pediatric cohorts         |
+-------------------------------------------------------------------------------------------------+
```

### 6.1 Archetype 1: Viral vs. Bacterial Pneumonia Radiographic Overlap
- **Classical Radiographic Distinction:**
  - *Bacterial Pneumonia:* Typically causes intra-alveolar exudate resulting in homogeneous **lobar or segmental consolidation**, patent **air bronchograms**, and silhouette signs along adjacent cardiac or diaphragmatic borders.
  - *Viral Pneumonia (including COVID-19):* Typically initiates in the bronchial walls and peribronchial interstitial tissues, manifesting as **diffuse, bilateral, multifocal ground-glass opacities (GGO)** with peripheral and subpleural predilection.
- **The Diagnostic Confounding Gray Zone:**
  1. *Atypical Bacterial Pneumonia:* Organisms such as *Mycoplasma pneumoniae*, *Chlamydia pneumoniae*, and *Legionella* frequently present with patchy interstitial opacities and hazy ground-glass haziness rather than dense lobar consolidation, mimicking viral pneumonia.
  2. *Severe Viral Pneumonia & Secondary Bacterial Superinfection:* Advanced COVID-19 or Influenza with Diffuse Alveolar Damage (DAD) progresses to dense confluent alveolar consolidation, mimicking classic bacterial lobar pneumonia.
  3. **Model Vulnerability:** Because 2D projection radiographs compress 3D lung volumes, the models cannot distinguish pure interstitial thickening from mild alveolar fluid. On Cohen et al. test radiographs, $20$ of $37$ confirmed pneumonia cases were misclassified as COVID-19 ($54.1\%$ error rate).

### 6.2 Archetype 2: Hilar Bronchovascular Convergence
In radiographs obtained with sub-optimal inspiratory effort (< 8 posterior ribs visible above the diaphragm), normal pulmonary vascular trunks crowd together around the pulmonary hila. Because deep convolutional filters and Swin self-attention patches detect high-frequency contrast variations, they systematically misidentify dense branching pulmonary vessels as perihilar inflammatory opacification, leading to false-positive pneumonia calls ($17.7\%$ in the RSNA normal test cohort).

### 6.3 Archetype 3: Retrocardiac Masking
Left lower lobe consolidations located posterior to the left ventricular cardiac silhouette or deep within the posterior costophrenic sulcus were systematically overlooked by both models. The radiopaque density of the heart muscle and blood pool attenuates the X-ray beam, obscuring underlying lung consolidation. Without a complementary lateral radiograph, the anterior-posterior (AP) projection leads to a false-negative classification ($25.7\%$ false-negative rate in RSNA pneumonia).

### 6.4 Archetype 4: Pediatric Thoracic Divergence
Pediatric chest radiographs (under 5 years of age) differ fundamentally from adult radiographs:
- Ribs are oriented horizontally rather than obliquely downward.
- The cardiothoracic ratio is naturally larger ($>0.55$).
- The normal thymus creates a prominent mediastinal widening ("thymic sail sign").
- Diaphragmatic excursion is shallower.
These structural distinctions induced a catastrophic domain shift, triggering $>80\%$ false-positive COVID-19 classifications on healthy children.

---

## 7. Reliability Recommendations for Clinical Research

1. **Mandatory Patient-Level Grouping:** Never perform random image-level train/test splits on medical imaging datasets. Authentic patient identifiers must be hashed and grouped to prevent memorization of chronic anatomical landmarks.
2. **Quarantined External Multi-Center Audits:** Internal validation metrics (>80% macro-F1) provide zero guarantee against deployment failure. All medical AI pipelines must be audited on externally locked cohorts from independent hospital systems.
3. **Upstream Uncertainty & Distribution Shift Gating:** Downstream RAG pipelines must not generate clinical impressions when the input image exhibits out-of-distribution characteristics (e.g., pediatric age, severe rotation, low inspiratory volume).
4. **Human-in-the-Loop Governance:** Because automated models cannot reliably resolve viral vs. bacterial overlap or retrocardiac masking, all automated findings must be presented as non-autonomous decision support requiring board-certified radiologist verification.
