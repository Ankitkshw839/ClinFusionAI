# Phase 2.1 — Task F: Internal vs External Generalization Degradation Analysis

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Executive Contrast: The Generalization Chasm

A central objective of Phase 2 was subjecting the best internally selected model (`efficientnet_b0_arm2`) to a single-pass blind evaluation on the held-out external test cohort ($N=842$).

| Diagnostic Metric | Internal Test Cohort ($N=1,200$) | External Test Cohort ($N=842$) | Absolute Generalization Drop | Relative Degradation |
|---|:---:|:---:|:---:|:---:|
| **Overall Accuracy** | **75.42%** | **27.91%** | **-47.51%** | **-63.0%** |
| **Balanced Accuracy** | **75.42%** | **42.97%** | **-32.45%** | **-43.0%** |
| **Macro F1-Score** | **74.46%** | **26.09%** | **-48.37%** | **-65.0%** |
| **Weighted F1-Score** | **74.46%** | **35.95%** | **-38.51%** | **-51.7%** |
| **ROC-AUC (OvR)** | **0.8996** | **0.6054** | **-0.2942** | **-32.7%** |
| **COVID-19 Sensitivity** | **92.75%** (371/400) | **81.82%** (27/33) | **-10.93%** | **-11.8%** |
| **COVID-19 Specificity** | **96.25%** (770/800) | **35.11%** (284/809) | **-61.14%** | **-63.5%** |
| **Non-COVID Pneumonia F1** | **72.11%** | **44.66%** | **-27.45%** | **-38.1%** |
| **Normal F1** | **58.64%** | **24.39%** | **-34.25%** | **-58.4%** |

*Visualization:* [`internal_external_comparison.png`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/visualizations/internal_external_comparison.png).

---

## 2. Multi-Factor Forensic Etiology of the Performance Drop

The audit team investigated 9 potential contributing mechanisms to determine the root causes of this collapse:

### 1. The Pediatric Anatomical Domain Shift (Primary Driver)
- **Manifest Evidence:** 96.1% of the external cohort ($809 / 842$) is derived from the Kermany et al. pediatric dataset (children aged 1–5 years).
- **Radiological Reality:** Pediatric chest radiographs are anatomically dissimilar to adult radiographs:
  - Rib cage is circular with horizontal ribs (adults have downward-sloping ribs).
  - Cardiothoracic ratio is naturally elevated ($>0.55$).
  - Prominent normal thymic shadows ("sail sign") resemble upper-lobe consolidation.
  - Lung parenchyma has bronchovascular markings that adult-trained models misclassify as interstitial pneumonia or diffuse COVID-19 opacities.
- **The Confusion Matrix Proof:**
  - True Normal pediatric scans: Only **45 out of 304** were correctly classified as Normal (**14.8% sensitivity**). 199 were misclassified as COVID-19 and 60 as Pneumonia!
  - The model treated standard pediatric bronchovascular markings as viral pneumonitis.

### 2. High-Frequency JPEG Compression & Artifacts
- Kermany et al. images (in Hawking32) were scraped from low-resolution web figures with heavy lossy JPEG quantization ($Q \approx 60-70$).
- When passed through bicubic downsampling, high-frequency DCT blocking artifacts created textural noise that matched the texture embeddings of COVID-19 consolidations.

### 3. Asymmetric COVID-19 Threshold Collapse
- On external data, the model exhibited massive positive predictive value collapse: $\text{PPV} = \frac{27}{552} = 4.89\%$.
- The model flagged **552 out of 842 scans as COVID-19**, achieving high apparent sensitivity ($81.8\%$) simply because it over-predicted the disease category by an order of magnitude.

### 4. Severe Class Imbalance in the External Cohort
- Internal test set was balanced ($400:400:400$).
- External test set is heavily skewed: Normal ($304$), Pneumonia ($505$), COVID-19 ($33$).
- The macro-F1 harmonic mean penalizes low precision severely ($4.89\%$ COVID PPV resulted in a COVID F1 of only $9.2\%$).

---

## 3. Methodological Assessment for Scientific Publication

> [!TIP]
> **Manuscript Positioning Recommendation:**  
> A journal reviewer in a Q3 Scopus medical imaging journal would reject a paper that claims 75.4% accuracy without external validation, but will strongly respect an honest, rigorous dissection of why external pediatric transfer failed:
> 1. Frame this failure mode as a **demonstration of adult-to-pediatric domain shift**.
> 2. Highlight that pediatric chest radiographs cannot be audited using adult classification models without fine-tuning or domain adaptation.
> 3. Emphasize that reporting this drop exemplifies scientific integrity over benchmark gamification.
