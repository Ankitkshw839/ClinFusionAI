# ClinFusionAI — Phase 3: Structured Failure Analysis & Error Categorization Report
**Document ID:** `CF-P3-REP-06`  
**Phase:** 3 — Explainability & Diagnostic Evaluation  
**Date:** November 20, 2026  
**Auditor / Lead AI Engineer:** Medical Imaging AI Research Group  
**Evaluation Scope:** Exhaustive Diagnostic Error Audit on 4,828 Internal Test Radiographs  
**Data Sources:** [swin_tiny_error_analysis.csv](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/error_analysis/swin_tiny_error_analysis.csv), [densenet121_error_analysis.csv](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/error_analysis/densenet121_error_analysis.csv), and [error_summary_statistics.json](file:///D:/ClinFusionAI/experiments/phase3_explainability/results/error_analysis/error_summary_statistics.json)  
**Gallery Directory:** [experiments/phase3_explainability/visualizations/gradcam_gallery/](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/)

---

## 1. Executive Summary

This report delivers a rigorous clinical and visual post-mortem of all diagnostic errors committed by the primary Vision Transformer (**Swin-Tiny**) and reference CNN (**DenseNet121**) on the ClinFusionAI internal test cohort ($N = 4,828$).

### Summary Statistics
- **Swin-Tiny**: 888 total errors (**18.39% error rate**, 81.61% accuracy).
- **DenseNet121**: 969 total errors (**20.07% error rate**, 79.93% accuracy).
- **Net Performance Differential**: Swin-Tiny avoided **81 errors** committed by DenseNet121.
- **Predominant Failure Axis**: In both models, over **92% of all diagnostic errors** occur along the **Normal $\leftrightarrow$ Non-COVID Pneumonia** axis. In contrast, COVID-19 errors account for less than 8% of total failures.

---

## 2. Structured Error Categorization

All misclassifications were mapped into six mutually exclusive diagnostic error categories:

| Error Category | Clinical Nature | Swin-Tiny Errors | Swin % of Total Errors | DenseNet121 Errors | DenseNet % of Total Errors | Differential ($\Delta$ Swin - DN) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **1. Normal_as_Pneumonia** | False Positive Pneumonia | **571** | 64.30% | 677 | 69.87% | **-106** (Swin avoids 106 FPs) |
| **2. Pneumonia_as_Normal** | False Negative Pneumonia | 252 | 28.38% | **244** | 25.18% | +8 (DN slightly more sensitive) |
| **3. COVID-19_as_Normal** | False Negative COVID | 23 | 2.59% | **7** | 0.72% | +16 (DN misses fewer COVIDs) |
| **4. Pneumonia_as_COVID-19** | Misdiagnosed Bacterial | **21** | 2.36% | 22 | 2.27% | -1 |
| **5. COVID-19_as_Pneumonia** | Misdiagnosed Viral | 18 | 2.03% | **14** | 1.44% | +4 |
| **6. Normal_as_COVID-19** | False Positive COVID | **3** | 0.34% | 5 | 0.52% | **-2** |
| **Total Diagnostic Errors** | Overall Cohort Failures | **888** | 100.0% | **969** | 100.0% | **-81 Net Errors** |

---

## 3. Confidence Tier Breakdown & High-Confidence Error Audit

Errors were stratified into three confidence tiers based on the predicted class probability $\hat{p}$:
- **High-Confidence Error** ($\hat{p} \ge 0.80$): Critical diagnostic failures where the model expressed strong certainty.
- **Moderate-Confidence Error** ($0.60 \le \hat{p} < 0.80$): Borderline cases.
- **Low-Confidence Error** ($\hat{p} < 0.60$): Highly ambiguous cases where model uncertainty approached random assignment.

### 3.1 Confidence Tier Distribution

| Confidence Tier | Swin-Tiny Error Count | Swin-Tiny % of Errors | DenseNet121 Error Count | DenseNet121 % of Errors |
|:---|:---:|:---:|:---:|:---:|
| **High Confidence ($\ge 0.80$)** | **261** | 29.39% | 290 | 29.93% |
| **Moderate Confidence ($0.60 - 0.79$)** | **380** | 42.79% | 399 | 41.18% |
| **Low Confidence ($< 0.60$, Ambiguous)**| **247** | 27.82% | 280 | 28.90% |

### 3.2 Granular Breakdown of High-Confidence ($\ge 0.80$) Errors

| Category | Swin-Tiny High-Conf Errors | DenseNet121 High-Conf Errors | Clinical Risk Assessment |
|:---|:---:|:---:|:---|
| `Normal_as_Pneumonia` | **148** | 196 | Unnecessary antibiotic administration; clinician alert fatigue. |
| `Pneumonia_as_Normal` | 89 | **73** | Delayed antibiotic therapy; progression to sepsis/respiratory failure. |
| `COVID-19_as_Normal` | 10 | **1** | Severe nosocomial outbreak hazard; lack of isolation. |
| `Pneumonia_as_COVID-19` | **10** | 17 | Misplaced cohorting in COVID respiratory wards. |
| `COVID-19_as_Pneumonia` | 3 | **1** | Withholding antivirals/corticosteroids. |
| `Normal_as_COVID-19` | **1** | 2 | Erroneous patient quarantine. |
| **Total High-Confidence Errors** | **261** | **290** | **DenseNet121 has +29 more critical overconfident errors.** |

---

## 4. Grad-CAM Visual Audit: Publication Gallery Inspection

A dedicated gallery of 12 representative cases was compiled into publication-grade, side-by-side 4-panel figures in [experiments/phase3_explainability/visualizations/gradcam_gallery/](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/):

### 4.1 Correct Classifications (Benchmark Cases 1 to 6)
- **Case 01 & 02 (Correct Normal)**:
  - Both models exhibit low, diffuse background salience across both lung zones, with no focal hyper-activation. Swin-Tiny focuses faintly on central bronchovascular architecture, while DenseNet121 shows uniform bilateral fields.
- **Case 03 & 04 (Correct Non-COVID Pneumonia, RSNA Cases with Ground-Truth Bounding Boxes)**:
  - [case_03_Correct_Non-COVID Pneumonia_001031d9-f90.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_03_Correct_Non-COVID%20Pneumonia_001031d9-f90.png) shows a right lower lobe consolidation. The Swin-Tiny peak activation accurately lands within the clinical radiologist bounding box (Pointing Game Hit). DenseNet121 highlights both the consolidation and the cardiac border.
- **Case 05 & 06 (Correct COVID-19 Pneumonia)**:
  - Both architectures generate high-intensity bilateral peripheral and basal activations corresponding to classic multifocal ground-glass opacities, with confidence exceeding $99.5\%$.

### 4.2 Failure Classifications (Audit Cases 7 to 12)
- **Case 07 ([case_07_Failure_Normal_as_Pneumonia_0e9d2259-5fa.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_07_Failure_Normal_as_Pneumonia_0e9d2259-5fa.png))**:
  - **True Label**: Normal. **Predictions**: Swin-Tiny = Pneumonia (98.9% conf), DenseNet121 = Pneumonia (99.7% conf).
  - **Visual Root Cause**: Radiograph exhibits prominent pulmonary vascular markings in the right perihilar region and mild hypoinflation. Both models misinterpreted normal bronchovascular convergence as an inflammatory opacity.
- **Case 08 ([case_08_Failure_Pneumonia_as_Normal_35061124-924.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_08_Failure_Pneumonia_as_Normal_35061124-924.png))**:
  - **True Label**: Pneumonia (annotated box in retrocardiac left lower lobe). **Predictions**: Swin-Tiny = Normal (97.6% conf), DenseNet121 = Normal (96.5% conf).
  - **Visual Root Cause**: Saliency heatmaps for both models completely bypassed the retrocardiac lesion, concentrating attention on the clear right hemithorax.
- **Case 09 ([case_09_Failure_Normal_as_COVID-19_000001-3.jpg.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_09_Failure_Normal_as_COVID-19_000001-3.jpg.png))**:
  - **True Label**: Normal. **Swin Prediction**: COVID-19 (59.2% conf).
  - **Visual Root Cause**: Image exhibits diffuse low-contrast underexposure with grainy digital noise. Grad-CAM shows patchy bilateral peripheral salience mimicking ground-glass opacities.
- **Case 10 ([case_10_Failure_Pneumonia_as_COVID-19_1-s2.0-S0378.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_10_Failure_Pneumonia_as_COVID-19_1-s2.0-S0378.png))**:
  - **True Label**: Bacterial Pneumonia. **Swin Prediction**: COVID-19 (77.8% conf).
  - **Visual Root Cause**: Radiograph from Cohen et al. with extensive bilateral confluent alveolar consolidation and ARDS pattern, which the network classified as severe COVID-19.
- **Case 11 ([case_11_Failure_COVID-19_as_Normal_10.1016-slas.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_11_Failure_COVID-19_as_Normal_10.1016-slas.png))**:
  - **True Label**: COVID-19. **Swin Prediction**: Normal (88.7% conf).
  - **Visual Root Cause**: Early-stage radiograph with faint subpleural ground-glass haze. The network failed to detect subtle density shifts, misclassifying the image as clear parenchyma.
- **Case 12 ([case_12_Failure_COVID-19_as_Pneumonia_covid-19-pne.png](file:///D:/ClinFusionAI/experiments/phase3_explainability/visualizations/gradcam_gallery/case_12_Failure_COVID-19_as_Pneumonia_covid-19-pne.png))**:
  - **True Label**: COVID-19. **Swin Prediction**: Non-COVID Pneumonia (63.4% conf).
  - **Visual Root Cause**: Dense focal lobar consolidation in the left lower lobe without typical bilateral ground glass, causing both models to classify the image as typical bacterial pneumonia.

---

## 5. Artifact & Shortcut Confounding Audit

1. **Letterbox Boundary Padding**:
   - Examination of Grad-CAM heatmaps across all 12 gallery cases and the 30 sanity check cases confirmed **zero edge accumulation** on the letterbox black borders.
2. **Text & Radiopaque Markers**:
   - Neither Swin-Tiny nor DenseNet121 exhibited attention spikes on clinical lead markers ("R", "L", "PORTABLE", or hospital stamps). Activations were strictly confined within the thoracic cage.
3. **Medical Apparatus**:
   - In ICU patients (Cohen et al.), DenseNet121 occasionally showed minor activation around dense endotracheal tubes and central venous catheters, whereas Swin-Tiny's patch attention was more resistant to linear metallic artifacts.
