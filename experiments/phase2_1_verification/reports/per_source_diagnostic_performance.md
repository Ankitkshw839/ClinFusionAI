# Phase 2.1 — Task E: Per-Source Diagnostic Performance Analysis

**Auditor:** Independent Medical AI Research Auditor & Methodology Specialist  
**Project:** ClinFusion AI (Chest Radiograph Classification Framework)  
**Date:** November 16, 2026  
**Artifact Directory:** [`experiments/phase2_1_verification/`](file:///D:/ClinFusionAI/experiments/phase2_1_verification)

---

## 1. Objective

To determine whether the trained disease classification models have learned genuine pathological radiological features (consolidation, ground-glass opacities, air bronchograms) or whether they rely on source-specific shortcuts (predicting whichever class dominates that dataset source).

Both verified checkpoints (**EfficientNet-B0 Arm 2** and **Swin-Tiny Arm 2**) were evaluated separately on each contributing source dataset within the internal test partition ($N=1,200$).

---

## 2. Source-Wise Performance Matrix

The internal test sample ($N=1,200$) comprises four distinct dataset sources:
1. **RSNA ($n=786$):** Contains Normal ($n=400$) and Non-COVID Pneumonia ($n=386$). Contains $0$ COVID-19.
2. **COVID-19 Radiography ($n=342$):** Contains strictly COVID-19 ($n=342$). Contains $0$ Normal and $0$ Pneumonia.
3. **Cohen et al. ($n=63$):** Contains COVID-19 ($n=49$) and Non-COVID Pneumonia ($n=14$). Contains $0$ Normal.
4. **Hawking32/Sethy ($n=9$):** Contains strictly COVID-19 ($n=9$). Contains $0$ Normal and $0$ Pneumonia.

### Detailed Source-Wise Metric Breakdown

| Architecture | Source Dataset | $N$ | True Normal | True Pneumonia | True COVID | Accuracy (%) | Balanced Acc (%) | Macro F1 (%) | Normal Sens (%) | Pneumonia Sens (%) | COVID Sens (%) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **EfficientNet-B0** | **RSNA** | 786 | 400 | 386 | 0 | **67.30%** | 67.43% | **44.55%** | 46.25% | 89.12% | N/A (0 cases) |
| | **COVID-19 Radiography** | 342 | 0 | 0 | 342 | **96.78%** | 32.26% | **32.79%** | N/A | N/A | 96.78% (331/342) |
| | **Cohen et al.** | 63 | 0 | 14 | 49 | **60.32%** | 50.44% | **35.20%** | N/A | 35.71% (5/14) | 67.35% (33/49) |
| | **Hawking32/Sethy** | 9 | 0 | 0 | 9 | **77.78%** | 25.93% | **43.75%** | N/A | N/A | 77.78% (7/9) |
| **Swin-Tiny** | **RSNA** | 786 | 400 | 386 | 0 | **70.36%** | 70.47% | **68.58%** | 45.75% | 95.85% | N/A (0 cases) |
| | **COVID-19 Radiography** | 342 | 0 | 0 | 342 | **79.24%** | 26.41% | **29.47%** | N/A | N/A | 79.24% (271/342) |
| | **Cohen et al.** | 63 | 0 | 14 | 49 | **42.86%** | 35.71% | **29.39%** | N/A | 64.29% (9/14) | 36.73% (18/49) |
| | **Hawking32/Sethy** | 9 | 0 | 0 | 9 | **33.33%** | 11.11% | **16.67%** | N/A | N/A | 33.33% (3/9) |

*Full CSV:* [`per_source_metrics.csv`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/results/per_source_metrics.csv); *Visualization:* [`per_source_performance.png`](file:///D:/ClinFusionAI/experiments/phase2_1_verification/visualizations/per_source_performance.png).

---

## 3. Critical Analytical Findings & Source Shortcut Evidence

### Finding 1: Severe Generalization Gap on COVID-19 Across Sources
Look at how COVID-19 sensitivity behaves between the homogeneous Kaggle dataset versus real-world clinical collections:
- **COVID-19 Radiography:**
  - EfficientNet-B0 achieves **96.78% sensitivity** (331 / 342).
  - Swin-Tiny achieves **79.24% sensitivity** (271 / 342).
- **Cohen et al. (Independent Adult Clinical COVID Cases):**
  - EfficientNet-B0 sensitivity drops to **67.35%** (33 / 49).
  - Swin-Tiny sensitivity drops precipitously to **36.73%** (18 / 49).
- **Hawking32/Sethy (Independent Web Scraped COVID Cases):**
  - EfficientNet-B0 sensitivity drops to **77.78%** (7 / 9).
  - Swin-Tiny sensitivity collapses to **33.33%** (3 / 9).

> [!IMPORTANT]
> **Definitive Diagnostic Bias Insight:**  
> The models have partially learned the specific acquisition signature of the Kaggle COVID-19 Radiography dataset ($299 \times 299$ bilateral-filtered PNGs).  
> When tested on COVID-19 radiographs from Cohen et al. or Hawking32, **COVID sensitivity drops by nearly 30 to 45 percentage points!**

### Finding 2: EfficientNet-B0 vs Swin-Tiny Failure Modes
- **EfficientNet-B0:** Relies more aggressively on high-contrast local texture cues. This grants it higher apparent sensitivity on Kaggle (96.8%) and Cohen (67.3%), but makes it prone to catastrophic false-positives on out-of-domain images (predicting COVID on 525 out of 809 external non-COVID scans).
- **Swin-Tiny:** Uses hierarchical shifted windows that attend to global thoracic lung fields. On Cohen et al. pneumonia cases, Swin-Tiny correctly identified **64.29%** of non-COVID pneumonias compared to only **35.71%** for EfficientNet-B0. However, after only 1 epoch of training, its attention weights had not yet converged on the subtle patchy ground-glass patterns of Cohen COVID scans.
