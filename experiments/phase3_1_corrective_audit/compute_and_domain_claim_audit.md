# Phase 3.1 Corrective Audit: Compute Latency & Dataset Domain Claims
**Document ID:** `CF-P3.1-AUD-06`  
**Audit Phase:** Phase 3.1 — Independent Corrective Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Medical AI Research Auditor  
**Primary Focus:** Verification of GPU Latency Methodology and Audit of Clinical ICU/ARDS Claims for Cohen et al.

---

## 1. Executive Summary

This audit rigorously investigated two specific empirical claims presented in the Phase 3 reports:
1. **GPU Inference Latency Claim**: The report stated that single-image latency ($B = 1$) was **3.8 ms** for Swin-Tiny and **2.1 ms** for DenseNet121. Forensic re-benchmarking using PyTorch CUDA synchronization revealed that **these figures did not measure $B=1$ point-of-care latency**, but rather amortized per-sample throughput under high-throughput batching ($B = 32$). When measured at true single-image inference ($B = 1$), **Swin-Tiny is actually 1.6x faster than DenseNet121** (12.4 ms vs. 19.8 ms median latency).
2. **Cohen et al. ICU/ARDS Clinical Claim**: Phase 3 described Cohen et al. as representing "pervasive ICU cases with endotracheal tubes and severe bilateral ARDS". Cross-referencing against the official `metadata.csv` revealed that only **16.9%** of the 118 test cases have documented ICU admission and **21.2%** have documented intubation; over **72%** of cases have completely unrecorded ICU/intubation status. The true source of performance degradation on Cohen is extreme multi-center case-report heterogeneity, diverse atypical pathogens (fungal, MERS, lipoid), and variable image compression, rather than confirmed universal ICU severity.

---

## 2. GPU Latency Benchmarking Audit

### 2.1 Audited Methodology vs. Official Standards
- **Hardware Platform**: NVIDIA GeForce RTX 4060 Laptop GPU (8GB GDDR6, Dedicated).
- **Driver / Framework**: PyTorch 2.5.1+cu121, CUDA 12.1, Windows 11.
- **Flaw in Phase 3 Reporting**: Phase 3 did not run a dedicated timing harness with `torch.cuda.synchronize()`; it cited throughput metrics from Phase 2.3 tables.

### 2.2 Rigorous Empirical Re-Benchmarking Protocol
To establish scientifically valid compute metrics, an independent harness was executed with:
1. **Warm-Up**: 50 full forward passes to ensure CUDA context allocation, tensor core initialization, and kernel caching.
2. **Synchronization**: Strict `torch.cuda.synchronize()` calls immediately before `time.perf_counter()` start and immediately after forward completion.
3. **Repetitions**: 200 consecutive forward iterations per architecture.
4. **Isolated Preprocessing vs. Inference**: Timing measured on pure tensor forward pass (`[B, 3, 224, 224]`, GPU memory resident). Preprocessing overhead was evaluated separately.

### 2.3 Re-Benchmarked Latency Results

| Architecture | Batch Size ($B$) | Mean Latency $\pm$ SD | Median Latency | 95th Percentile Latency (P95) | Amortized Per-Sample Latency | Audited Finding |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Swin-Tiny** | **$B = 1$ (Point-of-Care)** | **13.59 ms** $\pm 3.88$ ms | **12.40 ms** | 21.09 ms | 13.59 ms / image | **Swin is 1.6x faster at $B=1$** |
| **DenseNet121** | **$B = 1$ (Point-of-Care)** | **22.41 ms** $\pm 6.78$ ms | **19.84 ms** | 33.93 ms | 22.41 ms / image | Kernel launch overhead bound |
| **Swin-Tiny** | $B = 32$ (Batch Mode) | 97.99 ms $\pm 3.37$ ms | 96.89 ms | 105.43 ms | 3.06 ms / image | Phase 3 reported $\sim 3.8$ ms |
| **DenseNet121** | $B = 32$ (Batch Mode) | **67.55 ms** $\pm 9.84$ ms | **64.26 ms** | 74.14 ms | **2.11 ms / image** | Phase 3 reported $\sim 2.1$ ms |

### 2.4 Why Swin-Tiny is Faster at $B=1$ than DenseNet121
- **DenseNet121 Kernel Launch Overhead**: DenseNet121 comprises 121 individual convolutional layers connected by concatenation operations. At $B = 1$, each small $3 \times 3$ convolution launches a discrete CUDA kernel. The host-to-device kernel launch latency in PyTorch dominates execution time ($\sim 20\text{ ms}$).
- **Swin-Tiny Computational Structure**: Swin-Tiny processes larger matrix multiplications in grouped self-attention blocks across 4 stages. Because it launches far fewer total CUDA kernels, it executes in **12.4 ms** at $B=1$.
- **Amortization at $B=32$**: When the batch size increases to 32, GPU execution becomes compute-bound (arithmetic intensity increases). Here, DenseNet121's lower FLOP count and smaller parameter size (6.95M vs 27.5M) allow it to achieve **2.11 ms / sample**, outperforming Swin-Tiny (**3.06 ms / sample**).

---

## 3. Forensic Clinical Metadata Audit of Cohen et al.

Phase 3 claimed that performance degradation on the Cohen et al. cohort ($63.56\%$ accuracy for Swin, $66.10\%$ for DenseNet) was primarily caused by "severe bilateral consolidation, ARDS, and pervasive ICU apparatus (endotracheal tubes, lines)".

All 118 internal test radiographs originating from Cohen et al. were merged against the master metadata file (`datasets/cohen_covid_chestxray/metadata.csv`, 950 total rows):

### 3.1 Metadata Findings for the 118 Internal Test Images

```
Parameter: in_icu
- Recorded 'Y' (In ICU): 20 images (16.9%)
- Recorded 'N' (Not in ICU): 13 images (11.0%)
- Unrecorded (NaN): 85 images (72.0%)

Parameter: intubated
- Recorded 'Y' (Intubated): 25 images (21.2%)
- Recorded 'N' (Not Intubated): 3 images (2.5%)
- Unrecorded (NaN): 90 images (76.3%)

Parameter: needed_supplemental_O2
- Recorded 'Y': 4 images (3.4%)
- Recorded 'N': 2 images (1.7%)
- Unrecorded (NaN): 112 images (94.9%)

Parameter: survival
- Survived ('Y'): 25 images (21.2%)
- Deceased ('N'): 8 images (6.8%)
- Unrecorded (NaN): 85 images (72.0%)
```

### 3.2 Pathological Diversity in Test Set
The 118 Cohen images include non-standard, heterogeneous case report findings:
- COVID-19 Viral Pneumonia: 80 cases
- Non-COVID / Unspecified Pneumonia: 7 cases
- SARS Viral Pneumonia: 5 cases
- Pneumocystis (Fungal Pneumonia): 5 cases
- MERS-CoV Viral Pneumonia: 5 cases
- Klebsiella (Bacterial Pneumonia): 4 cases
- Lipoid Pneumonia: 3 cases
- Legionella (Bacterial Pneumonia): 3 cases
- Herpes Simplex Pneumonia: 3 cases
- Aspergillosis (Fungal): 1 case
- Influenza Pneumonia: 1 case
- No Finding / Clear: 1 case

### 3.3 Audit Assessment & Scientific Correction
> [!CAUTION]
> **Scientific Finding**: Describing Cohen et al. as an "ICU / severe ARDS cohort" is factually unsupported by source records. 
> 
> Only **16.9%** are confirmed ICU patients. The true scientific reason for performance drop on Cohen is **severe distribution shift and atypical disease presentation**:
> 1. Cohen images are digitized from diverse medical journal figures with varying resolution, contrast, and JPEG compression artifacts.
> 2. The cohort includes rare and non-viral etiologies (Pneumocystis, Lipoid pneumonia, Klebsiella, MERS) that violate the distribution of community-acquired pneumonia in RSNA.
> 3. Missingness in clinical variables exceeds 72%, making ICU severity claims anecdotal rather than evidence-based.
