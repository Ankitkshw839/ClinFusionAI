# Phase 8 — Phase 2 Summary: Lung-Mask Shortcut Test & Source Probes (No New Training)

**Lateral-view removal:** Dropped `23` lateral-view BIMCV scans (`18` Train, `3` Val, `2` Test) → `5,281` frontal deduplicated COVID-QU-Ex scans (`3,211` Train, `828` Val, `1,242` Test) in `manifests/covidquex_dedup_frontal_manifest.csv`.  
**Internal test lung masks:** Generated via `torchxrayvision.baseline_models.chestx_det.PSPNet` (`Left Lung` + `Right Lung`). Area-fraction sanity (`N=4,828`): `mean = 0.304 ± 0.074` (`p05 = 0.189`, `p95 = 0.431`, `empty < 5% = 8`, `oversized > 75% = 0`). Visual grid: `figures/phase2_xrv_mask_sanity_internal_test.png`.

## 2.1–2.2 Lung-Mask Shortcut Test (Phase 1 DenseNet121 Baseline, Seeds `42 / 123 / 456`)

| Dataset | Masking Version | N | Macro-F1 (Mean ± SD) | COVID-19 ROC-AUC (Mean ± SD) | COVID-19 Sens (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Internal Test (XRV Masks)** | `original` | 4,828 | **`0.8226 ± 0.0045`** | **`0.9978 ± 0.0004`** | `96.2% ± 1.2%` |
| **Internal Test (XRV Masks)** | `lungs_only` (background = 0) | 4,828 | `0.1993 ± 0.0877` | `0.6203 ± 0.0828` | `71.9% ± 28.8%` |
| **Internal Test (XRV Masks)** | `background_only` (lungs = 0) | 4,828 | **`0.4532 ± 0.0401`** | **`0.9772 ± 0.0027`** | **`94.7% ± 3.5%`** |
| **COVID-QU-Ex Test (GT Masks)** | `original` | 1,242 | `0.2886 ± 0.0462` | `0.5857 ± 0.0797` | `79.8% ± 5.3%` |
| **COVID-QU-Ex Test (GT Masks)** | `lungs_only` (background = 0) | 1,242 | `0.2118 ± 0.0289` | `0.4022 ± 0.0681` | `64.9% ± 48.2%` |
| **COVID-QU-Ex Test (GT Masks)** | `background_only` (lungs = 0) | 1,242 | `0.2889 ± 0.0730` | `0.5894 ± 0.0326` | `83.2% ± 12.7%` |

> **Shortcut Confirmed:** With the lungs completely blacked out (`background_only`), the Phase 1 baseline still achieves **`0.9772` COVID-19 ROC-AUC** (`94.7%` sensitivity) on `Internal_Test_4828`, whereas keeping only the lungs (`lungs_only`) collapses COVID-19 ROC-AUC to **`0.6203`** and Macro-F1 to **`0.1993`**.

## 2.3 Source Probes (Logistic Regression on Frozen Embeddings & Outer Border Strips)

| Probe | Feature Space | Eval Set (N) | Overall Source Acc | Normal Acc | Pneumonia Acc | COVID-19 Acc | `P(BIMCV) → COVID` ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Internal Sources** (`RSNA / COVID-19 Rad / Cohen / Hawking32`) | Outer 16-px Border Strips (`208-D`) | `Internal_Test` (4,828) | **`87.5%`** | `98.9%` | `95.9%` | `16.4%` | — |
| **Internal Sources** (`RSNA / COVID-19 Rad / Cohen / Hawking32`) | Frozen DN121 Emb (`1024-D`) | `Internal_Test` (4,828) | **`98.8%`** | `99.7%` | `99.0%` | `94.3%` | — |
| **CQX Source** (`BIMCV_COVID19` vs `unknown`) | Outer 16-px Border Strips (`208-D`) | `CQX_Test` (1,242) | **`87.1%`** | `94.1%` | `92.8%` | `78.2%` | **`0.9435`** |
| **CQX Source** (`BIMCV_COVID19` vs `unknown`) | Frozen DN121 Emb (`1024-D`) | `CQX_Test` (1,242) | **`96.9%`** | `99.5%` | `97.2%` | `95.4%` | **`0.9844`** |

> **Source-Confound Finding:** Outer border strips alone (zero lung pixels) predict `BIMCV_COVID19` vs `unknown` with `87.1%` accuracy and predict `COVID-19` class in COVID-QU-Ex with **`0.9435` ROC-AUC** (`0.9844` from frozen DenseNet121 embeddings).
