# Visual Artifact & Acquisition Confounder Investigation

## 1. Scope of Investigation
To evaluate whether deep learning models are exposed to non-pathological shortcuts, we performed high-resolution visual inspection and intensity profile analysis comparing the RSNA Pneumonia Detection cohort and the COVID-19 Radiography cohort.

## 2. Identified Artifact Categories

| Artifact Category | RSNA Cohort | COVID-19 Cohort | Confounding Severity |
| :--- | :--- | :--- | :--- |
| **Native Matrix Resolution** | 1024 x 1024 (100% of images) | 299 x 299 (100% of images) | **CRITICAL** (Deterministic shortcut) |
| **Interpolation / Aliasing** | Native sensor resolution preserved | High-frequency loss from downsampling to 299x299 | **HIGH** |
| **Dynamic Range & Bit Depth** | Standardized 12/16-bit DICOM windowing | Heterogeneous 8-bit PNG, frequent histogram clipping | **HIGH** |
| **Lateral Padding & Borders** | Strict collimation margins, minimal border artifacts | Inconsistent black lateral bands and non-anatomical crops | **MODERATE** |
| **Radiological Text Markers** | Uniform orientation stamps ('PA'/'AP', 'L'/'R') | Heterogeneous multi-institution stamps, varying font and size | **MODERATE** |
| **Acquisition Device Heterogeneity** | Uniform digital radiography (CR/DX, NIH repository) | Scraped across 6 global web portals (BIMCV, SIRM, Eurorad, etc.) | **CRITICAL** |

## 3. Radiological Evidence & Clinical Risk
- **Resolution Mismatch**: Neural networks trained on mixed datasets can easily exploit frequency-domain cues (e.g., Fourier spectra, blur kernels) to distinguish 299x299 images upscaled to 224x224 versus 1024x1024 images downscaled to 224x224.
- **Histogram Disparity**: RSNA radiographs display consistent tissue attenuation curves, whereas COVID-19 images display pronounced bimodality and high-intensity saturation due to web-compression and differing window/level settings.
- **Interpretation**: A classifier trained on this dataset pair risks achieving high apparent COVID-19 diagnostic performance by classifying dataset origin rather than true ground-glass opacities or bilateral consolidation.
