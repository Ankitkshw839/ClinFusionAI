# Phase 8 — Phase 1 Summary: COVID-QU-Ex Inspection, Deduplication & Manifest

## 1.1 Dataset Structure & Source Inference
- **Source archive:** `anasmohammedtahir/covidqu` downloaded to `datasets/covid_qu_ex/`.
- **Folder layout verified on disk:**
  - `Lung Segmentation Data/Lung Segmentation Data/{Train,Val,Test}/{COVID-19,Non-COVID,Normal}/{images,lung masks}` (`33,920` images, `0` missing lung masks).
  - `Infection Segmentation Data/Infection Segmentation Data/...` (subset of `5,826` images with infection masks).
  - `COVID-QU-Ex dataset.txt` explicitly verifies: `COVID-19` (`11,956`), `Non-COVID infections (Viral or Bacterial Pneumonia)` (`11,263` → mapped to `Non-COVID Pneumonia`), `Normal` (`10,701`).
- **Image sizes:** `100%` (`33,920 / 33,920`) are `256 × 256` PNGs.
- **Filename-inferred `source` patterns:**
  - `BIMCV_COVID19`: `8,078` images (`sub-S*_ses-E*_..._bp-chest_*.png`), all in `COVID-19` (`1,953` Train, `509` Val, `724` Test unique subjects; `0` cross-split subject overlap; `324` tagged `_vp-ll_`/`_vp-lateral_`).
  - `unknown`: `25,842` images (`covid_*.png`: `3,878`; `non_COVID (*).png` / `Non_COVID (*).png`: `11,263`; `Normal (*).png`: `10,701`).

## 1.2 Deduplication Findings (Heavy Overlap Confirmed)
Checked all `33,920` images against `train_manifest` (`21,676`), `val_manifest` (`4,672`), `test_manifest` (`4,828`), `external_test_manifest` (`842`, including `809` Kermany pediatric), and `adult_external_manifest` (`135`), using `exact SHA256`, `int32 pHash <= 8`, `Swin-Tiny cos > 0.98`, and `DenseNet121 cos > 0.98`, plus aspect-ratio check (`AR > 1.25`: `0`) and cross-split dedup (`Test > Val > Train` priority):
- **Overlaps with existing sets:** `Train = 24,861`, `Val = 15,928`, `Test = 16,049`, `Legacy_842 (incl. Kermany) = 2,519`, `Adult_135 = 367`; **Union = `28,323 / 33,920` (`83.5%`)**.
- **Cross-split dedup within remaining COVID-QU-Ex:** `Val vs Test = 54`, `Train vs Val/Test = 239` (**`293`** removed).
- **Retained clean deduplicated COVID-QU-Ex:** **`5,304 / 33,920` (`15.6%`)** (`23` lateral-tagged BIMCV images remain: `18` Train, `3` Val, `2` Test).

| Split | Class | N Before | Removed (Train) | Removed (Val/Test) | Removed (Legacy 842) | Removed (Adult 135) | Removed (Cross-Split) | N Removed Total | N After |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | Normal | 6,849 | 5,879 | 4,968 | 779 | 102 | 54 | 6,607 | **242** |
| **Train** | Non-COVID Pneumonia | 7,208 | 4,563 | 3,423 | 786 | 36 | 160 | 5,896 | **1,312** |
| **Train** | COVID-19 | 7,658 | 5,497 | 4,352 | 188 | 98 | 25 | 5,983 | **1,675** |
| **Val** | Normal | 1,712 | 1,525 | 1,300 | 122 | 20 | 12 | 1,671 | **41** |
| **Val** | Non-COVID Pneumonia | 1,802 | 1,135 | 828 | 103 | 11 | 39 | 1,399 | **403** |
| **Val** | COVID-19 | 1,903 | 1,401 | 1,120 | 39 | 25 | 3 | 1,516 | **387** |
| **Test** | Normal | 2,140 | 1,686 | 1,387 | 324 | 27 | 0 | 1,938 | **202** |
| **Test** | Non-COVID Pneumonia | 2,253 | 1,431 | 1,045 | 114 | 15 | 0 | 1,714 | **539** |
| **Test** | COVID-19 | 2,395 | 1,744 | 1,428 | 64 | 33 | 0 | 1,892 | **503** |
| **Total** | **All 3 Classes** | **33,920** | **24,861** | **19,851** | **2,519** | **367** | **293** | **28,616** | **5,304** |

*(Note: Individual overlap columns can overlap on the same image; `N Removed Total` is the union.)*

## 1.4 Class × Source Table (Deduplicated `N = 5,304`) & Source-Confound Warning

| Class | `BIMCV_COVID19` | `unknown` | Total |
| :--- | :---: | :---: | :---: |
| **COVID-19** | 2,374 (`1,553` Tr / `358` Val / `463` Te) | 191 (`122` Tr / `29` Val / `40` Te) | **2,565** |
| **Non-COVID Pneumonia** | 0 | 2,254 (`1,312` Tr / `403` Val / `539` Te) | **2,254** |
| **Normal** | 0 | 485 (`242` Tr / `41` Val / `202` Te) | **485** |

> **[SOURCE-CONFOUND WARNING]:**
> - `Non-COVID Pneumonia` (`2,254`) and `Normal` (`485`) come **100% from a single inferred source label (`unknown`)** with `0` `BIMCV_COVID19` images.
> - Conversely, `BIMCV_COVID19` (`2,374` images) appears **100% in `COVID-19`** (`92.6%` of deduplicated COVID-QU-Ex COVID-19 scans). Thus, within COVID-QU-Ex itself, `BIMCV_COVID19` is completely confounded with the `COVID-19` label.
