# ClinFusion AI — Phase 1.5: Dataset Discovery, Evaluation & Selection Report
**Project:** ClinFusion AI (Chest X-Ray Multi-Source Research Expansion)  
**Target Publication:** Scopus-Indexed Q3/Q2 Medical Imaging Journal  
**Auditor & Lead:** Senior Medical AI Research Engineer & Methodology Auditor  
**Date of Audit:** November 16, 2026  

---

## 1. Executive Context & Motivation

Phase 1 established that the initial ClinFusion AI dataset ($N = 30,300$) suffers from **100% deterministic dataset-source confounding** (Cramér's $V = 1.0000$):
- All 3,616 COVID-19 cases originated from a web-scraped 8-bit PNG dataset ($299 \times 299$).
- All 20,672 Normal and 6,012 Pneumonia cases originated from the RSNA 16-bit DICOM dataset ($1024 \times 1024$).
- A standard ResNet-18 diagnostic source classifier achieved **100.00% accuracy and 1.0000 ROC-AUC** in distinguishing between the two source repositories.
- Swin-Tiny latent embeddings clustered more than twice as strongly by dataset source (Silhouette = 0.6764) as by clinical disease pathology (Silhouette = 0.3156).
- 27 exact duplicate pairs leaked across data splits due to invalid filename-based pseudo-patient IDs.

To build a scientifically defensible cohort for Phase 2 benchmarking and peer-reviewed publication, Phase 1.5 systematically evaluates major public chest radiography datasets, audits their provenance and overlap, harmonizes their diagnostic labels, and establishes verifiable patient/study independence.

---

## 2. In-Depth Candidate Dataset Evaluation

### 1. COVID-QU-Ex Dataset
- **Official Dataset Name:** COVID-QU-Ex Dataset
- **Original Publication:** Tahir AM, Chowdhury MEH, Khandakar A, et al. *"COVID-19 infection localization and severity grading from chest X-ray images."* Computers in Biology and Medicine 2021; 139:105149.
- **Official Download Source:** Kaggle (`anashattat/covidquex` / `anasmohammedtahir/covidqu`) & Qatar University Department of Computer Science.
- **Licensing & Access:** Creative Commons Attribution 4.0 International (CC BY 4.0). Open access for academic research.
- **Total Image Count:** 33,920 chest radiographs + ground-truth lung segmentation masks for all images.
- **Diagnostic Categories:**
  - COVID-19: 11,956 images
  - Non-COVID Infections (Pneumonia): 11,263 images
  - Normal (Healthy controls): 10,701 images
- **Availability of Patient Identifiers:** Aggregated institutional splits with anonymous subject references; full clinical PACS patient IDs not provided.
- **Availability of Study Identifiers:** Folder partitions structured by clinical split (`Infection Segmentation Data` / `Lung Segmentation Data`).
- **Institution / Hospital:** Hamad Medical Corporation (HMC), Doha, Qatar; Medical Image Databank of the Valencian Region (BIMCV), Spain; Hannover Medical School, Germany; SIRM, Italy.
- **Acquisition Equipment & Format:** Standardized $256 \times 256$ grayscale PNG.
- **Label Reliability:** RT-PCR confirmed for COVID-19; clinical report and radiologist consensus for Pneumonia and Normal.
- **Annotation Availability:** High. Full lung segmentation masks for all 33,920 CXRs + 2,913 infection masks.
- **CRITICAL PROVENANCE DISCOVERY (Auditor Audit):**
  A rigorous examination of Tahir et al. (2021) Section 2 revealed the underlying data sources:
  - The **6,012 lung opacity images** used in COVID-QU-Ex's Non-COVID Pneumonia category were **directly imported from the RSNA Pneumonia Detection Challenge**.
  - The **8,851 normal images** were **also directly imported from RSNA**.
  - The **10,814 COVID-19 images** were **imported from BIMCV-COVID19+**.
  - **Scientific Consequence:** COVID-QU-Ex is **NOT an independent clinical cohort from RSNA**. If ClinFusion AI trains on RSNA and tests on COVID-QU-Ex without deduplication, **the test set contains the exact same 6,012 RSNA pneumonia images and 8,851 normal images used in training**.
- **Role in Study:** **REJECTED AS PURE EXTERNAL VALIDATION IN ITS RAW FORM**. Can only serve as external evaluation if all RSNA-derived samples are cryptographically purged.

---

### 2. MIDRC-RICORD (RSNA International COVID-19 Open Radiology Database)
- **Official Dataset Name:** MIDRC-RICORD 1a / 1b / 1c
- **Original Publication:** Tsai EB, Simpson S, Lungren MP, et al. *"The RSNA International COVID-19 Open Radiology Database (RICORD)."* Radiology 2021; 299(1):E110-E117.
- **Official Download Source:** The Cancer Imaging Archive (TCIA) / Gen3 (`data.midrc.org`) / NBIA.
- **Licensing & Access:** MIDRC Data Use Agreement (Open research, requires free account and specialized download client / API token).
- **Total Image Count:** ~1,000–2,500 clinical exams (RICORD 1a: 120 COVID+ CTs and ~1,000 CXRs; 1c: multi-center CXR cohort).
- **Diagnostic Categories:** COVID-19 Positive (PCR confirmed), COVID-19 Negative / Other Pulmonary Infiltrates.
- **Availability of Patient Identifiers:** **Fully verified Patient UIDs** (`RICORD_...`), StudyInstanceUID, SeriesInstanceUID. Complete longitudinal patient tracking.
- **Institution / Hospital:** International consortium across 4 continents curated by RSNA, ACR, and AAPM.
- **Acquisition Equipment & Format:** Native 16-bit DICOM ($>2000 \times 2000$).
- **Label Reliability:** Exceptional. Gold-standard RT-PCR with radiologist grading.
- **Annotation Availability:** Detailed radiological severity scoring and bounding boxes.
- **Limitations:** Focuses primarily on COVID-19 vs non-COVID controls without a dedicated, distinct 3-class "Non-COVID Pneumonia" taxonomy. Gated access client.
- **Role in Study:** High-value reference for DICOM COVID-19 validation; secondary confirmatory candidate.

---

### 3. BIMCV-COVID19+ (Iteration 2 / Full)
- **Official Dataset Name:** BIMCV-COVID19+: A Large Annotated Dataset of RX and CT Images from COVID-19 Patients
- **Original Publication:** Vayá M, Saborit JM, Montell JA, et al. *"BIMCV COVID-19+: a large annotated dataset of RX and CT images of COVID-19 patients."* Medical Image Analysis 2021; 68:101887.
- **Official Download Source:** Medical Imaging Databank of the Valencian Region (BIMCV-CSUSP), Generalitat Valenciana, Spain.
- **Licensing & Access:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0).
- **Total Image Count:** 1,380+ COVID-19 patients, 2,300+ CXRs and CT scans.
- **Diagnostic Categories:** COVID-19 Positive (PCR/serology), COVID-19 Negative control radiographs from PadChest.
- **Availability of Patient Identifiers:** **Fully verified BIDS standard identifiers** (`sub-bimcv_...`), session IDs (`ses-1`, `ses-2`).
- **Institution / Hospital:** Public Healthcare System of the Valencian Community (Conselleria de Sanitat Universal i Salut Pública), Spain.
- **Acquisition Equipment & Format:** Native 16-bit DICOM and 8-bit PNG.
- **Known Limitations:** 2,474 images in the existing ClinFusion AI COVID-19 dataset were scraped from BIMCV Iteration 1. Re-importing raw BIMCV without cross-dataset SHA-256 deduplication causes heavy test-train contamination.
- **Role in Study:** Valuable source of true patient IDs for COVID-19, but requires strict exclusion of previously scraped images.

---

### 4. MIMIC-CXR / MIMIC-CXR-JPG
- **Official Dataset Name:** MIMIC-CXR-JPG v2.0.0
- **Original Publication:** Johnson AEW, Pollard TJ, Berkowitz SJ, et al. *"MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports."* Scientific Data 2019; 6:317.
- **Official Download Source:** PhysioNet (`physionet.org/content/mimic-cxr-jpg/2.0.0/`).
- **Licensing & Access:** PhysioNet Credentialed Data Use Agreement. Requires CITI Program human subjects certification, institutional identity verification, and signed DUA.
- **Total Image Count:** 377,110 radiographs from 65,379 unique patients.
- **Diagnostic Categories:** 14 radiological labels (Pneumonia, Consolidation, No Finding, etc.) derived via CheXpert/NegBio NLP.
- **Availability of Patient Identifiers:** **Strictly verified `subject_id` and `study_id`**.
- **Institution / Hospital:** Beth Israel Deaconess Medical Center, Boston, MA.
- **Known Limitations:** Pre-dates the COVID-19 pandemic (collected 2011–2016; **0 COVID-19 cases**). Gated credentialing restricts open distribution.
- **Role in Study:** Incompatible with COVID-19 acquisition; restricted by PhysioNet credentialing.

---

### 5. CheXpert
- **Official Dataset Name:** CheXpert: A Large Chest Radiograph Dataset
- **Original Publication:** Irvin J, Rajpurkar P, Ko M, et al. *"CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison."* AAAI 2019.
- **Official Download Source:** Stanford ML Group (`stanfordmlgroup.github.io/competitions/chexpert/`).
- **Licensing & Access:** Stanford Research License Agreement (Registration required).
- **Total Image Count:** 224,316 chest radiographs of 65,240 patients.
- **Diagnostic Categories:** 14 thoracic observations (including Pneumonia, Consolidation, No Finding).
- **Availability of Patient Identifiers:** **Verified patient-level folders** (`patient00001` to `patient65240`).
- **Known Limitations:** Pre-dates COVID-19 pandemic (collected Oct 2002 to Jul 2017; **0 COVID-19 cases**). Large storage requirements (~439 GB full, ~11 GB small).
- **Role in Study:** Incompatible with COVID-19 multi-source integration.

---

### 6. NIH ChestX-ray14
- **Official Dataset Name:** ChestX-ray14 (NIH Clinical Center)
- **Original Publication:** Wang X, Peng Y, Lu L, et al. *"ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases."* CVPR 2017.
- **Official Download Source:** NIH Clinical Center Box / Kaggle (`nih-chest-xrays/data`).
- **Licensing & Access:** Public domain / CC0 equivalent open scientific research.
- **Total Image Count:** 112,120 frontal chest radiographs from 30,805 unique patients.
- **Diagnostic Categories:** 14 labels (Pneumonia, Infiltration, Consolidation, No Finding).
- **Availability of Patient Identifiers:** **Explicitly encoded in filenames**: `00000001_000.png` (`00000001` is patient ID; `000` is exam index).
- **Crucial Provenance Link to Existing Cohort:**
  The RSNA Pneumonia Detection Challenge dataset (already stored on disk in ClinFusion AI) was **directly curated from NIH ChestX-ray14**. Specifically, 26,684 radiographs were selected from NIH ChestX-ray14 and re-annotated by 18 board-certified thoracic radiologists from RSNA and STR.
- **Role in Study:** ClinFusion AI already possesses the highest-quality, radiologist-verified subset of NIH ChestX-ray14 locally on disk.

---

### 7. RSNA Pneumonia Detection Challenge Dataset (ALREADY LOCAL)
- **Official Dataset Name:** RSNA Pneumonia Detection Challenge (2018)
- **Original Publication:** Shih G, Wu CC, Halabi SS, et al. *"Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Radiologist Annotations of Pneumonia."* Radiology: Artificial Intelligence 2019; 1(6):e190033.
- **Local Availability:** Stored locally at `D:\ClinFusionAI\datasets\rsna` (26,684 native DICOMs in `stage_2_train_images`).
- **Diagnostic Categories:** Normal ($N = 20,672$) and Pneumonia ($N = 6,012$).
- **Availability of Patient Identifiers:** **Authentic DICOM PatientID GUIDs** matching filenames. Exactly 26,684 unique patients. Verified patient-level independence.
- **Annotation Quality:** Gold-standard multi-radiologist consensus for lung opacity localization.
- **Role in Study:** Retained as primary high-quality source of Normal and Non-COVID Pneumonia cases.

---

### 8. COVID-19 Radiography Database (ALREADY LOCAL - SUBSET)
- **Official Dataset Name:** COVID-19 Radiography Database (Kaggle Award Winner)
- **Original Publication:** Chowdhury MEH, Rahman T, Khandakar A, et al. *"Can AI help in screening Viral and COVID-19 pneumonia?"* IEEE Access 2020; 8:132665-132676. AND Rahman T, Khandakar A, Qiblawey Y, et al. *"Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-rays."* Computers in Biology and Medicine 2021; 132:104319.
- **Local Availability:** Stored locally at `D:\ClinFusionAI\datasets\covid19\images` (3,616 COVID-19 PNGs).
- **Full Dataset Scope on Kaggle:** The full database actually contains 21,165 images across 4 classes: COVID-19 (3,616), Normal (10,192), Lung Opacity (6,012), and Viral Pneumonia (1,345).
- **Critical Provenance Finding:** The 6,012 "Lung Opacity" images and 10,192 "Normal" images in this Kaggle release were downsampled from RSNA! The 1,345 "Viral Pneumonia" images were taken from Kermany et al.'s pediatric cohort (children aged 1–5).
- **Role in Study:** Retain the 3,616 COVID-19 cases (with duplicate filtering), but do not import its Normal or Lung Opacity classes as they duplicate RSNA.

---

### 9. Cohen et al. COVID-19 Image Data Collection (`ieee8023/covid-chestxray-dataset`)
- **Official Dataset Name:** COVID-19 Image Data Collection
- **Original Publication:** Cohen JP, Morrison P, Dao L, Roth K, Duong TQ, Ghassemi M. *"COVID-19 Image Data Collection: Prospective Predictions Are the Worst."* arXiv:2006.11988 (2020).
- **Official Download Source:** GitHub (`https://github.com/ieee8023/covid-chestxray-dataset`).
- **Licensing & Access:** Open Access for research (CC BY-NC-SA 4.0 / MIT / various open hospital licenses).
- **Total Image Count:** 866 chest radiographs + 84 thoracic CT scans across 950 total rows.
- **Diagnostic Categories:**
  - COVID-19 (Viral): 584 radiographs
  - Bacterial Pneumonia (*Streptococcus*, *Klebsiella*, *Legionella*, *Mycoplasma*, *E. Coli*, etc.): 81 radiographs
  - Non-COVID Viral Pneumonia (SARS, MERS, Influenza, Varicella, Herpes): 44 radiographs
  - Fungal Pneumonia (*Pneumocystis*, *Aspergillosis*): 32 radiographs
  - Normal / No Finding: 22 radiographs
- **Availability of Patient Identifiers:** **Genuine `patientid` strings**, longitudinal day offset (`offset`), patient `age`, `sex`, radiological projection `view` (PA, AP, AP Supine), and laboratory status `RT_PCR_positive`.
- **Institution / Hospital:** Multi-institutional international clinical literature collection.
- **Unique Scientific Value:** **Contains both COVID-19 and Non-COVID Pneumonia within the same unified acquisition and curation pipeline**.
- **Role in Study:** **RECOMMENDED FOR ACQUISITION**. Bridges the cross-source gap by providing verified Non-COVID Pneumonia and COVID-19 cases with authentic patient IDs.

---

### 10. Multi-Source Benchmark Cohort (Hawking32 / Sethy Multi-Class CXR)
- **Official Dataset Name:** COVID-19 Chest X-Ray Multi-Class Dataset
- **Original Publication:** Sethy PK, Behera SK, Ratha AK, Biswas P. *"Detection of Coronavirus Disease (COVID-19) Based on Deep Features and Support Vector Machine."* International Journal of Mathematical, Engineering and Management Sciences 2020; 5(4):643-651.
- **Official Download Source:** Hugging Face (`hawking32/covid_chestXray`) / Open Science Framework.
- **Licensing & Access:** MIT License. Open download via `huggingface_hub` (483.84 MB).
- **Total Image Count:** 3,076 chest radiographs.
- **Diagnostic Categories (3 Target Classes):**
  - COVID-19: 576 images (460 train + 116 test)
  - Normal: 1,250 images (1,000 train + 250 test)
  - Pneumonia (Non-COVID): 1,250 images (1,000 train + 250 test)
- **Availability of Patient Identifiers:** Indexed at the exam level (`COVID19(0).jpg`, `NORMAL(0).jpg`, `PNEUMONIA(0).jpg`).
- **Institution / Hospital:** Multi-institutional clinical repository compiled from Italian SIRM, GitHub COVID datasets, and public pneumonia archives.
- **Image Format & Resolution:** Color/grayscale JPEG ($224 \times 224$ to $1024 \times 1024$).
- **Unique Scientific Value:** **All three target classes exist within this single external repository**, enabling both multi-source integration and true cross-source generalization testing.
- **Role in Study:** **RECOMMENDED FOR ACQUISITION AS MULTI-SOURCE BRIDGE AND INDEPENDENT BENCHMARK**.

---

## 3. Comparative Dataset Matrix

| Candidate Dataset | Total Images | Diagnostic Categories | Real Patient IDs | Gated Access | RSNA Overlap Risk | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RSNA Pneumonia** | 26,684 | Normal, Pneumonia | **Yes (GUID)** | No (Local) | N/A (Baseline) | **RETAIN (Primary Normal/Pneumonia)** |
| **COVID-19 Radiography** | 3,616 | COVID-19 only (on disk) | No (Pseudo-ID) | No (Local) | Zero in COVID class | **RETAIN (Primary COVID-19 with Dedup)** |
| **Cohen et al. (ieee8023)** | 950 | COVID-19, Pneumonia, Normal | **Yes (patientid)** | No (GitHub) | None (Literature) | **ACQUIRE (Multi-source Bridge)** |
| **Hawking32 / Sethy** | 3,076 | COVID-19, Normal, Pneumonia | Exam-level | No (HuggingFace) | Partial (Check Dedup) | **ACQUIRE (3-Class Bridge & Test)** |
| **COVID-QU-Ex** | 33,920 | COVID-19, Pneumonia, Normal | Anonymous | No (Kaggle) | **CRITICAL (100% RSNA Pneumonia reused)** | **REJECT AS EXTERNAL TEST (Data Leakage)** |
| **BIMCV-COVID19+** | 2,300+ | COVID-19, Controls | **Yes (BIDS)** | No (Open) | 2,474 already in Kaggle | **DEFER (High Scraping Overlap)** |
| **MIDRC-RICORD** | ~2,500 | COVID-19, Controls | **Yes (UID)** | **Yes (DUA/Client)** | None | **DEFER (Access Restrictions)** |
| **MIMIC-CXR-JPG** | 377,110 | 14 Labels (Pre-COVID) | **Yes (subject_id)** | **Yes (PhysioNet CITI)** | None | **REJECT (0 COVID, Credentialed)** |
| **CheXpert** | 224,316 | 14 Labels (Pre-COVID) | **Yes (patientID)** | **Yes (Registration)** | None | **REJECT (0 COVID cases)** |
| **NIH ChestX-ray14** | 112,120 | 14 Labels (Pre-COVID) | **Yes (00000001)** | No | **100% (RSNA is subset)** | **REDUNDANT (RSNA local)** |

---

## 4. Evidence-Based Selection & Acquisition Plan

Based on rigorous scientific auditing:
1. **Preserve Existing Local Assets**: Retain RSNA ($N = 26,684$) and COVID-19 Radiography ($N = 3,616$).
2. **Download Cohen et al. (`ieee8023/covid-chestxray-dataset`)**: Download directly from GitHub (~650 MB). This adds clinically curated COVID-19 and Non-COVID Pneumonia cases with authentic patient IDs, clinical notes, and PCR verification.
3. **Download Hawking32 Multi-Class Cohort (`hawking32/covid_chestXray`)**: Download via `huggingface_hub` (~484 MB). This introduces balanced representations across all three classes (576 COVID-19, 1,250 Normal, 1,250 Pneumonia), breaking the single-source confounding barrier.
4. **Reject COVID-QU-Ex as External Test**: Formally document that COVID-QU-Ex cannot serve as an independent test set for an RSNA-trained model because COVID-QU-Ex directly ingested RSNA's 6,012 pneumonia cases and 8,851 normal cases.
5. **Cross-Source Overlap Guarantee**: With Cohen and Hawking32 integrated, **all three classes will exist across multiple distinct source repositories**, eliminating deterministic $V = 1.0$ confounding.
