# ClinFusion AI — Phase 1.5: Label Harmonization & Target Class Mapping Report

## 1. Executive Summary
This report formalizes the clinical and operational harmonization protocol converting heterogeneous multi-source labels into a scientifically defensible three-class diagnostic taxonomy:
- **Class 0: Normal**
- **Class 1: Non-COVID Pneumonia**
- **Class 2: COVID-19**

Phase 1 demonstrated that the original dataset suffered from total source-disease entanglement (Cramér's V = 1.0000, 100% source classification accuracy) because 100% of COVID-19 cases came from a single source while 100% of Normal and Pneumonia cases came from another. The harmonized multi-source cohort establishes cross-source disease overlap across multiple independent datasets.

## 2. Harmonized Class Definitions and Diagnostic Criteria

| Class ID | Class Name | Diagnostic Scope | Diagnostic Inclusion Criteria | Exclusion Criteria |
|---|---|---|---|---|
| **0** | **Normal** | Clear lungs, no active consolidation, infiltrate, or opacity | Formal radiologist sign-off of 'No Finding' or RSNA Target=0 absence of lung opacity | Cases with pneumothorax, severe effusion, cardiomegaly without opacity |
| **1** | **Non-COVID Pneumonia** | Infective pulmonary consolidation / infiltrate | Confirmed bacterial (Streptococcus, Klebsiella, etc.), non-COVID viral (Influenza, SARS, MERS), fungal (Pneumocystis), or pre-2019 RSNA radiologist-confirmed pneumonia opacities | Incidental atelectasis, non-infectious lipid pneumonia, active tuberculosis |
| **2** | **COVID-19** | SARS-CoV-2 viral pneumonia | RT-PCR confirmed COVID-19 or radiologist-adjudicated COVID-19 pneumonia pattern during pandemic | Unverified 'todo' records, indeterminate viral respiratory illness |

## 3. Label Harmonization Mapping Matrix

| Target Class ID | Target Class Name | Source Dataset | Source Original Label | Mapping Rationale |
|---|---|---|---|---|
| 0 | Normal | RSNA | Target=0 (No Lung Opacity / Normal) | RSNA radiologist panel confirmed absence of pneumonia/lung opacity. |
| 1 | Non-COVID Pneumonia | RSNA | Target=1 (Lung Opacity) | RSNA radiologist-annotated lung opacities representing pneumonia before COVID-19 pandemic (2018). |
| 2 | COVID-19 | COVID-19 Radiography | COVID-19 | RT-PCR positive / clinical COVID-19 positive chest radiographs. |
| 0 | Normal | Cohen et al. | No Finding | Normal chest radiograph with zero abnormal radiological findings. |
| 1 | Non-COVID Pneumonia | Cohen et al. | Pneumonia / Bacterial / Viral / Fungal | Clinically confirmed bacterial, viral (influenza, SARS, MERS), or fungal pneumonia. |
| 2 | COVID-19 | Cohen et al. | Pneumonia/Viral/COVID-19 | Confirmed SARS-CoV-2 viral pneumonia cases with clinical metadata. |
| 0 | Normal | Hawking32/Sethy | NORMAL | Normal chest radiographs curated in Sethy et al. benchmark. |
| 1 | Non-COVID Pneumonia | Hawking32/Sethy | PNEUMONIA | Non-COVID pneumonia radiographs curated in Sethy et al. benchmark. |
| 2 | COVID-19 | Hawking32/Sethy | COVID19 | COVID-19 chest radiographs curated in Sethy et al. benchmark. |

## 4. Multi-Source Candidate Cross-Tabulation

```
harmonized_class_name  COVID-19  Non-COVID Pneumonia  Normal    All
source_dataset                                                     
COVID-19 Radiography       3616                    0       0   3616
Cohen et al.                504                  242      18    764
Hawking32/Sethy             116                  521     317    954
RSNA                          0                 6012   20672  26684
All                        4236                 6775   21007  32018
```

## 5. Explicit Clinical Exclusions Log
A total of 186 records were formally excluded from candidate ingestion:
- **Axial CT slices:** Excluded from Cohen et al. to strictly maintain frontal projection radiography modality consistency.
- **Unverified/Pending status:** Excluded Cohen records annotated as 'todo' or without definitive etiology.
- **Distinct Non-Target Pathologies:** Active Tuberculosis (18 cases) and Lipoid Pneumonia (13 cases) were excluded to prevent non-infectious or chronic granulomatous confounding in acute pneumonia evaluation.

Saved Harmonized Data Pool to: `file:///D:/ClinFusionAI/experiments/phase1_5_dataset_reconstruction/results/harmonized_candidate_pool.csv.gz`
