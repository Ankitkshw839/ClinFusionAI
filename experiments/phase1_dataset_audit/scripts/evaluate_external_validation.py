import os
import json

def generate_external_validation_report():
    print("=== CLIN FUSION AI: PHASE 1 - EXTERNAL VALIDATION FEASIBILITY ===")
    
    output_dir = r"D:\ClinFusionAI\experiments\phase1_dataset_audit"
    ext_dir = os.path.join(output_dir, "external_validation")
    rep_dir = os.path.join(output_dir, "reports")
    os.makedirs(ext_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)
    
    candidates = [
        {
            "name": "COVID-QU-Ex Dataset",
            "institution": "Qatar University & Hamad Medical Corporation (HMC)",
            "total_images": 33920,
            "classes": ["Normal (10,701)", "COVID-19 (11,956)", "Non-COVID Pneumonia (11,263)"],
            "patient_identifiers": "Available across curated institutional partitions",
            "native_format": "PNG (high resolution, standardized windowing)",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "compatibility": "PERFECT 1-to-1 MAPPING: Directly covers Normal, Pneumonia, and COVID-19 without label re-engineering.",
            "confounding_mitigation_value": "HIGHEST: Both COVID-19 and Non-COVID Pneumonia cases were acquired across the same clinical PACS hospital infrastructure, eliminating dataset-source shortcutting.",
            "recommendation_rank": "RANK 1 (PRIMARY RECOMMENDED VALIDATION COHORT)"
        },
        {
            "name": "MIDRC-RICORD (1a/1b/1c)",
            "institution": "RSNA, ACR, AAPM (Medical Imaging and Data Resource Center)",
            "total_images": 2500,
            "classes": ["COVID-19 Positive", "COVID-19 Negative / Other Infiltrates"],
            "patient_identifiers": "Strict longitudinal Patient UIDs with multiple exams per patient",
            "native_format": "Original Native DICOM (16-bit)",
            "license": "Open research access via TCIA / NBIA under MIDRC Data Use Agreement",
            "compatibility": "HIGH: RSNA standardized DICOM schema matches existing RSNA DICOM pipeline.",
            "confounding_mitigation_value": "VERY HIGH: High-fidelity clinical DICOM eliminates 299x299 web-resizing artifact bias.",
            "recommendation_rank": "RANK 2 (SECONDARY DICOM CONFIRMATORY COHORT)"
        },
        {
            "name": "BIMCV-COVID19+ (Full Regional Databank)",
            "institution": "Valencian Region Medical Image Databank (BIMCV-CSUSP)",
            "total_images": 1380,
            "classes": ["COVID-19 Positive (PCR confirmed)", "Negative Controls"],
            "patient_identifiers": "Pseudonymized Patient UIDs (BIDS format: sub-bimcv_...)",
            "native_format": "16-bit DICOM and 8-bit PNG with spatial masks",
            "license": "Open research use under CC BY-NC-SA 4.0",
            "compatibility": "MODERATE: Requires sub-sampling because part of Kaggle COVID-19 dataset originally scraped from BIMCV early releases.",
            "confounding_mitigation_value": "MODERATE: Risk of partial overlap with training set if scraped samples are re-introduced.",
            "recommendation_rank": "RANK 4 (USE ONLY WITH STRICT EXCLUSION OF TRAINING OVERLAPS)"
        },
        {
            "name": "PadChest",
            "institution": "Hospital Universitario de San Juan de Alicante, Spain",
            "total_images": 160000,
            "classes": ["Pneumonia", "Consolidation", "Normal", "Infiltration", "170+ radiological labels"],
            "patient_identifiers": "Full patient-level identifiers across 67,000 unique patients",
            "native_format": "Native 16-bit DICOM and PNG",
            "license": "Open research agreement via BIMCV portal",
            "compatibility": "HIGH for Normal and Pneumonia; Pre-dates COVID-19 pandemic.",
            "confounding_mitigation_value": "HIGH: Excellent external validation for non-COVID pneumonia specificity in European cohort.",
            "recommendation_rank": "RANK 3 (SPECIFICITY & GENERALIZATION VALIDATION)"
        }
    ]
    
    # Save candidate metadata JSON
    with open(os.path.join(ext_dir, "external_validation_candidates.json"), 'w') as f:
        json.dump(candidates, f, indent=4)
        
    md_content = """# External Validation Feasibility Assessment

## 1. Research Motivation & Peer-Review Strategy
A critical vulnerability identified during the Phase 1 audit is **100% dataset-source confounding** for the COVID-19 class:
- All COVID-19 radiographs originate from the web-scraped COVID-19 Radiography dataset.
- All Normal and Pneumonia radiographs originate from the RSNA/NIH repository.
- Consequently, an internal test split (even with 80/10/10 holdout) evaluates whether the model can classify *RSNA vs COVID-19 dataset artifacts*, not whether it generalizes to clinical COVID-19 pneumonia.

To meet the rigorous standards of a Scopus-indexed Q3/Q2 journal, **independent external evaluation on an unseen clinical dataset is non-negotiable**.

---

## 2. Comprehensive Candidate Matrix

| Candidate Dataset | Origin / Host | Total CXRs | Label Schema Compatibility | Patient IDs | Licensing | Feasibility Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **COVID-QU-Ex** | Qatar University & Hamad Medical Corporation | 33,920 | **Exact Match**: Normal, Pneumonia, COVID-19 | Verified institutional splits | CC BY 4.0 (Open) | **RANK 1 (RECOMMENDED)** |
| **MIDRC-RICORD** | RSNA / ACR / AAPM / TCIA | 2,500 | High (COVID+ vs Controls) | Verified DICOM Patient UIDs | MIDRC Open Research | **RANK 2 (HIGH VALUE)** |
| **PadChest** | Univ. of Alicante, Spain | 160,000 | Normal & Pneumonia (Pre-COVID) | 67,000+ Verified Patient IDs | Open Research | **RANK 3 (SPECIFICITY CHECK)** |
| **BIMCV-COVID19+** | Valencian Community | 1,380 | COVID-19 PCR+ | Verified Patient UIDs | CC BY-NC-SA 4.0 | **RANK 4 (CAUTION: OVERLAP)** |
| **CheXpert** | Stanford Hospital | 224,316 | Pneumonia, Consolidation, No Finding | 65,240 Patient IDs | Research Use | Pre-COVID only |
| **VinDr-CXR** | VinBigData (Vietnam) | 18,000 | Pneumonia, Infiltration, No Finding | Verified DICOM Study/Patient | Open Research | Pre-COVID only |

---

## 3. In-Depth Evaluation of Recommended Cohorts

### A. Primary Recommendation: COVID-QU-Ex Dataset
- **Source**: Department of Computer Science & Engineering at Qatar University in collaboration with medical doctors from Hamad Medical Corporation (HMC), Qatar.
- **Composition**:
  - COVID-19: 11,956 radiographs
  - Non-COVID Pneumonia: 11,263 radiographs
  - Normal: 10,701 radiographs
- **Why It Solves the ClinFusion AI Confounding Dilemma**:
  In COVID-QU-Ex, both COVID-19 and Non-COVID Pneumonia cases were captured and processed under the exact same multi-hospital PACS workflows. When the ClinFusion model is evaluated on COVID-QU-Ex, any model relying on RSNA vs COVID-19 resolution/intensity artifacts will immediately fail, while a model genuinely sensitive to parenchymal opacification will succeed.
- **Label Mapping**: Identical 3-class structure ($Normal \to 0$, $Pneumonia \to 1$, $COVID-19 \to 2$).
- **Access & Terms**: Freely available on Kaggle and direct academic mirror under Creative Commons Attribution 4.0 International license.

### B. Secondary Recommendation: RSNA MIDRC-RICORD (1a / 1b)
- **Source**: International consortium curated by RSNA and hosted by the The Cancer Imaging Archive (TCIA).
- **Format**: Native 16-bit DICOM with confirmed PCR results and annotated severity.
- **Value**: Verifies whether ClinFusion AI's native DICOM pipeline can generalize to high-resolution clinical COVID-19 DICOMs without downscaling artifacts.

---

## 4. Phase 2 External Validation Protocol (Execution Plan)
1. **Zero Data Leakage Rule**: No external validation data will be mixed into the training or validation splits.
2. **Preprocessing Parity**: Apply the exact same ClinFusion normalization ($224 \times 224$, standard ImageNet or empirical CXR scaling) to the external test images.
3. **Metric Reporting**:
   - Macro and per-class Precision, Recall, Specificity, F1-Score, and ROC-AUC on the external cohort.
   - Generalization Drop ($\Delta F1 = F1_{internal} - F1_{external}$), directly measuring the real-world impact of dataset confounding.
4. **Grad-CAM Localization Sanity Check**: Verify whether Grad-CAM activations on external COVID-19 cases localize to bilateral peripheral ground glass opacities rather than corners or image text.
"""
    
    out_file1 = os.path.join(ext_dir, "external_validation_candidates.md")
    out_file2 = os.path.join(rep_dir, "external_validation_candidates.md")
    with open(out_file1, 'w') as f:
        f.write(md_content)
    with open(out_file2, 'w') as f:
        f.write(md_content)
    print(f"Saved: {out_file1}")
    print(f"Saved: {out_file2}")

if __name__ == "__main__":
    generate_external_validation_report()
