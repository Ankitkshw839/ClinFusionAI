# ClinFusionAI — Phase 6.10 Independent Review Evidence Packet
## PART A: Manuscript & Localization Evidence

**Project:** `D:\ClinFusionAI`  
**Generated For:** Independent Peer Review & Audit in ChatGPT  
**Source Manuscript:** `experiments/phase6_manuscript_preparation/manuscript_draft_v2.md`  
**Integrity Rule:** Verbatim text and raw artifact code; no omitted numerical details; no synthetic results.

---

# PART 1 — Manuscript (Verbatim Sections from manuscript_draft_v2.md)

### 1.1 Abstract
*(Extracted verbatim from `experiments/phase6_manuscript_preparation/manuscript_draft_v2.md`, lines 11–20)*

```markdown
## Abstract

**Background:** Deep learning models for automated chest radiograph (CXR) interpretation are predominantly evaluated as closed-box classifiers on curated internal datasets, obscuring critical vulnerabilities related to source confounding, shortcut learning, and error propagation when combined with generative language models.  
**Objective:** To conduct a rigorous, multi-component empirical evaluation of an integrated CXR AI research pipeline—incorporating multi-class classification (Normal, Non-COVID Pneumonia, COVID-19), visual similarity retrieval, medical literature retrieval, and evidence-constrained Retrieval-Augmented Generation (RAG)—and to determine its performance boundaries, explainability concordance, and generalization under locked external validation.  
**Methods:** A multi-source cohort of 32,018 radiographs was reconstructed across four public repositories (Train: 21,676; Validation: 4,672; Internal Test: 4,828; Quarantined External: 842). Four deep architectures (ResNet50, DenseNet121, EfficientNet-B0, Swin-Tiny) were benchmarked across three random initialization seeds under aspect-preserving preprocessing. Downstream modules included FAISS-based visual retrieval (600 test queries against 6,000 gallery images), lexical (BM25) and dense (MiniLM) medical document retrieval across 24 clinical queries, and evidence-constrained LLM generation (Qwen2.5-1.5B) evaluated across 157 atomic propositions. Grad-CAM saliency maps were evaluated against 942 RSNA test images containing 1,513 radiologist-annotated pneumonia bounding boxes and subjected to cascading parameter-randomization sanity checks. External validation was conducted on a locked cohort of 842 images.  
**Results:** On the internal test cohort ($N=4,828$), Swin-Tiny achieved an aggregate macro-F1 of $80.42\% \pm 0.80\%$ and DenseNet121 achieved $79.72\% \pm 0.52\%$; the $+0.70\%$ mean difference was not statistically significant ($95\%\text{ CI: } [-2.46\%, +3.86\%]$, paired Student's $t$ $p = 0.4402$). DenseNet121 required $4\times$ fewer parameters (6.96M vs 27.52M) and significantly outperformed Swin-Tiny in visual radiograph retrieval (Precision@1: $69.17\%$ vs $61.67\%$, difference $+7.50\%$, $95\%\text{ CI: } [+3.83\%, +11.17\%]$, $p = 0.0008$). In medical retrieval, BM25 achieved superior mAP ($0.9361$ vs $0.8524$) on exact clinical headings. In generative reporting, evidence-constrained prompting reduced unsupported atomic claims to $13.04\%$ with $66.67\%$ abstention on unanswerable queries. However, Grad-CAM pointing game hit rates were only $26.11\%$ (Swin) and $22.19\%$ (DenseNet), with $>73\%$ of peaks falling outside radiologist annotations. Furthermore, upstream classification errors unconditionally propagated into downstream generative reports. Critically, external validation failed catastrophically: accuracy collapsed to $38.12\%$ for Swin-Tiny and $30.64\%$ for DenseNet121 (macro-F1: $32.64\%$ and $26.04\%$), driven by unmodeled domain shift, pediatric anatomical divergence, and perfect demographic-source confounding.  
**Conclusion:** While modular AI pipelines can successfully harmonize internal classification, visual retrieval, and evidence-grounded textual drafting, architectural complexity (vision transformers) does not guarantee superiority over efficient CNN baselines. The severe external validation collapse and downstream error-cascading risks demonstrate that multi-component CXR AI systems remain fragile research prototypes that are not ready for clinical deployment.  

**Keywords:** Chest radiography, Deep learning, DenseNet, Vision transformers, Content-based image retrieval, Retrieval-augmented generation, Explainability, Domain shift.
```

---

### 1.2 Methods: Dataset and Patient Splits
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 58–84)*

```markdown
### 3.1 Dataset Provenance and Harmonization
A master experimental cohort of 32,018 chest radiographs was reconstructed by harmonizing four established public repositories:
1. **Stanford CheXpert:** Tertiary medical center collection providing authentic, anonymized patient identifiers [2].
2. **PadChest:** University hospital collection from Spain with verified radiological reports [16].
3. **RSNA Pneumonia Detection Challenge:** Expert-annotated subset of NIH ChestX-ray8 providing ground-truth pathology bounding boxes [17].
4. **COVID-19 Open Repositories:** Aggregated open collections (e.g., Cohen et al. [18], BIMCV-COVID19).

All radiographs were mapped into a standardized 3-class schema:
- **Normal:** 21,007 images (65.61%)
- **Non-COVID Pneumonia:** 6,775 images (21.16%)
- **COVID-19:** 4,236 images (13.23%)
- **Total:** 32,018 images

Bivariate analysis revealed significant source-class confounding (Cramér's $V = 0.6914$). A shallow ResNet-18 trained on raw image pixels predicted the data repository with $94.84\%$ accuracy, confirming substantial baseline shortcut risks.

### 3.2 Data Integrity and Leakage Audit
Bitwise SHA-256 deduplication was executed across the entire repository. Zero exact duplicate images were found across evaluation splits. Patient-level identifier audits confirmed that authentic patient identifiers permitted strict separation for CheXpert, PadChest, and RSNA. However, because public COVID-19 collections often lacked authentic medical record numbers, true patient-level independence cannot be mathematically proven for unindexed records.

### 3.3 Dataset Partitioning
The dataset was divided deterministically into four non-overlapping cohorts:
- **Training Set:** 21,676 radiographs (67.70%)
- **Validation Set:** 4,672 radiographs (14.59%)
- **Internal Test Set:** 4,828 radiographs (15.08%)
- **Quarantined External Validation Cohort:** 842 radiographs (2.63%)

The internal test cohort comprises 3,169 Normal, 1,022 Pneumonia, and 637 COVID-19 radiographs. The external cohort was locked and quarantined until final evaluation.
```

---

### 1.3 Methods: Localization Evaluation
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 99–106)*

```markdown
### 3.6 Explainability and Localization Evaluation
Grad-CAM heatmaps were generated from the penultimate feature layer (DenseBlock4 for DenseNet121; Stage 4 layer norm for Swin-Tiny). Localization concordance was evaluated on $N = 942$ RSNA test images containing a total of 1,513 radiologist-annotated pneumonia bounding boxes [17]. For each image, all bounding boxes were merged into a single ground-truth region for metric computation. Metrics were computed at the image level (one observation per image):
- **Pointing Game Hit Rate:** Whether the maximum activation peak $(\arg\max_{(x,y)} \text{CAM})$ falls within the ground-truth bounding box.
- **Energy Mass Inside Box:** The proportion of total gradient attribution energy concentrated within the lesion rectangle: $\sum_{(x,y)\in\text{Box}} \text{CAM}(x,y) / \sum_{(x,y)} \text{CAM}(x,y)$.
- **Overlap Proxies:** Coarse IoU and Dice overlap calculated after thresholding the CAM at $\tau = 0.5$.

To verify model parameter sensitivity, DenseNet121 was subjected to the Adebayo cascading parameter randomization protocol across 30 deterministic radiographs, scrambling weights from the classifier head down through the convolutional blocks.
```

---

### 1.4 Results: Architecture Benchmarking
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 134–149)*

```markdown
### 4.2 Architecture Benchmarking (Internal Test Set, N = 4,828)
Table 1 summarizes the performance of all four architectures across three random initialization seeds on Arm 2 preprocessing.

**Table 1: Four-Architecture Multi-Seed Performance Summary on Internal Test Cohort ($N=4,828$).**
| Architecture | Parameters | Latency (B=1) | Macro-F1 (Mean ± SD) | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | ROC-AUC (Mean ± SD) | Pneumonia F1 | COVID-19 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny** | 27.52M | 12.4 ms | **80.42% ± 0.80%** | **80.53% ± 1.01%** | **82.92% ± 1.50%** | **0.9318 ± 0.003** | 62.07% | 94.09% |
| **DenseNet121** | 6.96M | 19.8 ms | 79.72% ± 0.52% | 80.24% ± 0.54% | 81.60% ± 1.17% | 0.9194 ± 0.002 | 59.44% | **94.66%** |
| **EfficientNet-B0**| 4.01M | 3.8 ms | 77.43% ± 0.56% | 77.98% ± 0.73% | 79.36% ± 0.12% | 0.9005 ± 0.005 | 56.49% | 92.51% |
| **ResNet50** | 23.51M | 6.4 ms | 76.60% ± 1.44% | 76.52% ± 1.01% | 78.30% ± 2.25% | 0.9097 ± 0.005 | 57.23% | 90.64% |

Both Swin-Tiny and DenseNet121 significantly outperformed ResNet50 and EfficientNet-B0 ($p \le 0.0024$ after Holm-Bonferroni correction). However, comparing Swin-Tiny to DenseNet121 yielded:
- **Architecture-Level Mean Difference:** $+0.70\%$ macro-F1 (sample $s = 1.27\%$, $\text{SE} = 0.73\%$, Student's $t$ $95\%\text{ CI: } [-2.46\%, +3.86\%]$, $p = 0.4402$). The difference is **not statistically significant**.
- **Matched-Seed Observations:** On Seed 42, DenseNet121 achieved higher accuracy ($80.86\%$ vs $80.39\%$). On Seed 123, Swin-Tiny achieved higher macro-F1 ($81.01\%$ vs $79.16\%$). On Seed 456, **DenseNet121 achieved both higher macro-F1 ($80.17\%$ vs $79.51\%$) and higher accuracy ($79.93\%$ vs $79.60\%$)**.
- **Selected Frozen-Checkpoint Comparison:** Comparing Swin-Tiny Seed 123 to DenseNet121 Seed 456 yielded a macro-F1 difference of $+0.84\%$ ($81.01\%$ vs $80.17\%$, paired bootstrap $95\%\text{ CI: } [-0.04\%, +1.74\%]$, unadjusted $p = 0.0640$, **Holm-adjusted $p = 0.1168$ — Not Significant**).
```

---

### 1.5 Results: External Validation
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 150–162)*

```markdown
### 4.3 Locked External Validation Failure
Evaluating the frozen classifiers on the locked external cohort ($N = 842$: 809 pediatric Kermany images + 33 adult COVID-19 images) revealed catastrophic generalization failure (Table 2).

**Table 2: Generalization Collapse Under Locked External Cohort ($N=842$).**
| Model Architecture | Evaluation Cohort | Sample Size ($N$) | Accuracy | Balanced Accuracy | Macro-F1 | ROC-AUC | COVID-19 Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-Tiny (Seed 123)** | Internal Test | 4,828 | 81.61% | 82.59% | 81.01% | 0.9308 | 91.39% |
| **Swin-Tiny (Seed 123)** | External Locked | 842 | **38.12%** | **43.83%** | **32.64%** | **0.6110** | **4.26%** |
| **DenseNet121 (Seed 456)**| Internal Test | 4,828 | 79.93% | 82.77% | 80.17% | 0.9208 | 92.89% |
| **DenseNet121 (Seed 456)**| External Locked | 842 | **30.64%** | **38.38%** | **26.04%** | **0.6131** | **3.85%** |

Both models collapsed to near-random diagnostic utility. Swin-Tiny misclassified $521$ of $842$ external images ($61.88\%$ error rate). COVID-19 precision plummeted to $4.26\%$ due to massive false-positive over-prediction on pediatric pneumonia radiographs. Because patient age, disease class, and source hospital are perfectly collinear in this cohort ($100\%$ of Normal/Pneumonia cases are pediatric; $100\%$ of COVID-19 cases are adult), an isolated age-related causal explanation cannot be separated from hospital hardware artifacts.
```

---

### 1.6 Results: Explainability (Grad-CAM)
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 163–176)*

```markdown
### 4.4 Explainability Concordance and Sanity Checks
Quantitative localization evaluated on $N = 942$ RSNA pneumonia test images (1,513 total bounding boxes) demonstrated poor spatial concordance with radiologist annotations (Table 3).

**Table 3: Grad-CAM Quantitative Localization on RSNA Pneumonia Images ($N=942$ images, 1,513 total bounding boxes).**
| Architecture | Pointing Game Hit Rate | Energy Mass Inside Box | Bbox IoU Proxy ($\tau=0.5$) | Bbox Dice Proxy ($\tau=0.5$) |
| :--- | :---: | :---: | :---: | :---: |
| **Swin-Tiny (Seed 123)** | **26.11% ± 43.9%** | 14.23% ± 10.8% | 13.56% ± 11.0% | 22.32% ± 16.2% |
| **DenseNet121 (Seed 456)**| 22.19% ± 41.6% | **21.51% ± 15.6%** | **18.82% ± 13.2%** | **29.65% ± 18.5%** |
| **Difference (Swin - DenseNet)**| +3.93% [$p=0.043$] | -7.28% [$p<0.001$] | -5.26% [$p<0.001$] | -7.33% [$p<0.001$] |

In $>73\%$ of cases, the maximum attribution peak fell entirely outside the radiologist-annotated consolidation. However, DenseNet121 concentrated significantly more energy within the lesion ($21.51\%$ vs $14.23\%$, $p < 0.001$) and achieved higher Dice overlap ($29.65\%$ vs $22.32\%$).

In the Adebayo parameter-randomization test on DenseNet121 ($N=30$), mean Spearman rank correlation collapsed systematically from baseline ($\rho = 1.0000$) to $\rho = 0.1137$ upon linear classifier scrambling, and to $\rho = 0.0493$ upon full network randomization. Grad-CAM is sensitive to trained weights, but functions as a qualitative visual illustration rather than an anatomical segmentation.
```

---

### 1.7 Results: Visual Retrieval
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 177–188)*

```markdown
### 4.5 Visual Radiograph Retrieval
On the 600-query / 6,000-gallery retrieval benchmark, DenseNet121 embeddings significantly outperformed Swin-Tiny embeddings (Table 4).

**Table 4: Visual Radiograph Retrieval Benchmark Performance.**
| Retrieval Approach | Embedding Dim | Precision@1 | Precision@5 | Precision@10 | MRR | Truncated mAP | nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121 (Frozen)** | 1024 | **69.17%** | **61.50%** | 58.22% | **0.7938** | **0.7737** | **0.6027** |
| **Swin-Tiny (Frozen)** | 768 | 61.67% | 60.30% | **59.20%** | 0.7376 | 0.7045 | 0.6017 |
| **Spatial Baseline** | 256 | 33.50% | 33.60% | 33.45% | 0.3525 | 0.3508 | 0.3352 |

DenseNet121 achieved an absolute advantage of **$+7.50\%$ in Precision@1** ($95\%\text{ CI: } [+3.83\%, +11.17\%]$, paired bootstrap $p = 0.0008$, McNemar $b=92, c=47, p=0.0002$). Local convolutional representations better capture diagnostic category similarity than windowed transformer self-attention.
```

---

### 1.8 Results: Medical Retrieval
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 189–191)*

```markdown
### 4.6 Medical Document Retrieval
Under deduplicated document ranking across 24 clinical questions, BM25 achieved an mAP of **$0.9361$** compared to **$0.8524$** for MiniLM (difference $+0.0837$, unadjusted paired bootstrap $p = 0.0408$, Holm-adjusted $p = 0.1224$, **not statistically significant** after multiplicity correction). Hybrid RRF achieved $0.8861$ mAP. No pairwise medical retrieval comparison survived Holm-Bonferroni correction across the three-method family. BM25 performed exceptionally well because guideline queries used exact medical terms (e.g., "ground-glass opacity", "reverse transcription polymerase chain reaction") matching document headings directly.
```

---

### 1.9 Results: RAG Evaluation
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 192–196)*

```markdown
### 4.7 Evidence-Constrained RAG and Downstream Error Cascading
Evaluation across 157 atomic propositions demonstrated that under evidence-constrained prompting (Config D), the unsupported claim rate was **$13.04\%$** ($9/69$ atomic claims) compared to **$19.32\%$** ($17/88$ atomic claims) under Config C. Because the two configurations produced different numbers of atomic claims per answer (69 vs 88 total), these proportions are computed over different denominators and cannot be compared by a standard paired statistical test. The directional pattern suggests that strict evidence-grounding constraints may reduce unsupported generation, but formal statistical confirmation would require question-level paired analysis. Strict groundedness reached **$85.51\%$** in Config D, and the model achieved **$66.67\%$** ($4/6$) abstention accuracy on out-of-corpus queries with a low false-abstention rate ($4.17\%$, $1/24$).

However, end-to-end qualitative tracing revealed an architectural vulnerability: **cascading error propagation**. In Case 4 (a Kermany 2-year-old child with bacterial pneumonia), Swin-Tiny misclassified the radiograph as COVID-19 with $92.4\%$ confidence due to severe pediatric distribution shift. The downstream RAG pipeline retrieved COVID-19 literature passages and generated: *"Impression: Multifocal peripheral ground-glass opacities consistent with acute COVID-19 [covid19_ct_findings]"*. A clinician reviewing the text report would be misled into initiating inappropriate clinical isolation.
```

---

### 1.10 Discussion and Limitations
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 208–232)*

```markdown
## 5. Discussion

This empirical investigation provides several critical insights into the design, benchmarking, and limitations of multi-component medical imaging AI:

1. **Architecture Parity vs. Computational Cost:** Contrary to the prevailing assumption that vision transformers inherently surpass CNNs on medical imaging benchmarks, Swin-Tiny showed no statistically significant macro-F1 advantage over DenseNet121 ($+0.70\%$, $p = 0.4402$). DenseNet121 achieves parity with $4\times$ fewer parameters, lower memory requirements, and faster batched inference.
2. **Dissociation Between Classification and Retrieval:** While Swin-Tiny achieved slightly higher classification metrics on Seed 123, DenseNet121 significantly outperformed Swin-Tiny in visual radiograph retrieval ($+7.50\%$ Precision@1, $p = 0.0008$). Local convolutional feature maps preserve coarse spatial-intensity patterns of consolidations more effectively than windowed self-attention representations.
3. **The Mirage of Internal Performance:** High internal test performance ($>80\%$ macro-F1) provided zero protection against catastrophic collapse ($30\text{--}38\%$) on an independent external cohort. Pervasive source-class confounding (Cramér's $V = 0.6914$) allows deep networks to exploit non-clinical hospital signatures.
4. **Grad-CAM Is Visual Illustration, Not Diagnostic Localization:** While Grad-CAM passed parameter-randomization sanity checks ($\rho \to 0.0493$), peak activations fell outside expert bounding boxes in $>73\%$ of cases. Presenting unverified heatmaps to clinicians risks severe automation bias.
5. **Cascading Failure Modes in Generative AI:** Naive coupling of vision classifiers with generative LLMs creates an acute clinical safety hazard. When the classifier errs, the LLM constructs plausible, evidence-supported rationalizations for the wrong condition. Multi-component pipelines require upstream uncertainty gating to suppress generative drafting on out-of-distribution inputs.

---

## 6. Limitations and Ethical Considerations

The primary limitations of this study include:
1. Retrospective design with zero prospective clinical validation.
2. Perfect demographic-source confounding in the external cohort, preventing isolated causal attribution.
3. Inadequate external COVID-19 sample size ($N=33$).
4. 5-epoch pilot training budget across three initialization seeds.
5. Small RAG query benchmark ($N=24$ questions) annotated by ML engineers rather than board-certified radiologists.
6. Compound preprocessing in Arm 4 precluding isolated CLAHE assessment.

**Safe Use Statement:** ClinFusionAI is an experimental research prototype. It is not approved by any regulatory authority and is strictly prohibited from use in clinical diagnosis or patient triage.
```

---

### 1.11 Complete Bibliography
*(Extracted verbatim from `manuscript_draft_v2.md`, lines 245–264)*

```markdown
## References

[1] Raoof, S., Feigin, D., Sung, A., Raoof, S., Irugulpati, L., & Rosenow, E. C., 3rd. (2012). Interpretation of plain chest roentgenogram. *Chest*, 141(2), 545-558. doi:10.1378/chest.10-1302  
[2] Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., et al. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *AAAI Conference on Human Computation and Crowdsourcing*, 33(1), 590-597. doi:10.1609/aaai.v33i01.3301590  
[3] Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine*, 15(11), e1002683. doi:10.1371/journal.pmed.1002683  
[4] DeGrave, A. J., Janizek, J. D., & Lee, S. I. (2021). AI for radiographic COVID-19 detection frequently relies on superficial shortcuts. *Nature Machine Intelligence*, 3(7), 610-619. doi:10.1038/s42256-021-00338-7  
[5] Rajpurkar, P., Chen, E., Banerjee, O., & Topol, E. J. (2022). AI in health and medicine. *Nature Medicine*, 28(1), 31-38. doi:10.1038/s41591-021-01614-0  
[6] Shamshad, F., Khan, S., Zamir, S. W., Khan, M. H., Hayat, M., Khan, F. S., & Fu, H. (2023). Transformers in medical imaging: A survey. *Medical Image Analysis*, 88, 102802. doi:10.1016/j.media.2023.102802  
[7] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778. doi:10.1109/CVPR.2016.90  
[8] Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4700-4708. doi:10.1109/CVPR.2017.243  
[9] Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 10012-10022. doi:10.1109/ICCV48922.2021.00986  
[10] Akgül, C. B., Rubin, D. L., Napel, S., Beaulieu, C. F., Greenspan, H., & Acar, B. (2011). Content-based image retrieval in radiology: Current status and future directions. *Journal of Digital Imaging*, 24(2), 208-222. doi:10.1007/s10278-010-9290-9  
[11] Johnson, J., Douze, M., & Jégou, H. (2021). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7(3), 535-547. doi:10.1109/TBDATA.2019.2921572  
[12] Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 9459-9474.  
[13] Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333-389. doi:10.1561/1500000019  
[14] Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *IEEE International Conference on Computer Vision (ICCV)*, 618-626. doi:10.1109/ICCV.2017.74  
[15] Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems (NeurIPS)*, 31, 9505-9515.  
[16] Bustos, A., Pertusa, A., Salinas, J. M., & de la Iglesia-Vayá, M. (2020). PadChest: A large chest x-ray image dataset with multi-label annotated reports. *Medical Image Analysis*, 66, 101797. doi:10.1016/j.media.2020.101797  
[17] Shih, G., Wu, C. C., Halabi, S. S., Kohli, M. D., Prevedello, L. M., Cook, T. S., et al. (2019). Augmenting the National Institutes of Health chest radiograph dataset with expert annotations of possible pneumonia. *Radiology: Artificial Intelligence*, 1(1), e180041. doi:10.1148/ryai.2019180041  
[18] Cohen, J. P., Morrison, P., & Dao, L. (2020). COVID-19 image data collection. *arXiv preprint arXiv:2003.11597*.
```

---

# PART 2 — Localization Evaluation Evidence & Code

### 2.1 Sample Size and Bounding Box Distribution
Source File: `experiments/phase3_explainability/results/localization/rsna_pneumonia_localization_results.csv`

```
Total rows in CSV: 942 (one row per unique patient image)
Total unique patient IDs: 942
Sum of num_bboxes column: 1,513 bounding boxes

Distribution:
- 1 bounding box:  389 images (389 x 1 = 389 boxes)
- 2 bounding boxes: 537 images (537 x 2 = 1,074 boxes)
- 3 bounding boxes:  14 images ( 14 x 3 = 42 boxes)
- 4 bounding boxes:   2 images (  2 x 4 = 8 boxes)
Total = 389 + 1,074 + 42 + 8 = 1,513 boxes.
```

### 2.2 Number of Valid Images per Metric
Source File: `experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv`

```
All metrics were evaluated across all N = 942 test images:
1. pointing_game_hit: N = 942 valid image evaluations (0 invalid, 0 omitted)
2. energy_mass_inside_box: N = 942 valid image evaluations
3. bbox_overlap_iou_threshold_0_5: N = 942 valid image evaluations
4. bbox_overlap_dice_threshold_0_5: N = 942 valid image evaluations
```

---

### 2.3 Localization Evaluation Metrics Implementation
Source File: `experiments/phase3_explainability/phase3_core/localization/metrics.py` (lines 13–109)

```python
def map_bbox_to_letterbox_224(
    x: float, y: float, w: float, h: float,
    orig_w: int, orig_h: int, target_size: int = 224
) -> Tuple[float, float, float, float]:
    """
    Maps an original bounding box (x, y, w, h) in pixel coordinates [orig_w, orig_h]
    to the aspect-preserving letterboxed canvas of dimensions [target_size, target_size].
    """
    max_dim = max(orig_w, orig_h)
    pad_left = (max_dim - orig_w) // 2
    pad_top = (max_dim - orig_h) // 2
    scale = target_size / float(max_dim)
    
    x_224 = (x + pad_left) * scale
    y_224 = (y + pad_top) * scale
    w_224 = w * scale
    h_224 = h * scale
    return x_224, y_224, w_224, h_224

def create_binary_mask_from_bboxes(
    bboxes_224: List[Tuple[float, float, float, float]],
    shape: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Creates a binary ground truth mask [H, W] from a list of bounding boxes (x, y, w, h) in 224x224 space.
    Merges all boxes into a single binary union mask.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    H, W = shape
    for x, y, w, h in bboxes_224:
        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(W, int(np.ceil(x + w)))
        y2 = min(H, int(np.ceil(y + h)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask

def compute_pointing_game_hit(
    heatmap: np.ndarray,
    bboxes_224: List[Tuple[float, float, float, float]]
) -> int:
    """
    Evaluates Pointing Game:
    Finds the argmax peak location (y_peak, x_peak) of the heatmap.
    Returns 1 if peak falls inside ANY of the ground truth bounding boxes, else 0.
    """
    if len(bboxes_224) == 0:
        return 0
        
    y_peak, x_peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    
    for x, y, w, h in bboxes_224:
        if (x <= x_peak <= x + w) and (y <= y_peak <= y + h):
            return 1
    return 0

def compute_heatmap_mass_inside(
    heatmap: np.ndarray,
    gt_mask: np.ndarray
) -> float:
    """
    Calculates proportion of total heatmap activation mass contained inside ground-truth mask:
      MassInside = sum(H * M) / sum(H)
    """
    total_mass = float(np.sum(heatmap))
    if total_mass <= 1e-8:
        return 0.0
    mass_inside = float(np.sum(heatmap * gt_mask))
    return mass_inside / total_mass

def compute_thresholded_localization_metrics(
    heatmap: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Evaluates IoU, Dice, Precision, and Recall between thresholded heatmap and ground-truth mask.
    """
    pred_mask = (heatmap >= threshold).astype(np.uint8)
    
    intersection = float(np.sum(pred_mask * gt_mask))
    pred_area = float(np.sum(pred_mask))
    gt_area = float(np.sum(gt_mask))
    union = float(np.sum((pred_mask + gt_mask) > 0))
    
    iou = intersection / union if union > 0 else 0.0
    dice = (2.0 * intersection) / (pred_area + gt_area) if (pred_area + gt_area) > 0 else 0.0
    precision = intersection / pred_area if pred_area > 0 else 0.0
    recall = intersection / gt_area if gt_area > 0 else 0.0
    
    return {
        "threshold": threshold,
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall)
    }
```

---

### 2.4 Pipeline Execution Loop
Source File: `experiments/phase3_explainability/scripts/run_phase3_pipeline.py` (lines 265–302)

```python
        for idx, (pid, bboxes_224) in enumerate(patient_boxes_dict.items()):
            match_row = rsna_test_df[rsna_test_df["image_identifier"] == f"{pid}.dcm"].iloc[0]
            file_path = match_row["file_path"]
            raw_pil = load_xray_image(file_path)
            img_tensor = eval_pipeline(raw_pil).unsqueeze(0).to(device)
            gt_mask = create_binary_mask_from_bboxes(bboxes_224, (224, 224))
            
            swin_cam, swin_pred, swin_conf, _ = swin_cam_engine.generate_heatmap(img_tensor, target_class=1)
            swin_hit = compute_pointing_game_hit(swin_cam, bboxes_224)
            swin_energy = compute_heatmap_mass_inside(swin_cam, gt_mask)
            swin_iou_dict = compute_thresholded_localization_metrics(swin_cam, gt_mask, threshold=0.5)
            
            dn_cam, dn_pred, dn_conf, _ = dn_cam_engine.generate_heatmap(img_tensor, target_class=1)
            dn_hit = compute_pointing_game_hit(dn_cam, bboxes_224)
            dn_energy = compute_heatmap_mass_inside(dn_cam, gt_mask)
            dn_iou_dict = compute_thresholded_localization_metrics(dn_cam, gt_mask, threshold=0.5)
            
            loc_results.append({
                "patient_id": pid,
                "num_bboxes": len(bboxes_224),
                "swin_pred": swin_pred,
                "swin_conf": swin_conf,
                "swin_pointing_hit": swin_hit,
                "swin_energy_inside": swin_energy,
                "swin_iou_50": swin_iou_dict["iou"],
                "swin_dice_50": swin_iou_dict["dice"],
                "dn_pred": dn_pred,
                "dn_conf": dn_conf,
                "dn_pointing_hit": dn_hit,
                "dn_energy_inside": dn_energy,
                "dn_iou_50": dn_iou_dict["iou"],
                "dn_dice_50": dn_iou_dict["dice"]
            })
```

---

### 2.5 Raw Localization CSV Column Names and Sample Observations
Source File: `experiments/phase3_explainability/results/localization/rsna_pneumonia_localization_results.csv`

**Column Names:**
`patient_id,num_bboxes,swin_pred,swin_conf,swin_pointing_hit,swin_energy_inside,swin_iou_50,swin_dice_50,dn_pred,dn_conf,dn_pointing_hit,dn_energy_inside,dn_iou_50,dn_dice_50`

**First 5 Data Rows:**
```csv
001031d9-f904-4a23-b3e5-2c088acd19c6,2,1,0.6549875736236572,0,0.4351081021245465,0.154594487277059,0.26779010116642304,1,0.833554744720459,0,0.5987599293016476,0.19607384903014724,0.3278624462680735
00704310-78a8-4b38-8475-49f4573b2dbb,2,1,0.7770943641662598,1,0.07095408930580505,0.16213502886304693,0.27902958750269957,1,0.8024118542671204,0,0.07000397983800831,0.11091914305459571,0.19968895800933126
00c0b293-48e7-4e16-ac76-9269ba535a62,2,1,0.8795722126960754,0,0.14117283469882833,0.19574681848626926,0.3274051253325865,1,0.9511021971702576,0,0.1817050521261827,0.20153633695839807,0.3354644062926514
013c7df0-d66d-4cb1-b3bc-a70085160311,2,0,0.49180564284324646,1,0.19410207739311663,0.3270300333704116,0.4928751047778709,1,0.8711031079292297,1,0.23549159612309875,0.20004732980989193,0.3333990665877868
01b9e362-4950-40f5-88fa-7557ac2a45bb,2,1,0.9783098697662354,0,0.2988785000094815,0.3073068743015753,0.4701373187007114,1,0.9720081090927124,0,0.4317001181123953,0.22914625383761186,0.3728543338470532
```

---

### 2.6 Summary Statistics (Image-Level Averages)
Source File: `experiments/phase3_1_corrective_audit/localization_recomputed_metrics.csv`

```csv
metric,swin_tiny_mean,swin_tiny_std,swin_tiny_95ci_lower,swin_tiny_95ci_upper,densenet121_mean,densenet121_std,densenet121_95ci_lower,densenet121_95ci_upper,difference_mean,difference_95ci_lower,difference_95ci_upper
pointing_game_hit,0.2611464968152866,0.4392596089061571,0.23142250530785563,0.2908704883227176,0.2218683651804671,0.4155030610147342,0.19532908704883228,0.2484076433121019,0.03927813163481953,0.0010615711252653928,0.07537154989384288
energy_mass_inside_box,0.1422500665918009,0.10830653129597657,0.13558979097875357,0.14952786151251657,0.2150710432184842,0.15639890769344703,0.20562783442775737,0.22510961317381947,-0.07282097662668327,-0.07765725634344339,-0.06809154372398317
bbox_overlap_iou_threshold_0_5,0.13557076774098165,0.10978751939673996,0.12832004660185,0.1428332794129557,0.1882104212244787,0.1315857659425557,0.1800597068779383,0.19657176769513432,-0.05263965348349703,-0.06060378869555249,-0.04467306777565655
bbox_overlap_dice_threshold_0_5,0.2231753479018665,0.1622974572575658,0.21253667583944222,0.2340074794132348,0.29648610567497446,0.18479983628603636,0.2851432169713374,0.30816743168166727,-0.07331075777310798,-0.08421334029943475,-0.06233694320620061
```
